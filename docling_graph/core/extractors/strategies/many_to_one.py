"""
Many-to-one extraction strategy.

Extracts one consolidated model from an entire document.

For LLM backend, extraction behavior is driven by the configured
extraction contract (direct or dense).
"""

import time
from typing import Any, Tuple, Type, cast

from docling_core.types.doc import DoclingDocument
from pydantic import BaseModel

from ....exceptions import ConfigurationError, ExtractionError
from ....logging_utils import get_component_logger
from ....protocols import (
    Backend,
    ExtractionBackendProtocol,
    TextExtractionBackendProtocol,
    get_backend_type,
    is_llm_backend,
    is_vlm_backend,
)
from ...utils.dict_merger import merge_pydantic_models
from ...utils.doclang_format import content_chars
from ...utils.root_identity import repair_root_identity
from ..contracts.auto import resolve_auto_contract, template_output_scales_with_document
from ..contracts.dense.strategy_ops import extract_dense_from_document, extract_dense_from_text
from ..document_processor import DocumentProcessor
from ..extractor_base import BaseExtractor

logger = get_component_logger("ManyToOneStrategy", __name__)


class ManyToOneStrategy(BaseExtractor):
    """
    Many-to-one extraction strategy.

    Extracts one consolidated model from an entire document.
    """

    def __init__(
        self,
        backend: Backend,
        docling_config: str = "ocr",
        extraction_contract: str = "direct",
        use_chunking: bool = True,
        chunk_max_tokens: int | None = None,
        llm_input_format: str = "markdown",
        docling_serve_config: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize extraction strategy.

        Args:
            backend: Extraction backend (VLM or LLM)
            docling_config: Docling pipeline config ("ocr" or "vision")
            llm_input_format: Document serialization for the LLM ('markdown',
                'doclang', or 'doclang-geo')
            docling_serve_config: When set, document conversion is delegated
                to a remote docling-serve instance (see DocumentProcessor)
        """
        super().__init__()
        self.backend = backend

        # Cache protocol checks
        self._is_llm = is_llm_backend(self.backend)
        self._is_vlm = is_vlm_backend(self.backend)
        self._backend_type = get_backend_type(self.backend)
        self._extraction_contract = extraction_contract

        if extraction_contract == "dense" and not use_chunking:
            raise ValueError("Dense extraction requires use_chunking=True.")

        # A chunker is configured whenever chunking is enabled — dense needs it
        # for extraction, and direct uses it (extraction unchanged) only to build
        # a chunk-level provenance index so its nodes can be located precisely.
        chunker_config: dict[str, Any] | None = None
        if use_chunking:
            chunker_config = {"chunk_max_tokens": int(chunk_max_tokens or 512)}

        self.doc_processor = DocumentProcessor(
            docling_config=docling_config,
            chunker_config=chunker_config,
            llm_input_format=llm_input_format,
            docling_serve_config=docling_serve_config,
        )

        logger.info(
            f"Initialized with {self._backend_type.upper()} backend: "
            f"Backend={self.backend.__class__.__name__}"
        )

    def extract(
        self, source: str, template: Type[BaseModel]
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """
        Extract structured data using many-to-one strategy.

        Returns:
            Tuple containing:
                - List with single merged model, or empty list on failure
                - DoclingDocument object (or None if extraction failed)
        """
        try:
            if self._is_vlm:
                logger.info("Using VLM backend")
                return self._extract_with_vlm(
                    cast(ExtractionBackendProtocol, self.backend), source, template
                )

            elif self._is_llm:
                logger.info("Using LLM backend (%s extraction)", self._extraction_contract)
                return self._extract_with_llm(
                    cast(TextExtractionBackendProtocol, self.backend), source, template
                )

            else:
                backend_class = self.backend.__class__.__name__
                raise TypeError(
                    f"Backend '{backend_class}' does not implement a recognized extraction protocol"
                )

        except (ExtractionError, ConfigurationError):
            # Conversion/extraction failures carry a precise cause (auth,
            # timeout, HTTP status, ...) — let the pipeline surface it instead
            # of laundering it into an empty result.
            raise
        except Exception as e:
            logger.error(f"Extraction error: {e}")
            import traceback

            logger.debug(f"Traceback:\n{traceback.format_exc()}")
            return [], None

    def extract_from_document(
        self, document: DoclingDocument, template: Type[BaseModel]
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """
        Extract from a pre-converted DoclingDocument (skips file conversion).

        Honors the configured extraction contract (direct or dense), so large
        pre-converted documents still get chunked dense extraction.
        """
        if not self._is_llm:
            raise ExtractionError(
                "Pre-converted DoclingDocument input requires the LLM backend",
                details={"backend": self.backend.__class__.__name__},
            )
        return self._extract_direct_mode(
            cast(TextExtractionBackendProtocol, self.backend), document, template
        )

    def _extract_with_vlm(
        self, backend: ExtractionBackendProtocol, source: str, template: Type[BaseModel]
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """Extract using VLM backend."""
        try:
            logger.info("Running VLM extraction...")
            models = backend.extract_from_document(source, template)

            if not models:
                logger.warning("No models extracted by VLM")
                return [], None

            if len(models) == 1:
                logger.info("Single-page document extracted")
                return models, None

            logger.info(f"Merging {len(models)} page models...")
            merged_model = merge_pydantic_models(
                models,
                template,
                description_merge_fields={"description", "summary"},
                description_merge_max_length=4096,
            )

            if merged_model:
                logger.info("Successfully merged VLM page models")
                return [merged_model], None
            else:
                logger.warning("Merge failed - returning all page models (zero data loss)")
                return models, None

        except Exception as e:
            logger.error(f"VLM extraction failed: {e}")
            import traceback

            logger.debug(f"Traceback:\n{traceback.format_exc()}")
            return [], None

    def _extract_with_llm(
        self, backend: TextExtractionBackendProtocol, source: str, template: Type[BaseModel]
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """Extract using LLM backend (contract-driven full-document extraction)."""
        try:
            conversion_started_at = time.time()
            document = self.doc_processor.convert_to_docling_doc(source)
            conversion_runtime_seconds = time.time() - conversion_started_at
            return self._extract_direct_mode(
                backend,
                document,
                template,
                conversion_runtime_seconds=conversion_runtime_seconds,
            )
        except (ExtractionError, ConfigurationError):
            # Conversion failures (docling-serve auth/timeout/HTTP errors,
            # parse failures) carry a precise cause — let them propagate.
            raise
        except Exception as e:
            logger.error(f"LLM extraction failed: {e}")
            import traceback

            logger.debug(f"Traceback:\n{traceback.format_exc()}")
            return [], None

    def _extract_with_llm_from_text(
        self,
        backend: TextExtractionBackendProtocol,
        text: str,
        template: Type[BaseModel],
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """
        Extract using LLM backend from raw text/markdown input.

        Handles TEXT, TEXT_FILE, and MARKDOWN inputs that don't have a DoclingDocument.
        """
        try:
            return self._extract_direct_mode_from_text(backend, text, template)
        except Exception as e:
            logger.error(f"LLM text extraction failed: {e}")
            import traceback

            logger.debug(f"Traceback:\n{traceback.format_exc()}")
            return [], None

    def _resolve_contract(
        self,
        backend: TextExtractionBackendProtocol,
        markdown: str,
        template: Type[BaseModel] | None = None,
    ) -> str:
        """Resolve the effective contract for this document.

        Explicit contracts pass through. "auto" picks direct when a single
        full-document call fits both the model's context window and its
        output budget, dense otherwise; the decision and the numbers behind
        it are logged so a run is never opaque about which path it took.

        The size heuristic measures CONTENT characters (markup stripped for
        DocLang serializations): the same document must resolve to the same
        contract regardless of which LLM serialization the user picked, and
        DocLang markup inflates raw length without adding information. The
        backend's pre-flight context check still uses the actual serialized
        text it sends.
        """
        if self._extraction_contract != "auto":
            return self._extraction_contract

        budget_fn = getattr(backend, "_estimated_output_token_budget", None)
        output_budget = int(budget_fn()) if callable(budget_fn) else 4092
        context_limit = getattr(getattr(backend, "client", None), "context_limit", None)
        chunking_available = getattr(self.doc_processor, "chunker", None) is not None and hasattr(
            backend, "extract_from_chunk_batches"
        )
        input_format = getattr(self.doc_processor, "llm_input_format", "markdown")

        decision = resolve_auto_contract(
            markdown_chars=content_chars(markdown, input_format),
            output_budget_tokens=output_budget,
            context_limit_tokens=context_limit if isinstance(context_limit, int) else None,
            chunking_available=chunking_available,
            output_scales_with_document=(
                template_output_scales_with_document(template) if template is not None else True
            ),
        )
        logger.info("Resolved %s", decision.describe(), extra={"component": "AutoContract"})
        return decision.contract

    def _direct_escalation_reason(
        self,
        backend: TextExtractionBackendProtocol,
        effective_contract: str,
        model: BaseModel | None,
    ) -> str | None:
        """Why an auto-selected direct call should be redone as dense, if at all.

        "auto" predicts from the document's size; when the prediction was
        direct and the call came back empty (refused for length, unparseable)
        or cut off at the output limit, the document was a dense one after all.
        Explicit contracts are never second-guessed, and a direct call that was
        itself the fallback of a failed dense run is final.
        """
        if self._extraction_contract != "auto" or effective_contract != "direct":
            return None
        if getattr(self.doc_processor, "chunker", None) is None or not hasattr(
            backend, "extract_from_chunk_batches"
        ):
            return None
        if model is None:
            return "returned no result"
        diagnostics = getattr(backend, "last_call_diagnostics", None)
        if isinstance(diagnostics, dict) and diagnostics.get("truncated"):
            return "was cut off at the output limit"
        return None

    def _resolve_llm_format(
        self,
        backend: TextExtractionBackendProtocol,
        effective_contract: str,
        *,
        text_input: bool = False,
    ) -> bool:
        """Resolve ``llm_input_format="auto"`` once the contract is known.

        Pairing (2026-07-06 benchmark): direct -> doclang-geo (geometry
        recovers footer identifiers and table matrices in one-call
        extraction), dense -> doclang (structure without geometry keeps chunk
        batches content-dense). Raw text inputs have no DoclingDocument to
        serialize, so ``text_input=True`` resolves to markdown. Updates the
        document processor (full-text + chunk serialization) and the backend
        (prompt framing + dense orchestrator config). Returns True when a
        resolution was applied, so callers can re-serialize text produced
        before the resolution.
        """
        if getattr(self.doc_processor, "llm_input_format", "markdown") != "auto":
            return False
        if text_input:
            resolved = "markdown"
        else:
            resolved = "doclang-geo" if effective_contract == "direct" else "doclang"
        logger.info(
            "Resolved llm_input_format=auto -> %s (contract=%s)",
            resolved,
            effective_contract,
            extra={"component": "AutoContract"},
        )
        set_format = getattr(self.doc_processor, "set_llm_input_format", None)
        if callable(set_format):
            set_format(resolved)
        if hasattr(backend, "llm_input_format"):
            backend.llm_input_format = resolved
        raw = getattr(backend, "_dense_config_raw", None)
        if isinstance(raw, dict):
            raw["llm_input_format"] = resolved
        return True

    def _extract_direct_mode_from_text(
        self,
        backend: TextExtractionBackendProtocol,
        text: str,
        template: Type[BaseModel],
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """Contract-driven extraction from raw text."""
        logger.info("Contract-driven mode: full-text extraction")

        try:
            # Emit one docling_conversion event so the step appears (conversion skipped / text input)
            if hasattr(self, "trace_data") and self.trace_data:
                self.trace_data.emit(
                    "page_markdown_extracted",
                    "extraction",
                    {
                        "page_number": 1,
                        "text_content": text or "",
                        "metadata": {"source": "text_input"},
                    },
                )
                self.trace_data.emit(
                    "docling_conversion_completed",
                    "extraction",
                    {"runtime_seconds": 0.0, "page_count": 1, "source": "text_input"},
                )
            if (
                hasattr(self, "trace_data")
                and self.trace_data is not None
                and hasattr(backend, "trace_data")
            ):
                backend.trace_data = self.trace_data

            effective_contract = self._resolve_contract(backend, text, template)
            self._resolve_llm_format(backend, effective_contract, text_input=True)
            if effective_contract == "dense" and hasattr(backend, "extract_from_chunk_batches"):
                model, extraction_time = extract_dense_from_text(
                    backend=backend,
                    doc_processor=self.doc_processor,
                    text=text,
                    template=template,
                )
                if hasattr(self, "trace_data") and self.trace_data:
                    extraction_metadata = {}
                    backend_diag = getattr(backend, "last_call_diagnostics", None)
                    if isinstance(backend_diag, dict) and backend_diag:
                        extraction_metadata.update(backend_diag)
                    self.trace_data.emit(
                        "extraction_completed",
                        "extraction",
                        {
                            "extraction_id": 0,
                            "source_type": "chunk",
                            "source_id": 0,
                            "parsed_model": model,
                            "extraction_time": extraction_time,
                            "error": None,
                            "metadata": extraction_metadata,
                        },
                    )
                if model:
                    logger.info("Dense text extraction successful")
                    repair_root_identity(model)
                    return [model], None
                logger.warning(
                    "Dense text extraction returned no model; falling back to direct extraction"
                )
                # Fall through to the direct single-call path below.
            start_time = time.time()
            # Always a direct single call: the dense path (when applicable)
            # already ran above with proper chunking, so the backend must not
            # re-enter dense with the whole text as one chunk.
            model = backend.extract_from_markdown(
                markdown=text,
                template=template,
                context="text input",
                is_partial=False,
                allow_dense=False,
            )
            extraction_time = time.time() - start_time

            if hasattr(self, "trace_data") and self.trace_data:
                extraction_metadata = {}
                backend_diag = getattr(backend, "last_call_diagnostics", None)
                if isinstance(backend_diag, dict) and backend_diag:
                    extraction_metadata.update(backend_diag)
                self.trace_data.emit(
                    "extraction_completed",
                    "extraction",
                    {
                        "extraction_id": 0,
                        "source_type": "chunk",
                        "source_id": 0,
                        "parsed_model": model,
                        "extraction_time": extraction_time,
                        "error": None,
                        "metadata": extraction_metadata,
                    },
                )

            escalation = self._direct_escalation_reason(backend, effective_contract, model)
            if escalation:
                logger.warning(
                    "Direct extraction %s; auto contract is retrying with dense extraction",
                    escalation,
                )
                dense_model, _dense_time = extract_dense_from_text(
                    backend=backend,
                    doc_processor=self.doc_processor,
                    text=text,
                    template=template,
                )
                if dense_model:
                    repair_root_identity(dense_model)
                    return [dense_model], None

            if model:
                logger.info("Direct text extraction successful")
                repair_root_identity(model)
                return [model], None
            else:
                logger.warning("Direct text extraction returned no model")
                return [], None

        except Exception as e:
            logger.error(f"Direct text extraction failed: {e}")
            if hasattr(self, "trace_data") and self.trace_data:
                self.trace_data.emit(
                    "extraction_failed",
                    "extraction",
                    {
                        "extraction_id": 0,
                        "source_type": "chunk",
                        "source_id": 0,
                        "parsed_model": None,
                        "extraction_time": 0.0,
                        "error": str(e),
                        "metadata": {},
                    },
                )
            return [], None

    def _extract_direct_mode(
        self,
        backend: TextExtractionBackendProtocol,
        document: DoclingDocument,
        template: Type[BaseModel],
        conversion_runtime_seconds: float = 0.0,
    ) -> Tuple[list[BaseModel], DoclingDocument | None]:
        """Contract-driven full-document extraction."""
        logger.info("Contract-driven mode: full-document extraction")

        try:
            full_markdown = self.doc_processor.extract_full_markdown(document)

            if hasattr(self, "trace_data") and self.trace_data:
                page_markdown_started_at = time.time()
                page_markdowns = self.doc_processor.extract_page_markdowns(document)
                page_markdown_runtime_seconds = time.time() - page_markdown_started_at
                if len(page_markdowns) == 0:
                    # Ensure docling_conversion step appears (e.g. single-page or non-paged doc)
                    self.trace_data.emit(
                        "page_markdown_extracted",
                        "extraction",
                        {"page_number": 1, "text_content": full_markdown or "", "metadata": {}},
                    )
                else:
                    for page_num, page_md in enumerate(page_markdowns, start=1):
                        self.trace_data.emit(
                            "page_markdown_extracted",
                            "extraction",
                            {"page_number": page_num, "text_content": page_md, "metadata": {}},
                        )
                self.trace_data.emit(
                    "docling_conversion_completed",
                    "extraction",
                    {
                        "runtime_seconds": conversion_runtime_seconds
                        + page_markdown_runtime_seconds,
                        "page_count": len(page_markdowns) if page_markdowns else 1,
                        "source": "docling_document_conversion",
                    },
                )

            if (
                hasattr(self, "trace_data")
                and self.trace_data is not None
                and hasattr(backend, "trace_data")
            ):
                backend.trace_data = self.trace_data

            effective_contract = self._resolve_contract(backend, full_markdown, template)
            if self._resolve_llm_format(backend, effective_contract):
                # The text above was serialized before the format resolution;
                # re-serialize so the LLM sees the resolved format.
                full_markdown = self.doc_processor.extract_full_markdown(document)
            if effective_contract == "dense" and hasattr(backend, "extract_from_chunk_batches"):
                model, extraction_time = extract_dense_from_document(
                    backend=backend,
                    doc_processor=self.doc_processor,
                    document=document,
                    template=template,
                    trace_data=self.trace_data if hasattr(self, "trace_data") else None,
                )
                if hasattr(self, "trace_data") and self.trace_data:
                    extraction_metadata = {}
                    backend_diag = getattr(backend, "last_call_diagnostics", None)
                    if isinstance(backend_diag, dict) and backend_diag:
                        extraction_metadata.update(backend_diag)
                    self.trace_data.emit(
                        "extraction_completed",
                        "extraction",
                        {
                            "extraction_id": 0,
                            "source_type": "chunk_batch",
                            "source_id": 0,
                            "parsed_model": model,
                            "extraction_time": extraction_time,
                            "error": None,
                            "metadata": extraction_metadata,
                        },
                    )
                if model:
                    logger.info("Dense extraction successful")
                    repair_root_identity(model, document_stem=getattr(document, "name", None))
                    return [model], document
                logger.warning(
                    "Dense extraction returned no model; falling back to direct extraction"
                )
                # Fall through to the direct single-call path below.

            start_time = time.time()
            # Always a direct single call: the dense path (when applicable)
            # already ran above with proper chunking, so the backend must not
            # re-enter dense with the whole document as one chunk.
            model = backend.extract_from_markdown(
                markdown=full_markdown,
                template=template,
                context="full document",
                is_partial=False,
                allow_dense=False,
            )
            extraction_time = time.time() - start_time

            if hasattr(self, "trace_data") and self.trace_data:
                direct_extraction_metadata: dict[str, Any] = {}
                backend_diag = getattr(backend, "last_call_diagnostics", None)
                if isinstance(backend_diag, dict) and backend_diag:
                    direct_extraction_metadata.update(backend_diag)
                self.trace_data.emit(
                    "extraction_completed",
                    "extraction",
                    {
                        "extraction_id": 0,
                        "source_type": "chunk",
                        "source_id": 0,
                        "parsed_model": model,
                        "extraction_time": extraction_time,
                        "error": None,
                        "metadata": direct_extraction_metadata,
                    },
                )

            escalation = self._direct_escalation_reason(backend, effective_contract, model)
            if escalation:
                logger.warning(
                    "Direct extraction %s; auto contract is retrying with dense extraction",
                    escalation,
                )
                dense_model, _dense_time = extract_dense_from_document(
                    backend=backend,
                    doc_processor=self.doc_processor,
                    document=document,
                    template=template,
                    trace_data=self.trace_data if hasattr(self, "trace_data") else None,
                )
                if dense_model:
                    repair_root_identity(dense_model, document_stem=getattr(document, "name", None))
                    return [dense_model], document

            if model:
                logger.info("Direct extraction successful")
                repair_root_identity(model, document_stem=getattr(document, "name", None))
                self._attach_direct_provenance(backend, document)
                return [model], document
            else:
                logger.warning("Direct extraction returned no model")
                return [], document

        except Exception as e:
            logger.error(f"Direct extraction failed: {e}")
            if hasattr(self, "trace_data") and self.trace_data:
                self.trace_data.emit(
                    "extraction_failed",
                    "extraction",
                    {
                        "extraction_id": 0,
                        "source_type": "chunk",
                        "source_id": 0,
                        "parsed_model": None,
                        "extraction_time": 0.0,
                        "error": str(e),
                        "metadata": {},
                    },
                )
            return [], document

    def _attach_direct_provenance(self, backend: Any, document: DoclingDocument) -> None:
        """Upgrade the direct contract's document-level ledger to a chunk index.

        The direct call extracts the whole document at once, so there are no
        skeleton anchors — but chunking the document (page numbers + text) lets
        the binder verbatim-locate each extracted node's identifier, turning
        "whole document" into an exact chunk/page. Falls back silently to the
        backend's document-level ledger when provenance is off or no chunker is
        available (e.g. a format Docling exposes no structure for).
        """
        if getattr(backend, "last_provenance", None) is None:
            return  # provenance disabled: backend produced no ledger
        processor = self.doc_processor
        if getattr(processor, "chunker", None) is None:
            return  # keep the document-level fallback
        try:
            chunks, metadata = processor.extract_chunks_with_metadata(document)
        except Exception as e:
            logger.warning("Direct provenance chunk index unavailable: %s", e)
            return
        if not chunks:
            return
        from ...provenance import chunk_index_ledger

        backend.last_provenance = chunk_index_ledger(chunks, metadata)
