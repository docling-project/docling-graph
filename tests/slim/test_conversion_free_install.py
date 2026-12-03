"""The base install must work without torch and the docling model stack.

CI runs this module in an environment built from the base dependencies only
(``DOCLING_GRAPH_EXPECT_SLIM=1``), where it also asserts that the heavy
packages really are absent. In a full development environment the same
tests run as ordinary checks of the conversion-free paths.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from docling_graph import run_pipeline
from docling_graph.exceptions import PipelineError

EXPECT_SLIM = os.environ.get("DOCLING_GRAPH_EXPECT_SLIM") == "1"

pytestmark = pytest.mark.timeout(300)


class Party(BaseModel):
    model_config = ConfigDict(graph_id_fields=["name"])
    name: str


class Invoice(BaseModel):
    model_config = ConfigDict(graph_id_fields=["invoice_number"])
    invoice_number: str
    seller: Party | None = Field(default=None, json_schema_extra={"edge_label": "ISSUED_BY"})


class _Client:
    model = "scripted"
    context_limit = 32_000
    max_tokens = 4_000

    def __init__(self) -> None:
        self.last_call_diagnostics: dict[str, Any] = {}

    def get_json_response(self, prompt: Any, schema_json: str, **_: Any) -> dict[str, Any]:
        return {"invoice_number": "INV-001", "seller": {"name": "Acme Tools"}}


def _config(source: Path, **overrides: Any) -> dict[str, Any]:
    return {
        "source": str(source),
        "template": Invoice,
        "backend": "llm",
        "inference": "remote",
        "processing_mode": "many-to-one",
        "extraction_contract": "direct",
        "gleaning_enabled": False,
        "dump_to_disk": False,
        "llm_client": _Client(),
        **overrides,
    }


@pytest.fixture
def markdown_source(tmp_path: Path) -> Path:
    source = tmp_path / "invoice.md"
    source.write_text("# Invoice INV-001\n\nSeller: Acme Tools\n", encoding="utf-8")
    return source


@pytest.mark.skipif(not EXPECT_SLIM, reason="only meaningful in the base-dependencies CI job")
def test_environment_has_no_local_model_stack() -> None:
    assert importlib.util.find_spec("torch") is None
    assert importlib.util.find_spec("docling_ibm_models") is None


def test_markdown_input_extracts_without_local_models(markdown_source: Path) -> None:
    context = run_pipeline(_config(markdown_source))

    assert context.knowledge_graph.number_of_nodes() == 2
    assert context.knowledge_graph.number_of_edges() == 1
    if EXPECT_SLIM:
        assert "torch" not in sys.modules


def test_docling_document_json_input_extracts_without_local_models(
    markdown_source: Path, tmp_path: Path
) -> None:
    from docling.document_converter import DocumentConverter

    document = DocumentConverter().convert(str(markdown_source)).document
    source = tmp_path / "invoice.json"
    source.write_text(json.dumps(document.export_to_dict()), encoding="utf-8")

    context = run_pipeline(_config(source))

    assert context.knowledge_graph.number_of_nodes() == 2


def _html_source(tmp_path: Path) -> Path:
    source = tmp_path / "page.html"
    source.write_text(
        "<html><body><h1>Acme Corp</h1><p>Contact: Jane Doe, jane@acme.com</p></body></html>"
    )
    return source


def _office_sources(tmp_path: Path) -> list[Path]:
    import docx
    import openpyxl
    import pptx

    word = docx.Document()
    word.add_heading("Acme Corp", 1)
    word.add_paragraph("Contact: Jane Doe, jane@acme.com")
    word.save(tmp_path / "doc.docx")
    slides = pptx.Presentation()
    slide = slides.slides.add_slide(slides.slide_layouts[1])
    slide.shapes.title.text = "Acme Corp"
    slide.placeholders[1].text = "Contact: Jane Doe, jane@acme.com"
    slides.save(tmp_path / "deck.pptx")
    sheet = openpyxl.Workbook()
    sheet.active.append(["Company", "Contact"])
    sheet.active.append(["Acme Corp", "jane@acme.com"])
    sheet.save(tmp_path / "book.xlsx")
    return [tmp_path / "doc.docx", tmp_path / "deck.pptx", tmp_path / "book.xlsx"]


def test_html_converts_without_local_models(tmp_path: Path) -> None:
    from docling_graph.core.extractors.document_processor import DocumentProcessor

    document = DocumentProcessor().convert_to_docling_doc(str(_html_source(tmp_path)))
    assert "jane@acme.com" in document.export_to_markdown()


def test_office_files_convert_without_local_models(tmp_path: Path) -> None:
    from docling_graph.core.extractors.document_processor import DocumentProcessor

    processor = DocumentProcessor()
    for source in _office_sources(tmp_path):
        document = processor.convert_to_docling_doc(str(source))
        assert "Acme Corp" in document.export_to_markdown(), source.name


@pytest.mark.skipif(not EXPECT_SLIM, reason="a full install converts PDFs locally")
@pytest.mark.parametrize("processing_mode", ["many-to-one", "one-to-one"])
def test_pdf_input_explains_what_to_install(tmp_path: Path, processing_mode: str) -> None:
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-1.4\n%%EOF\n")

    with pytest.raises(PipelineError, match=r"docling-graph\[docling\]"):
        run_pipeline(_config(source, processing_mode=processing_mode))


@pytest.mark.skipif(not EXPECT_SLIM, reason="a full install has the VLM stack")
def test_vlm_backend_explains_what_to_install(markdown_source: Path) -> None:
    with pytest.raises(PipelineError, match=r"docling-graph\[vlm\]"):
        run_pipeline(_config(markdown_source, backend="vlm", inference="local", llm_client=None))
