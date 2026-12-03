"""Unit tests for the auto extraction-contract resolution."""

from pydantic import BaseModel

from docling_graph.core.extractors.contracts.auto import (
    DIRECT_OVERFLOW_RATIO,
    INPUT_CHARS_PER_TOKEN,
    OUTPUT_TOKENS_PER_DOCUMENT_CHAR,
    ContractDecision,
    resolve_auto_contract,
    template_output_scales_with_document,
)


class TestResolveAutoContract:
    def test_small_document_resolves_direct(self):
        decision = resolve_auto_contract(
            markdown_chars=3_000,
            output_budget_tokens=4092,
            context_limit_tokens=131_072,
            chunking_available=True,
        )
        assert decision.contract == "direct"
        assert "fits" in decision.reason

    def test_document_exceeding_context_resolves_dense(self):
        # The 2026-07-05 IBM annual report: 626,746 chars vs 131k context.
        decision = resolve_auto_contract(
            markdown_chars=626_746,
            output_budget_tokens=8192,
            context_limit_tokens=131_072,
            chunking_available=True,
        )
        assert decision.contract == "dense"
        assert "context window" in decision.reason

    def test_document_exceeding_output_budget_resolves_dense(self):
        # Fits the context window but a single response cannot represent it.
        decision = resolve_auto_contract(
            markdown_chars=100_000,
            output_budget_tokens=4092,
            context_limit_tokens=131_072,
            chunking_available=True,
        )
        assert decision.contract == "dense"
        assert "output tokens" in decision.reason

    def test_unknown_context_limit_uses_output_budget_only(self):
        decision = resolve_auto_contract(
            markdown_chars=8_000,
            output_budget_tokens=4092,
            context_limit_tokens=None,
            chunking_available=True,
        )
        assert decision.contract == "direct"

    def test_chunking_unavailable_forces_direct(self):
        decision = resolve_auto_contract(
            markdown_chars=626_746,
            output_budget_tokens=8192,
            context_limit_tokens=131_072,
            chunking_available=False,
        )
        assert decision.contract == "direct"
        assert "chunking disabled" in decision.reason

    def test_boundary_exactly_at_output_capacity(self):
        # Expected output exactly at the budget is still direct (<=).
        budget = 4092
        boundary_chars = int(budget / OUTPUT_TOKENS_PER_DOCUMENT_CHAR)
        decision = resolve_auto_contract(
            markdown_chars=boundary_chars,
            output_budget_tokens=budget,
            context_limit_tokens=1_000_000,
            chunking_available=True,
        )
        assert decision.contract == "direct"
        over = resolve_auto_contract(
            markdown_chars=boundary_chars + 2,
            output_budget_tokens=budget,
            context_limit_tokens=1_000_000,
            chunking_available=True,
        )
        assert over.contract == "dense"

    def test_output_pressure_ratio_is_one(self):
        """R=1.0 by decision: silent self-rationing of verbatim fields costs
        more than dense's extra calls. Guards against quietly relaxing it."""
        assert DIRECT_OVERFLOW_RATIO == 1.0

    def test_cgv_sized_document_now_routes_dense(self):
        """Regression for the 2026-07-06 run: 62,540 chars with an 8192-token
        output budget resolved direct at ratio 2.0 and lost 57% of verbatim
        exclusion texts; at R=1.0 it must route to dense."""
        decision = resolve_auto_contract(
            markdown_chars=62_540,
            output_budget_tokens=8_192,
            context_limit_tokens=131_072,
            chunking_available=True,
        )
        assert decision.contract == "dense"
        assert "output tokens" in decision.reason

    def test_describe_includes_numbers(self):
        decision = resolve_auto_contract(
            markdown_chars=4_000,
            output_budget_tokens=4092,
            context_limit_tokens=131_072,
            chunking_available=True,
        )
        text = decision.describe()
        assert "contract=direct" in text
        assert str(4_000 // INPUT_CHARS_PER_TOKEN) in text
        assert "131072" in text

    def test_decision_is_frozen_dataclass(self):
        decision = ContractDecision(
            contract="direct",
            reason="r",
            estimated_input_tokens=1,
            output_budget_tokens=2,
            context_limit_tokens=None,
        )
        try:
            decision.contract = "dense"  # type: ignore[misc]
            raised = False
        except AttributeError:
            raised = True
        assert raised


class _Flat(BaseModel):
    number: str
    total: float | None = None


class _Line(BaseModel):
    sku: str


class _WithList(BaseModel):
    number: str
    lines: list[_Line] = []


class TestCalibration:
    def test_entity_dense_catalogue_routes_dense_at_a_small_budget(self):
        """Measured: an 11,215-char catalogue of 96 products extracts to ~4,900
        output tokens. The old rule (output <= input at 4 chars/token) sent it
        to a 4,096-token direct call."""
        decision = resolve_auto_contract(
            markdown_chars=11_215,
            output_budget_tokens=4096,
            context_limit_tokens=131_072,
            chunking_available=True,
        )
        assert decision.contract == "dense"

    def test_context_check_uses_a_realistic_token_ratio(self):
        # 39k chars is ~13k tokens; with a 4,096 budget it does not fit 16,384
        # (at 4 chars/token it appeared to: 9,750 + 4,096).
        decision = resolve_auto_contract(
            markdown_chars=39_000,
            output_budget_tokens=4096,
            context_limit_tokens=16_384,
            chunking_available=True,
            output_scales_with_document=False,
        )
        assert decision.contract == "dense"
        assert "context window" in decision.reason

    def test_template_without_lists_stays_direct_on_a_long_document(self):
        decision = resolve_auto_contract(
            markdown_chars=100_000,
            output_budget_tokens=4096,
            context_limit_tokens=131_072,
            chunking_available=True,
            output_scales_with_document=False,
        )
        assert decision.contract == "direct"
        assert "bounded" in decision.reason

    def test_list_detection_on_templates(self):
        assert template_output_scales_with_document(_Flat) is False
        assert template_output_scales_with_document(_WithList) is True
        assert template_output_scales_with_document(object()) is True


class TestDirectEscalation:
    """An auto-selected direct call that comes back empty or cut off is redone
    as dense; explicit contracts and dense fallbacks are left alone."""

    def _strategy(self, contract: str, chunker: bool = True) -> object:
        from unittest.mock import MagicMock

        from docling_graph.core.extractors.strategies.many_to_one import ManyToOneStrategy

        strategy = ManyToOneStrategy.__new__(ManyToOneStrategy)
        strategy._extraction_contract = contract
        strategy.doc_processor = MagicMock()
        strategy.doc_processor.chunker = MagicMock() if chunker else None
        return strategy

    def _backend(self, truncated: bool = False) -> object:
        from unittest.mock import MagicMock

        backend = MagicMock()
        backend.last_call_diagnostics = {"truncated": truncated}
        return backend

    def test_empty_result_escalates(self):
        reason = self._strategy("auto")._direct_escalation_reason(self._backend(), "direct", None)
        assert reason == "returned no result"

    def test_truncated_result_escalates(self):
        reason = self._strategy("auto")._direct_escalation_reason(
            self._backend(truncated=True), "direct", _Flat(number="1")
        )
        assert reason == "was cut off at the output limit"

    def test_complete_result_is_kept(self):
        strategy = self._strategy("auto")
        assert (
            strategy._direct_escalation_reason(self._backend(), "direct", _Flat(number="1")) is None
        )

    def test_explicit_direct_is_never_second_guessed(self):
        strategy = self._strategy("direct")
        assert strategy._direct_escalation_reason(self._backend(True), "direct", None) is None

    def test_direct_fallback_of_a_failed_dense_run_is_final(self):
        strategy = self._strategy("auto")
        assert strategy._direct_escalation_reason(self._backend(True), "dense", None) is None

    def test_no_escalation_without_a_chunker(self):
        strategy = self._strategy("auto", chunker=False)
        assert strategy._direct_escalation_reason(self._backend(True), "direct", None) is None


class TestStrategyContractResolution:
    """ManyToOneStrategy._resolve_contract: passthrough for explicit contracts,
    size-driven decision (with logging) for auto."""

    def _strategy(self, contract: str, chunker: bool = True) -> object:
        from unittest.mock import MagicMock

        from docling_graph.core.extractors.strategies.many_to_one import ManyToOneStrategy

        strategy = ManyToOneStrategy.__new__(ManyToOneStrategy)
        strategy._extraction_contract = contract
        strategy.doc_processor = MagicMock()
        strategy.doc_processor.chunker = MagicMock() if chunker else None
        return strategy

    def _backend(self, budget: int = 4092, context: int = 131_072) -> object:
        from unittest.mock import MagicMock

        backend = MagicMock()
        backend._estimated_output_token_budget = lambda: budget
        backend.client.context_limit = context
        return backend

    def test_explicit_contract_passes_through(self):
        strategy = self._strategy("dense")
        assert strategy._resolve_contract(self._backend(), "x" * 1_000_000) == "dense"
        strategy = self._strategy("direct")
        assert strategy._resolve_contract(self._backend(), "tiny") == "direct"

    def test_auto_picks_dense_for_oversized_document(self):
        strategy = self._strategy("auto")
        assert strategy._resolve_contract(self._backend(budget=8192), "x" * 626_746) == "dense"

    def test_auto_picks_direct_for_small_document(self):
        strategy = self._strategy("auto")
        assert strategy._resolve_contract(self._backend(), "x" * 2_000) == "direct"

    def test_auto_without_chunker_picks_direct(self):
        strategy = self._strategy("auto", chunker=False)
        assert strategy._resolve_contract(self._backend(budget=8192), "x" * 626_746) == "direct"


class TestFormatNeutralDecision:
    """The auto decision measures content chars, not serialized chars: the same
    document resolves to the same contract in every LLM serialization."""

    def _strategy(self, contract: str, llm_format: str) -> object:
        from unittest.mock import MagicMock

        from docling_graph.core.extractors.strategies.many_to_one import ManyToOneStrategy

        strategy = ManyToOneStrategy.__new__(ManyToOneStrategy)
        strategy._extraction_contract = contract
        strategy.doc_processor = MagicMock()
        strategy.doc_processor.chunker = MagicMock()
        strategy.doc_processor.llm_input_format = llm_format
        return strategy

    def _backend(self, budget: int = 8192, context: int = 131_072) -> object:
        from unittest.mock import MagicMock

        backend = MagicMock()
        backend._estimated_output_token_budget = lambda: budget
        backend.client.context_limit = context
        return backend

    def test_doclang_geo_markup_does_not_flip_the_contract(self):
        # ~15k chars of content: direct at an 8192-token budget.
        content = "word " * 3_000
        markdown_strategy = self._strategy("auto", "markdown")
        assert markdown_strategy._resolve_contract(self._backend(), content) == "direct"

        # The same content wrapped in enough geo markup to cross 16k raw chars
        # must STILL resolve direct: markup is not information.
        geo_text = "".join(
            f'<text><location value="{i}"/><location value="{i}"/><![CDATA[{chunk}]]></text>\n'
            for i, chunk in enumerate([content[i : i + 100] for i in range(0, len(content), 100)])
        )
        assert len(geo_text) * OUTPUT_TOKENS_PER_DOCUMENT_CHAR > 8192
        geo_strategy = self._strategy("auto", "doclang-geo")
        assert geo_strategy._resolve_contract(self._backend(), geo_text) == "direct"


class TestAutoFormatPairing:
    """llm_input_format='auto' pairs the serialization to the resolved contract."""

    def _strategy_and_backend(self, llm_format: str = "auto") -> tuple:
        from unittest.mock import MagicMock

        from docling_graph.core.extractors.strategies.many_to_one import ManyToOneStrategy

        strategy = ManyToOneStrategy.__new__(ManyToOneStrategy)
        strategy._extraction_contract = "auto"
        strategy.doc_processor = MagicMock()
        strategy.doc_processor.llm_input_format = llm_format
        backend = MagicMock()
        backend.llm_input_format = "auto"
        backend._dense_config_raw = {"llm_input_format": "auto"}
        return strategy, backend

    def test_direct_pairs_with_doclang_geo(self):
        strategy, backend = self._strategy_and_backend()
        assert strategy._resolve_llm_format(backend, "direct") is True
        strategy.doc_processor.set_llm_input_format.assert_called_once_with("doclang-geo")
        assert backend.llm_input_format == "doclang-geo"
        assert backend._dense_config_raw["llm_input_format"] == "doclang-geo"

    def test_dense_pairs_with_doclang(self):
        strategy, backend = self._strategy_and_backend()
        assert strategy._resolve_llm_format(backend, "dense") is True
        strategy.doc_processor.set_llm_input_format.assert_called_once_with("doclang")
        assert backend.llm_input_format == "doclang"

    def test_text_input_resolves_markdown(self):
        strategy, backend = self._strategy_and_backend()
        assert strategy._resolve_llm_format(backend, "dense", text_input=True) is True
        strategy.doc_processor.set_llm_input_format.assert_called_once_with("markdown")

    def test_explicit_format_is_never_touched(self):
        strategy, backend = self._strategy_and_backend(llm_format="markdown")
        assert strategy._resolve_llm_format(backend, "direct") is False
        strategy.doc_processor.set_llm_input_format.assert_not_called()
