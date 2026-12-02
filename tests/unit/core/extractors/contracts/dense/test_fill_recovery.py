"""Dense fill phase: identity alignment, failure recovery, and context scoping."""

from __future__ import annotations

import json
from typing import Any

from docling_graph.core.extractors.contracts.dense.catalog import NodeSpec
from docling_graph.core.extractors.contracts.dense.orchestrator import (
    _FILL_CONTEXT_MAX_CHARS,
    DenseOrchestrator,
    DenseOrchestratorConfig,
    align_filled_items,
)
from tests.fixtures.sample_templates.test_template import SampleCompany

PATH = "employees[]"
SPEC = NodeSpec(path=PATH, node_type="SamplePerson", id_fields=["email"], is_list=True)
SCHEMA = json.dumps({"type": "object", "properties": {"email": {"type": "string"}}})


def _descriptors(*emails: str) -> list[dict[str, Any]]:
    return [{"ids": {"email": email}} for email in emails]


# ---------------------------------------------------------------- alignment


def test_alignment_keeps_an_in_order_response_unchanged() -> None:
    items = [{"email": "a@x", "age": 1}, {"email": "b@x", "age": 2}]
    aligned, moved = align_filled_items(items, _descriptors("a@x", "b@x"), PATH, SPEC)
    assert aligned == items
    assert moved == 0


def test_alignment_survives_a_skipped_instance() -> None:
    """Positional matching would shift c's data onto b and leave c empty."""
    items = [{"email": "a@x", "age": 1}, {"email": "c@x", "age": 3}]
    aligned, moved = align_filled_items(items, _descriptors("a@x", "b@x", "c@x"), PATH, SPEC)
    assert aligned == [{"email": "a@x", "age": 1}, {}, {"email": "c@x", "age": 3}]
    assert moved == 1


def test_alignment_survives_a_reordered_response() -> None:
    items = [{"email": "B@X ", "age": 2}, {"email": "a@x", "age": 1}]
    aligned, moved = align_filled_items(items, _descriptors("a@x", "b@x"), PATH, SPEC)
    assert [item["age"] for item in aligned] == [1, 2]
    assert moved == 2


def test_alignment_falls_back_to_position_when_ids_are_not_echoed() -> None:
    items = [{"age": 1}, {"age": 2}]
    aligned, moved = align_filled_items(items, _descriptors("a@x", "b@x"), PATH, SPEC)
    assert aligned == items
    assert moved == 0


def test_alignment_places_an_altered_id_in_the_remaining_slot() -> None:
    items = [{"email": "b@x", "age": 2}, {"email": "a-typo@x", "age": 1}]
    aligned, _moved = align_filled_items(items, _descriptors("a@x", "b@x"), PATH, SPEC)
    assert [item["age"] for item in aligned] == [1, 2]


def test_alignment_drops_extras_and_non_objects() -> None:
    items = ["junk", {"email": "a@x", "age": 1}, {"email": "zzz@x"}, {"email": "yyy@x"}]
    aligned, _moved = align_filled_items(items, _descriptors("a@x", "b@x"), PATH, SPEC)
    assert aligned == [{"email": "a@x", "age": 1}, {"email": "zzz@x"}]


def test_alignment_of_id_less_path_is_positional() -> None:
    spec = NodeSpec(path="notes[]", node_type="Note", id_fields=[], is_list=True)
    items = [{"text": "one"}, {"text": "two"}]
    aligned, moved = align_filled_items(items, [{"ids": {}}, {"ids": {}}], "notes[]", spec)
    assert aligned == items
    assert moved == 0


# ----------------------------------------------------------------- recovery


class _ScriptedLLM:
    """Answers per requested-instance count; records every call."""

    def __init__(self, behaviour: Any) -> None:
        self.behaviour = behaviour
        self.requested: list[list[str]] = []

    def __call__(
        self,
        *,
        prompt: dict[str, str],
        schema_json: str,
        context: str,
        _diagnostics_out: dict[str, Any] | None = None,
        **_: Any,
    ) -> Any:
        block = prompt["user"].split("instances):\n", 1)[1].split("\n\nReturn JSON", 1)[0]
        emails = [entry["email"] for entry in json.loads(block)]
        self.requested.append(emails)
        return self.behaviour(emails, _diagnostics_out)


def _orchestrator(llm: Any, **config: Any) -> DenseOrchestrator:
    return DenseOrchestrator(
        llm_call_fn=llm, template=SampleCompany, config=DenseOrchestratorConfig(**config)
    )


def _fill(orch: DenseOrchestrator, emails: list[str], markdown: str = "doc") -> list[dict]:
    spec = next(s for s in orch._catalog.nodes if s.path == PATH)
    _path, _index, filled = orch._run_one_fill_batch(
        path=PATH,
        spec=spec,
        batch_descriptors=_descriptors(*emails),
        batch_index=0,
        sub_schema=SCHEMA,
        fill_markdown=markdown,
        context="t",
    )
    return filled


def test_failed_batch_is_split_until_it_succeeds() -> None:
    def behaviour(emails: list[str], _diag: Any) -> Any:
        if len(emails) > 2:
            return None  # e.g. unparseable JSON for a response that is too long
        return {"items": [{"email": e, "first_name": e[0]} for e in emails]}

    llm = _ScriptedLLM(behaviour)
    orch = _orchestrator(llm)

    filled = _fill(orch, ["a@x", "b@x", "c@x", "d@x", "e@x"])

    assert [item["email"] for item in filled] == ["a@x", "b@x", "c@x", "d@x", "e@x"]
    assert all(item.get("first_name") for item in filled)
    assert orch._counters["fill_split_count"] >= 2
    assert "fill_instances_unfilled" not in orch._counters


def test_truncated_batch_is_split_instead_of_keeping_a_partial_answer() -> None:
    def behaviour(emails: list[str], diag: Any) -> Any:
        if len(emails) > 1:
            diag["truncated"] = True
            return {"items": [{"email": emails[0], "first_name": "partial"}]}
        return {"items": [{"email": emails[0], "first_name": "full"}]}

    orch = _orchestrator(_ScriptedLLM(behaviour))

    filled = _fill(orch, ["a@x", "b@x"])

    assert [item["first_name"] for item in filled] == ["full", "full"]


def test_single_instance_is_retried_then_kept_id_only() -> None:
    llm = _ScriptedLLM(lambda _emails, _diag: None)
    orch = _orchestrator(llm, max_pass_retries=1)

    filled = _fill(orch, ["a@x"])

    assert len(llm.requested) == 2  # one call + one retry
    assert filled == [{"email": "a@x"}]  # identity restored, nothing invented
    assert orch._counters["fill_instances_unfilled"] == 1


def test_response_that_skips_an_instance_does_not_shift_the_others() -> None:
    def behaviour(emails: list[str], _diag: Any) -> Any:
        return {"items": [{"email": e, "first_name": e[0].upper()} for e in emails if e != "b@x"]}

    orch = _orchestrator(_ScriptedLLM(behaviour))

    filled = _fill(orch, ["a@x", "b@x", "c@x"])

    assert filled[0] == {"email": "a@x", "first_name": "A"}
    assert filled[1] == {"email": "b@x"}
    assert filled[2] == {"email": "c@x", "first_name": "C"}
    assert orch._counters["fill_items_realigned"] == 1


# ------------------------------------------------------------------ context


def test_oversized_fill_context_is_cut_loudly(caplog: Any) -> None:
    seen: list[int] = []

    def llm(*, prompt: dict[str, str], **_: Any) -> Any:
        seen.append(len(prompt["user"]))
        return {"items": [{"email": "a@x"}]}

    orch = _orchestrator(llm)
    with caplog.at_level("WARNING"):
        _fill(orch, ["a@x"], markdown="x" * (_FILL_CONTEXT_MAX_CHARS + 5_000))

    assert seen[0] < _FILL_CONTEXT_MAX_CHARS + 2_000
    assert orch._counters["fill_context_truncated"] == 1
    assert "only the first" in caplog.text


def test_scoped_context_adds_batches_that_mention_the_instance() -> None:
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped")
    batch_texts = [
        "Cover page.",
        "Acme Tools is introduced here.",
        "Unrelated section about weather.",
        "Address of ACME  TOOLS: 1 Main Street, Lyon.",
    ]
    full = "\n\n".join(batch_texts) + "\n\n" + "padding " * 200
    descriptors = [{"ids": {"name": "Acme Tools"}, "_source_batch_indexes": [1]}]

    scoped = orch._build_fill_context("parties[]", descriptors, batch_texts, full, "Cover page.")

    assert "is introduced here" in scoped
    assert "1 Main Street" in scoped  # a later mention, found by identifier
    assert "weather" not in scoped
    assert orch._counters["fill_context_mention_batches"] == 1


def test_scoped_context_ignores_short_identifiers_and_caps_mentions() -> None:
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped")
    batch_texts = ["A1 first"] + [f"batch {i} mentions Widget and A1" for i in range(1, 12)]
    full = "\n\n".join(batch_texts) + "\n\n" + "padding " * 400

    short = orch._build_fill_context(
        "items[]", [{"ids": {"code": "A1"}, "_source_batch_indexes": [0]}], batch_texts, full, ""
    )
    assert short == "A1 first"

    capped = orch._build_fill_context(
        "items[]",
        [{"ids": {"name": "Widget"}, "_source_batch_indexes": [0]}],
        batch_texts,
        full,
        "",
    )
    # Discovery batch + the 4 nearest mentioning batches, not all 11.
    assert capped.count("mentions Widget") == 4
    assert "batch 4 mentions" in capped and "batch 5 mentions" not in capped
