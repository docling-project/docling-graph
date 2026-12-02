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


def _context(
    orch: DenseOrchestrator, descriptors: list[dict], batch_texts: list[str], **kw: Any
) -> str:
    full = kw.pop("full", "\n\n".join(batch_texts))
    return orch._build_fill_context("parties[]", descriptors, batch_texts, full, kw.pop("head", ""))


def test_scoped_context_adds_excerpts_from_other_mentions() -> None:
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped")
    batch_texts = [
        "--- CHUNK 1 ---\nCover page of the catalogue." + " filler" * 80,
        "--- CHUNK 2 ---\nAcme Tools is introduced here." + " filler" * 80,
        "--- CHUNK 3 ---\nUnrelated section about the weather." + " filler" * 80,
        "--- CHUNK 4 ---\nDirectory"
        + " filler" * 60
        + " Switchboard of ACME TOOLS: +44 20 7946 0000.",
    ]
    descriptors = [{"ids": {"name": "Acme Tools"}, "_source_batch_indexes": [1]}]

    scoped = _context(orch, descriptors, batch_texts)

    assert "is introduced here" in scoped  # the discovery batch, whole
    assert "+44 20 7946 0000" in scoped  # a later mention, as an excerpt
    assert "OTHER PLACES THESE INSTANCES ARE MENTIONED" in scoped
    assert "weather" not in scoped
    assert len(scoped) < len("\n\n".join(batch_texts))
    assert orch._counters["fill_context_mention_excerpts"] == 1


def test_body_mentions_are_preferred_over_heading_breadcrumbs() -> None:
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped", fill_context_max_chars=2_000)
    breadcrumb_only = "--- CHUNK 2 ---\nAcme Tools\n" + "row " * 200
    body_mention = "--- CHUNK 3 ---\nAppendix\n" + "x " * 150 + "Acme Tools: manager Ines Okafor."
    batch_texts = ["--- CHUNK 1 ---\nAcme Tools intro.", breadcrumb_only, body_mention]
    descriptors = [{"ids": {"name": "Acme Tools"}, "_source_batch_indexes": [0]}]

    scoped = _context(orch, descriptors, batch_texts, full="x" * 10_000)

    assert "Ines Okafor" in scoped
    excerpts = scoped.split("OTHER PLACES THESE INSTANCES ARE MENTIONED")[1]
    assert excerpts.index("Ines Okafor") < excerpts.index("row row")


def test_short_identifiers_are_not_used_to_find_mentions() -> None:
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped")
    batch_texts = ["--- CHUNK 1 ---\nA1 first"] + [
        f"--- CHUNK {i} ---\nmentions A1" for i in range(2, 8)
    ]
    descriptors = [{"ids": {"code": "A1"}, "_source_batch_indexes": [0]}]

    scoped = _context(orch, descriptors, batch_texts, full="pad " * 500)

    assert scoped == batch_texts[0]


def test_instance_seen_in_many_batches_keeps_the_most_informative_ones() -> None:
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped", fill_context_max_chars=3_000)
    rich = "--- CHUNK 2 ---\n" + "Acme Tools was founded in 1970. Acme Tools is in Lyon. " * 10
    thin = [f"--- CHUNK {i} ---\nAcme Tools\n" + "row " * 300 for i in (1, 3, 4)]
    batch_texts = [thin[0], rich, thin[1], thin[2]]
    descriptors = [{"ids": {"name": "Acme Tools"}, "_source_batch_indexes": [0, 1, 2, 3]}]

    scoped = _context(orch, descriptors, batch_texts, full="x" * 20_000)

    assert len(scoped) <= 3_000
    assert "founded in 1970" in scoped
    assert orch._counters["fill_context_batches_trimmed"] >= 1


def test_root_context_keeps_the_beginning_and_end_of_an_oversized_document(caplog: Any) -> None:
    orch = _orchestrator(lambda **_: None, fill_context_max_chars=2_000)
    document = "TITLE PAGE " + "middle " * 2_000 + " FOOTER REFERENCE"

    with caplog.at_level("WARNING"):
        context = orch._build_fill_context("", [{"ids": {}}], [], document, "")

    assert len(context) <= 2_000
    assert context.startswith("TITLE PAGE") and context.endswith("FOOTER REFERENCE")
    assert "[...]" in context
    assert orch._counters["fill_context_truncated"] == 1
    assert "exceeds the fill context budget" in caplog.text


def test_context_window_rejection_shrinks_the_context_and_retries() -> None:
    sizes: list[int] = []

    def llm(
        *, prompt: dict[str, str], _diagnostics_out: dict[str, Any] | None = None, **_: Any
    ) -> Any:
        sizes.append(len(prompt["user"]))
        if len(prompt["user"]) > 6_000:
            if _diagnostics_out is not None:
                _diagnostics_out["error_kind"] = "context_window"
            return None
        return {"items": [{"email": "a@x", "first_name": "A"}]}

    orch = _orchestrator(llm, max_pass_retries=0)

    filled = _fill(orch, ["a@x"], markdown="START " + "word " * 3_000 + " END")

    assert filled == [{"email": "a@x", "first_name": "A"}]
    assert len(sizes) >= 2 and sizes == sorted(sizes, reverse=True)
    assert orch._counters["fill_context_shrunk"] == len(sizes) - 1
    assert "fill_instances_unfilled" not in orch._counters


def test_fill_budget_follows_the_model_context_window() -> None:
    from unittest.mock import MagicMock

    from docling_graph.core.extractors.backends.llm_backend import LlmBackend

    client = MagicMock()
    client.context_limit = 16_384
    client._generation = MagicMock(max_tokens=4_092)
    backend = LlmBackend(llm_client=client)

    budget = backend._dense_fill_context_chars()

    assert budget is not None and 15_000 < budget < 30_000  # far below the 120k default
    client.context_limit = None
    assert backend._dense_fill_context_chars() is None


# ------------------------------------------------- skeleton id verification


def _skeleton_orchestrator(responses: list[Any]) -> tuple[DenseOrchestrator, list[str]]:
    prompts: list[str] = []

    def llm(*, prompt: dict[str, str], **_: Any) -> Any:
        prompts.append(prompt["user"])
        return responses[min(len(prompts) - 1, len(responses) - 1)]

    return _orchestrator(llm), prompts


def _run_skeleton(orch: DenseOrchestrator, text: str) -> list[dict[str, Any]]:
    allowed = set(orch._catalog.paths())
    _index, nodes = orch._run_one_skeleton_batch(
        batch_idx=0,
        batch=[(0, text, 50)],
        total_batches=1,
        catalog_block="",
        allowed_paths=allowed,
        global_context=None,
        semantic_guide=None,
        schema_json="{}",
        context="t",
        spec_by_path={s.path: s for s in orch._catalog.nodes},
        already_found_str=None,
    )
    return nodes


TEXT = "Acme employs alice@x.com and bob@x.com."


def test_identifiers_missing_from_the_text_trigger_one_corrective_reask() -> None:
    first = {
        "nodes": [
            {"i": 1, "path": "", "ids": {"company_name": "Acme"}},
            {"i": 2, "path": "employees[]", "ids": {"email": "alice@x.com"}, "p": 1},
            {"i": 3, "path": "employees[]", "ids": {"email": "carol@x.com"}, "p": 1},
        ]
    }
    corrected = {
        "nodes": [
            {"i": 1, "path": "", "ids": {"company_name": "Acme"}},
            {"i": 2, "path": "employees[]", "ids": {"email": "bob@x.com"}, "p": 1},
        ]
    }
    orch, prompts = _skeleton_orchestrator([first, corrected])

    nodes = _run_skeleton(orch, TEXT)

    emails = sorted(n["ids"]["email"] for n in nodes if n["path"] == "employees[]")
    assert emails == ["alice@x.com", "bob@x.com"]  # the invented one is gone
    assert len(prompts) == 2
    assert "do not occur in the text" in prompts[1] and "carol@x.com" in prompts[1]
    assert orch._counters["skeleton_batches_reasked"] == 1
    assert orch._counters.get("skeleton_ids_unverified", 0) == 0


def test_verbatim_identifiers_cost_no_extra_call() -> None:
    answer = {
        "nodes": [
            {"i": 1, "path": "", "ids": {"company_name": "ACME"}},  # casing differs: still verbatim
            {"i": 2, "path": "employees[]", "ids": {"email": "Alice@X.com"}, "p": 1},
        ]
    }
    orch, prompts = _skeleton_orchestrator([answer])

    nodes = _run_skeleton(orch, TEXT)

    assert len(prompts) == 1 and len(nodes) == 2
    assert "skeleton_batches_reasked" not in orch._counters


def test_nothing_is_dropped_when_the_model_insists() -> None:
    answer = {
        "nodes": [
            {"i": 1, "path": "", "ids": {"company_name": "Acme"}},
            {"i": 2, "path": "employees[]", "ids": {"email": "carol@x.com"}, "p": 1},
        ]
    }
    orch, prompts = _skeleton_orchestrator([answer, answer])

    nodes = _run_skeleton(orch, TEXT)

    assert len(prompts) == 2
    assert [n["ids"]["email"] for n in nodes if n["path"] == "employees[]"] == ["carol@x.com"]
    assert orch._counters["skeleton_ids_unverified"] == 1


# ------------------------------------------------ short-id parent anchoring


def test_children_identified_by_short_codes_are_linked_through_their_chunk() -> None:
    """The model omitted every parent handle; each chunk's heading names the owner."""
    from pydantic import BaseModel, ConfigDict, Field

    from docling_graph.core.extractors.contracts.dense.catalog import build_node_catalog
    from docling_graph.core.extractors.contracts.dense.orchestrator import merge_filled_into_root

    class Product(BaseModel):
        model_config = ConfigDict(graph_id_fields=["sku"])
        sku: str

    class Supplier(BaseModel):
        model_config = ConfigDict(graph_id_fields=["name"])
        name: str
        products: list[Product] = Field(default_factory=list)

    class Catalogue(BaseModel):
        model_config = ConfigDict(graph_id_fields=["reference"])
        reference: str
        suppliers: list[Supplier] = Field(default_factory=list)

    catalog = build_node_catalog(Catalogue)
    chunk_texts = {
        0: "Catalogue\nAldermoor Fasteners\n<table><fcel/>KX-1007<fcel/>Coupling<nl/></table>",
        1: "Catalogue\nBrightwell Hydraulics\n<table><fcel/>MV-1137<fcel/>Flange<nl/></table>",
    }
    descriptors = {
        "": [{"path": "", "ids": {"reference": "R-1"}, "parent": None}],
        "suppliers[]": [
            {"path": "suppliers[]", "ids": {"name": "Aldermoor Fasteners"}, "parent": None},
            {"path": "suppliers[]", "ids": {"name": "Brightwell Hydraulics"}, "parent": None},
        ],
        "suppliers[].products[]": [
            {
                "path": "suppliers[].products[]",
                "ids": {"sku": sku},
                "parent": None,
                "_source_chunk_ids": [0, 1],  # batch-granular: the model gave no chunk
                "_source_batch_indexes": [0],
            }
            for sku in ("KX-1007", "MV-1137")
        ],
    }
    filled = {
        "": [{"reference": "R-1"}],
        "suppliers[]": [{"name": "Aldermoor Fasteners"}, {"name": "Brightwell Hydraulics"}],
        "suppliers[].products[]": [{"sku": "KX-1007"}, {"sku": "MV-1137"}],
    }
    stats: dict[str, int] = {}

    root = merge_filled_into_root(
        filled, descriptors, catalog, stats_out=stats, template=Catalogue, chunk_texts=chunk_texts
    )

    by_supplier = {s["name"]: [p["sku"] for p in s.get("products", [])] for s in root["suppliers"]}
    assert by_supplier == {
        "Aldermoor Fasteners": ["KX-1007"],
        "Brightwell Hydraulics": ["MV-1137"],
    }
    assert stats["recovered_text_anchor"] == 2
    assert stats["dropped"] == 0


# ------------------------------------------------------- excerpt assembly


def test_adjacent_mentions_are_merged_into_one_excerpt_not_skipped() -> None:
    """Instances filled together are often listed on adjacent lines."""
    orch = _orchestrator(lambda **_: None, fill_context_mode="scoped")
    directory = (
        "--- CHUNK 9 ---\nDirectory\n"
        + "filler " * 40
        + "".join(f"PRJ-{n} is managed by Manager {n}. " for n in range(201, 213))
    )
    batch_texts = ["--- CHUNK 1 ---\nProjects PRJ-201 to PRJ-212 are described here.", directory]
    descriptors = [
        {"ids": {"code": f"PRJ-{n}"}, "_source_batch_indexes": [0]} for n in range(201, 213)
    ]

    scoped = orch._build_fill_context("projects[]", descriptors, batch_texts, "x" * 50_000, "")

    for n in range(201, 213):
        assert f"PRJ-{n} is managed by Manager {n}." in scoped
    assert scoped.count("[...]") == 0  # one merged excerpt


def test_excerpts_end_on_sentence_or_row_boundaries() -> None:
    from docling_graph.core.extractors.contracts.dense.orchestrator import _snap_to_boundaries

    text = (
        "Intro sentence one. "
        + "word " * 30
        + "PRJ-7 is managed by Ada Lovelace. Next sentence follows here."
    )
    position = text.index("PRJ-7")
    start, end = _snap_to_boundaries(text, position - 20, position + 12)
    excerpt = text[start:end]
    assert excerpt.rstrip().endswith("Ada Lovelace.")
    assert not excerpt.startswith("ord")  # not cut inside a word

    row = "<fcel/>R-1<fcel/>high<nl/><fcel/>R-2<fcel/>PRJ-7<fcel/>Late permit<nl/><fcel/>R-3<fcel/>low<nl/>"
    position = row.index("PRJ-7")
    start, end = _snap_to_boundaries(row, position - 3, position + 8)
    assert row[start:end] == "<fcel/>R-2<fcel/>PRJ-7<fcel/>Late permit<nl/>"


def test_fill_prompt_says_excerpts_are_valid_sources() -> None:
    from docling_graph.core.extractors.contracts.dense.prompts import get_fill_batch_prompt

    prompt = get_fill_batch_prompt(
        markdown="doc", path=PATH, spec=SPEC, descriptors=_descriptors("a@x")
    )
    assert "excerpts from elsewhere in the document" in prompt["system"]


# ------------------------------------------------------ minority-gap recheck


def test_field_missing_for_one_sibling_is_asked_once_more() -> None:
    emails = ["a@x.io", "b@x.io", "c@x.io"]

    def behaviour(requested: list[str], _diag: Any) -> Any:
        if len(requested) == 3:
            return {
                "items": [
                    {"email": e, "first_name": "N", "last_name": None if e == "b@x.io" else "L"}
                    for e in requested
                ]
            }
        return {
            "items": [
                {"email": e, "first_name": "Changed", "last_name": "Found"} for e in requested
            ]
        }

    llm = _ScriptedLLM(behaviour)
    orch = _orchestrator(llm)
    filled = _fill(orch, emails)

    assert llm.requested == [emails, ["b@x.io"]]
    assert filled[1]["last_name"] == "Found"
    # Only the empty field is taken from the second answer.
    assert filled[1]["first_name"] == "N"
    assert orch._counters["fill_fields_rechecked"] == 1
    assert orch._counters["fill_fields_recovered"] == 1


def test_field_most_siblings_lack_is_not_rechecked() -> None:
    emails = ["a@x.io", "b@x.io", "c@x.io"]

    def behaviour(requested: list[str], _diag: Any) -> Any:
        return {
            "items": [
                {"email": e, "first_name": "N", "last_name": "L" if e == "a@x.io" else None}
                for e in requested
            ]
        }

    llm = _ScriptedLLM(behaviour)
    _fill(_orchestrator(llm), emails)
    assert llm.requested == [emails]


def test_recheck_that_finds_nothing_keeps_the_first_answer() -> None:
    emails = ["a@x.io", "b@x.io", "c@x.io"]

    def behaviour(requested: list[str], _diag: Any) -> Any:
        if len(requested) == 3:
            return {
                "items": [
                    {"email": e, "first_name": "N", "last_name": None if e == "c@x.io" else "L"}
                    for e in requested
                ]
            }
        return None

    llm = _ScriptedLLM(behaviour)
    orch = _orchestrator(llm, max_pass_retries=0)
    filled = _fill(orch, emails)
    assert filled[2]["first_name"] == "N"
    assert filled[2].get("last_name") is None
    assert orch._counters.get("fill_instances_unfilled", 0) == 0


def test_recheck_reads_only_the_passages_about_the_instance() -> None:
    orch = _orchestrator(_ScriptedLLM(lambda *_: None))
    filler = "Unrelated paragraph about something else entirely. " * 40
    text = f"{filler}\nContact b@x.io on extension 42.\n{filler}\nAnnex: b@x.io reports to Ada.\n{filler}"
    focused = orch._passages_mentioning(text, _descriptors("b@x.io"))
    assert "extension 42" in focused
    assert "reports to Ada" in focused
    assert len(focused) < len(text) / 2
    # An instance the text never names keeps the whole context.
    assert orch._passages_mentioning(text, _descriptors("zz@nowhere.io")) == text
