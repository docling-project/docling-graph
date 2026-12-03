"""Scoring of an extracted graph against a template-shaped ground truth."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from docling_graph.evaluation.scoring import (
    collect_id_fields,
    evaluate,
    evaluate_graphs,
    is_filled,
    load_source_text,
    load_template,
    print_report,
    records_from_truth,
    relaxed_match,
)

LONG_NOTE = (
    "Supplied under the framework agreement; substitutions need written approval "
    "from the procurement office before dispatch."
)


class Product(BaseModel):
    model_config = ConfigDict(graph_id_fields=["sku"])
    sku: str
    name: str | None = None
    tags: list[str] = Field(default_factory=list)


class Supplier(BaseModel):
    model_config = ConfigDict(graph_id_fields=["name"])
    name: str
    city: str | None = None
    note: str | None = None
    products: list[Product] = Field(
        default_factory=list, json_schema_extra={"edge_label": "OFFERS"}
    )


class Catalogue(BaseModel):
    model_config = ConfigDict(graph_id_fields=["reference"])
    reference: str
    suppliers: list[Supplier] = Field(
        default_factory=list, json_schema_extra={"edge_label": "HAS_SUPPLIER"}
    )
    # Same class reachable twice: collect_id_fields must visit it once.
    preferred: Supplier | None = Field(default=None, json_schema_extra={"edge_label": "PREFERS"})


TEMPLATE = f"{__name__}.Catalogue"


def _truth() -> dict[str, Any]:
    return {
        "reference": "CAT-2026",
        "suppliers": [
            {
                "name": f"Supplier {letter}",
                "city": "Lyon",
                "note": LONG_NOTE if letter == "A" else None,
                "products": [
                    {"sku": f"{letter}X-{n}", "name": f"Part {letter}{n}", "tags": ["steel"]}
                    for n in (101, 202)
                ],
            }
            for letter in "ABC"
        ],
    }


SOURCE = "\n".join(
    [
        "Catalogue CAT-2026",
        *(
            f"Supplier {x}, Lyon. Products {x}X-101 Part {x}101, {x}X-202 Part {x}202."
            for x in "ABC"
        ),
        LONG_NOTE,
    ]
)


def _score(truth: dict[str, Any], extracted: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    truth_nodes, truth_edges = records_from_truth(truth, Catalogue)
    got_nodes, got_edges = records_from_truth(extracted, Catalogue)
    return evaluate_graphs(
        Catalogue,
        truth_nodes=truth_nodes,
        truth_edges=truth_edges,
        extracted_nodes=got_nodes,
        extracted_edges=got_edges,
        **kwargs,
    )


# --------------------------------------------------------------------- loading


def test_load_template_resolves_a_dotted_path() -> None:
    assert load_template(TEMPLATE) is Catalogue


@pytest.mark.parametrize("dotted", ["Catalogue", f"{__name__}.SOURCE"])
def test_load_template_rejects_what_is_not_a_model_path(dotted: str) -> None:
    with pytest.raises(ValueError):
        load_template(dotted)


def test_id_fields_cover_every_reachable_class_once() -> None:
    assert collect_id_fields(Catalogue) == {
        "Catalogue": ["reference"],
        "Supplier": ["name"],
        "Product": ["sku"],
    }


def test_doclang_source_is_stripped_to_content(tmp_path: Path) -> None:
    source = tmp_path / "doc.dclg"
    source.write_text("<doctag><text>Supplier A, Lyon</text></doctag>")
    text = load_source_text(source)
    assert "Supplier A, Lyon" in text
    assert "<text>" not in text

    plain = tmp_path / "doc.md"
    plain.write_text("# Title")
    assert load_source_text(plain) == "# Title"


def test_is_filled() -> None:
    assert not is_filled(None)
    assert not is_filled("  ")
    assert not is_filled([])
    assert is_filled(["x"])
    assert is_filled(0)


# --------------------------------------------------------------------- scoring


def test_identical_graphs_score_perfectly_with_attributes_and_verbatim() -> None:
    result = _score(_truth(), _truth(), source_text=SOURCE)

    assert result["micro"]["nodes"]["strict"]["f1"] == 1.0
    assert result["micro"]["edges"]["strict"]["f1"] == 1.0
    assert result["attribute_completeness"]["Product"]["name"] == {"filled": 6, "expected": 6}
    assert result["verbatim_ratio"] == 1.0  # the long note is quoted from the source
    assert result["verbatim_n"] == 1
    assert result["integrity"]["empty_identity_nodes"] == []


def test_end_to_end_from_files(tmp_path: Path) -> None:
    from docling_graph.core.converters.graph_converter import GraphConverter
    from docling_graph.core.exporters.json_exporter import JSONExporter

    truth_path = tmp_path / "truth.json"
    truth_path.write_text(json.dumps(_truth()))
    extracted = _truth()
    extracted["suppliers"].pop()  # supplier C and its products are missed
    graph, _ = GraphConverter(validate_graph=False).pydantic_list_to_graph(
        [Catalogue.model_validate(extracted)]
    )
    graph_path = tmp_path / "graph.json"
    JSONExporter().export(graph, graph_path)
    source_path = tmp_path / "doc.md"
    source_path.write_text(SOURCE)

    result = evaluate(graph_path, truth_path, TEMPLATE, source_path)

    assert result["template"] == TEMPLATE
    nodes = result["micro"]["nodes"]["strict"]
    assert (nodes["tp"], nodes["fp"], nodes["fn"]) == (7, 0, 3)
    assert result["nodes"]["Supplier"]["strict"]["r"] == pytest.approx(0.667, abs=1e-3)


def test_relaxed_rung_tolerates_an_alias_with_the_same_digits() -> None:
    extracted = _truth()
    extracted["suppliers"][0]["products"][0]["sku"] = "AX-101-B"  # same digit runs, longer
    extracted["suppliers"][1]["products"][0]["sku"] = "BX-999"  # different digits

    result = _score(_truth(), extracted)

    pairs = result["relaxed_alias_pairs"]
    assert pairs == [{"truth": "ax101", "extracted": "ax101b", "class": "Product"}]
    assert result["micro"]["nodes"]["relaxed"]["tp"] == result["micro"]["nodes"]["strict"]["tp"] + 1


def test_relaxed_match_ignores_other_classes_and_empty_identities() -> None:
    a = [("Product", ("ax101",)), ("Product", ("",))]
    b = [("Supplier", ("ax101x",)), ("Product", ("",)), ("Product", ("ax101x",))]
    assert relaxed_match(a, b) == [(("Product", ("ax101",)), ("Product", ("ax101x",)))]


def test_invented_identifiers_are_aligned_on_their_attributes() -> None:
    # The ground truth invented product codes that never occur in the source:
    # strict matching is unwinnable, so "auto" aligns those nodes structurally.
    truth = _truth()
    for supplier in truth["suppliers"]:
        for product in supplier["products"]:
            product["sku"] = "GT-" + product["name"].replace(" ", "-").upper()

    result = _score(truth, _truth(), source_text=SOURCE)

    alignment = result["structural_alignment"]
    assert alignment["synthetic_id_classes"] == ["Product"]
    assert len(alignment["pairs"]) == 6
    assert result["micro"]["nodes"]["strict"]["fn"] == 6
    assert result["micro"]["nodes"]["aligned"]["f1"] == 1.0
    assert result["micro"]["edges"]["aligned"]["f1"] == 1.0


def test_alignment_needs_one_exact_attribute() -> None:
    truth = _truth()
    extracted = _truth()
    for supplier in extracted["suppliers"]:
        for product in supplier["products"]:
            product["sku"] = "ZZ-" + product["sku"]
            product["name"] = "Unrelated name"
            product["tags"] = ["steel", "new"]  # list overlap alone scores 0.5

    result = _score(truth, extracted, structural_align_mode="on")

    assert [p for p in result["structural_alignment"]["pairs"] if p["class"] == "Product"] == []


def test_long_shared_text_is_strong_alignment_evidence() -> None:
    truth = _truth()
    extracted = _truth()
    truth["suppliers"][0]["name"] = "Alpha Holdings"  # no overlap with "Supplier A"
    extracted["suppliers"][0]["note"] = LONG_NOTE + " Updated yearly."
    extracted["suppliers"][0]["city"] = None

    result = _score(truth, extracted, structural_align_mode="on")

    supplier_pairs = [
        p for p in result["structural_alignment"]["pairs"] if p["class"] == "Supplier"
    ]
    # Only the quoted note matches, with drift; that alone pairs the two nodes.
    assert [p["score"] for p in supplier_pairs] == [1.0]
    assert result["nodes"]["Supplier"]["aligned"]["f1"] == 1.0


def test_single_roots_are_paired_whatever_their_identifier() -> None:
    extracted = _truth()
    extracted["reference"] = "catalogue_stem"  # synthetic fallback identity

    result = _score(_truth(), extracted)

    pairs = result["structural_alignment"]["pairs"]
    assert pairs[0]["score"] == "singleton-root"
    assert result["edges"]["HAS_SUPPLIER"]["aligned"]["f1"] == 1.0
    assert result["edges"]["HAS_SUPPLIER"]["strict"]["f1"] == 0.0


def test_alignment_off_reports_strict_and_relaxed_only() -> None:
    extracted = _truth()
    extracted["reference"] = "catalogue_stem"
    result = _score(_truth(), extracted, structural_align_mode="off")
    assert "aligned" not in result["micro"]["nodes"]
    assert result["structural_alignment"]["pairs"] == []


def test_nodes_without_identity_and_dangling_edges_are_reported() -> None:
    truth_nodes, truth_edges = records_from_truth(_truth(), Catalogue)
    got_nodes = copy.deepcopy(truth_nodes)
    got_edges = copy.deepcopy(truth_edges)
    product = next(n for n in got_nodes if n.get("__class__") == "Product")
    product["sku"] = None
    got_edges.append({"source": "missing-node", "target": product["id"], "label": "OFFERS"})

    result = evaluate_graphs(
        Catalogue,
        truth_nodes=truth_nodes,
        truth_edges=truth_edges,
        extracted_nodes=got_nodes,
        extracted_edges=got_edges,
    )

    integrity = result["integrity"]
    assert integrity["unkeyed_extracted_nodes"] == 1
    assert integrity["empty_identity_nodes"] == [product["id"]]
    assert result["micro"]["nodes"]["strict"]["fn"] == 1


# ---------------------------------------------------------------------- report


def test_report_prints_every_section(capsys: pytest.CaptureFixture[str]) -> None:
    truth = _truth()
    for supplier in truth["suppliers"]:
        for product in supplier["products"]:
            product["sku"] = "GT-" + product["name"].replace(" ", "-").upper()
    extracted = _truth()
    extracted["suppliers"][0]["products"][0]["sku"] = "AX-101-B"
    # Every product dumped under the first supplier: a fan-out warning.
    extracted["suppliers"][0]["products"] = [
        p for s in extracted["suppliers"] for p in s["products"]
    ]
    for supplier in extracted["suppliers"][1:]:
        supplier["products"] = []

    result = _score(truth, extracted, source_text=SOURCE)
    result["graph"] = "graph.json"
    print_report(result)

    out = capsys.readouterr().out
    for heading in (
        "Micro P / R / F1",
        "Nodes per class",
        "Edges per label",
        "Synthetic-id classes",
        "Structurally aligned pairs",
        "Attribute completeness",
        "TOTAL:",
        "Verbatim ratio",
        "Edge fan-out warnings",
        "Integrity:",
    ):
        assert heading in out, heading


def test_report_lists_alias_pairs(capsys: pytest.CaptureFixture[str]) -> None:
    extracted = _truth()
    extracted["suppliers"][0]["products"][0]["sku"] = "AX-101-B"
    result = _score(_truth(), extracted, structural_align_mode="off")
    result["graph"] = "graph.json"
    print_report(result)
    assert "Alias pairs tolerated in relaxed mode" in capsys.readouterr().out
