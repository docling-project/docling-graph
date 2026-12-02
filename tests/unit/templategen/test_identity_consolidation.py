"""Induced identities: one identity per class across documents, typed by evidence."""

from __future__ import annotations

import pytest

from docling_graph.templategen.induce.documents import _examples_fit_type
from docling_graph.templategen.induce.merge import (
    ClassCandidate,
    DocumentCandidates,
    FieldCandidate,
    merge_documents,
)


def _doc(name: str, *identity_names: str, extra: tuple[str, ...] = ()) -> DocumentCandidates:
    fields = [
        FieldCandidate(name=n, role="identity", examples=[f"{n}-1"]) for n in identity_names
    ] + [FieldCandidate(name=n, examples=["x"]) for n in extra]
    return DocumentCandidates(
        name=name,
        classes=[
            ClassCandidate(
                name="Invoice",
                kind="entity",
                is_root=True,
                what_it_is="A bill.",
                fields=fields,
                identity_survived=True,
            )
        ],
    )


def _invoice(draft: dict) -> dict:
    return next(m for m in draft["models"] if m["name"] == "Invoice")


def test_synonym_identities_from_different_documents_do_not_form_a_composite():
    docs = [
        _doc("a.md", "invoice_number"),
        _doc("b.md", "invoice_no"),
        _doc("c.md", "invoice_number"),
    ]

    draft, report, _gaps = merge_documents(docs)

    invoice = _invoice(draft)
    assert invoice["identity_fields"] == ["invoice_number"]
    roles = {f["name"]: f["role"] for f in invoice["fields"]}
    assert roles == {"invoice_number": "identity", "invoice_no": "property"}
    demoted = [d for d in report.decisions if d.kind == "identity_demotion"]
    assert [d.field for d in demoted] == ["invoice_no"]
    assert "2 of 3" in demoted[0].message


def test_tie_keeps_the_identity_seen_first():
    draft, _report, _gaps = merge_documents([_doc("a.md", "reference"), _doc("b.md", "number")])
    assert _invoice(draft)["identity_fields"] == ["reference"]


def test_composite_identity_proposed_by_one_document_is_kept_whole():
    docs = [_doc("a.md", "series", "number"), _doc("b.md", "series", "number")]
    draft, report, _gaps = merge_documents(docs)
    assert _invoice(draft)["identity_fields"] == ["series", "number"]
    assert not [d for d in report.decisions if d.kind == "identity_demotion"]


def test_single_agreed_identity_is_untouched():
    docs = [_doc("a.md", "invoice_number", extra=("total",)), _doc("b.md", "invoice_number")]
    draft, report, _gaps = merge_documents(docs)
    assert _invoice(draft)["identity_fields"] == ["invoice_number"]
    assert not [d for d in report.decisions if d.kind == "identity_demotion"]


@pytest.mark.parametrize(
    ("examples", "scalar", "fits"),
    [
        (["INV-2024-0113"], "date", False),
        (["2024-01-13", "2024-02-01"], "date", True),
        (["φ = 0.10"], "float", False),
        (["0.10", "2"], "float", True),
        (["12", "13"], "int", True),
        (["12a"], "int", False),
        (["anything"], "str", True),
        ([], "str", True),
        ([], "date", False),  # no evidence for a narrower type
        (["yes", "No"], "bool", True),
    ],
)
def test_identity_is_retyped_only_when_its_examples_fit(examples, scalar, fits):
    assert _examples_fit_type(examples, scalar) is fits
