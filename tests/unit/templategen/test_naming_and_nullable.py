"""Unicode/reserved names and Pydantic-style optional references end to end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docling_graph.templategen import generate_template
from docling_graph.templategen.naming import sanitize_class_name, sanitize_field_name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Numéro de facture", "numero_de_facture"),
        ("Société Générale", "societe_generale"),
        ("发票号", "发票号"),
        ("Дата", "дата"),
        ("model_config", "model_config_field"),
        ("copy", "copy_field"),
        ("model_name", "model_name"),
        ("!!!", "field"),
    ],
)
def test_field_names_keep_their_letters_and_avoid_pydantic_attributes(raw, expected):
    name = sanitize_field_name(raw)
    assert name == expected
    assert name.isidentifier()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Numéro de facture", "NumeroDeFacture"), ("发票", "发票"), ("???", "Model")],
)
def test_class_names_keep_their_letters(raw, expected):
    assert sanitize_class_name(raw) == expected


SCHEMA = {
    "title": "Facture",
    "type": "object",
    "properties": {
        "Numéro de facture": {"type": "string", "description": "Invoice number."},
        "model_config": {"type": "string", "description": "Hardware model configuration."},
        "发票日期": {"type": "string", "format": "date", "description": "Issue date."},
        # How Pydantic spells `Fournisseur | None` and `list[Ligne] | None`.
        "fournisseur": {
            "anyOf": [{"$ref": "#/$defs/Fournisseur"}, {"type": "null"}],
            "default": None,
            "description": "The supplier issuing the invoice.",
        },
        "lignes": {
            "anyOf": [
                {"type": "array", "items": {"$ref": "#/$defs/Ligne"}},
                {"type": "null"},
            ],
            "default": None,
        },
        "montant": {"anyOf": [{"type": "number"}, {"type": "null"}], "default": None},
    },
    "required": ["Numéro de facture"],
    "$defs": {
        "Fournisseur": {
            "type": "object",
            "properties": {"nom": {"type": "string", "description": "Supplier name."}},
            "required": ["nom"],
        },
        "Ligne": {
            "type": "object",
            "properties": {
                "désignation": {"type": "string"},
                "quantité": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            },
            "required": ["désignation"],
        },
    },
}


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory):
    path: Path = tmp_path_factory.mktemp("schema") / "facture.schema.json"
    path.write_text(json.dumps(SCHEMA, ensure_ascii=False), encoding="utf-8")
    return generate_template(path, kind="ontology", fmt="jsonschema")


def test_template_with_unicode_and_reserved_names_verifies(generated) -> None:
    assert generated.verification.passed, generated.verification
    source = generated.source_code
    assert "numero_de_facture" in source
    assert "model_config_field" in source
    assert "发票日期" in source
    assert "num_ro" not in source  # the ASCII-only splitter's signature


def test_pydantic_style_optionals_keep_their_class_and_edge(generated) -> None:
    models = {model.name: model for model in generated.spec.models}
    assert {"Facture", "Fournisseur", "Ligne"} <= set(models)
    fields = {field.name: field for field in models["Facture"].fields}
    assert fields["fournisseur"].type == "Fournisseur"  # was flattened to str
    assert fields["lignes"].type == "Ligne"
    assert fields["lignes"].is_list
    assert fields["montant"].type == "float"
    ligne = {field.name: field for field in models["Ligne"].fields}
    assert ligne["quantite"].type == "int"
