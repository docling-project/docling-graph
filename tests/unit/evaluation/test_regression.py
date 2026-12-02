"""Regression harness: record a case, replay it offline, hold it to floors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, Field

from docling_graph.evaluation import RegressionCase, record_case, run_case
from docling_graph.exceptions import ClientError

# These tests run the real pipeline (conversion, chunker, extraction, graph).
pytestmark = pytest.mark.timeout(120)


class Party(BaseModel):
    model_config = ConfigDict(graph_id_fields=["name"])
    name: str = Field(description="Legal name of the company")
    city: str | None = None


class LineItem(BaseModel):
    model_config = ConfigDict(graph_id_fields=["description"])
    description: str
    amount: float | None = None


class Invoice(BaseModel):
    model_config = ConfigDict(graph_id_fields=["invoice_number"])
    invoice_number: str
    seller: Party | None = Field(default=None, json_schema_extra={"edge_label": "ISSUED_BY"})
    items: list[LineItem] = Field(
        default_factory=list, json_schema_extra={"edge_label": "HAS_ITEM"}
    )


DOCUMENT = """# Invoice INV-001

Seller: Acme Tools, Lyon

| Description | Amount |
|---|---|
| Hammer | 12.50 |
| Saw | 30.00 |
"""

TRUTH = {
    "invoice_number": "INV-001",
    "seller": {"name": "Acme Tools", "city": "Lyon"},
    "items": [
        {"description": "Hammer", "amount": 12.5},
        {"description": "Saw", "amount": 30.0},
    ],
}


class _OracleClient:
    """Stands in for a real model while recording: always answers ``answer``."""

    model = "oracle"
    context_limit = 32_000
    max_tokens = 4_000

    def __init__(self, answer: dict[str, Any]) -> None:
        self.answer = answer
        self.last_call_diagnostics: dict[str, Any] = {}
        self.calls = 0

    def get_json_response(self, prompt: Any, schema_json: str, **_: Any) -> dict[str, Any]:
        self.calls += 1
        self.last_call_diagnostics = {
            "truncated": False,
            "usage": {"prompt_tokens": 100, "completion_tokens": 40},
        }
        return json.loads(json.dumps(self.answer))


def _case(tmp_path: Path, floors: dict[str, float]) -> RegressionCase:
    source = tmp_path / "document.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    return RegressionCase(
        name="invoice",
        template=Invoice,
        source=source,
        truth=TRUTH,
        cassette=tmp_path / "cassette.json",
        config={"extraction_contract": "direct", "gleaning_enabled": False},
        floors=floors,
    )


def test_recorded_case_replays_offline_and_meets_its_floors(tmp_path: Path) -> None:
    case = _case(tmp_path, {"node_f1": 0.99, "edge_f1": 0.99})
    oracle = _OracleClient(TRUTH)

    recorded = record_case(case, oracle)
    assert oracle.calls >= 1
    assert case.cassette.is_file()
    assert recorded.passed, recorded.describe()

    replayed = run_case(case)  # no model: answers come from the cassette

    assert replayed.passed, replayed.describe()
    assert replayed.node_f1 == pytest.approx(1.0)
    assert replayed.edge_f1 == pytest.approx(1.0)
    assert replayed.llm_usage["calls"] == oracle.calls
    assert replayed.llm_usage["prompt_tokens"] == 100 * oracle.calls
    assert "PASS" in replayed.describe()


def test_a_worse_extraction_falls_below_the_floor(tmp_path: Path) -> None:
    case = _case(tmp_path, {"node_f1": 0.9, "edge_f1": 0.9})
    degraded = {"invoice_number": "INV-001", "items": [{"description": "Hammer"}]}

    result = record_case(case, _OracleClient(degraded))

    assert not result.passed
    assert result.node_f1 < 0.9
    assert any("node_f1" in failure for failure in result.failures)
    assert "FAIL" in result.describe()


def test_a_changed_request_cannot_ride_on_a_stale_cassette(tmp_path: Path) -> None:
    case = _case(tmp_path, {})
    record_case(case, _OracleClient(TRUTH))

    case.source.write_text(DOCUMENT + "\nPayment due in 30 days.\n", encoding="utf-8")

    from docling_graph.llm_clients.replay import RecordReplayClient

    replay = RecordReplayClient(case.cassette)
    with pytest.raises(ClientError, match="No recorded response"):
        replay.get_json_response({"system": "s", "user": "changed"}, "{}")


def test_case_loads_from_a_directory(tmp_path: Path) -> None:
    (tmp_path / "document.md").write_text(DOCUMENT, encoding="utf-8")
    (tmp_path / "truth.json").write_text(json.dumps(TRUTH), encoding="utf-8")
    (tmp_path / "case.json").write_text(
        json.dumps(
            {
                "template": f"{__name__}.Invoice",
                "config": {"extraction_contract": "direct"},
                "floors": {"node_f1": 0.8},
            }
        ),
        encoding="utf-8",
    )

    case = RegressionCase.load(tmp_path)

    assert case.name == tmp_path.name
    assert case.template is Invoice
    assert case.floors == {"node_f1": 0.8, "edge_f1": 0.0}
    assert case.cassette == tmp_path / "cassette.json"
