"""Extraction quality regression harness.

A *case* pins everything a quality measurement depends on: the document, the
template, the ground truth, the pipeline settings, and — through an LLM
cassette — the model's answers. Running a case is then deterministic and
needs no model, so it can gate CI::

    case = RegressionCase.load("benchmarks/cases/invoice")
    result = run_case(case)
    assert result.passed, result.describe()

Layout of a case directory::

    case.json        {"template": "pkg.module.Class", "source": "document.md",
                      "config": {...}, "floors": {"node_f1": 0.9, "edge_f1": 0.8}}
    document.md      the source the pipeline reads
    truth.json       template-shaped ground truth
    cassette.json    recorded LLM answers (docling_graph.llm_clients.replay)

Record (or re-record after a prompt change) with ``record_case(case, client)``
against a real model; the floors then tell you whether the change helped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..llm_clients.replay import RecordReplayClient
from .scoring import evaluate_graphs, graph_to_records, load_template, records_from_truth

CASE_FILE = "case.json"
DEFAULT_FLOORS = {"node_f1": 0.0, "edge_f1": 0.0}


@dataclass
class RegressionCase:
    """One pinned extraction scenario."""

    name: str
    template: type[BaseModel]
    source: Path
    truth: dict[str, Any]
    cassette: Path
    config: dict[str, Any] = field(default_factory=dict)
    floors: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_FLOORS))

    @classmethod
    def load(cls, directory: str | Path) -> RegressionCase:
        directory = Path(directory)
        spec = json.loads((directory / CASE_FILE).read_text(encoding="utf-8"))
        return cls(
            name=str(spec.get("name") or directory.name),
            template=load_template(spec["template"]),
            source=directory / spec.get("source", "document.md"),
            truth=json.loads(
                (directory / spec.get("truth", "truth.json")).read_text(encoding="utf-8")
            ),
            cassette=directory / spec.get("cassette", "cassette.json"),
            config=dict(spec.get("config") or {}),
            floors={**DEFAULT_FLOORS, **(spec.get("floors") or {})},
        )


@dataclass
class CaseResult:
    """Scores of one run, with the floors it was held to."""

    name: str
    node_f1: float
    edge_f1: float
    floors: dict[str, float]
    llm_usage: dict[str, Any]
    report: dict[str, Any]

    @property
    def failures(self) -> list[str]:
        failures = []
        for metric in ("node_f1", "edge_f1"):
            score, floor = getattr(self, metric), self.floors.get(metric, 0.0)
            if score < floor:
                failures.append(f"{metric} {score:.3f} is below its floor {floor:.3f}")
        return failures

    @property
    def passed(self) -> bool:
        return not self.failures

    def describe(self) -> str:
        status = "PASS" if self.passed else "FAIL: " + "; ".join(self.failures)
        return (
            f"{self.name}: node F1 {self.node_f1:.3f}, edge F1 {self.edge_f1:.3f}, "
            f"{self.llm_usage.get('calls', 0)} LLM call(s), "
            f"{self.llm_usage.get('total_tokens', 0)} tokens — {status}"
        )


def _micro_f1(report: dict[str, Any], kind: str) -> float:
    """Headline F1 for nodes or edges (relaxed matching when reported)."""
    micro = (report.get("micro") or {}).get(kind) or {}
    for rung in ("relaxed", "strict"):
        value = micro.get(rung)
        if isinstance(value, dict) and isinstance(value.get("f1"), int | float):
            return float(value["f1"])
    value = micro.get("f1")
    return float(value) if isinstance(value, int | float) else 0.0


def _run(case: RegressionCase, client: Any) -> CaseResult:
    # Imported here: the pipeline pulls in the full extraction stack.
    from ..pipeline import run_pipeline

    config = {
        "backend": "llm",
        "inference": "remote",
        "processing_mode": "many-to-one",
        "dump_to_disk": False,
        **case.config,
        "source": str(case.source),
        "template": case.template,
        "llm_client": client,
    }
    context = run_pipeline(config)
    extracted_nodes, extracted_edges = graph_to_records(context.knowledge_graph)
    truth_nodes, truth_edges = records_from_truth(case.truth, case.template)
    report = evaluate_graphs(
        case.template,
        truth_nodes=truth_nodes,
        truth_edges=truth_edges,
        extracted_nodes=extracted_nodes,
        extracted_edges=extracted_edges,
        source_text=case.source.read_text(encoding="utf-8"),
    )
    return CaseResult(
        name=case.name,
        node_f1=_micro_f1(report, "nodes"),
        edge_f1=_micro_f1(report, "edges"),
        floors=dict(case.floors),
        llm_usage=client.usage.snapshot(),
        report=report,
    )


def run_case(case: RegressionCase) -> CaseResult:
    """Replay a case from its cassette and score it. No model is contacted."""
    return _run(case, RecordReplayClient(case.cassette))


def record_case(case: RegressionCase, llm_client: Any) -> CaseResult:
    """Run a case against a real client, (re)writing its cassette, and score it."""
    recorder = RecordReplayClient(case.cassette, inner=llm_client)
    try:
        return _run(case, recorder)
    finally:
        recorder.save()
