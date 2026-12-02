"""Replay every recorded benchmark case and hold it to its quality floors."""

from __future__ import annotations

from pathlib import Path

import pytest

from docling_graph.evaluation import RegressionCase, run_case

CASES_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "cases"
CASE_DIRS = sorted(p.parent for p in CASES_DIR.glob("*/case.json"))


@pytest.mark.timeout(300)
@pytest.mark.parametrize("case_dir", CASE_DIRS, ids=lambda p: p.name)
def test_benchmark_case_meets_its_floors(case_dir: Path) -> None:
    result = run_case(RegressionCase.load(case_dir))
    assert result.passed, result.describe()


def test_benchmark_cases_are_discoverable() -> None:
    """Every case directory is complete, so a half-added case fails loudly."""
    for case_dir in CASE_DIRS:
        case = RegressionCase.load(case_dir)
        assert case.source.is_file(), f"{case_dir.name}: missing {case.source.name}"
        assert case.cassette.is_file(), f"{case_dir.name}: missing {case.cassette.name}"
