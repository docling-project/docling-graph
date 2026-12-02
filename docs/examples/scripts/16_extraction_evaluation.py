"""
Example 16: Extraction Evaluation (graph vs. ground truth)

Description:
    Scores an extracted `graph.json` against a template-shaped ground-truth JSON.
    The ground truth is validated through the SAME Pydantic template and converted
    with the SAME GraphConverter as the pipeline output, then the two graphs are
    compared. Fully domain-agnostic: any `(template, ground_truth.json, graph.json)`
    triple works, so it doubles as a regression harness when tuning a template or
    the extraction contracts.

Use Cases:
    - Measuring extraction quality (node/edge P/R/F1) before and after a change
    - Comparing the "direct" vs "dense" contracts on the same document
    - Catching integrity regressions (empty-identity nodes, orphans)
    - Scoring ground truths whose identifiers are synthesized (structural alignment)

Prerequisites:
    - Installation: uv sync
    - A completed run's `docling_graph/graph.json`
    - A ground-truth JSON shaped like the template (validates against it)
    - Optional: the source text, to compute a verbatim-fidelity ratio — pass the
      serialization the model was actually served (`document.md`, or
      `document.dclg` for DocLang runs; markup is stripped automatically)

Key Concepts:
    - Strict node match: exact canonical `graph_id_fields` equality
    - Relaxed node match: unique same-class containment with equal digit signature
      (tolerates a short table label vs. a full section-title alias)
    - Structural alignment (id-agnostic): when both sides invent identifier slugs
      (detected via the source text, or forced with --structural-align on),
      unmatched same-class nodes are paired by attribute overlap instead — strict
      identity matching on two models' invented slugs is unwinnable by design
    - Edge metrics: endpoints matched via node identity, per edge label
    - Micro P/R/F1: tp/fp/fn summed across classes (large classes dominate),
      reported separately for nodes and edges — the headline numbers
    - Attribute completeness: fill-rate on strictly matched nodes, per field
    - Edge fan-out: per label, the share of edges hanging off the single busiest
      source node, extracted vs truth — flags "dump everything on one parent"

Expected Output:
    - A one-screen console report (nodes, edges, micro, completeness, integrity)
    - Optional `--out eval.json` with the full machine-readable report

Related Examples:
    - Example 02: Basic LLM extraction (produces the graph.json to score)
    - Example 15: Provenance grounding (another way to audit extracted nodes)
    - Example 17: Benchmark aggregation (consumes eval.json across a matrix)
    - Documentation: docs/examples/README.md

Usage:
    uv run python docs/examples/scripts/16_extraction_evaluation.py \
        --graph outputs/RUN_DIR/docling_graph/graph.json \
        --truth data/insurance_terms/ground_truth.json \
        --template docs.examples.templates.insurance_terms.AssuranceMRH \
        [--out eval.json] [--source document.md] [--structural-align auto|on|off]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow the dotted --template path (e.g. docs.examples.templates.<name>.<Class>)
# to resolve when run from anywhere: put the repo root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# The scoring logic lives in the package (docling_graph.evaluation) so the same
# code backs this script, the regression harness, and your own tooling.
from docling_graph.evaluation.scoring import (
    _pair_similarity,
    collect_id_fields,
    evaluate,
    evaluate_graphs,
    graph_from_truth,
    load_graph_json,
    load_template,
    micro_prf,
    node_identity,
    prf,
    print_report,
    relaxed_match,
    structural_align,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--template", required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help=(
            "Source text the model was served (document.md, or document.dclg for "
            "DocLang runs); enables the verbatim ratio and synthetic-id detection"
        ),
    )
    parser.add_argument(
        "--structural-align",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "Id-agnostic node alignment: 'auto' aligns only classes whose GT "
            "identifiers are absent from --source (default; no-op without "
            "--source), 'on' aligns every class, 'off' disables"
        ),
    )
    args = parser.parse_args()

    result = evaluate(args.graph, args.truth, args.template, args.source, args.structural_align)
    print_report(result)
    if args.out:
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        print(f"\nSaved JSON report to {args.out}")


if __name__ == "__main__":
    main()
