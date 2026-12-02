# Extraction quality benchmarks

Each directory under `cases/` is one pinned extraction scenario that CI replays
without contacting a model and holds to F1 floors
(`tests/benchmarks/test_regression_cases.py`).

```
cases/<name>/
  case.json       {"template": "pkg.module.Class", "config": {...},
                   "floors": {"node_f1": 0.90, "edge_f1": 0.80}}
  document.md     the source the pipeline reads
  truth.json      ground truth, shaped like the template
  cassette.json   recorded LLM answers
```

## Recording a case

Recording needs a real model, so it is a manual step:

```python
from docling_graph.evaluation import RegressionCase, record_case
from docling_graph.llm_clients import get_client
from docling_graph.llm_clients.config import resolve_effective_model_config

case = RegressionCase.load("benchmarks/cases/<name>")
config = resolve_effective_model_config("openai", "gpt-4o-mini")
result = record_case(case, get_client("openai")(model_config=config))
print(result.describe())
```

Commit the resulting `cassette.json`, and set the floors a little below the
recorded scores.

## When a prompt changes

A cassette entry is keyed by a hash of the prompt, the schema and the output
budget. Editing a prompt therefore makes the replay miss and the case fail with
"No recorded response" — on purpose: the old answers say nothing about the new
prompt. Re-record the affected cases and compare the new scores and token
counts (`result.llm_usage`) with the previous ones before committing.
