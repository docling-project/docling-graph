# LLM Clients API

!!! note
    LiteLLM is the default client path for LLM calls. You can also supply a custom client (see below).

## Overview

**Module:** `docling_graph.llm_clients`

All LLM calls go through `LiteLLMClient.get_json_response()` when using the default provider/model path. That method implements `LLMClientProtocol` directly. This preserves the extraction/consolidation pipeline while standardizing provider differences through LiteLLM.

---

## LiteLLMClient (Default)

`LiteLLMClient` wraps `litellm.completion()` and uses OpenAI-style parameters with
`drop_params=True` to avoid provider-specific branching.

### Example

```python
from docling_graph.llm_clients import get_client
from docling_graph.llm_clients.config import resolve_effective_model_config

effective = resolve_effective_model_config(
    "mistral",
    "mistral-large-latest",
    overrides={"generation": {"max_tokens": 4096}},
)
client_class = get_client("mistral")
client = client_class(model_config=effective)

result = client.get_json_response(
    prompt={"system": "Extract data", "user": "Alice is a manager"},
    schema_json="{}",
)
```

### JSON Mode

JSON/Structured Outputs are requested by default via `response_format`, with
`ResponseHandler` providing a fallback if the model output is not strictly JSON.

### Streaming Responses

`LiteLLMClient` supports streaming responses via the `get_json_response_stream()` method, which returns an iterator that yields parsed JSON results. This enables real-time processing and progress feedback for interactive applications.

**Method Signature:**

```python
def get_json_response_stream(
    self,
    prompt: str | Mapping[str, str],
    schema_json: str,
    structured_output: bool = True,
    response_top_level: Literal["object", "array"] = "object",
    response_schema_name: str = "extraction_result",
) -> Iterator[Dict[str, Any] | list[Any]]:
    """Stream JSON responses from LiteLLM."""
```

**Basic Usage:**

```python
from docling_graph.llm_clients import get_client
from docling_graph.llm_clients.config import resolve_effective_model_config

effective = resolve_effective_model_config(
    "mistral",
    "mistral-large-latest",
    overrides={"generation": {"max_tokens": 4096}},
)
client_class = get_client("mistral")
client = client_class(model_config=effective)

# Stream responses
for result in client.get_json_response_stream(
    prompt={"system": "Extract data", "user": "Alice is a manager"},
    schema_json="{}",
):
    print("Received result:", result)
    # Process result in real-time
```

**Implementation Notes:**

The current implementation accumulates the full streaming response before yielding the final parsed result. This provides a foundation for future chunk-by-chunk streaming while maintaining compatibility with the existing JSON parsing and validation pipeline.

**Error Handling:**

Streaming may fail if the model/provider doesn't support streaming with structured output (`response_format: json_schema`). In such cases, disable structured output or use a compatible model:

```python
# Disable structured output for streaming if needed
for result in client.get_json_response_stream(
    prompt=prompt,
    schema_json=schema_json,
    structured_output=False,  # Use json_object mode instead
):
    process(result)
```

---

## Token Usage

Every `LiteLLMClient` carries a `usage` tracker that records calls, errors and input/output tokens per call type. The pipeline writes its snapshot to `metadata.json` under `results.llm_usage` and logs a one-line total at the end of a run.

```python
snapshot = client.usage.snapshot()
print(snapshot["calls"], snapshot["prompt_tokens"], snapshot["completion_tokens"])
client.usage.reset()
```

## Provider Errors

A failed provider call raises `ClientError` with `details["error_kind"]` set to one of `authentication`, `rate_limit`, `timeout`, `context_window`, `not_found`, `server` or `connection` when the failure can be classified. Branch on it instead of matching message text; see [Exceptions](exceptions.md#clienterror).

## Recording and Replaying Calls

`RecordReplayClient` wraps a real client to record its answers to a cassette file, or replays a cassette with no model at all. It is what the regression harness in `docling_graph.evaluation` uses to hold extraction quality to F1 floors in CI (see `benchmarks/README.md` in the repository).

```python
from docling_graph.llm_clients.replay import RecordReplayClient

recorder = RecordReplayClient("cassette.json", inner=real_client)  # record
# ... run the pipeline with llm_client=recorder ...
recorder.save()

replayer = RecordReplayClient("cassette.json")  # replay, no network
```

Entries are keyed by a hash of the prompt, schema and output budget, so a changed prompt is a deliberate miss rather than a stale answer.

## Custom LLM Clients

You can supply your own LLM client so the pipeline uses your inference URL, auth, or protocol while docling-graph still builds prompts, schemas, and runs the normal extraction flow.

**Contract:** Your client must implement `LLMClientProtocol`: a single method

- `get_json_response(self, prompt: str | Mapping[str, str], schema_json: str) -> dict | list`

A client may also accept an optional `max_tokens: int | None = None` keyword. When it does, the pipeline passes each call's output budget through it; clients without the parameter keep working unchanged.

Pass it to the pipeline via `PipelineConfig(llm_client=your_client)` (or `run_pipeline({"llm_client": your_client, ...})`). When `llm_client` is set, the pipeline uses it and does not initialize a provider/model client from config.

### Example: custom LiteLLM-backed client (custom URL)

Use this pattern to point at an OpenAI-compatible or custom endpoint (e.g. on-prem watsonx, vLLM, proxy) while reusing docling-graph’s `ResponseHandler` for consistent JSON parsing:

```python
from typing import Any, Dict, List, Mapping

import litellm

from docling_graph.exceptions import ClientError
from docling_graph.llm_clients.response_handler import ResponseHandler
from docling_graph.protocols import LLMClientProtocol


class LiteLLMEndpointClient:
    """Custom client that calls a single endpoint via LiteLLM with your URL/auth."""

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: int = 120,
        max_tokens: int = 4096,
        temperature: float = 0.1,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.headers = headers or {}
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.temperature = temperature

    def get_json_response(
        self, prompt: str | Mapping[str, str], schema_json: str
    ) -> Dict[str, Any] | List[Any]:
        messages = self._messages(prompt)
        request = {
            "model": self.model,
            "messages": messages,
            "api_base": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_s,
            "response_format": {"type": "json_object"},
        }
        if self.api_key:
            request["api_key"] = self.api_key
        if self.headers:
            request["headers"] = dict(self.headers)

        try:
            response = litellm.completion(**request)
        except Exception as e:
            raise ClientError(
                f"LiteLLM call failed: {type(e).__name__}",
                details={"model": self.model, "api_base": self.base_url, "error": str(e)},
                cause=e,
            ) from e

        choices = response.get("choices", [])
        if not choices:
            raise ClientError("No choices in response", details={"model": self.model})
        content = choices[0].get("message", {}).get("content") or ""
        finish_reason = choices[0].get("finish_reason")
        truncated = finish_reason == "length"

        return ResponseHandler.parse_json_response(
            content,
            client_name=self.__class__.__name__,
            aggressive_clean=False,
            truncated=truncated,
            max_tokens=self.max_tokens,
        )

    def _messages(self, prompt: str | Mapping[str, str]) -> list[dict[str, str]]:
        if isinstance(prompt, Mapping):
            out = []
            if prompt.get("system"):
                out.append({"role": "system", "content": prompt["system"]})
            if prompt.get("user"):
                out.append({"role": "user", "content": prompt["user"]})
            return out if out else [{"role": "user", "content": ""}]
        return [{"role": "user", "content": prompt}]
```

Usage with the pipeline:

```python
from docling_graph import PipelineConfig, run_pipeline

client = LiteLLMEndpointClient(
    model="openai/your-model-name",  # or e.g. hosted_vllm/...
    base_url="https://your-inference.example.com/v1",
    api_key="optional-key",
)

config = PipelineConfig(
    source="document.pdf",
    template="templates.BillingDocument",
    backend="llm",
    inference="remote",
    llm_client=client,
)
run_pipeline(config)
# or: config.run()
```

For OpenAI-compatible endpoints, use a model string like `openai/<model-name>` so LiteLLM routes correctly. For other protocols, implement your own HTTP call inside `get_json_response()` and return a `dict` or `list`; you can still use `ResponseHandler.parse_json_response(raw_text, ...)` for the response body.

---

## See Also

- **[API Keys Setup](../fundamentals/installation/api-keys.md)** - Configure API keys (including optional LM Studio API key and watsonx)
- **[Model Configuration](../fundamentals/pipeline-configuration/model-configuration.md)** - Model setup (vLLM, Ollama, LM Studio, remote providers)
- **[Remote Inference](../fundamentals/pipeline-configuration/backend-selection.md)** - Backend selection
