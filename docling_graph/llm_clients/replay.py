"""Record / replay LLM client for deterministic, offline pipeline runs.

Wrap any client to capture every call's request and parsed response in a
JSON *cassette*; replay the cassette later with no model, network or cost::

    from docling_graph.llm_clients.replay import RecordReplayClient

    # Record once against a real model.
    client = RecordReplayClient("cassettes/invoice.json", inner=real_client)
    run_pipeline(PipelineConfig(..., llm_client=client))
    client.save()

    # Replay anywhere (CI included): same calls, same answers.
    client = RecordReplayClient("cassettes/invoice.json")
    run_pipeline(PipelineConfig(..., llm_client=client))

A call is keyed by a hash of everything that determines the answer — prompt,
schema, structured-output mode and output budget. That is deliberate: editing
a prompt changes the key, the replay misses, and the cassette has to be
re-recorded against a real model. A prompt change can therefore never ride
through a regression benchmark on stale answers.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, cast

from ..exceptions import ClientError
from .usage import UsageTracker, token_count

CASSETTE_FORMAT = "docling-graph/llm-cassette/v1"


def request_key(
    prompt: str | Mapping[str, str],
    schema_json: str,
    structured_output: bool,
    response_top_level: str,
    max_tokens: int | None,
) -> str:
    """Stable hash of the request fields that determine the model's answer."""
    try:
        schema: Any = json.loads(schema_json) if schema_json else None
    except json.JSONDecodeError:
        schema = schema_json
    payload = {
        "prompt": dict(prompt) if isinstance(prompt, Mapping) else str(prompt),
        "schema": schema,
        "structured_output": bool(structured_output),
        "response_top_level": response_top_level,
        "max_tokens": max_tokens,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RecordReplayClient:
    """LLM client that records an inner client's answers or replays a cassette.

    With ``inner`` the wrapper is in record mode: calls are forwarded, and each
    answer is stored (call :meth:`save` to write the cassette). Without
    ``inner`` it is in replay mode and never touches a model; a request that is
    not in the cassette raises :class:`ClientError` naming the call type, so a
    stale cassette fails loudly instead of degrading the run.
    """

    def __init__(self, cassette_path: str | Path, inner: Any | None = None) -> None:
        self.cassette_path = Path(cassette_path)
        self._inner = inner
        self._lock = threading.Lock()
        self._thread_state = threading.local()
        self._entries: dict[str, dict[str, Any]] = {}
        self._meta: dict[str, Any] = {}
        self.usage = UsageTracker()
        self.streaming = False
        self.replay_hits = 0
        if inner is None:
            self._load()
        self.model = getattr(inner, "model", None) or self._meta.get("model") or "replay"
        self.model_id = self.model

    # ------------------------------------------------------------------ state

    @property
    def recording(self) -> bool:
        return self._inner is not None

    @property
    def last_call_diagnostics(self) -> dict[str, Any]:
        diagnostics = getattr(self._thread_state, "diagnostics", None)
        if diagnostics is None:
            diagnostics = {}
            self._thread_state.diagnostics = diagnostics
        return cast("dict[str, Any]", diagnostics)

    @last_call_diagnostics.setter
    def last_call_diagnostics(self, value: dict[str, Any]) -> None:
        self._thread_state.diagnostics = value

    def __getattr__(self, name: str) -> Any:
        # Capability attributes (context_limit, max_tokens, provider, ...) come
        # from the wrapped client while recording and from the cassette header
        # on replay, so sizing decisions match the recorded run.
        if name.startswith("__") or name in {"_inner", "_meta", "_entries", "_thread_state"}:
            raise AttributeError(name)
        inner = self.__dict__.get("_inner")
        if inner is not None:
            return getattr(inner, name)
        meta = self.__dict__.get("_meta") or {}
        if name in meta:
            return meta[name]
        raise AttributeError(name)

    # ------------------------------------------------------------- persistence

    def _load(self) -> None:
        if not self.cassette_path.is_file():
            raise ClientError(
                f"LLM cassette not found: {self.cassette_path}",
                details={"hint": "record it first by passing inner=<real client>"},
            )
        data = json.loads(self.cassette_path.read_text(encoding="utf-8"))
        if data.get("format") != CASSETTE_FORMAT:
            raise ClientError(
                f"Unsupported LLM cassette format in {self.cassette_path}",
                details={"format": data.get("format"), "expected": CASSETTE_FORMAT},
            )
        self._meta = dict(data.get("client") or {})
        self._entries = {entry["key"]: entry for entry in data.get("calls") or []}

    def save(self) -> Path:
        """Write the cassette (record mode). Entries are sorted for stable diffs."""
        inner = self._inner
        meta = {
            name: value
            for name in ("model", "provider", "context_limit", "max_tokens")
            if isinstance(value := getattr(inner, name, None), str | int)
        }
        with self._lock:
            calls = sorted(self._entries.values(), key=lambda e: (e["call_type"], e["key"]))
        payload = {"format": CASSETTE_FORMAT, "client": meta, "calls": calls}
        self.cassette_path.parent.mkdir(parents=True, exist_ok=True)
        self.cassette_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return self.cassette_path

    # ------------------------------------------------------------------- calls

    def get_json_response(
        self,
        prompt: str | Mapping[str, str],
        schema_json: str,
        structured_output: bool = True,
        response_top_level: Literal["object", "array"] = "object",
        response_schema_name: str = "extraction_result",
        max_tokens: int | None = None,
    ) -> dict[str, Any] | list[Any]:
        key = request_key(prompt, schema_json, structured_output, response_top_level, max_tokens)
        if self._inner is None:
            return self._replay(key, response_schema_name)
        return self._record(
            key,
            prompt=prompt,
            schema_json=schema_json,
            structured_output=structured_output,
            response_top_level=response_top_level,
            response_schema_name=response_schema_name,
            max_tokens=max_tokens,
        )

    def get_json_response_stream(
        self,
        prompt: str | Mapping[str, str],
        schema_json: str,
        structured_output: bool = True,
        response_top_level: Literal["object", "array"] = "object",
        response_schema_name: str = "extraction_result",
    ) -> Iterator[dict[str, Any] | list[Any]]:
        yield self.get_json_response(
            prompt, schema_json, structured_output, response_top_level, response_schema_name
        )

    def _replay(self, key: str, call_type: str) -> dict[str, Any] | list[Any]:
        entry = self._entries.get(key)
        if entry is None:
            self.usage.record(call_type, failed=True)
            raise ClientError(
                f"No recorded response for this '{call_type}' request in "
                f"{self.cassette_path.name}: the prompt, schema or output budget changed "
                "since the cassette was recorded. Re-record it against a real model.",
                details={"request_key": key, "call_type": call_type},
            )
        truncated = bool(entry.get("truncated"))
        with self._lock:
            self.replay_hits += 1
        self.usage.record(call_type, entry.get("usage"), truncated=truncated)
        self.last_call_diagnostics = {"truncated": truncated, "replayed": True, "model": self.model}
        if entry.get("error"):
            raise ClientError(
                str(entry["error"]), details={"truncated": truncated, "replayed": True}
            )
        # Round-trip for a defensive copy: callers mutate parsed responses.
        return cast("dict[str, Any] | list[Any]", json.loads(json.dumps(entry["response"])))

    def _record(self, key: str, **call: Any) -> dict[str, Any] | list[Any]:
        inner = self._inner
        call_type = call["response_schema_name"]
        kwargs = dict(call)
        if kwargs.get("max_tokens") is None:
            kwargs.pop("max_tokens")
        entry: dict[str, Any] = {"key": key, "call_type": call_type}
        try:
            response = inner.get_json_response(**kwargs)  # type: ignore[union-attr]
        except ClientError as error:
            details = error.details if isinstance(error.details, dict) else {}
            entry.update(error=str(error), truncated=bool(details.get("truncated")))
            with self._lock:
                self._entries[key] = entry
            self.usage.record(call_type, failed=True)
            raise
        diagnostics = getattr(inner, "last_call_diagnostics", None)
        diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
        truncated = bool(diagnostics.get("truncated"))
        usage = diagnostics.get("usage")
        entry.update(response=response, truncated=truncated)
        if usage is not None:
            entry["usage"] = {
                name: token_count(usage, name) for name in ("prompt_tokens", "completion_tokens")
            }
        with self._lock:
            self._entries[key] = entry
        self.usage.record(call_type, entry.get("usage"), truncated=truncated)
        self.last_call_diagnostics = dict(diagnostics)
        return response  # type: ignore[no-any-return]
