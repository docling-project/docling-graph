"""Usage accounting and the record/replay client."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from docling_graph.exceptions import ClientError
from docling_graph.llm_clients.replay import CASSETTE_FORMAT, RecordReplayClient, request_key
from docling_graph.llm_clients.usage import UsageTracker


def test_usage_tracker_accumulates_by_call_type() -> None:
    tracker = UsageTracker()
    tracker.record("dense_fill", {"prompt_tokens": 100, "completion_tokens": 20})
    tracker.record("dense_fill", SimpleNamespace(prompt_tokens=50, completion_tokens=5))
    tracker.record("dense_skeleton", None, truncated=True)
    tracker.record("dense_skeleton", failed=True)

    snap = tracker.snapshot()

    assert snap["calls"] == 4
    assert snap["prompt_tokens"] == 150
    assert snap["completion_tokens"] == 25
    assert snap["total_tokens"] == 175
    assert snap["truncated_calls"] == 1
    assert snap["failed_calls"] == 1
    assert snap["by_call_type"]["dense_fill"]["calls"] == 2
    assert "4 LLM call(s), 150 input + 25 output tokens" in tracker.summary_line()
    json.dumps(snap)  # plain data


def test_usage_tracker_is_thread_safe() -> None:
    tracker = UsageTracker()

    def work() -> None:
        for _ in range(500):
            tracker.record("x", {"prompt_tokens": 1, "completion_tokens": 1})

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert tracker.snapshot()["calls"] == 4000
    assert tracker.snapshot()["total_tokens"] == 8000


class _Inner:
    model = "fake-model"
    context_limit = 8000
    max_tokens = 1000

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.last_call_diagnostics: dict[str, Any] = {}

    def get_json_response(self, prompt: Any, schema_json: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, **kwargs})
        if "boom" in str(prompt):
            raise ClientError("truncated output", details={"truncated": True})
        self.last_call_diagnostics = {
            "truncated": False,
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }
        return {"echo": str(prompt)}


def test_record_then_replay_round_trip(tmp_path) -> None:
    cassette = tmp_path / "c" / "run.json"
    recorder = RecordReplayClient(cassette, inner=_Inner())
    assert recorder.recording
    assert recorder.context_limit == 8000

    first = recorder.get_json_response({"system": "s", "user": "u"}, "{}", response_schema_name="a")
    with pytest.raises(ClientError):
        recorder.get_json_response("boom", "{}", response_schema_name="b")
    recorder.save()

    data = json.loads(cassette.read_text())
    assert data["format"] == CASSETTE_FORMAT
    assert len(data["calls"]) == 2

    replay = RecordReplayClient(cassette)
    assert not replay.recording
    assert replay.model == "fake-model"
    assert replay.context_limit == 8000  # sizing decisions match the recorded run
    assert replay.get_json_response({"system": "s", "user": "u"}, "{}") == first
    assert replay.last_call_diagnostics["replayed"] is True
    with pytest.raises(ClientError, match="truncated output") as excinfo:
        replay.get_json_response("boom", "{}")
    assert excinfo.value.details["truncated"] is True
    snap = replay.usage.snapshot()
    assert snap["calls"] == 2
    assert snap["prompt_tokens"] == 7


def test_replay_miss_names_the_call_type(tmp_path) -> None:
    cassette = tmp_path / "run.json"
    recorder = RecordReplayClient(cassette, inner=_Inner())
    recorder.get_json_response("original prompt", "{}")
    recorder.save()

    replay = RecordReplayClient(cassette)
    with pytest.raises(ClientError, match="No recorded response for this 'dense_fill' request"):
        replay.get_json_response("edited prompt", "{}", response_schema_name="dense_fill")


def test_request_key_tracks_everything_that_determines_the_answer() -> None:
    base = request_key({"system": "s", "user": "u"}, '{"a": 1}', False, "object", None)
    assert base == request_key({"user": "u", "system": "s"}, '{ "a":1 }', False, "object", None)
    assert base != request_key({"system": "s", "user": "u2"}, '{"a": 1}', False, "object", None)
    assert base != request_key({"system": "s", "user": "u"}, '{"a": 2}', False, "object", None)
    assert base != request_key({"system": "s", "user": "u"}, '{"a": 1}', True, "object", None)
    assert base != request_key({"system": "s", "user": "u"}, '{"a": 1}', False, "object", 99)


def test_missing_or_foreign_cassette_is_rejected(tmp_path) -> None:
    with pytest.raises(ClientError, match="cassette not found"):
        RecordReplayClient(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text('{"format": "something-else"}')
    with pytest.raises(ClientError, match="Unsupported LLM cassette format"):
        RecordReplayClient(bad)
