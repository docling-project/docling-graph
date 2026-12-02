"""Token usage accounting for LLM calls.

Every provider response carries a ``usage`` block that used to be captured
and thrown away, so the cost of a run — and the effect of a prompt change on
it — was invisible. :class:`UsageTracker` accumulates it per call label
(``dense_skeleton``, ``dense_fill``, ``extraction``, ...) and is safe to
share across the dense extraction worker pool.
"""

from __future__ import annotations

import threading
from typing import Any, Mapping

_COUNTERS = ("calls", "prompt_tokens", "completion_tokens", "truncated_calls", "failed_calls")


def token_count(usage: Any, key: str) -> int:
    """Read one token counter from a provider usage block (mapping or object)."""
    if usage is None:
        return 0
    value = usage.get(key) if isinstance(usage, Mapping) else getattr(usage, key, None)
    return int(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0


class UsageTracker:
    """Thread-safe accumulator of LLM calls and token counts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_label: dict[str, dict[str, int]] = {}

    def record(
        self,
        label: str,
        usage: Any = None,
        *,
        truncated: bool = False,
        failed: bool = False,
    ) -> None:
        """Record one call. ``usage`` is the provider's usage block, if any."""
        prompt_tokens = token_count(usage, "prompt_tokens")
        completion_tokens = token_count(usage, "completion_tokens")
        with self._lock:
            bucket = self._by_label.setdefault(label or "unlabeled", dict.fromkeys(_COUNTERS, 0))
            bucket["calls"] += 1
            bucket["prompt_tokens"] += prompt_tokens
            bucket["completion_tokens"] += completion_tokens
            bucket["truncated_calls"] += int(truncated)
            bucket["failed_calls"] += int(failed)

    def reset(self) -> None:
        with self._lock:
            self._by_label.clear()

    def snapshot(self) -> dict[str, Any]:
        """Totals plus the per-label breakdown, as plain JSON-serializable data.

        Token counts are 0 for providers that do not report usage; ``calls``
        is always exact.
        """
        with self._lock:
            by_label = {label: dict(bucket) for label, bucket in sorted(self._by_label.items())}
        totals = dict.fromkeys(_COUNTERS, 0)
        for bucket in by_label.values():
            for counter in _COUNTERS:
                totals[counter] += bucket[counter]
        return {
            **totals,
            "total_tokens": totals["prompt_tokens"] + totals["completion_tokens"],
            "by_call_type": by_label,
        }

    def summary_line(self) -> str:
        """One-line human summary for logs."""
        snap = self.snapshot()
        line = (
            f"{snap['calls']} LLM call(s), {snap['prompt_tokens']} input + "
            f"{snap['completion_tokens']} output tokens"
        )
        if snap["truncated_calls"]:
            line += f", {snap['truncated_calls']} truncated"
        if snap["failed_calls"]:
            line += f", {snap['failed_calls']} failed"
        return line
