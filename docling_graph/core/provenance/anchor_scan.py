"""Deterministic verbatim locator — the precise node-to-source mechanism.

Given an identifier string and the chunk texts, finds the exact chunk(s) and
character span(s) where it literally appears — pure string search, never an LLM.

This is what turns a vague batch-level ``observed`` set into an exact
chunk/page. The binder drives it with each graph node's *final* identifier
values (post-fill/post-validation), which is essential: the dense skeleton may
capture a generic placeholder (e.g. "SlurryComponent") while the real value the
node ends up with ("LiFePO4") is what actually appears in the document.

Guards (fail-empty, never fail-wrong):
- values shorter than 3 characters, or short purely-numeric values, are skipped;
- a value only matches as a whole term: "KX-100" is not found inside "KX-1007";
- an identifier matching more than ``_MAX_VERBATIM_CHUNKS`` chunks is treated as
  a non-distinctive common term and skipped, so it never re-smears the node —
  unless the caller knows which chunks concern the node, in which case its
  occurrences in those chunks are kept;
- a composite identity is located where all of its parts appear together;
- one location per matching chunk (first occurrence in that chunk); spans are
  offsets into the stored chunk text.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Collection, Mapping
from xml.sax.saxutils import escape as _xml_escape

from .models import ProvenanceLedger, SourceAnchor

logger = logging.getLogger(__name__)

_MIN_TEXT_LEN = 3
_MIN_DIGIT_ONLY_LEN = 4
# An identifier literally appearing in more chunks than this is not a
# distinctive locator (e.g. a common term); skip it rather than re-smear.
_MAX_VERBATIM_CHUNKS = 6


# A value that starts or ends with a letter or digit must not continue into
# another one in the text: "KX-100" is not located inside "KX-1007", nor "Ann"
# inside "Annex". Scripts written without word separators are left alone.
_WORD_CHAR = "0-9A-Za-z\u00c0-\u024f"
_WORD_EDGE = re.compile(f"[{_WORD_CHAR}]")


@lru_cache(maxsize=4096)
def _needle_pattern(needle: str) -> re.Pattern[str] | None:
    """Case-insensitive pattern for ``needle`` as a whole term.

    Runs of whitespace in the value match any run of whitespace in the text, so
    a name broken over a line or padded inside a table cell is still found.
    """
    tokens = needle.split()
    if not tokens:
        return None
    body = r"\s+".join(re.escape(token) for token in tokens)
    before = f"(?<![{_WORD_CHAR}])" if _WORD_EDGE.match(tokens[0][0]) else ""
    after = f"(?![{_WORD_CHAR}])" if _WORD_EDGE.match(tokens[-1][-1]) else ""
    return re.compile(f"{before}{body}{after}", re.IGNORECASE)


def _first_occurrence(needle: str, haystack: str) -> tuple[int, int] | None:
    """Span of the first whole-term occurrence of needle in haystack, or None."""
    pattern = _needle_pattern(needle)
    match = pattern.search(haystack) if pattern is not None else None
    return (match.start(), match.end()) if match else None


def locate_identifier(
    value: str,
    chunk_texts: Mapping[int, str],
    prefer_chunks: Collection[int] | None = None,
) -> list[tuple[int, tuple[int, int]]]:
    """Return [(chunk_id, span)] where a distinctive identifier appears verbatim.

    Empty when the value is non-distinctive (too short/numeric), absent, or so
    common it exceeds the chunk cap.

    ``prefer_chunks`` are chunks already known to concern the node (where the
    extraction saw it). A value found in too many chunks to be a locator on its
    own — a section title repeated in every chunk's heading trail, say — is
    still exact inside those chunks, so its occurrences there are kept instead
    of giving up.

    When chunk text is DocLang, XML special characters are entity-escaped
    (``R&D`` -> ``R&amp;D``), so a value containing ``& < > " '`` is retried in
    its escaped form. Any returned span points at the occurrence in the stored
    chunk text, keeping the ledger's spans consistent with its ``text``.
    """
    value = (value or "").strip()
    if len(value) < _MIN_TEXT_LEN:
        return []
    if value.isdigit() and len(value) < _MIN_DIGIT_ONLY_LEN:
        return []
    matches = _scan(value, chunk_texts, prefer_chunks)
    if matches:
        return matches
    # Retry escaped form only when the value actually has escapable characters.
    escaped = _xml_escape(value)
    if escaped != value and len(escaped) >= _MIN_TEXT_LEN:
        return _scan(escaped, chunk_texts, prefer_chunks)
    return matches


def _scan(
    needle: str,
    chunk_texts: Mapping[int, str],
    prefer_chunks: Collection[int] | None = None,
) -> list[tuple[int, tuple[int, int]]]:
    """Locate one needle across chunks with the distinctiveness cap applied."""
    pattern = _needle_pattern(needle)
    if pattern is None:
        return []
    probe = needle.split()[0].casefold()
    matches: list[tuple[int, tuple[int, int]]] = []
    for chunk_id, chunk_text in chunk_texts.items():
        if not chunk_text or probe not in chunk_text.casefold():
            continue
        found = pattern.search(chunk_text)
        if found is not None:
            matches.append((chunk_id, (found.start(), found.end())))
    if len(matches) <= _MAX_VERBATIM_CHUNKS:
        return matches
    if prefer_chunks:
        preferred = [hit for hit in matches if hit[0] in prefer_chunks]
        if 0 < len(preferred) <= _MAX_VERBATIM_CHUNKS:
            return preferred
    return []  # non-distinctive; do not re-smear


def locate_values(
    values: list[str],
    chunk_texts: Mapping[int, str],
    prefer_chunks: Collection[int] | None = None,
) -> list[tuple[int, tuple[int, int]]]:
    """Verbatim locations of a node's identifier values.

    When several identifier values are located and some chunk holds all of
    them, only those chunks are returned: a composite identity (a name plus a
    date) is where its parts meet, not everywhere either part is mentioned.
    Otherwise the locations of every value are returned together.
    """
    per_value = [
        hits for value in values if (hits := locate_identifier(value, chunk_texts, prefer_chunks))
    ]
    if len(per_value) > 1:
        shared = set.intersection(*({chunk_id for chunk_id, _ in hits} for hits in per_value))
        if shared:
            per_value = [[hit for hit in hits if hit[0] in shared] for hits in per_value]
    seen: set[tuple[int, tuple[int, int]]] = set()
    out: list[tuple[int, tuple[int, int]]] = []
    for hits in per_value:
        for hit in hits:
            if hit not in seen:
                seen.add(hit)
                out.append(hit)
    return out


def refine_ledger_spans(ledger: ProvenanceLedger, chunk_texts: Mapping[int, str]) -> int:
    """Add verbatim anchors to every non-synthetic ledger entry from its ids.

    Kept for completeness / direct ledger post-processing; the binder is the
    primary caller of :func:`locate_values` because it has the final model ids.
    Returns the number of verbatim anchors added.
    """
    added = 0
    for entry in ledger.nodes.values():
        if entry.synthetic or "scope:document" in entry.notes:
            continue
        existing = {(a.chunk_id, a.span) for a in entry.anchors if a.kind == "verbatim"}
        for chunk_id, span in locate_values(list(entry.ids.values()), chunk_texts):
            if chunk_id not in ledger.chunks or (chunk_id, span) in existing:
                continue
            entry.anchors.append(SourceAnchor(chunk_id=chunk_id, kind="verbatim", span=span))
            existing.add((chunk_id, span))
            added += 1
    if added:
        ledger.resolution = "span"
        logger.info("Provenance anchor scan: %s verbatim anchor(s) resolved", added)
    return added
