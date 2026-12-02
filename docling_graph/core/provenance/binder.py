"""Bind provenance ledger entries to graph nodes after conversion (spec hook H9).

The binder walks the validated model tree along the same catalog paths the
dense contract used, computes each entity's canonical identity with the same
shared function the orchestrator recorded with, and resolves node IDs through
the same NodeIDRegistry instance the converter used — so binding can never
disagree with either side.

Resolution ladder (fail-empty, never fail-wrong):
    exact identity key -> unique same-path fuzzy containment -> unresolved.

Not imported from the package __init__ (and the dense catalog is imported
lazily) to keep ``docling_graph.core.provenance`` import-light: the dense
orchestrator imports that package at module load.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Collection, Iterator, Literal, get_args, get_origin

import networkx as nx
from pydantic import BaseModel

from .anchor_scan import locate_values
from .identity import (
    DEFAULT_MAX_ANCHORS,
    PROVENANCE_NODE_ATTR,
    _pages_for_chunks,
    _refs_for_chunks,
    canonical_id_text,
    compact_view,
    identity_key,
    merge_compact_views,
)
from .models import NodeProvenance, ProvenanceLedger, SourceAnchor

logger = logging.getLogger(__name__)

# Max char spans surfaced in a located node-attribute view (detailed mode);
# mirrors identity.py's cap for the compact_view path.
_VIEW_MAX_SPANS = 4
# Upper bound on a non-identity string field considered as a distinctive
# locator — long paraphrased prose rarely appears verbatim in one chunk.
_MAX_DISTINCTIVE_LEN = 300


def _is_free_text_field(annotation: Any) -> bool:
    """False for closed vocabularies (enums, literals): their values are labels, not locators."""
    if annotation is None:
        return True
    if get_origin(annotation) is Literal:
        return False
    if isinstance(annotation, type) and issubclass(annotation, Enum):
        return False
    return all(_is_free_text_field(arg) for arg in get_args(annotation))


def _distinctive_values(
    instance: BaseModel,
    id_fields: list[str],
    shared_values: Collection[tuple[type, str, str]] = (),
) -> list[str]:
    """Non-identity, short string field values worth locating verbatim (V1).

    Longest first: a fuller phrase is the more distinctive locator and, when it
    matches, pins the node to a single chunk. A value is only a locator for
    THIS node when no other instance of the same class carries it — a category
    or a status shared by several nodes would pin each of them to wherever the
    word first appears — and when its field is free text rather than an enum.
    anchor_scan's guards (min length, short-numeric skip, the
    ``_MAX_VERBATIM_CHUNKS`` cap) reject the remaining non-distinctive values,
    so this stays fail-empty.
    """
    out: list[str] = []
    model = type(instance)
    for field_name, field in model.model_fields.items():
        if field_name in id_fields or not _is_free_text_field(field.annotation):
            continue
        value = getattr(instance, field_name, None)
        if isinstance(value, Enum) or not isinstance(value, str):
            continue
        text = value.strip()
        if not 3 <= len(text) <= _MAX_DISTINCTIVE_LEN:
            continue
        if (model, field_name, text.casefold()) in shared_values:
            continue
        out.append(text)
    out.sort(key=len, reverse=True)
    return out


def _shared_string_values(models: list[BaseModel]) -> set[tuple[type, str, str]]:
    """(class, field, value) triples carried by more than one instance."""
    counts: dict[tuple[type, str, str], int] = {}
    seen: set[int] = set()
    stack: list[Any] = list(models)
    while stack:
        current = stack.pop()
        if isinstance(current, list | tuple):
            stack.extend(current)
            continue
        if not isinstance(current, BaseModel) or id(current) in seen:
            continue
        seen.add(id(current))
        for field_name in type(current).model_fields:
            value = getattr(current, field_name, None)
            if isinstance(value, str) and not isinstance(value, Enum):
                key = (type(current), field_name, value.strip().casefold())
                counts[key] = counts.get(key, 0) + 1
            elif isinstance(value, BaseModel | list | tuple):
                stack.append(value)
    return {key for key, count in counts.items() if count > 1}


def _locate_distinctive(
    instance: BaseModel,
    id_fields: list[str],
    chunk_texts: dict[int, str],
    valid_chunk_ids: set[int],
    shared_values: Collection[tuple[type, str, str]] = (),
    prefer_chunks: Collection[int] | None = None,
) -> list[tuple[int, tuple[int, int]]]:
    """First distinctive non-identity field that appears verbatim, else empty."""
    for candidate in _distinctive_values(instance, id_fields, shared_values):
        hits = [
            (c, s)
            for c, s in locate_values([candidate], chunk_texts, prefer_chunks)
            if c in valid_chunk_ids
        ]
        if hits:
            return hits
    return []


def _located_view(
    located: list[tuple[int, tuple[int, int]]],
    ledger: ProvenanceLedger,
    document_id: str,
    include_spans: bool,
) -> dict[str, Any]:
    """Verbatim compact view built directly from located anchors.

    Bypasses compact_view's scope:document short-circuit so a root/entry that is
    document-scoped but *also* pinned to a distinctive field still reports the
    precise chunk (V2).
    """
    chunk_ids = sorted({c for c, _ in located})
    shown = chunk_ids[:DEFAULT_MAX_ANCHORS]
    view: dict[str, Any] = {
        "document_id": document_id,
        "match": "verbatim",
        "chunks": shown,
        "pages": _pages_for_chunks(ledger, shown),
    }
    refs = _refs_for_chunks(ledger, shown)
    if refs:
        view["refs"] = refs
    if len(chunk_ids) > len(shown):
        view["chunks_omitted"] = len(chunk_ids) - len(shown)
    if include_spans:
        spans = [{"chunk": c, "start": s[0], "end": s[1]} for c, s in sorted(located)][
            :_VIEW_MAX_SPANS
        ]
        if spans:
            view["spans"] = spans
    return view


def _relative_path(parent_path: str, child_path: str) -> str:
    """Catalog path of child relative to parent (e.g. 'a[].b[]' under 'a[]' -> 'b[]')."""
    if not parent_path:
        return child_path
    if child_path.startswith(parent_path):
        return child_path[len(parent_path) :].lstrip(".")
    return child_path


def _instances_at(instance: BaseModel, relative_path: str) -> Iterator[BaseModel]:
    """Yield model instances reached from ``instance`` along a relative catalog path.

    Handles component hops: a child entity path may traverse embedded
    non-entity models (e.g. 'metadata.authors[]' from the root entity).
    """
    current: list[BaseModel] = [instance]
    for segment in relative_path.split("."):
        if not segment:
            continue
        is_list = segment.endswith("[]")
        field_name = segment[:-2] if is_list else segment
        next_level: list[BaseModel] = []
        for obj in current:
            value = getattr(obj, field_name, None)
            if value is None:
                continue
            if is_list:
                if isinstance(value, list):
                    next_level.extend(v for v in value if isinstance(v, BaseModel))
            elif isinstance(value, BaseModel):
                next_level.append(value)
        current = next_level
        if not current:
            return
    yield from current


def _fuzzy_same_path_lookup(
    path: str,
    ids: dict[str, Any],
    fuzzy_index: dict[str, list[tuple[str, NodeProvenance]]],
) -> NodeProvenance | None:
    """Unique canonical-containment match within the same catalog path, else None."""
    ref_text = canonical_id_text(ids)
    if not ref_text or len(ref_text) < 3:
        return None
    matches: list[NodeProvenance] = []
    for candidate_text, entry in fuzzy_index.get(path, []):
        if candidate_text and (ref_text in candidate_text or candidate_text in ref_text):
            matches.append(entry)
            if len(matches) > 1:
                return None
    return matches[0] if len(matches) == 1 else None


def bind_provenance(
    *,
    graph: nx.DiGraph,
    models: list[BaseModel],
    ledger: ProvenanceLedger,
    registry: Any,
    template: type[BaseModel],
    include_spans: bool = False,
) -> dict[str, int]:
    """Annotate graph nodes with compact provenance views; returns bind stats.

    Every entity node reached from the extracted models gets exactly one of:
    a resolved compact view, or ``{"status": "unresolved"}`` — never a wrong
    attribution and never silence.
    """
    from ..extractors.contracts.dense.catalog import build_node_catalog

    # include_references: nodes that exist only via reference fields (id-only
    # links filled by their parent) still live in the graph and must be walked
    # here, or they would end up with no provenance at all.
    catalog = build_node_catalog(template, include_references=True)
    spec_by_path = {s.path: s for s in catalog.nodes}
    children_by_parent: dict[str, list[Any]] = {}
    for spec in catalog.nodes:
        if spec.path:
            children_by_parent.setdefault(spec.parent_path, []).append(spec)

    fuzzy_index: dict[str, list[tuple[str, NodeProvenance]]] = {}
    for entry in ledger.nodes.values():
        text = canonical_id_text(entry.ids)
        if text:
            fuzzy_index.setdefault(entry.catalog_path, []).append((text, entry))

    # Verbatim location uses each node's FINAL identifier values against the
    # stored chunk text — this is the precise locator and is what makes the
    # skeleton-vs-fill id mismatch (issue: all-unresolved dense) a non-problem.
    chunk_texts = {cid: rec.text for cid, rec in ledger.chunks.items() if rec.text}

    stats = {
        "nodes_seen": 0,
        "bound_verbatim": 0,
        "bound_observed": 0,
        "bound_document": 0,
        "unresolved": 0,
    }
    added_verbatim = 0
    visited: set[int] = set()
    # A ledger without per-node skeleton entries (direct contract) falls back to
    # document scope when a node cannot be located; a node-level (dense) ledger
    # falls back to unresolved.
    document_fallback = not ledger.node_level
    document_id = ledger.document.document_id if ledger.document is not None else ""

    valid_chunk_ids = set(ledger.chunks)
    shared_values = _shared_string_values([m for m in models if isinstance(m, BaseModel)])

    def _emit_located(
        node_data: dict[str, Any],
        entry: NodeProvenance | None,
        key: str | None,
        path: str,
        spec: Any,
        ids: dict[str, Any],
        located: list[tuple[int, tuple[int, int]]],
    ) -> None:
        nonlocal added_verbatim
        if entry is None:
            # Direct contract (or unmatched dense node): synthesize an entry so
            # the ledger records the grounding too.
            entry = NodeProvenance(
                identity_key=key or f"{path}#located{len(ledger.nodes)}",
                catalog_path=path,
                node_type=spec.node_type,
                ids={str(k): str(v) for k, v in ids.items()},
            )
            ledger.nodes[entry.identity_key] = entry
        existing = {(a.chunk_id, a.span) for a in entry.anchors if a.kind == "verbatim"}
        for chunk_id, span in located:
            if (chunk_id, span) not in existing:
                entry.anchors.append(SourceAnchor(chunk_id=chunk_id, kind="verbatim", span=span))
                existing.add((chunk_id, span))
                added_verbatim += 1
        _assign(node_data, _located_view(located, ledger, document_id, include_spans))

    def _bind_instance(instance: BaseModel, path: str) -> None:
        spec = spec_by_path.get(path)
        if spec is None or spec.kind != "entity":
            return
        node_id = registry.get_node_id(instance)
        if node_id not in graph.nodes:
            return
        stats["nodes_seen"] += 1
        node_data = graph.nodes[node_id]
        ids = {
            f: getattr(instance, f, None)
            for f in spec.id_fields
            if getattr(instance, f, None) is not None
        }
        key = identity_key(path, ids, spec.id_fields)
        entry = ledger.nodes.get(key) if key else None
        if entry is None:
            entry = _fuzzy_same_path_lookup(path, ids, fuzzy_index)

        # A document-scoped entry (the root) is whole-document by design, but a
        # distinctive *non-identity* attribute (an insurer name, a paper title)
        # can still pin it to an exact chunk — try that before falling back to
        # document scope (V2). The locator's _MAX_VERBATIM_CHUNKS cap keeps a
        # common root id document-scoped.
        if entry is not None and "scope:document" in entry.notes:
            located = _locate_distinctive(
                instance, list(spec.id_fields), chunk_texts, valid_chunk_ids, shared_values
            )
            if located:
                _emit_located(node_data, entry, key, path, spec, ids, located)
                stats["bound_verbatim"] += 1
                return
            _assign(node_data, compact_view(entry, ledger, include_spans=include_spans))
            stats["bound_observed"] += 1
            return

        # Precise location: the node's real identifier appears verbatim, or —
        # when identity values are synthesized/absent (direct mode) — a
        # distinctive non-identity field pins the node instead (V1).
        # Chunks where the extraction saw this node: an identifier too common
        # to locate on its own is still exact inside them.
        seen_in = {a.chunk_id for a in entry.anchors} if entry is not None else None
        located = [
            (c, s)
            for c, s in locate_values([str(v) for v in ids.values()], chunk_texts, seen_in)
            if c in ledger.chunks
        ]
        if not located:
            located = _locate_distinctive(
                instance,
                list(spec.id_fields),
                chunk_texts,
                valid_chunk_ids,
                shared_values,
                seen_in,
            )
        if located:
            _emit_located(node_data, entry, key, path, spec, ids, located)
            stats["bound_verbatim"] += 1
            return

        if entry is not None:
            _assign(node_data, compact_view(entry, ledger, include_spans=include_spans))
            stats["bound_observed"] += 1
        elif document_fallback:
            if PROVENANCE_NODE_ATTR not in node_data:
                node_data[PROVENANCE_NODE_ATTR] = {
                    "document_id": document_id,
                    "scope": "document",
                }
                stats["bound_document"] += 1
        elif PROVENANCE_NODE_ATTR not in node_data:
            node_data[PROVENANCE_NODE_ATTR] = {"status": "unresolved"}
            stats["unresolved"] += 1

    def _assign(node_data: dict[str, Any], view: dict[str, Any]) -> None:
        existing = node_data.get(PROVENANCE_NODE_ATTR)
        if existing and existing.get("status") != "unresolved":
            view = merge_compact_views(existing, view) or view
        node_data[PROVENANCE_NODE_ATTR] = view

    def _visit(instance: BaseModel, path: str) -> None:
        if id(instance) in visited:
            return
        visited.add(id(instance))
        _bind_instance(instance, path)
        for child_spec in children_by_parent.get(path, []):
            relative = _relative_path(path, child_spec.path)
            for child in _instances_at(instance, relative):
                _visit(child, child_spec.path)

    for model in models:
        if isinstance(model, BaseModel):
            _visit(model, "")

    if added_verbatim:
        ledger.resolution = "span"
    resolved = stats["bound_verbatim"] + stats["bound_observed"] + stats["bound_document"]
    logger.info(
        "Provenance binding: %s/%s node(s) grounded "
        "(%s verbatim, %s observed, %s document, %s unresolved)",
        resolved,
        stats["nodes_seen"],
        stats["bound_verbatim"],
        stats["bound_observed"],
        stats["bound_document"],
        stats["unresolved"],
    )
    ledger.bind_stats = dict(stats)
    return stats
