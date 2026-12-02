"""Chunks that split a DocLang table mid-row are made self-contained."""

from __future__ import annotations

from docling_graph.core.utils.doclang_format import repair_doclang_table_splits

HEAD = "Catalogue\nAcme Tools\n"
HEADER = "<ched/>SKU<ched/>Product<ched/>Price<nl/>"


def test_partial_row_moves_to_the_continuation_with_the_header() -> None:
    chunks = [
        f"{HEAD}<table>{HEADER}<fcel/>KX-1<fcel/>Small hammer<fcel/>9.50<nl/><fcel/>KX-2<fcel/>Sealed",
        f"{HEAD}spindle<fcel/>41.45<nl/><fcel/>KX-3<fcel/>Saw<fcel/>30.00<nl/></table>",
    ]

    changed = repair_doclang_table_splits(chunks)

    assert changed == [0, 1]
    assert (
        chunks[0] == f"{HEAD}<table>{HEADER}<fcel/>KX-1<fcel/>Small hammer<fcel/>9.50<nl/></table>"
    )
    assert chunks[1] == (
        f"{HEAD}<table>{HEADER}<fcel/>KX-2<fcel/>Sealed spindle<fcel/>41.45<nl/>"
        "<fcel/>KX-3<fcel/>Saw<fcel/>30.00<nl/></table>"
    )
    for chunk in chunks:
        assert chunk.count("<table>") == chunk.count("</table>") == 1


def test_cut_at_a_row_boundary_only_repeats_the_header() -> None:
    chunks = [
        f"{HEAD}<table>{HEADER}<fcel/>KX-1<fcel/>Hammer<fcel/>9.50<nl/>",
        f"{HEAD}<fcel/>KX-2<fcel/>Saw<fcel/>30.00<nl/></table>",
    ]

    repair_doclang_table_splits(chunks)

    assert chunks[0].endswith("<nl/></table>")
    assert chunks[1] == f"{HEAD}<table>{HEADER}<fcel/>KX-2<fcel/>Saw<fcel/>30.00<nl/></table>"


def test_a_table_spanning_three_chunks_is_repaired_twice() -> None:
    chunks = [
        f"{HEAD}<table>{HEADER}<fcel/>A<fcel/>one<fcel/>1<nl/><fcel/>B<fcel/>tw",
        f"{HEAD}o<fcel/>2<nl/><fcel/>C<fcel/>thr",
        f"{HEAD}ee<fcel/>3<nl/></table>\n<text>After the table.</text>",
    ]

    repair_doclang_table_splits(chunks)

    assert all(chunk.count("<table>") == chunk.count("</table>") for chunk in chunks)
    assert all(HEADER in chunk for chunk in chunks)
    assert "<fcel/>C<fcel/>thr ee<fcel/>3<nl/>" in chunks[2]
    assert chunks[2].endswith("<text>After the table.</text>")


def test_complete_tables_and_plain_text_are_left_alone() -> None:
    chunks = [
        f"{HEAD}<table>{HEADER}<fcel/>A<fcel/>one<fcel/>1<nl/></table>",
        f"{HEAD}<text>Prose only.</text>",
        "Other\n<table><ched/>X<nl/><fcel/>1<nl/></table>",
    ]
    before = list(chunks)

    assert repair_doclang_table_splits(chunks) == []
    assert chunks == before


def test_headerless_table_is_still_closed_and_reopened() -> None:
    chunks = [
        f"{HEAD}<table><fcel/>A<fcel/>1<nl/><fcel/>B<fcel/>2",
        f"{HEAD}2<nl/></table>",
    ]

    repair_doclang_table_splits(chunks)

    assert chunks[0] == f"{HEAD}<table><fcel/>A<fcel/>1<nl/></table>"
    assert chunks[1] == f"{HEAD}<table><fcel/>B<fcel/>2 2<nl/></table>"
