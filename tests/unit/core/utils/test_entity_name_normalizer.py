"""Unit tests for entity name normalizer."""

import pytest

from docling_graph.core.utils.entity_name_normalizer import (
    canonicalize_identity_for_dedup,
    normalize_entity_name,
)


def test_john_doe():
    assert normalize_entity_name("John Doe") == "JOHN_DOE"


def test_the_company():
    assert normalize_entity_name("The Company") == "COMPANY"
    assert normalize_entity_name("the company") == "COMPANY"


def test_sarah_chen_whitespace():
    assert normalize_entity_name("  Sarah  Chen  ") == "SARAH_CHEN"


def test_empty_string():
    assert normalize_entity_name("") == ""


def test_whitespace_only():
    assert normalize_entity_name("   ") == ""


def test_single_word():
    assert normalize_entity_name("OpenAI") == "OPENAI"
    assert normalize_entity_name("  Apple  ") == "APPLE"


def test_prefix_a_an():
    assert normalize_entity_name("A Person") == "PERSON"
    assert normalize_entity_name("An Event") == "EVENT"


def test_possessive():
    assert normalize_entity_name("John's") == "JOHN"
    assert normalize_entity_name("Company's Products") == "COMPANY_PRODUCTS"


def test_case_insensitive():
    assert normalize_entity_name("john doe") == "JOHN_DOE"
    assert normalize_entity_name("JOHN DOE") == "JOHN_DOE"


def test_none_input():
    assert normalize_entity_name(None) == ""


def test_the_strips_to_empty():
    # "The " with trailing space strips to empty; single word "The" stays THE
    assert normalize_entity_name("The ") == ""
    assert normalize_entity_name("The  ") == ""


def test_non_string_input_returns_empty():
    """Non-string input (e.g. int) returns empty string."""
    assert normalize_entity_name(123) == ""
    assert normalize_entity_name(0) == ""


def test_single_word_article_returns_empty():
    """Single-word articles 'The', 'A', 'An' (and lowercase) normalize to empty."""
    assert normalize_entity_name("The") == ""
    assert normalize_entity_name("the") == ""
    assert normalize_entity_name("A") == ""
    assert normalize_entity_name("a") == ""
    assert normalize_entity_name("An") == ""
    assert normalize_entity_name("an") == ""


def test_unicode_possessive_right_single_quote():
    """Unicode right single quote (\\u2019) possessive is stripped like ASCII apostrophe."""
    # \u2019 is the Unicode right single quotation mark (e.g. from smart quotes)
    assert normalize_entity_name("Company\u2019s") == "COMPANY"
    assert normalize_entity_name("John\u2019s Report") == "JOHN_REPORT"


def test_prefix_strip_then_multiple_words():
    """Prefix strip (trimmed[len(prefix):].strip() and break) then multiple words normalized."""
    assert normalize_entity_name("A New Hope") == "NEW_HOPE"
    assert normalize_entity_name("The Alpha Beta") == "ALPHA_BETA"


def test_unicode_possessive_word_appended():
    """Unicode possessive branch (word[-2:] == \\u2019s) strips suffix then words.append(word) (line 40)."""
    assert normalize_entity_name("Test\u2019s") == "TEST"


def test_canonicalize_identity_for_dedup_name_fields():
    """name/title/nom use normalize_entity_name."""
    assert canonicalize_identity_for_dedup("name", "John Doe") == "JOHN_DOE"
    assert canonicalize_identity_for_dedup("title", "The Company") == "COMPANY"
    assert canonicalize_identity_for_dedup("nom", "  Alpha  ") == "ALPHA"


def test_canonicalize_identity_for_dedup_identifier_collapse():
    """Identifier-style id fields collapse run_1/run1/Run-1 to same canonical form."""
    assert canonicalize_identity_for_dedup("run_id", "run_1") == "run1"
    assert canonicalize_identity_for_dedup("run_id", "run1") == "run1"
    assert canonicalize_identity_for_dedup("run_id", "Run-1") == "run1"
    assert canonicalize_identity_for_dedup("batch_id", "batch1") == "batch1"
    assert canonicalize_identity_for_dedup("batch_id", "batch_1") == "batch1"
    assert canonicalize_identity_for_dedup("dataset_id", "dataset1") == "dataset1"
    assert canonicalize_identity_for_dedup("dataset_id", "dataset_1") == "dataset1"


def test_canonicalize_identity_for_dedup_none_empty():
    """None and empty return empty string."""
    assert canonicalize_identity_for_dedup("run_id", None) == ""
    assert canonicalize_identity_for_dedup("name", "") == ""
    assert canonicalize_identity_for_dedup("batch_id", "  ") == ""


class TestAccentAndSeparatorFolding:
    """P4: accent marks and _/- separators must not split dedup keys."""

    def test_accent_variants_fold(self):
        assert (
            normalize_entity_name("PROPRIÉTAIRE NON OCCUPANT")
            == normalize_entity_name("PROPRIETAIRE_NON_OCCUPANT")
            == "PROPRIETAIRE_NON_OCCUPANT"
        )
        assert normalize_entity_name("Événements climatiques") == normalize_entity_name(
            "EVENEMENTS CLIMATIQUES"
        )

    def test_hyphen_and_underscore_are_separators(self):
        assert normalize_entity_name("Jean-Pierre Dupont") == "JEAN_PIERRE_DUPONT"
        assert normalize_entity_name("vol-sans-effraction") == normalize_entity_name(
            "vol sans effraction"
        )

    def test_distinct_words_stay_distinct(self):
        assert normalize_entity_name("CONFORT") != normalize_entity_name("CONFORT PLUS")


def test_canonicalize_identity_for_dedup_keeps_non_latin_letters():
    """Non-Latin identifiers keep their letters instead of collapsing to ""."""
    assert canonicalize_identity_for_dedup("city_code", "北京") == "北京"
    assert canonicalize_identity_for_dedup("city_code", "上海") == "上海"
    assert canonicalize_identity_for_dedup("full_name", "Иван-Петров") == "иванпетров"
    assert canonicalize_identity_for_dedup("label", "Αθήνα") == "αθηνα"
    assert canonicalize_identity_for_dedup("ref", "Ølsen_1") == "ølsen1"


# Pairs that differ only by a script-specific mark (kana voicing mark,
# Devanagari vowel sign, Thai tone mark, Arabic harakat). The mark is part
# of the letter.
_MARK_DISTINCT_PAIRS = [
    ("ガス", "カス"),
    ("किताब", "कताब"),
    ("ไก่", "ไก"),
    ("مَلِك", "مَلَك"),
]


@pytest.mark.parametrize(("a", "b"), _MARK_DISTINCT_PAIRS)
def test_script_specific_marks_stay_distinct_in_names(a, b):
    assert normalize_entity_name(a) != normalize_entity_name(b)


@pytest.mark.parametrize(("a", "b"), _MARK_DISTINCT_PAIRS)
def test_script_specific_marks_stay_distinct_in_identifiers(a, b):
    assert canonicalize_identity_for_dedup("code", a) != canonicalize_identity_for_dedup("code", b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Électroménager", "electromenager"),
        ("Run-1", "run_1"),
        ("Αθήνα", "αθηνα"),
        ("\uff21\uff22\uff23\uff11", "abc1"),
        ("Straße", "strasse"),
    ],
)
def test_identifier_folding_still_matches(a, b):
    assert canonicalize_identity_for_dedup("code", a) == canonicalize_identity_for_dedup("code", b)


# ---------------------------------------------------------------------------
# Digit groups stay delimited; word-edge punctuation does not matter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [("1.5", "15"), ("1.10", "11.0"), ("2024-001", "2024001"), ("v1.2", "v12"), ("3/4", "34")],
)
def test_distinct_numbers_do_not_collide_in_identifiers(a, b):
    assert canonicalize_identity_for_dedup("code", a) != canonicalize_identity_for_dedup("code", b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("INV-2024-001", "inv 2024/001"),
        ("INV-2024-001", "INV_2024_001"),
        ("1.5", "1,5"),
        ("Run-1", "run_1"),
        ("FIG. 4", "Fig 4"),
        ("A.B.", "ab"),
    ],
)
def test_separator_choice_still_does_not_matter_in_identifiers(a, b):
    assert canonicalize_identity_for_dedup("code", a) == canonicalize_identity_for_dedup("code", b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("ACME Inc.", "ACME Inc"),
        ("Smith, John", "Smith John"),
        ('"Acme" (Lyon)', "Acme Lyon"),
    ],
)
def test_word_edge_punctuation_is_ignored_in_names(a, b):
    assert normalize_entity_name(a) == normalize_entity_name(b)
    assert normalize_entity_name(a)


def test_punctuation_only_name_normalizes_to_empty():
    assert normalize_entity_name("...") == ""


def test_canonicalize_identity_for_dedup_keeps_symbol_and_emoji_values_distinct():
    rocket = canonicalize_identity_for_dedup("code", "🚀")
    globe = canonicalize_identity_for_dedup("code", "🌍")
    assert rocket
    assert globe
    assert rocket != globe
    assert canonicalize_identity_for_dedup("code", "★") != canonicalize_identity_for_dedup(
        "code", "☆"
    )
    assert canonicalize_identity_for_dedup("code", "  🚀  ") == rocket


def test_canonicalize_identity_for_dedup_keeps_vs16_emoji_distinct():
    sun = canonicalize_identity_for_dedup("code", "☀️")
    heart = canonicalize_identity_for_dedup("code", "❤️")
    assert sun
    assert heart
    assert sun != heart


def test_canonicalize_identity_for_dedup_blank_values_stay_empty():
    assert canonicalize_identity_for_dedup("code", None) == ""
    assert canonicalize_identity_for_dedup("code", "") == ""
    assert canonicalize_identity_for_dedup("code", "   ") == ""
