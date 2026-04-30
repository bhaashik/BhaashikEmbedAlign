"""Tests for ISO 639-3 Indic language profile registry."""

import pytest

from bilingual_embeddings.indic import (
    BRIDGE_LANGUAGE,
    LOW_RESOURCE_INDIC_LANGUAGES,
    SUPPORTED_INDIC_LANGUAGES,
    all_aliases,
    canonical_code,
    get_profile,
    is_low_resource_indic,
    iter_profiles,
)


def test_low_resource_targets_use_iso_639_3_codes():
    assert LOW_RESOURCE_INDIC_LANGUAGES == ("awa", "bho", "bra", "mag", "mai", "mwr", "npi")
    assert all(len(code) == 3 for code in LOW_RESOURCE_INDIC_LANGUAGES)


def test_bridge_language_is_hindi_iso_639_3():
    assert BRIDGE_LANGUAGE == "hin"
    assert get_profile("hin").name == "Hindi"
    assert get_profile("hi").code == "hin"


@pytest.mark.parametrize(
    ("alias", "expected"),
    [
        ("hi", "hin"),
        ("hindi", "hin"),
        ("ne", "npi"),
        ("nep", "npi"),
        ("nepali", "npi"),
        ("bhojpuri", "bho"),
        ("braj-bhasha", "bra"),
        ("english", "eng"),
        ("bn", "ben"),
        ("or", "ory"),
    ],
)
def test_aliases_canonicalize_to_iso_639_3(alias, expected):
    assert canonical_code(alias) == expected


def test_low_resource_flags_are_explicit():
    assert is_low_resource_indic("bho")
    assert is_low_resource_indic("npi")
    assert not is_low_resource_indic("hin")
    assert not is_low_resource_indic("eng")


def test_profile_aliases_include_canonical_code_once():
    aliases = all_aliases("hi")
    assert aliases[0] == "hin"
    assert aliases.count("hin") == 1
    assert "hi" in aliases


def test_iter_profiles_are_sorted_and_supported():
    codes = [profile.code for profile in iter_profiles()]
    assert codes == sorted(codes)
    assert tuple(codes) == SUPPORTED_INDIC_LANGUAGES


def test_unknown_language_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown language"):
        canonical_code("not-a-language")
