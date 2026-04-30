"""Tests for Indic corpus normalization."""

from bilingual_embeddings.indic.normalization import (
    IndicNormalizationConfig,
    language_summary,
    normalize_lines,
    normalize_parallel_pair,
    normalize_text,
)


def test_normalize_text_canonicalizes_language_alias_and_spacing():
    config = IndicNormalizationConfig(language="hi")
    assert config.language == "hin"
    text = "\ufeffयह\u200c  वाक्य  है ।अगला"
    assert normalize_text(text, config) == "यह वाक्य है। अगला"


def test_normalize_text_translates_common_punctuation_and_digits():
    text = "“मूल्य”— १२३…"
    assert normalize_text(text, "bho") == '"मूल्य"- 123...'


def test_normalize_text_can_preserve_devanagari_digits():
    config = IndicNormalizationConfig(language="bho", normalize_digits=False)
    assert normalize_text("१२३", config) == "१२३"


def test_normalize_lines_reports_stats_and_drops_empty_by_default():
    lines = ["  ई   किताब  बा ।\n", "\u200b\n", "ठीक\n"]
    normalized, stats = normalize_lines(lines, "bho")
    assert normalized == ["ई किताब बा।", "ठीक"]
    assert stats.as_dict() == {
        "total": 3,
        "changed": 2,
        "empty_input": 1,
        "empty_output": 1,
    }


def test_normalize_parallel_pair_uses_independent_language_configs():
    src, tgt = normalize_parallel_pair("हम  अइनी ।", "मैं  आया ।", "bho", "hin")
    assert src == "हम अइनी।"
    assert tgt == "मैं आया।"


def test_language_summary_uses_iso_639_3_profile():
    summary = language_summary("ne")
    assert summary["code"] == "npi"
    assert summary["script"] == "Devanagari"
    assert summary["low_resource"] is True
