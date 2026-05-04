"""Tests for seed lexicon extraction and TSV handling."""

from bilingual_embeddings.lexicon import (
    ExtractionConfig,
    LexiconEntry,
    extract_from_parallel,
    filter_lexicon,
    lexicon_stats,
    merge_lexicons,
    normalized_edit_similarity,
    read_lexicon,
    score_lexicon_entries,
    write_lexicon,
)


def test_extract_from_parallel_uses_iso_codes_and_normalization():
    src = ["हम घर जाई ।", "हम किताब पढ़ी ।"]
    tgt = ["मैं घर जाऊँगा ।", "मैं किताब पढ़ूँगा ।"]
    entries = extract_from_parallel(
        src,
        tgt,
        ExtractionConfig(src_lang="bho", tgt_lang="hi", min_score=0.5),
    )

    assert entries
    assert entries[0].src_lang == "bho"
    assert entries[0].tgt_lang == "hin"
    assert ("घर", "घर") in {(entry.src_word, entry.tgt_word) for entry in entries}


def test_lexicon_tsv_roundtrip(tmp_path):
    path = tmp_path / "lexicon.tsv"
    entries = [
        LexiconEntry("घर", "house", 0.9, "hi", "eng", "manual", {"rank": 1}),
        LexiconEntry("किताब", "book", 0.8, "hin", "en", "manual"),
    ]

    write_lexicon(entries, path)
    loaded = read_lexicon(path)

    assert [entry.src_word for entry in loaded] == ["घर", "किताब"]
    assert loaded[0].src_lang == "hin"
    assert loaded[0].tgt_lang == "eng"
    assert loaded[0].metadata == {"rank": 1}


def test_merge_lexicons_keeps_max_score_and_combines_sources():
    entries = [
        LexiconEntry("घर", "house", 0.6, "hin", "eng", "mined"),
        LexiconEntry("घर", "house", 0.9, "hi", "en", "dict"),
    ]

    merged = merge_lexicons(entries)

    assert len(merged) == 1
    assert merged[0].score == 0.9
    assert merged[0].source == "dict+mined"
    assert merged[0].metadata["merged"] is True


def test_filter_and_stats():
    entries = [
        LexiconEntry("घर", "house", 0.9, "hin", "eng", "manual"),
        LexiconEntry("घर", "home", 0.4, "hin", "eng", "manual"),
        LexiconEntry("किताब", "book", 0.8, "hin", "eng", "manual"),
    ]

    filtered = filter_lexicon(entries, min_score=0.5)
    stats = lexicon_stats(filtered)

    assert [entry.tgt_word for entry in filtered] == ["house", "book"]
    assert stats["entries"] == 2
    assert stats["source_vocabulary"] == 2
    assert stats["language_pairs"] == {"hin-eng": 2}


def test_score_lexicon_entries_adds_edit_similarity_metadata():
    entries = [
        LexiconEntry("घर", "घर", 0.5, "hin", "hin", "parallel"),
        LexiconEntry("घर", "book", 0.5, "hin", "eng", "parallel"),
    ]

    scored = score_lexicon_entries(entries, frequency_weight=0.5, edit_weight=0.5)

    assert normalized_edit_similarity("घर", "घर") == 1.0
    assert scored[0].src_word == "घर"
    assert scored[0].tgt_word == "घर"
    assert scored[0].score > scored[1].score
    assert scored[0].metadata["previous_score"] == 0.5
    assert scored[0].source == "scored"
