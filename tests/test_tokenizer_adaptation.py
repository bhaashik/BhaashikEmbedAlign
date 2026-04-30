"""Tests for tokenizer adaptation planning."""

from bilingual_embeddings.lexicon import LexiconEntry, write_lexicon
from bilingual_embeddings.vocab.token_selection import (
    TokenSelectionConfig,
    read_token_candidates,
    select_tokens_from_files,
    write_token_candidates,
)
from bilingual_embeddings.vocab.tokenizer_extension import (
    TokenizerExtensionPlan,
    apply_extension_plan,
)
from bilingual_embeddings.anchors.vectors import VectorStore
from bilingual_embeddings.vocab.embedding_transplant import (
    TransplantConfig,
    initialize_added_embeddings,
)
import numpy as np


def test_select_tokens_from_corpus_and_lexicon_excludes_existing_vocab(tmp_path):
    corpus = tmp_path / "bho.txt"
    vocab = tmp_path / "existing.vocab"
    lexicon = tmp_path / "lexicon.tsv"
    corpus.write_text("हम घर जाई।\nघर घर किताब।\n", encoding="utf-8")
    vocab.write_text("हम\n", encoding="utf-8")
    write_lexicon(
        [
            LexiconEntry("नदी", "river", 0.9, "bho", "eng", "manual"),
            LexiconEntry("घर", "house", 0.8, "bho", "eng", "manual"),
        ],
        lexicon,
    )

    candidates = select_tokens_from_files(
        [corpus],
        TokenSelectionConfig(language="bho", min_frequency=2, max_tokens=10),
        existing_vocab_path=vocab,
        lexicon_paths=[lexicon],
    )

    assert [candidate.token for candidate in candidates] == ["घर", "नदी"]
    assert candidates[0].sources == ("corpus", "lexicon")
    assert candidates[1].frequency == 0


def test_token_candidates_roundtrip_jsonl(tmp_path):
    corpus = tmp_path / "mai.txt"
    output = tmp_path / "tokens.jsonl"
    corpus.write_text("किताब किताब घर\n", encoding="utf-8")

    candidates = select_tokens_from_files(
        [corpus],
        TokenSelectionConfig(language="mai", min_frequency=1),
    )
    write_token_candidates(candidates, output)
    loaded = read_token_candidates(output)

    assert [candidate.token for candidate in loaded] == ["किताब", "घर"]
    assert all(candidate.language == "mai" for candidate in loaded)


def test_apply_extension_plan_uses_minimal_tokenizer_protocol():
    class ToyTokenizer:
        def __init__(self):
            self.added = []

        def add_tokens(self, new_tokens):
            self.added.extend(new_tokens)
            return len(new_tokens)

    corpus_candidates = select_tokens_from_files(
        [],
        TokenSelectionConfig(language="hin", min_frequency=1),
    )
    assert corpus_candidates == []

    plan = TokenizerExtensionPlan(tokens=("घर", "किताब"), language="hin")
    tokenizer = ToyTokenizer()

    assert apply_extension_plan(tokenizer, plan) == 2
    assert tokenizer.added == ["घर", "किताब"]


def test_initialize_added_embeddings_strategy_order():
    existing = VectorStore(
        words=["घर", "house", "##किताब", "नदिया"],
        vectors=np.asarray(
            [
                [1.0, 0.0],
                [0.5, 0.5],
                [0.0, 1.0],
                [0.25, 0.75],
            ],
            dtype=np.float32,
        ),
    )
    candidates = ["घर", "किताब", "नदिय", "अज्ञात"]
    lexicon = [LexiconEntry("अज्ञात", "house", 1.0, "bho", "eng", "manual")]

    result = initialize_added_embeddings(
        candidates,
        existing,
        lexicon_entries=lexicon,
        config=TransplantConfig(min_neighbor_similarity=0.65),
    )

    assert result.tokens == tuple(candidates)
    assert [record.source for record in result.records] == [
        "exact",
        "exact",
        "neighbor",
        "lexicon",
    ]
    np.testing.assert_allclose(result.vectors[0], [1.0, 0.0])
    np.testing.assert_allclose(result.vectors[1], [0.0, 1.0])
    np.testing.assert_allclose(result.vectors[3], [0.5, 0.5])
