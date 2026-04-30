"""Tests for lexical pretraining loss utilities."""

import pytest

from bilingual_embeddings.lexicon import LexiconEntry
from bilingual_embeddings.pretrain.losses import build_lexical_anchor_pairs, lexical_anchor_loss


class ToyTokenizer:
    unk_token_id = 0

    def __init__(self):
        self.vocab = {
            "[UNK]": 0,
            "घर": 1,
            "house": 2,
            "##किताब": 3,
            "book": 4,
        }

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)


def test_build_lexical_anchor_pairs_filters_unknowns_and_uses_wordpiece_fallback():
    entries = [
        LexiconEntry("घर", "house", 0.9, "hin", "eng", "seed"),
        LexiconEntry("किताब", "book", 0.8, "hi", "en", "seed"),
        LexiconEntry("अज्ञात", "missing", 0.7, "hin", "eng", "seed"),
    ]

    pairs = build_lexical_anchor_pairs(entries, ToyTokenizer(), src_lang="hi", tgt_lang="eng")

    assert [(pair.src_token_id, pair.tgt_token_id, pair.score) for pair in pairs] == [
        (1, 2, 0.9),
        (3, 4, 0.8),
    ]


def test_lexical_anchor_loss_cosine_zero_for_identical_vectors():
    torch = pytest.importorskip("torch")
    entries = [LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed")]
    pairs = build_lexical_anchor_pairs(entries, ToyTokenizer())
    embeddings = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=torch.float32,
    )

    loss = lexical_anchor_loss(embeddings, pairs, loss_type="cosine")

    assert float(loss) == pytest.approx(0.0)


def test_lexical_anchor_loss_mse_matches_expected_value():
    torch = pytest.importorskip("torch")
    entries = [LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed")]
    pairs = build_lexical_anchor_pairs(entries, ToyTokenizer())
    embeddings = torch.tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ],
        dtype=torch.float32,
    )

    loss = lexical_anchor_loss(embeddings, pairs, loss_type="mse")

    assert float(loss) == pytest.approx(0.5)


def test_lexical_anchor_loss_empty_pairs_returns_zero():
    torch = pytest.importorskip("torch")
    embeddings = torch.zeros((3, 2), dtype=torch.float32)

    loss = lexical_anchor_loss(embeddings, [])

    assert float(loss) == pytest.approx(0.0)
