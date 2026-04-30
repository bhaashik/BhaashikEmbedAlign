"""Tests for alignment utilities: pharaoh helpers, aligners, mappers."""

import json
import tempfile
import os

import numpy as np
import pytest

from bilingual_embeddings.alignment.word_aligner import (
    AwesomeAligner,
    pairs_to_pharaoh,
    pharaoh_to_pairs,
)
from bilingual_embeddings.alignment.aligners import (
    StatisticalAligner,
    NeuralAligner,
    HybridAligner,
)
from bilingual_embeddings.alignment.mapping import OrthogonalMapper, LinearMapper
from bilingual_embeddings.alignment import (
    ADVERSARIAL_AVAILABLE,
    DEDICATED_ALIGNMENT_AVAILABLE,
)
from bilingual_embeddings.alignment.supervision import lexical_alignment_loss
from bilingual_embeddings.pretrain.losses import LexicalAnchorPair


# ─────────────────────────────────────────────────────────────────────────────
# Pharaoh helpers
# ─────────────────────────────────────────────────────────────────────────────

class TestPharaohHelpers:
    def test_pairs_to_pharaoh_basic(self):
        assert pairs_to_pharaoh([(0, 0), (1, 2), (2, 1)]) == "0-0 1-2 2-1"

    def test_pairs_to_pharaoh_empty(self):
        assert pairs_to_pharaoh([]) == ""

    def test_pairs_to_pharaoh_single(self):
        assert pairs_to_pharaoh([(3, 5)]) == "3-5"

    def test_pharaoh_to_pairs_basic(self):
        assert pharaoh_to_pairs("0-0 1-2 2-1") == [(0, 0), (1, 2), (2, 1)]

    def test_pharaoh_to_pairs_empty(self):
        assert pharaoh_to_pairs("") == []

    def test_pharaoh_to_pairs_single(self):
        assert pharaoh_to_pairs("3-5") == [(3, 5)]

    def test_roundtrip(self):
        pairs = [(0, 0), (1, 2), (2, 1), (3, 3)]
        assert pharaoh_to_pairs(pairs_to_pharaoh(pairs)) == pairs

    def test_many_to_one(self):
        # source words 2 and 3 both align to target word 1
        pairs = [(2, 1), (3, 1)]
        s = pairs_to_pharaoh(pairs)
        assert pharaoh_to_pairs(s) == pairs

    def test_one_to_many(self):
        # source word 1 aligns to target words 0 and 2
        pairs = [(1, 0), (1, 2)]
        s = pairs_to_pharaoh(pairs)
        assert pharaoh_to_pairs(s) == pairs


# ─────────────────────────────────────────────────────────────────────────────
# AwesomeAligner (no model loaded — config only)
# ─────────────────────────────────────────────────────────────────────────────

class TestAwesomeAlignerConfig:
    def test_default_init(self):
        a = AwesomeAligner()
        assert a.method == "inter"
        assert a.align_layer == 8
        assert a.softmax_threshold == pytest.approx(0.001)
        assert a.device_str == "cpu"   # public str; internal tensor device is _device

    def test_custom_init(self):
        a = AwesomeAligner(device="cpu", method="argmax", align_layer=10,
                           softmax_threshold=0.01)
        assert a.method == "argmax"
        assert a.align_layer == 10
        assert a.softmax_threshold == pytest.approx(0.01)

    def test_save_load_roundtrip(self):
        a = AwesomeAligner(device="cpu", method="inter", align_layer=8,
                           softmax_threshold=0.001)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "aligner")
            a.save(p)

            cfg_path = p + ".json"
            assert os.path.exists(cfg_path)
            cfg = json.load(open(cfg_path))
            assert cfg["method"] == "inter"
            assert cfg["align_layer"] == 8

            a2 = AwesomeAligner(device="cpu")
            a2.load(p)
            assert a2.method == "inter"
            assert a2.align_layer == 8
            assert a2.softmax_threshold == pytest.approx(0.001)

    def test_save_preserves_model_name(self):
        model = "aneuraz/awesome-align-with-co"
        a = AwesomeAligner(model_name=model)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "aligner")
            a.save(p)
            cfg = json.load(open(p + ".json"))
            assert cfg["model_name"] == model

    def test_align_empty_returns_empty(self):
        """align() on empty input should return [] without loading the model."""
        a = AwesomeAligner(device="cpu")
        a._ensure_loaded = lambda: None
        result = a.align([], [])
        assert result == []


# ─────────────────────────────────────────────────────────────────────────────
# StatisticalAligner / NeuralAligner / HybridAligner
# ─────────────────────────────────────────────────────────────────────────────

PARALLEL_CORPUS = [
    (["the", "cat", "sat"], ["le", "chat", "s'est", "assis"]),
    (["she", "went", "home"], ["elle", "est", "rentrée"]),
    (["the", "sun", "rises"], ["le", "soleil", "se", "lève"]),
    (["he", "read", "the", "book"], ["il", "a", "lu", "le", "livre"]),
    (["they", "played", "outside"], ["ils", "ont", "joué", "dehors"]),
]


class TestStatisticalAligner:
    @pytest.fixture
    def trained_aligner(self):
        src_sents = [s for s, _ in PARALLEL_CORPUS]
        tgt_sents = [t for _, t in PARALLEL_CORPUS]
        a = StatisticalAligner({})
        a.train(src_sents, tgt_sents)
        return a

    def test_train_then_align(self, trained_aligner):
        pairs = trained_aligner.align(["the", "cat"], ["le", "chat"])
        assert isinstance(pairs, list)
        assert all(isinstance(p, tuple) and len(p) == 2 for p in pairs)

    def test_align_returns_valid_indices(self, trained_aligner):
        src = ["the", "sun", "rises"]
        tgt = ["le", "soleil", "se", "lève"]
        pairs = trained_aligner.align(src, tgt)
        for si, ti in pairs:
            assert 0 <= si < len(src)
            assert 0 <= ti < len(tgt)

    def test_align_empty_src(self, trained_aligner):
        result = trained_aligner.align([], ["le", "chat"])
        assert result == []

    def test_align_empty_tgt(self, trained_aligner):
        result = trained_aligner.align(["the", "cat"], [])
        assert result == []

    def test_align_multiple_pairs(self, trained_aligner):
        """Run align() on several pairs — StatisticalAligner has no align_batch."""
        results = [
            trained_aligner.align(src, tgt)
            for src, tgt in PARALLEL_CORPUS[:2]
        ]
        assert len(results) == 2
        assert all(isinstance(r, list) for r in results)


class TestNeuralAligner:
    def test_train_and_align(self):
        src_sents = [s for s, _ in PARALLEL_CORPUS]
        tgt_sents = [t for _, t in PARALLEL_CORPUS]
        a = NeuralAligner({})
        a.train(src_sents, tgt_sents)
        pairs = a.align(["the", "cat"], ["le", "chat"])
        assert isinstance(pairs, list)


class TestHybridAligner:
    def test_train_and_align(self):
        src_sents = [s for s, _ in PARALLEL_CORPUS]
        tgt_sents = [t for _, t in PARALLEL_CORPUS]
        a = HybridAligner({})
        a.train(src_sents, tgt_sents)
        pairs = a.align(["she", "went"], ["elle", "est"])
        assert isinstance(pairs, list)


# ─────────────────────────────────────────────────────────────────────────────
# OrthogonalMapper / LinearMapper
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def random_embedding_pair():
    np.random.seed(42)
    src = np.random.randn(20, 8).astype(np.float32)
    tgt = np.random.randn(20, 8).astype(np.float32)
    return src, tgt


class TestOrthogonalMapper:
    def test_learn_and_map_shape(self, random_embedding_pair):
        src, tgt = random_embedding_pair
        m = OrthogonalMapper({"dimension": 8})
        m.learn_mapping(src, tgt)
        mapped = m.map(src[:5])
        assert mapped.shape == (5, 8)

    def test_save_load_roundtrip(self, random_embedding_pair):
        src, tgt = random_embedding_pair
        m = OrthogonalMapper({"dimension": 8})
        m.learn_mapping(src, tgt)
        mapped_before = m.map(src[:3])

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "mapper")
            m.save(p)
            # load accepts path without .npz extension
            m2 = OrthogonalMapper({"dimension": 8})
            m2.load(p)

        mapped_after = m2.map(src[:3])
        np.testing.assert_allclose(mapped_before, mapped_after, atol=1e-5)

    def test_save_load_with_npz_extension(self, random_embedding_pair):
        src, tgt = random_embedding_pair
        m = OrthogonalMapper({"dimension": 8})
        m.learn_mapping(src, tgt)

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "mapper")
            m.save(p)
            # load also accepts explicit .npz path
            m2 = OrthogonalMapper({"dimension": 8})
            m2.load(p + ".npz")

        np.testing.assert_allclose(m.map(src[:2]), m2.map(src[:2]), atol=1e-5)

    def test_orthogonality_preserved(self, random_embedding_pair):
        """Procrustes mapping matrix should be approximately orthogonal (W^T W ≈ I)."""
        src, tgt = random_embedding_pair
        m = OrthogonalMapper({"dimension": 8})
        m.learn_mapping(src, tgt)
        W = m.mapping_matrix
        product = W.T @ W
        np.testing.assert_allclose(product, np.eye(8), atol=1e-4)


class TestLinearMapper:
    def test_learn_and_map_shape(self, random_embedding_pair):
        src, tgt = random_embedding_pair
        m = LinearMapper({"dimension": 8})
        m.learn_mapping(src, tgt)
        mapped = m.map(src[:4])
        assert mapped.shape == (4, 8)

    def test_save_load_roundtrip(self, random_embedding_pair):
        src, tgt = random_embedding_pair
        m = LinearMapper({"dimension": 8})
        m.learn_mapping(src, tgt)

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "linear_mapper")
            m.save(p)
            m2 = LinearMapper({"dimension": 8})
            m2.load(p)

        np.testing.assert_allclose(m.map(src[:3]), m2.map(src[:3]), atol=1e-5)


# ─────────────────────────────────────────────────────────────────────────────
# ADVERSARIAL_AVAILABLE flag
# ─────────────────────────────────────────────────────────────────────────────

class TestAdversarialFlag:
    def test_flag_is_bool(self):
        assert isinstance(ADVERSARIAL_AVAILABLE, bool)

    def test_adversarial_classes_when_available(self):
        from bilingual_embeddings.alignment import (
            AdversarialAligner,
            ProcrustesRefiner,
            CSLSMatcher,
            Discriminator,
        )
        if ADVERSARIAL_AVAILABLE:
            assert AdversarialAligner is not None
            assert ProcrustesRefiner is not None
            assert CSLSMatcher is not None
            assert Discriminator is not None
        else:
            assert AdversarialAligner is None


class TestDedicatedAlignmentExports:
    def test_flag_is_bool(self):
        assert isinstance(DEDICATED_ALIGNMENT_AVAILABLE, bool)

    def test_public_api_is_present(self):
        from bilingual_embeddings.alignment import (
            AlignmentLayer,
            AlignmentTrainer,
            AlignmentTrainerConfig,
            TransformerWordAligner,
            concentration_loss,
        )

        if DEDICATED_ALIGNMENT_AVAILABLE:
            assert AlignmentLayer is not None
            assert AlignmentTrainer is not None
            assert AlignmentTrainerConfig is not None
            assert TransformerWordAligner is not None
            assert callable(concentration_loss)
        else:
            assert AlignmentLayer is None


class TestLexicalAlignmentSupervision:
    def test_lexical_alignment_loss_rewards_anchor_probability_mass(self):
        torch = pytest.importorskip("torch")
        alpha = torch.tensor(
            [
                [
                    [0.8, 0.2, 0.0],
                    [0.1, 0.7, 0.2],
                ]
            ],
            dtype=torch.float32,
        )
        source_ids = torch.tensor([[10, 11, 0]])
        target_ids = torch.tensor([[20, 21]])
        pairs = [
            LexicalAnchorPair(10, 20, 1.0, "घर", "house"),
            LexicalAnchorPair(11, 21, 1.0, "किताब", "book"),
        ]

        loss = lexical_alignment_loss(
            alpha,
            source_ids,
            target_ids,
            pairs,
            source_padding_mask=torch.tensor([[False, False, True]]),
        )

        expected = (-torch.log(torch.tensor(0.8)) - torch.log(torch.tensor(0.7))) / 2
        assert float(loss) == pytest.approx(float(expected))

    def test_lexical_alignment_loss_returns_zero_without_batch_matches(self):
        torch = pytest.importorskip("torch")
        alpha = torch.full((1, 1, 2), 0.5)
        source_ids = torch.tensor([[10, 11]])
        target_ids = torch.tensor([[99]])
        pairs = [LexicalAnchorPair(10, 20, 1.0, "घर", "house")]

        loss = lexical_alignment_loss(alpha, source_ids, target_ids, pairs)

        assert float(loss) == pytest.approx(0.0)

    def test_alignment_trainer_config_validates_lexical_supervision(self):
        from bilingual_embeddings.alignment import AlignmentTrainerConfig

        cfg = AlignmentTrainerConfig(
            corpus_src="src.txt",
            corpus_tgt="tgt.txt",
            lexicon_path="lexicon.tsv",
            lexical_loss_weight=0.25,
        )
        cfg.validate()

    def test_alignment_trainer_config_rejects_weight_without_lexicon(self):
        from bilingual_embeddings.alignment import AlignmentTrainerConfig

        cfg = AlignmentTrainerConfig(
            corpus_src="src.txt",
            corpus_tgt="tgt.txt",
            lexical_loss_weight=0.25,
        )
        with pytest.raises(ValueError, match="lexicon_path"):
            cfg.validate()
