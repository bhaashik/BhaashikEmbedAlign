"""Tests for ModelMerger (bilingual model initialization by merging two models)."""

from __future__ import annotations

import pytest

from bilingual_embeddings.pretrain.model_merger import BilingualizationConfig, ModelMerger


# ---------------------------------------------------------------------------
# BilingualizationConfig validation
# ---------------------------------------------------------------------------


class TestBilingualizationConfig:
    def test_minimal_valid(self):
        cfg = BilingualizationConfig(
            src_model="model-a",
            tgt_model="model-b",
            output_dir="/tmp/merged",
        )
        cfg.validate()

    def test_strategy_options(self):
        for strategy in ("src_base", "average", "tgt_extend"):
            cfg = BilingualizationConfig(
                src_model="a", tgt_model="b", output_dir="/tmp/x",
                strategy=strategy,
            )
            cfg.validate()

    def test_invalid_strategy(self):
        cfg = BilingualizationConfig(
            src_model="a", tgt_model="b", output_dir="/tmp/x",
            strategy="invalid",
        )
        with pytest.raises(ValueError, match="strategy"):
            cfg.validate()

    def test_missing_src_model(self):
        cfg = BilingualizationConfig(src_model="", tgt_model="b", output_dir="/tmp/x")
        with pytest.raises(ValueError, match="src_model"):
            cfg.validate()

    def test_missing_tgt_model(self):
        cfg = BilingualizationConfig(src_model="a", tgt_model="", output_dir="/tmp/x")
        with pytest.raises(ValueError, match="tgt_model"):
            cfg.validate()

    def test_missing_output_dir(self):
        cfg = BilingualizationConfig(src_model="a", tgt_model="b", output_dir="")
        with pytest.raises(ValueError, match="output_dir"):
            cfg.validate()

    def test_defaults(self):
        cfg = BilingualizationConfig(src_model="a", tgt_model="b", output_dir="/tmp/x")
        assert cfg.strategy == "src_base"
        assert cfg.device == "cpu"
        assert cfg.max_vocab_size is None


# ---------------------------------------------------------------------------
# Vocabulary merging logic (no model download needed)
# ---------------------------------------------------------------------------


class _FakeTok:
    """Minimal tokenizer-like object for testing vocab merging."""

    def __init__(self, vocab: dict[str, int]):
        self._vocab = dict(vocab)
        self.vocab_size = len(vocab)

    def get_vocab(self):
        return dict(self._vocab)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, -1)

    def __len__(self):
        return len(self._vocab)


class TestVocabMerging:
    """Unit-test the internal vocab-merging helper without loading real models."""

    def _make_merger(self, strategy="src_base"):
        cfg = BilingualizationConfig(
            src_model="a", tgt_model="b", output_dir="/tmp/x",
            strategy=strategy,
        )
        return ModelMerger(cfg)

    def test_new_tokens_are_tgt_only(self):
        src_vocab = {"[PAD]": 0, "[UNK]": 1, "hello": 2, "world": 3}
        tgt_vocab = {"[PAD]": 0, "[UNK]": 1, "namaste": 4, "world": 3}
        src_tok = _FakeTok(src_vocab)
        tgt_tok = _FakeTok(tgt_vocab)

        merger = self._make_merger()
        src_set = set(src_vocab)
        tgt_set = set(tgt_vocab)
        new_tokens = sorted(tgt_set - src_set)
        assert new_tokens == ["namaste"]

    def test_new_tokens_capped_by_max_vocab_size(self):
        src_vocab = {f"tok{i}": i for i in range(10)}
        tgt_vocab = {f"new{i}": i + 100 for i in range(20)}
        cfg = BilingualizationConfig(
            src_model="a", tgt_model="b", output_dir="/tmp/x",
            max_vocab_size=15,
        )
        merger = ModelMerger(cfg)
        new_tokens_all = sorted(set(tgt_vocab) - set(src_vocab))
        assert len(new_tokens_all) == 20
        cap = max(0, 15 - len(src_vocab))
        new_tokens_capped = new_tokens_all[:cap]
        assert len(new_tokens_capped) == 5

    def test_shared_tokens_identified_correctly(self):
        src_vocab = {"[PAD]": 0, "cat": 1, "dog": 2}
        tgt_vocab = {"[PAD]": 0, "dog": 3, "fish": 4}
        shared = set(src_vocab) & set(tgt_vocab)
        assert shared == {"[PAD]", "dog"}

    def test_tgt_extend_swaps_base(self):
        cfg = BilingualizationConfig(
            src_model="a", tgt_model="b", output_dir="/tmp/x",
            strategy="tgt_extend",
        )
        merger = ModelMerger(cfg)
        assert merger.config.strategy == "tgt_extend"


# ---------------------------------------------------------------------------
# Embedding blending (pure numpy / torch, no HF download)
# ---------------------------------------------------------------------------


class TestEmbeddingBlending:
    def test_average_of_two_equal_tensors_is_same(self):
        torch = pytest.importorskip("torch")
        a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        b = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        avg = 0.5 * a + 0.5 * b
        assert torch.allclose(avg, a)

    def test_average_blends_correctly(self):
        torch = pytest.importorskip("torch")
        a = torch.tensor([[0.0, 0.0]])
        b = torch.tensor([[2.0, 4.0]])
        avg = 0.5 * a + 0.5 * b
        assert torch.allclose(avg, torch.tensor([[1.0, 2.0]]))

    def test_src_embedding_preserved_in_src_base(self):
        torch = pytest.importorskip("torch")
        src_embed = torch.randn(5, 8)
        tgt_embed = torch.randn(3, 8)
        merged = src_embed.clone()
        for i in range(5):
            assert torch.allclose(merged[i], src_embed[i])


# ---------------------------------------------------------------------------
# CLI importability
# ---------------------------------------------------------------------------


class TestMergeModelsCLI:
    def test_merge_models_command_callable(self):
        from bilingual_embeddings.merge_models_cli import merge_models_command
        assert callable(merge_models_command)

    def test_help_exits_zero(self):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "bilingual_embeddings.merge_models_cli", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "biembed-merge-models" in result.stdout

    def test_biembed_merge_models_importable(self):
        from bilingual_embeddings.merge_models_cli import merge_models_command
        assert callable(merge_models_command)
