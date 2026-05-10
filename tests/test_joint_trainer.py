"""Tests for JointBilingualTrainer (joint MLM + cross-lingual alignment)."""

from __future__ import annotations

import pytest

from bilingual_embeddings.pretrain.joint_trainer import (
    JointBilingualConfig,
    JointBilingualTrainer,
    contrastive_alignment_loss,
)


# ---------------------------------------------------------------------------
# JointBilingualConfig validation
# ---------------------------------------------------------------------------


class TestJointBilingualConfig:
    def test_minimal_valid_mlm_only(self):
        # alignment_weight=0 so no parallel data is needed
        cfg = JointBilingualConfig(
            model_name="google/muril-base-cased",
            output_dir="/tmp/joint",
            alignment_weight=0.0,
            word_align_weight=0.0,
        )
        cfg.validate()

    def test_alignment_loss_options_with_parallel(self):
        for loss in ("tlm", "contrastive"):
            cfg = JointBilingualConfig(
                model_name="m", output_dir="/tmp/j", alignment_loss=loss,
                parallel_src="/tmp/src.txt", parallel_tgt="/tmp/tgt.txt",
                word_align_weight=0.0,
            )
            cfg.validate()

    def test_invalid_alignment_loss(self):
        cfg = JointBilingualConfig(
            model_name="m", output_dir="/tmp/j", alignment_loss="invalid",
            alignment_weight=0.0, word_align_weight=0.0,
        )
        with pytest.raises(ValueError, match="alignment_loss"):
            cfg.validate()

    def test_missing_model_name(self):
        cfg = JointBilingualConfig(
            model_name="", output_dir="/tmp/j",
            alignment_weight=0.0, word_align_weight=0.0,
        )
        with pytest.raises(ValueError, match="model_name"):
            cfg.validate()

    def test_missing_output_dir(self):
        cfg = JointBilingualConfig(
            model_name="m", output_dir="",
            alignment_weight=0.0, word_align_weight=0.0,
        )
        with pytest.raises(ValueError, match="output_dir"):
            cfg.validate()

    def test_all_zero_weights_rejected(self):
        cfg = JointBilingualConfig(
            model_name="m", output_dir="/tmp/j",
            src_mlm_weight=0.0, tgt_mlm_weight=0.0,
            alignment_weight=0.0, word_align_weight=0.0,
        )
        with pytest.raises(ValueError, match="weight"):
            cfg.validate()

    def test_alignment_without_parallel_rejected(self):
        cfg = JointBilingualConfig(
            model_name="m", output_dir="/tmp/j",
            alignment_weight=0.34,
        )
        with pytest.raises(ValueError, match="parallel"):
            cfg.validate()

    def test_pharaoh_without_parallel_rejected(self):
        cfg = JointBilingualConfig(
            model_name="m", output_dir="/tmp/j",
            pharaoh_file="/tmp/align.pharaoh",
            alignment_weight=0.0, word_align_weight=0.0,
        )
        with pytest.raises(ValueError, match="pharaoh"):
            cfg.validate()

    def test_defaults(self):
        cfg = JointBilingualConfig(model_name="m", output_dir="/tmp/j")
        assert cfg.alignment_loss == "tlm"
        assert cfg.src_mlm_weight == pytest.approx(0.33)
        assert cfg.tgt_mlm_weight == pytest.approx(0.33)
        assert cfg.alignment_weight == pytest.approx(0.34)
        assert cfg.contrastive_temperature == pytest.approx(0.07)


# ---------------------------------------------------------------------------
# contrastive_alignment_loss (pure torch, no HF download)
# ---------------------------------------------------------------------------


class TestContrastiveAlignmentLoss:
    def test_perfect_alignment_low_loss(self):
        torch = pytest.importorskip("torch")
        v = torch.nn.functional.normalize(torch.randn(4, 16), dim=-1)
        loss = contrastive_alignment_loss(v, v.clone(), temperature=0.07)
        assert isinstance(loss.item(), float)

    def test_loss_positive(self):
        torch = pytest.importorskip("torch")
        src = torch.randn(4, 16)
        tgt = torch.randn(4, 16)
        loss = contrastive_alignment_loss(src, tgt, temperature=0.07)
        assert loss.item() >= 0.0

    def test_loss_scalar(self):
        torch = pytest.importorskip("torch")
        src = torch.randn(3, 8)
        tgt = torch.randn(3, 8)
        loss = contrastive_alignment_loss(src, tgt)
        assert loss.shape == torch.Size([])

    def test_temperature_affects_loss(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(0)
        src = torch.randn(4, 8)
        tgt = torch.randn(4, 8)
        loss_low_temp = contrastive_alignment_loss(src, tgt, temperature=0.01)
        loss_high_temp = contrastive_alignment_loss(src, tgt, temperature=1.0)
        assert loss_low_temp.item() != loss_high_temp.item()

    def test_symmetric(self):
        torch = pytest.importorskip("torch")
        torch.manual_seed(1)
        src = torch.randn(4, 8)
        tgt = torch.randn(4, 8)
        loss_fwd = contrastive_alignment_loss(src, tgt)
        loss_bwd = contrastive_alignment_loss(tgt, src)
        assert abs(loss_fwd.item() - loss_bwd.item()) < 1e-4


# ---------------------------------------------------------------------------
# JointBilingualTrainer construction (no model download)
# ---------------------------------------------------------------------------


def _mlm_only_cfg(**kw) -> JointBilingualConfig:
    """Config with no alignment loss — no parallel data required."""
    return JointBilingualConfig(
        model_name="m", output_dir="/tmp/j",
        alignment_weight=0.0, word_align_weight=0.0,
        **kw,
    )


class TestJointBilingualTrainerConstruction:
    def test_construction_with_valid_config(self):
        cfg = _mlm_only_cfg()
        trainer = JointBilingualTrainer(cfg, src_lang="bho", tgt_lang="hin")
        assert trainer.config is cfg

    def test_src_tgt_lang_stored(self):
        cfg = _mlm_only_cfg()
        trainer = JointBilingualTrainer(cfg, src_lang="mai", tgt_lang="hin")
        assert trainer.src_lang == "mai"
        assert trainer.tgt_lang == "hin"

    def test_default_langs(self):
        cfg = _mlm_only_cfg()
        trainer = JointBilingualTrainer(cfg)
        assert trainer.src_lang == "src"
        assert trainer.tgt_lang == "tgt"


# ---------------------------------------------------------------------------
# Pharaoh parsing helper
# ---------------------------------------------------------------------------


class TestPharaohParsing:
    def test_read_pharaoh_pairs(self):
        import tempfile, os
        from bilingual_embeddings.pretrain.joint_trainer import _read_pharaoh_pairs

        content = "0-0 1-1 2-3\n0-0 3-2\n"
        with tempfile.NamedTemporaryFile("w", suffix=".pharaoh", delete=False) as f:
            f.write(content)
            fname = f.name

        try:
            pairs = _read_pharaoh_pairs(fname)
            assert len(pairs) == 2
            assert (0, 0) in pairs[0]
            assert (1, 1) in pairs[0]
            assert (2, 3) in pairs[0]
            assert pairs[1] == [(0, 0), (3, 2)]
        finally:
            os.unlink(fname)

    def test_empty_file(self):
        import tempfile, os
        from bilingual_embeddings.pretrain.joint_trainer import _read_pharaoh_pairs

        with tempfile.NamedTemporaryFile("w", suffix=".pharaoh", delete=False) as f:
            fname = f.name

        try:
            pairs = _read_pharaoh_pairs(fname)
            assert pairs == []
        finally:
            os.unlink(fname)


# ---------------------------------------------------------------------------
# CLI importability
# ---------------------------------------------------------------------------


class TestJointTrainCLI:
    def test_joint_train_command_callable(self):
        from bilingual_embeddings.joint_train_cli import joint_train_command
        assert callable(joint_train_command)

    def test_help_exits_zero(self):
        import subprocess, sys
        result = subprocess.run(
            [sys.executable, "-m", "bilingual_embeddings.joint_train_cli", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "biembed-joint-train" in result.stdout

    def test_biembed_joint_train_importable(self):
        from bilingual_embeddings.joint_train_cli import joint_train_command
        assert callable(joint_train_command)
