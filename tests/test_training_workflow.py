"""Phase 6: training workflow import surface tests.

Verifies that all core training modules are importable via both the biembed
alias and the bilingual_embeddings implementation path, without downloading
models or requiring a GPU.  Heavy functionality is kept behind the
requires_model / requires_gpu markers.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from bilingual_embeddings.alignment import (
    ADVERSARIAL_AVAILABLE,
    DEDICATED_ALIGNMENT_AVAILABLE,
)


# ---------------------------------------------------------------------------
# Core training surfaces via bilingual_embeddings (implementation path)
# ---------------------------------------------------------------------------


class TestDedicatedAlignmentImports:
    """Song et al. (2020) alignment layer — guarded by DEDICATED_ALIGNMENT_AVAILABLE."""

    def test_alignment_trainer_importable(self):
        from bilingual_embeddings.alignment import AlignmentTrainer
        if DEDICATED_ALIGNMENT_AVAILABLE:
            assert AlignmentTrainer is not None
            assert isinstance(AlignmentTrainer, type)
        else:
            assert AlignmentTrainer is None

    def test_alignment_trainer_config_importable(self):
        from bilingual_embeddings.alignment import AlignmentTrainerConfig
        if DEDICATED_ALIGNMENT_AVAILABLE:
            assert AlignmentTrainerConfig is not None
            assert isinstance(AlignmentTrainerConfig, type)
        else:
            assert AlignmentTrainerConfig is None

    def test_transformer_word_aligner_importable(self):
        from bilingual_embeddings.alignment import TransformerWordAligner
        if DEDICATED_ALIGNMENT_AVAILABLE:
            assert TransformerWordAligner is not None
            assert isinstance(TransformerWordAligner, type)
        else:
            assert TransformerWordAligner is None

    def test_alignment_layer_importable(self):
        from bilingual_embeddings.alignment import AlignmentLayer
        if DEDICATED_ALIGNMENT_AVAILABLE:
            assert AlignmentLayer is not None
            assert isinstance(AlignmentLayer, type)
        else:
            assert AlignmentLayer is None

    def test_concentration_loss_importable(self):
        from bilingual_embeddings.alignment import concentration_loss
        if DEDICATED_ALIGNMENT_AVAILABLE:
            assert callable(concentration_loss)

    def test_direct_module_import(self):
        """Direct submodule import (bypasses __init__ guards)."""
        if not DEDICATED_ALIGNMENT_AVAILABLE:
            pytest.skip("DEDICATED_ALIGNMENT_AVAILABLE is False")
        from bilingual_embeddings.alignment.alignment_trainer import (
            AlignmentTrainer,
            AlignmentTrainerConfig,
        )
        from bilingual_embeddings.alignment.dedicated_layer import (
            AlignmentLayer,
            TransformerWordAligner,
        )
        assert isinstance(AlignmentTrainer, type)
        assert isinstance(AlignmentTrainerConfig, type)
        assert isinstance(AlignmentLayer, type)
        assert isinstance(TransformerWordAligner, type)


class TestAdversarialAlignmentImports:
    """MUSE-style adversarial alignment — guarded by ADVERSARIAL_AVAILABLE."""

    def test_adversarial_aligner_importable(self):
        from bilingual_embeddings.alignment import AdversarialAligner
        if ADVERSARIAL_AVAILABLE:
            assert AdversarialAligner is not None
            assert isinstance(AdversarialAligner, type)
        else:
            assert AdversarialAligner is None

    def test_procrustes_refiner_importable(self):
        from bilingual_embeddings.alignment import ProcrustesRefiner
        if ADVERSARIAL_AVAILABLE:
            assert ProcrustesRefiner is not None

    def test_csls_matcher_importable(self):
        from bilingual_embeddings.alignment import CSLSMatcher
        if ADVERSARIAL_AVAILABLE:
            assert CSLSMatcher is not None

    def test_discriminator_importable(self):
        from bilingual_embeddings.alignment import Discriminator
        if ADVERSARIAL_AVAILABLE:
            assert Discriminator is not None


# ---------------------------------------------------------------------------
# Same surfaces via biembed alias (path-redirect verification)
# ---------------------------------------------------------------------------


class TestBiembedAlignmentAlias:
    """biembed.alignment must expose the same objects as bilingual_embeddings.alignment."""

    def test_flags_match(self):
        from biembed.alignment import (
            ADVERSARIAL_AVAILABLE as A_adv,
            DEDICATED_ALIGNMENT_AVAILABLE as A_ded,
        )
        assert A_adv is ADVERSARIAL_AVAILABLE
        assert A_ded is DEDICATED_ALIGNMENT_AVAILABLE

    def test_dedicated_classes_same_objects(self):
        if not DEDICATED_ALIGNMENT_AVAILABLE:
            pytest.skip("DEDICATED_ALIGNMENT_AVAILABLE is False")
        from biembed.alignment import (
            AlignmentLayer as A_layer,
            AlignmentTrainer as A_trainer,
            AlignmentTrainerConfig as A_cfg,
            TransformerWordAligner as A_twa,
        )
        from bilingual_embeddings.alignment import (
            AlignmentLayer as B_layer,
            AlignmentTrainer as B_trainer,
            AlignmentTrainerConfig as B_cfg,
            TransformerWordAligner as B_twa,
        )
        assert A_layer is B_layer
        assert A_trainer is B_trainer
        assert A_cfg is B_cfg
        assert A_twa is B_twa

    def test_adversarial_classes_same_objects(self):
        if not ADVERSARIAL_AVAILABLE:
            pytest.skip("ADVERSARIAL_AVAILABLE is False")
        from biembed.alignment import AdversarialAligner as A
        from bilingual_embeddings.alignment import AdversarialAligner as B
        assert A is B

    def test_core_pipeline_importable(self):
        from bilingual_embeddings.core.pipeline import EmbeddingPipeline
        assert isinstance(EmbeddingPipeline, type)


# ---------------------------------------------------------------------------
# AlignmentTrainerConfig unit — no model required
# ---------------------------------------------------------------------------


class TestAlignmentTrainerConfig:
    def test_minimal_construction(self):
        if not DEDICATED_ALIGNMENT_AVAILABLE:
            pytest.skip("DEDICATED_ALIGNMENT_AVAILABLE is False")
        from bilingual_embeddings.alignment import AlignmentTrainerConfig
        cfg = AlignmentTrainerConfig(corpus_src="src.txt", corpus_tgt="tgt.txt")
        assert cfg.corpus_src == "src.txt"
        assert cfg.corpus_tgt == "tgt.txt"

    def test_lexical_supervision_roundtrip(self):
        if not DEDICATED_ALIGNMENT_AVAILABLE:
            pytest.skip("DEDICATED_ALIGNMENT_AVAILABLE is False")
        from bilingual_embeddings.alignment import AlignmentTrainerConfig
        cfg = AlignmentTrainerConfig(
            corpus_src="src.txt",
            corpus_tgt="tgt.txt",
            lexicon_path="lex.tsv",
            lexical_loss_weight=0.1,
        )
        cfg.validate()
        assert cfg.lexical_loss_weight == pytest.approx(0.1)

    def test_missing_lexicon_raises(self):
        if not DEDICATED_ALIGNMENT_AVAILABLE:
            pytest.skip("DEDICATED_ALIGNMENT_AVAILABLE is False")
        from bilingual_embeddings.alignment import AlignmentTrainerConfig
        cfg = AlignmentTrainerConfig(
            corpus_src="src.txt",
            corpus_tgt="tgt.txt",
            lexical_loss_weight=0.5,
        )
        with pytest.raises(ValueError, match="lexicon_path"):
            cfg.validate()


# ---------------------------------------------------------------------------
# Scripts --help (subprocess; no model downloads)
# ---------------------------------------------------------------------------


_SCRIPTS = [
    "evaluate_corpus_similarity.py",
    "evaluate_cross_dataset.py",
    "evaluate_dataset_quality.py",
    "evaluate_repair_steps.py",
    "find_alignment_breaks.py",
    "normalize_eval_steps.py",
    "repair_concatenated_corpus.py",
    "train_bilingual_embeddings.py",
    "train_bilingual_transformer.py",
]


def _scripts_dir() -> str:
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[1] / "scripts")


@pytest.mark.parametrize("script", _SCRIPTS)
def test_script_help(script: str) -> None:
    """Every script in scripts/ must exit 0 for --help."""
    import pathlib
    path = pathlib.Path(_scripts_dir()) / script
    result = subprocess.run(
        [sys.executable, str(path), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (
        f"{script} --help failed:\n{result.stderr.strip()}"
    )
    assert "usage" in result.stdout.lower(), (
        f"{script} --help produced no usage line:\n{result.stdout[:200]}"
    )
