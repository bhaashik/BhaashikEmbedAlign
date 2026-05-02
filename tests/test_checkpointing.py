"""Tests for long-running stage checkpoint helpers and config wiring."""

from bilingual_embeddings.alignment.alignment_trainer import AlignmentTrainerConfig
from bilingual_embeddings.nmt.trainer import NMTConfig
from bilingual_embeddings.pretrain.config import PretrainConfig
from bilingual_embeddings.utils.checkpointing import (
    find_latest_checkpoint,
    resolve_resume_checkpoint,
)


def test_find_latest_checkpoint_supports_hf_epoch_and_step_names(tmp_path):
    for name in ["checkpoint-2", "checkpoint-epoch3", "checkpoint-step5"]:
        (tmp_path / name).mkdir()
    (tmp_path / "final").mkdir()

    assert find_latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-step5")


def test_find_latest_checkpoint_returns_none_without_checkpoints(tmp_path):
    (tmp_path / "final").mkdir()

    assert find_latest_checkpoint(tmp_path) is None


def test_resolve_resume_checkpoint_modes(tmp_path):
    checkpoint = tmp_path / "checkpoint-7"
    checkpoint.mkdir()

    assert resolve_resume_checkpoint(None, tmp_path) is None
    assert resolve_resume_checkpoint(False, tmp_path) is None
    assert resolve_resume_checkpoint(True, tmp_path) == str(checkpoint)
    assert resolve_resume_checkpoint("latest", tmp_path) == str(checkpoint)
    assert resolve_resume_checkpoint("/explicit/checkpoint", tmp_path) == "/explicit/checkpoint"


def test_long_running_configs_expose_resume_and_checkpoint_controls():
    pretrain = PretrainConfig(
        corpus_src="src.txt",
        corpus_tgt="tgt.txt",
        use_parallel_for_training=True,
        resume_from_checkpoint=True,
        save_steps=250,
        save_total_limit=None,
    )
    pretrain.validate()
    assert pretrain.resume_from_checkpoint is True
    assert pretrain.save_total_limit is None

    nmt = NMTConfig(
        corpus_src="src.txt",
        corpus_tgt="tgt.txt",
        resume_from_checkpoint="checkpoint-1000",
        save_steps=250,
        save_total_limit=4,
    )
    nmt.validate()
    assert nmt.resume_from_checkpoint == "checkpoint-1000"
    assert nmt.save_total_limit == 4

    align = AlignmentTrainerConfig(
        corpus_src="src.txt",
        corpus_tgt="tgt.txt",
        resume_from_checkpoint=True,
        save_steps=250,
        save_every_n_epochs=1,
    )
    align.validate()
    assert align.resume_from_checkpoint is True
    assert align.save_steps == 250


def test_train_script_help_exposes_checkpointing_options(capsys):
    import pytest
    import scripts.train_bilingual_transformer as train_script

    parser = train_script._build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])

    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--resume-from-checkpoint" in help_text
    assert "--pretrain-save-steps" in help_text
    assert "--nmt-save-steps" in help_text
    assert "--align-save-steps" in help_text
