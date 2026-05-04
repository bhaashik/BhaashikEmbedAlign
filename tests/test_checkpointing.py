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
    assert "--config" in help_text
    assert "--profile" in help_text
    assert "--tokenizer-mode" in help_text
    assert "--pretrain-objective" in help_text
    assert "--teacher-model" in help_text
    assert "--distillation-weight" in help_text
    assert "--ablation-name" in help_text


def test_train_script_config_loading_maps_extension_fields(tmp_path):
    import scripts.train_bilingual_transformer as train_script

    config = tmp_path / "config.yaml"
    config.write_text(
        """
profile: indic-lowres
pair: bho-hin
phase: align
src_lang: bho
tgt_lang: hin
use_parallel_for_training: true
paths:
  parallel_src: train.bho
  parallel_tgt: train.hin
  output_root: models/biembed
  lexicon: seed.tsv
pretrain:
  base_model: google/muril-base-cased
  objective: mlm_tlm_lexical
  teacher_model_name: bert-base-multilingual-cased
  distillation_weight: 0.05
  save_steps: 123
  save_total_limit: 7
  max_train_samples: 99
alignment:
  lexical_loss_weight: 0.2
  save_steps: 456
evaluation:
  ablation_name: strong
tokenizer:
  mode: shared
""",
        encoding="utf-8",
    )

    parser = train_script._build_parser()
    args = parser.parse_args(["--config", str(config)])
    args = train_script._apply_config_defaults(parser, args)

    assert args.profile == "indic-lowres"
    assert args.pair == "bho-hin"
    assert args.phase == "align"
    assert args.use_parallel_for_training is True
    assert args.parallel_src == "train.bho"
    assert args.pretrain_objective == "mlm_tlm_lexical"
    assert args.teacher_model == "bert-base-multilingual-cased"
    assert args.distillation_weight == 0.05
    assert args.pretrain_save_steps == 123
    assert args.save_total_limit == 7
    assert args.max_train_samples == 99
    assert args.align_save_steps == 456
    assert args.alignment_lexicon == "seed.tsv"
    assert args.ablation_name == "strong"
    assert args.shared_vocab is True
