"""Tests for MLM/TLM pretraining data helpers."""

import pytest

from bilingual_embeddings.pretrain.config import PretrainConfig
from bilingual_embeddings.pretrain.tlm_data import (
    build_tlm_examples,
    build_tlm_texts,
    mix_mlm_tlm_texts,
    read_parallel_lines,
)


def test_build_tlm_examples_normalizes_and_canonicalizes_codes():
    examples = build_tlm_examples(
        ["हम  घर जाई ।"],
        ["मैं  घर जाऊँगा ।"],
        src_lang="bho",
        tgt_lang="hi",
    )

    assert len(examples) == 1
    assert examples[0].src_lang == "bho"
    assert examples[0].tgt_lang == "hin"
    assert examples[0].text == "हम घर जाई। [SEP] मैं घर जाऊँगा।"


def test_build_tlm_texts_skips_empty_pairs():
    texts = build_tlm_texts(["", "घर"], ["house", ""], src_lang="hin", tgt_lang="eng")
    assert texts == []


def test_mix_mlm_tlm_texts_is_deterministic():
    mixed = mix_mlm_tlm_texts(
        ["m1", "m2", "m3", "m4"],
        ["t1", "t2"],
        tlm_probability=0.5,
    )
    assert mixed == ["m1", "t1", "m2", "t2", "m3", "m4"]


def test_read_parallel_lines_validates_line_count(tmp_path):
    src = tmp_path / "src.txt"
    tgt = tmp_path / "tgt.txt"
    src.write_text("a\nb\n", encoding="utf-8")
    tgt.write_text("x\n", encoding="utf-8")

    with pytest.raises(ValueError, match="same number"):
        read_parallel_lines(src, tgt)


def test_pretrain_config_validates_parallel_objectives():
    cfg = PretrainConfig(
        objective="tlm",
        corpus_src="src.txt",
        corpus_tgt="tgt.txt",
    )
    cfg.validate()


def test_pretrain_config_rejects_lexical_without_lexicon():
    cfg = PretrainConfig(
        objective="mlm_tlm_lexical",
        corpus_src="src.txt",
        corpus_tgt="tgt.txt",
        src_corpus="src_mono.txt",
        tgt_corpus="tgt_mono.txt",
    )
    with pytest.raises(ValueError, match="lexicon_path"):
        cfg.validate()


def test_pretrain_config_validates_lexical_loss_options():
    cfg = PretrainConfig(
        objective="mlm_tlm_lexical",
        corpus_src="src.txt",
        corpus_tgt="tgt.txt",
        src_corpus="src_mono.txt",
        tgt_corpus="tgt_mono.txt",
        lexicon_path="lexicon.tsv",
        lexical_loss_weight=0.2,
        lexical_loss_type="mse",
    )
    cfg.validate()


def test_pretrain_config_validates_teacher_distillation_options():
    cfg = PretrainConfig(
        src_corpus="src_mono.txt",
        tgt_corpus="tgt_mono.txt",
        teacher_model_name="bert-base-multilingual-cased",
        distillation_weight=0.2,
        distillation_layers=[-1],
        distillation_loss="hidden_cosine",
    )
    cfg.validate()


def test_pretrain_config_rejects_distillation_without_teacher():
    cfg = PretrainConfig(
        src_corpus="src_mono.txt",
        tgt_corpus="tgt_mono.txt",
        distillation_weight=0.2,
    )
    with pytest.raises(ValueError, match="teacher_model_name"):
        cfg.validate()
