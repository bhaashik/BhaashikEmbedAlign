"""Continued MLM pre-training (DAPT) for bilingual transformer models."""

from bilingual_embeddings.pretrain.model_merger import BilingualizationConfig, ModelMerger
from bilingual_embeddings.pretrain.joint_trainer import (
    JointBilingualConfig,
    JointBilingualTrainer,
    contrastive_alignment_loss,
)
from bilingual_embeddings.pretrain.config import PretrainConfig
from bilingual_embeddings.pretrain.mlm_trainer import BilingualMLMTrainer
from bilingual_embeddings.pretrain.tlm_data import (
    TLMExample,
    build_tlm_examples,
    build_tlm_texts,
    mix_mlm_tlm_texts,
    read_parallel_lines,
)
from bilingual_embeddings.pretrain.losses import (
    LexicalAnchorPair,
    build_lexical_anchor_pairs,
    lexical_anchor_loss,
)
from bilingual_embeddings.pretrain.lexical_trainer import (
    combine_mlm_and_lexical_loss,
    make_lexical_mlm_trainer_class,
)
from bilingual_embeddings.pretrain.distillation import (
    combine_mlm_and_distillation_loss,
    distillation_loss,
    make_distillation_mlm_trainer_class,
    select_distillation_layers,
    teacher_forward_inputs,
)

__all__ = [
    "BilingualizationConfig",
    "ModelMerger",
    "JointBilingualConfig",
    "JointBilingualTrainer",
    "contrastive_alignment_loss",
    "BilingualMLMTrainer",
    "LexicalAnchorPair",
    "PretrainConfig",
    "TLMExample",
    "build_lexical_anchor_pairs",
    "build_tlm_examples",
    "build_tlm_texts",
    "combine_mlm_and_distillation_loss",
    "combine_mlm_and_lexical_loss",
    "distillation_loss",
    "lexical_anchor_loss",
    "make_distillation_mlm_trainer_class",
    "make_lexical_mlm_trainer_class",
    "mix_mlm_tlm_texts",
    "read_parallel_lines",
    "select_distillation_layers",
    "teacher_forward_inputs",
]
