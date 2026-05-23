"""Shared vocabulary utilities for bilingual transformer training."""

from bilingual_embeddings.vocab.shared_vocab import prepare_tokenizer, train_shared_bpe
from bilingual_embeddings.vocab.embedding_transplant import (
    TransplantConfig,
    TransplantRecord,
    TransplantResult,
    initialize_added_embeddings,
    initialize_added_embeddings_from_files,
)
from bilingual_embeddings.vocab.token_selection import (
    TokenCandidate,
    TokenSelectionConfig,
    read_token_candidates,
    select_token_candidates,
    select_tokens_from_files,
    write_token_candidates,
)
from bilingual_embeddings.vocab.tokenizer_extension import (
    TokenizerExtensionPlan,
    apply_extension_plan,
)

__all__ = [
    "TokenCandidate",
    "TokenSelectionConfig",
    "TokenizerExtensionPlan",
    "TransplantConfig",
    "TransplantRecord",
    "TransplantResult",
    "apply_extension_plan",
    "initialize_added_embeddings",
    "initialize_added_embeddings_from_files",
    "prepare_tokenizer",
    "read_token_candidates",
    "select_token_candidates",
    "select_tokens_from_files",
    "train_shared_bpe",
    "write_token_candidates",
]
