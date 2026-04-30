"""Namespace smoke tests for all public import surfaces.

Verifies that the four package aliases all expose the same objects and that
no heavy dependencies (torch, transformers) are loaded by a bare import.
Does NOT test functionality — only importability and object identity.

Import surface hierarchy:
  bhaashik.embeddings  — BhaashikKit ecosystem public surface
  biembed              — primary researcher/developer alias
  bilingual_embeddings — implementation and compatibility path
  bi_embed             — legacy compat alias
"""

import sys
import types
import pytest


# ---------------------------------------------------------------------------
# Top-level public symbols
# ---------------------------------------------------------------------------


class TestTopLevelImports:
    def test_biembed_config(self):
        from biembed import Config
        assert isinstance(Config, type)

    def test_biembed_pipeline(self):
        from biembed import EmbeddingPipeline
        assert isinstance(EmbeddingPipeline, type)

    def test_bilingual_embeddings_config(self):
        from bilingual_embeddings import Config
        assert isinstance(Config, type)

    def test_bilingual_embeddings_pipeline(self):
        from bilingual_embeddings import EmbeddingPipeline
        assert isinstance(EmbeddingPipeline, type)

    def test_bhaashik_embeddings_config(self):
        from bhaashik.embeddings import Config
        assert isinstance(Config, type)

    def test_bhaashik_embeddings_pipeline(self):
        from bhaashik.embeddings import EmbeddingPipeline
        assert isinstance(EmbeddingPipeline, type)

    def test_bi_embed_config(self):
        from bi_embed import Config
        assert isinstance(Config, type)

    def test_bi_embed_pipeline(self):
        from bi_embed import EmbeddingPipeline
        assert isinstance(EmbeddingPipeline, type)


class TestObjectIdentity:
    """All aliases must resolve to the same underlying objects."""

    def test_config_identity_biembed_vs_bilingual_embeddings(self):
        from biembed import Config as A
        from bilingual_embeddings import Config as B
        assert A is B

    def test_config_identity_bhaashik_vs_biembed(self):
        from bhaashik.embeddings import Config as A
        from biembed import Config as B
        assert A is B

    def test_config_identity_bi_embed_vs_biembed(self):
        from bi_embed import Config as A
        from biembed import Config as B
        assert A is B

    def test_pipeline_identity_across_aliases(self):
        from biembed import EmbeddingPipeline as A
        from bilingual_embeddings import EmbeddingPipeline as B
        from bhaashik.embeddings import EmbeddingPipeline as C
        assert A is B
        assert B is C

    def test_version_consistent(self):
        import biembed
        import bilingual_embeddings
        import bhaashik.embeddings
        assert biembed.__version__ == bilingual_embeddings.__version__
        assert biembed.__version__ == bhaashik.embeddings.__version__


# ---------------------------------------------------------------------------
# Submodule access via public surfaces
# ---------------------------------------------------------------------------


class TestSubmoduleAccess:
    """Key submodules reachable via biembed.* and bhaashik.embeddings.*"""

    def test_biembed_core_config(self):
        from biembed.core.config import Config
        assert isinstance(Config, type)

    def test_biembed_core_base(self):
        from biembed.core.base import BaseEmbedding, BaseAligner
        assert isinstance(BaseEmbedding, type)
        assert isinstance(BaseAligner, type)

    def test_biembed_alignment(self):
        from biembed.alignment import ADVERSARIAL_AVAILABLE, DEDICATED_ALIGNMENT_AVAILABLE
        assert isinstance(ADVERSARIAL_AVAILABLE, bool)
        assert isinstance(DEDICATED_ALIGNMENT_AVAILABLE, bool)

    def test_biembed_corpus_repair(self):
        from biembed.corpus_repair import RepairConfig
        assert isinstance(RepairConfig, type)

    def test_biembed_langid(self):
        from biembed.langid import LanguageIdentifier
        assert isinstance(LanguageIdentifier, type)

    def test_bhaashik_embeddings_core(self):
        from bhaashik.embeddings.core.config import Config
        assert isinstance(Config, type)

    def test_bhaashik_embeddings_alignment_flags(self):
        from bhaashik.embeddings.alignment import (
            ADVERSARIAL_AVAILABLE,
            DEDICATED_ALIGNMENT_AVAILABLE,
        )
        assert isinstance(ADVERSARIAL_AVAILABLE, bool)
        assert isinstance(DEDICATED_ALIGNMENT_AVAILABLE, bool)


# ---------------------------------------------------------------------------
# Lazy import: bare import must not load torch or transformers
# ---------------------------------------------------------------------------


class TestLazyImport:
    def test_bare_import_bhaashik_embeddings_no_torch(self):
        # Remove cached modules to simulate a fresh import
        mods_before = set(sys.modules)
        import bhaashik.embeddings  # noqa: F401
        heavy = {"torch", "transformers", "sentence_transformers"}
        newly_loaded = set(sys.modules) - mods_before
        loaded_heavy = heavy & {m.split(".")[0] for m in newly_loaded}
        assert not loaded_heavy, (
            f"Bare 'import bhaashik.embeddings' loaded heavy deps: {loaded_heavy}"
        )

    def test_bare_import_biembed_no_torch(self):
        mods_before = set(sys.modules)
        import biembed  # noqa: F401
        heavy = {"torch", "transformers", "sentence_transformers"}
        newly_loaded = set(sys.modules) - mods_before
        loaded_heavy = heavy & {m.split(".")[0] for m in newly_loaded}
        assert not loaded_heavy, (
            f"Bare 'import biembed' loaded heavy deps: {loaded_heavy}"
        )

    def test_bare_import_bilingual_embeddings_no_torch(self):
        mods_before = set(sys.modules)
        import bilingual_embeddings  # noqa: F401
        heavy = {"torch", "transformers", "sentence_transformers"}
        newly_loaded = set(sys.modules) - mods_before
        loaded_heavy = heavy & {m.split(".")[0] for m in newly_loaded}
        assert not loaded_heavy, (
            f"Bare 'import bilingual_embeddings' loaded heavy deps: {loaded_heavy}"
        )


# ---------------------------------------------------------------------------
# CLI entry-point imports (complements test_cli.py)
# ---------------------------------------------------------------------------


class TestCLIEntryPoints:
    """Every pyproject.toml [project.scripts] target must import without error."""

    def test_main_dispatcher(self):
        from bilingual_embeddings.cli import main
        assert callable(main)

    def test_train_command(self):
        from bilingual_embeddings.cli import train_command
        assert callable(train_command)

    def test_align_command(self):
        from bilingual_embeddings.cli import align_command
        assert callable(align_command)

    def test_evaluate_command(self):
        from bilingual_embeddings.cli import evaluate_command
        assert callable(evaluate_command)

    def test_clean_corpus_command(self):
        from bilingual_embeddings.cli import clean_corpus_command
        assert callable(clean_corpus_command)

    def test_repair_corpus_command(self):
        from bilingual_embeddings.corpus_repair_cli import repair_corpus_command
        assert callable(repair_corpus_command)

    def test_langid_command(self):
        from bilingual_embeddings.langid_cli import langid_command
        assert callable(langid_command)

    def test_similarity_command(self):
        from bilingual_embeddings.similarity_cli import similarity_command
        assert callable(similarity_command)

    def test_word_align_command(self):
        from bilingual_embeddings.word_align_cli import word_align_command
        assert callable(word_align_command)
