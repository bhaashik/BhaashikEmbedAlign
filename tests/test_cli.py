"""Tests for CLI entry points — import and basic dispatch sanity."""

import sys
import pytest


class TestCLIImports:
    """All CLI modules must import without errors."""

    def test_main_cli_imports(self):
        from bilingual_embeddings.cli import (
            main,
            train_command,
            align_command,
            evaluate_command,
            clean_corpus_command,
        )
        assert callable(main)
        assert callable(train_command)

    def test_word_align_cli_imports(self):
        from bilingual_embeddings.word_align_cli import word_align_command
        assert callable(word_align_command)

    def test_langid_cli_imports(self):
        from bilingual_embeddings.langid_cli import langid_command
        assert callable(langid_command)

    def test_similarity_cli_imports(self):
        from bilingual_embeddings.similarity_cli import similarity_command
        assert callable(similarity_command)

    def test_corpus_repair_cli_imports(self):
        from bilingual_embeddings.corpus_repair_cli import repair_corpus_command
        assert callable(repair_corpus_command)

    def test_bhaashik_namespace_imports(self):
        from bhaashik.embeddings import Config, EmbeddingPipeline
        from bhaashik.embeddings.core import Config as CoreConfig
        from biembed import Config as BiEmbedConfig
        from bi_embed import Config as BiEmbedCompatConfig

        assert callable(EmbeddingPipeline)
        assert Config is CoreConfig
        assert Config is BiEmbedConfig
        assert Config is BiEmbedCompatConfig


class TestCLIDispatcher:
    """Top-level bilingual-embeddings dispatcher sanity checks."""

    def test_unknown_subcommand_exits(self):
        from bilingual_embeddings.cli import main
        sys.argv = ["bilingual-embeddings", "not-a-real-command"]
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code != 0

    def test_no_subcommand_exits_zero(self):
        from bilingual_embeddings.cli import main
        sys.argv = ["bilingual-embeddings"]
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0

    def test_biembed_no_subcommand_exits_zero(self):
        from bilingual_embeddings.cli import main
        sys.argv = ["biembed"]
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0

    def test_stub_train_exits_nonzero(self):
        from bilingual_embeddings.cli import train_command
        with pytest.raises(SystemExit) as exc:
            train_command()
        assert exc.value.code != 0

    def test_stub_align_exits_nonzero(self):
        from bilingual_embeddings.cli import align_command
        with pytest.raises(SystemExit) as exc:
            align_command()
        assert exc.value.code != 0

    def test_stub_evaluate_exits_nonzero(self):
        from bilingual_embeddings.cli import evaluate_command
        with pytest.raises(SystemExit) as exc:
            evaluate_command()
        assert exc.value.code != 0


class TestWordAlignCLI:
    """biembed-word-align argument parsing and file I/O."""

    def test_missing_src_exits(self):
        from bilingual_embeddings.word_align_cli import word_align_command
        sys.argv = ["biembed-word-align", "--tgt", "t.txt"]
        with pytest.raises(SystemExit):
            word_align_command()

    def test_mismatched_lines_exits(self, tmp_path):
        from bilingual_embeddings.word_align_cli import word_align_command
        src = tmp_path / "src.txt"
        tgt = tmp_path / "tgt.txt"
        src.write_text("line one\nline two\n")
        tgt.write_text("ligne un\n")  # fewer lines
        sys.argv = ["biembed-word-align", "--src", str(src), "--tgt", str(tgt)]
        with pytest.raises(SystemExit) as exc:
            word_align_command()
        assert exc.value.code != 0
