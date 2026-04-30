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

    def test_train_missing_args_exits_nonzero(self):
        from bilingual_embeddings.cli import train_command
        with pytest.raises(SystemExit) as exc:
            train_command()
        assert exc.value.code != 0

    def test_align_missing_args_exits_nonzero(self):
        from bilingual_embeddings.cli import align_command
        with pytest.raises(SystemExit) as exc:
            align_command()
        assert exc.value.code != 0

    def test_evaluate_missing_args_exits_nonzero(self):
        from bilingual_embeddings.cli import evaluate_command
        with pytest.raises(SystemExit) as exc:
            evaluate_command()
        assert exc.value.code != 0

    def test_clean_corpus_missing_mode_exits_nonzero(self):
        from bilingual_embeddings.cli import clean_corpus_command
        with pytest.raises(SystemExit) as exc:
            clean_corpus_command()
        assert exc.value.code != 0


class TestCLIHelp:
    """CLI help must expose options and concrete examples."""

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            (
                ["biembed-align", "--help"],
                ["--source", "--target", "--method", "Examples:"],
            ),
            (
                ["biembed-evaluate", "--help"],
                ["--generated", "--gold", "--k", "Examples:"],
            ),
            (
                ["biembed-clean-corpus", "--help"],
                ["mono", "parallel", "Examples:"],
            ),
        ],
    )
    def test_direct_help_exits_zero_with_examples(self, argv, expected, capsys):
        commands = {
            "biembed-align": "bilingual_embeddings.alignment_cli",
            "biembed-evaluate": "bilingual_embeddings.evaluate_cli",
            "biembed-clean-corpus": "bilingual_embeddings.clean_corpus_cli",
        }
        module_name = commands[argv[0]]
        command_name = {
            "biembed-align": "align_command",
            "biembed-evaluate": "evaluate_command",
            "biembed-clean-corpus": "clean_corpus_command",
        }[argv[0]]

        module = __import__(module_name, fromlist=[command_name])
        sys.argv = argv
        with pytest.raises(SystemExit) as exc:
            getattr(module, command_name)()
        assert exc.value.code == 0

        help_text = capsys.readouterr().out
        for needle in expected:
            assert needle in help_text

    @pytest.mark.parametrize(
        ("subcommand", "expected"),
        [
            ("align", "--source"),
            ("evaluate", "--generated"),
            ("clean-corpus", "mono"),
        ],
    )
    def test_dispatcher_subcommand_help(self, subcommand, expected, capsys):
        from bilingual_embeddings.cli import main

        sys.argv = ["biembed", subcommand, "--help"]
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 0
        assert expected in capsys.readouterr().out


class TestImplementedCLIs:
    """Functional smoke tests for implemented CLI commands."""

    def test_align_orthogonal_writes_mapping(self, tmp_path):
        import numpy as np
        from bilingual_embeddings.alignment_cli import align_command

        src = tmp_path / "src.npy"
        tgt = tmp_path / "tgt.npy"
        out = tmp_path / "mapping.npz"
        np.save(src, np.eye(3, dtype=np.float32))
        np.save(tgt, np.eye(3, dtype=np.float32))

        sys.argv = ["biembed-align", "--source", str(src), "--target", str(tgt), "--output", str(out)]
        align_command()
        assert out.exists()

    def test_evaluate_tsv_outputs_metrics(self, tmp_path, capsys):
        from bilingual_embeddings.evaluate_cli import evaluate_command

        generated = tmp_path / "generated.tsv"
        gold = tmp_path / "gold.tsv"
        generated.write_text("ghar\thouse\t0.9\nghar\thome\t0.8\n", encoding="utf-8")
        gold.write_text("ghar\thouse\n", encoding="utf-8")

        sys.argv = ["biembed-evaluate", "--generated", str(generated), "--gold", str(gold), "--k", "1"]
        evaluate_command()
        assert '"precision@1": 1.0' in capsys.readouterr().out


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
