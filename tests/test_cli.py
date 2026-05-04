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

    def test_indic_normalize_cli_imports(self):
        from bilingual_embeddings.indic_normalize_cli import indic_normalize_command
        assert callable(indic_normalize_command)

    def test_lexicon_cli_imports(self):
        from bilingual_embeddings.lexicon_cli import lexicon_command
        assert callable(lexicon_command)

    def test_anchors_cli_imports(self):
        from bilingual_embeddings.anchors_cli import anchors_command
        assert callable(anchors_command)

    def test_tokenizer_cli_imports(self):
        from bilingual_embeddings.tokenizer_cli import tokenizer_command
        assert callable(tokenizer_command)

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
                ["--generated", "--gold", "--task", "alignment", "Examples:"],
            ),
            (
                ["biembed-clean-corpus", "--help"],
                ["mono", "parallel", "Examples:"],
            ),
            (
                ["biembed-indic-normalize", "--help"],
                ["--language", "--input", "--output", "Examples:"],
            ),
            (
                ["biembed-lexicon", "--help"],
                ["extract", "merge", "score", "filter", "stats", "Examples:"],
            ),
            (
                ["biembed-anchors", "--help"],
                ["train-fasttext", "map", "mine", "export-loss-data", "Examples:"],
            ),
            (
                ["biembed-tokenizer", "--help"],
                ["select", "transplant", "--corpus", "--language", "Examples:"],
            ),
        ],
    )
    def test_direct_help_exits_zero_with_examples(self, argv, expected, capsys):
        commands = {
            "biembed-align": "bilingual_embeddings.alignment_cli",
            "biembed-evaluate": "bilingual_embeddings.evaluate_cli",
            "biembed-clean-corpus": "bilingual_embeddings.clean_corpus_cli",
            "biembed-indic-normalize": "bilingual_embeddings.indic_normalize_cli",
            "biembed-lexicon": "bilingual_embeddings.lexicon_cli",
            "biembed-anchors": "bilingual_embeddings.anchors_cli",
            "biembed-tokenizer": "bilingual_embeddings.tokenizer_cli",
        }
        module_name = commands[argv[0]]
        command_name = {
            "biembed-align": "align_command",
            "biembed-evaluate": "evaluate_command",
            "biembed-clean-corpus": "clean_corpus_command",
            "biembed-indic-normalize": "indic_normalize_command",
            "biembed-lexicon": "lexicon_command",
            "biembed-anchors": "anchors_command",
            "biembed-tokenizer": "tokenizer_command",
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
            ("indic-normalize", "--language"),
            ("lexicon", "extract"),
            ("anchors", "map"),
            ("tokenizer", "select"),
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

    def test_evaluate_alignment_outputs_aer(self, tmp_path, capsys):
        from bilingual_embeddings.evaluate_cli import evaluate_command

        predicted = tmp_path / "pred.align"
        sure = tmp_path / "sure.align"
        possible = tmp_path / "possible.align"
        predicted.write_text("0-0 1-1\n", encoding="utf-8")
        sure.write_text("0-0\n", encoding="utf-8")
        possible.write_text("0-0 1-1\n", encoding="utf-8")

        sys.argv = [
            "biembed-evaluate",
            "--task",
            "alignment",
            "--predicted",
            str(predicted),
            "--sure",
            str(sure),
            "--possible",
            str(possible),
        ]
        evaluate_command()
        output = capsys.readouterr().out
        assert '"aer": 0.0' in output
        assert '"precision": 1.0' in output

    def test_evaluate_lexicon_task_outputs_precision(self, tmp_path, capsys):
        from bilingual_embeddings.evaluate_cli import evaluate_command

        predicted = tmp_path / "pred.tsv"
        gold = tmp_path / "gold.tsv"
        predicted.write_text(
            "src_word\ttgt_word\tscore\tsrc_lang\ttgt_lang\tsource\tmetadata\n"
            "घर\thouse\t1.0\thin\teng\ttest\t\n",
            encoding="utf-8",
        )
        gold.write_text(
            "src_word\ttgt_word\tscore\tsrc_lang\ttgt_lang\tsource\tmetadata\n"
            "घर\thouse\t1.0\thin\teng\tgold\t\n",
            encoding="utf-8",
        )

        sys.argv = [
            "biembed-evaluate",
            "--task",
            "lexicon",
            "--predicted-lexicon",
            str(predicted),
            "--gold-lexicon",
            str(gold),
            "--k",
            "1",
        ]
        evaluate_command()
        assert '"precision@1": 1.0' in capsys.readouterr().out

    def test_indic_normalize_writes_output_and_stats(self, tmp_path, capsys):
        from bilingual_embeddings.indic_normalize_cli import indic_normalize_command

        inp = tmp_path / "hi.txt"
        out = tmp_path / "hin.norm.txt"
        inp.write_text("यह  वाक्य  है ।\n", encoding="utf-8")

        sys.argv = [
            "biembed-indic-normalize",
            "--language",
            "hi",
            "--input",
            str(inp),
            "--output",
            str(out),
        ]
        indic_normalize_command()

        assert out.read_text(encoding="utf-8") == "यह वाक्य है।\n"
        assert '"language": "hin"' in capsys.readouterr().out

    def test_lexicon_extract_writes_tsv(self, tmp_path):
        from bilingual_embeddings.lexicon_cli import lexicon_command

        src = tmp_path / "bho.txt"
        tgt = tmp_path / "hin.txt"
        out = tmp_path / "lexicon.tsv"
        src.write_text("हम घर जाई ।\n", encoding="utf-8")
        tgt.write_text("मैं घर जाऊँगा ।\n", encoding="utf-8")

        sys.argv = [
            "biembed-lexicon",
            "extract",
            "--source",
            str(src),
            "--target",
            str(tgt),
            "--source-lang",
            "bho",
            "--target-lang",
            "hi",
            "--output",
            str(out),
            "--min-score",
            "0.1",
        ]
        lexicon_command()

        text = out.read_text(encoding="utf-8")
        assert text.startswith("src_word\ttgt_word\tscore")
        assert "\tbho\thin\t" in text

    def test_lexicon_score_writes_rescored_entries(self, tmp_path):
        from bilingual_embeddings.lexicon_cli import lexicon_command

        inp = tmp_path / "lexicon.tsv"
        out = tmp_path / "scored.tsv"
        inp.write_text(
            "src_word\ttgt_word\tscore\tsrc_lang\ttgt_lang\tsource\tmetadata\n"
            "घर\tघर\t0.5\thin\thin\tparallel\t\n",
            encoding="utf-8",
        )

        sys.argv = ["biembed-lexicon", "score", "--input", str(inp), "--output", str(out)]
        lexicon_command()
        text = out.read_text(encoding="utf-8")
        assert "edit_similarity" in text
        assert "0.75000000" in text

    def test_anchors_map_and_mine_write_files(self, tmp_path):
        from bilingual_embeddings.anchors_cli import anchors_command
        from bilingual_embeddings.lexicon import LexiconEntry, write_lexicon

        src_vec = tmp_path / "src.vec"
        tgt_vec = tmp_path / "tgt.vec"
        lexicon = tmp_path / "seed.tsv"
        mapping = tmp_path / "mapping.npz"
        anchors = tmp_path / "anchors.tsv"
        src_vec.write_text("2 2\nघर 1 0\nकिताब 0 1\n", encoding="utf-8")
        tgt_vec.write_text("2 2\nhouse 1 0\nbook 0 1\n", encoding="utf-8")
        write_lexicon(
            [
                LexiconEntry("घर", "house", 1.0, "hin", "eng", "seed"),
                LexiconEntry("किताब", "book", 1.0, "hin", "eng", "seed"),
            ],
            lexicon,
        )

        sys.argv = [
            "biembed-anchors",
            "map",
            "--source-vectors",
            str(src_vec),
            "--target-vectors",
            str(tgt_vec),
            "--lexicon",
            str(lexicon),
            "--source-lang",
            "hi",
            "--target-lang",
            "en",
            "--output",
            str(mapping),
        ]
        anchors_command()
        assert mapping.exists()

        sys.argv = [
            "biembed-anchors",
            "mine",
            "--source-vectors",
            str(src_vec),
            "--target-vectors",
            str(tgt_vec),
            "--mapping",
            str(mapping),
            "--output",
            str(anchors),
            "--min-score",
            "0.99",
        ]
        anchors_command()
        text = anchors.read_text(encoding="utf-8")
        assert "घर\thouse" in text

    def test_anchors_train_fasttext_and_export_loss_data(self, tmp_path):
        from bilingual_embeddings.anchors_cli import anchors_command

        corpus = tmp_path / "corpus.txt"
        vectors = tmp_path / "vectors.txt"
        anchors = tmp_path / "anchors.tsv"
        loss_data = tmp_path / "anchors.jsonl"
        corpus.write_text("घर किताब घर\n", encoding="utf-8")

        sys.argv = [
            "biembed-anchors",
            "train-fasttext",
            "--corpus",
            str(corpus),
            "--output",
            str(vectors),
            "--dim",
            "4",
        ]
        anchors_command()
        assert vectors.exists()

        anchors.write_text(
            "src_word\ttgt_word\tscore\tsrc_lang\ttgt_lang\tsource\tmetadata\n"
            "घर\thouse\t1.0\thin\teng\tanchors\t\n",
            encoding="utf-8",
        )
        sys.argv = [
            "biembed-anchors",
            "export-loss-data",
            "--anchors",
            str(anchors),
            "--output",
            str(loss_data),
        ]
        anchors_command()
        assert '"src_word": "घर"' in loss_data.read_text(encoding="utf-8")

    def test_tokenizer_select_writes_jsonl(self, tmp_path, capsys):
        from bilingual_embeddings.tokenizer_cli import tokenizer_command

        corpus = tmp_path / "bho.txt"
        output = tmp_path / "tokens.jsonl"
        corpus.write_text("घर घर किताब\n", encoding="utf-8")

        sys.argv = [
            "biembed-tokenizer",
            "select",
            "--language",
            "bho",
            "--corpus",
            str(corpus),
            "--output",
            str(output),
            "--min-frequency",
            "1",
        ]
        tokenizer_command()

        text = output.read_text(encoding="utf-8")
        assert '"token": "घर"' in text
        assert '"language": "bho"' in capsys.readouterr().out

    def test_tokenizer_transplant_writes_npz_and_metadata(self, tmp_path, capsys):
        from bilingual_embeddings.tokenizer_cli import tokenizer_command
        from bilingual_embeddings.vocab.token_selection import TokenCandidate, write_token_candidates

        candidates = tmp_path / "tokens.jsonl"
        vectors = tmp_path / "vectors.txt"
        output = tmp_path / "init.npz"
        metadata = tmp_path / "init.json"
        write_token_candidates(
            [
                TokenCandidate("घर", 3.0, 3, "hin", ("corpus",)),
                TokenCandidate("किताब", 2.0, 2, "hin", ("corpus",)),
            ],
            candidates,
        )
        vectors.write_text("2 2\nघर 1 0\n##किताब 0 1\n", encoding="utf-8")

        sys.argv = [
            "biembed-tokenizer",
            "transplant",
            "--candidates",
            str(candidates),
            "--existing-vectors",
            str(vectors),
            "--output",
            str(output),
            "--metadata-output",
            str(metadata),
        ]
        tokenizer_command()

        assert output.exists()
        assert '"source": "exact"' in metadata.read_text(encoding="utf-8")
        assert '"tokens": 2' in capsys.readouterr().out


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
