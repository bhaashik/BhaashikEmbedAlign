"""Tests for extension evaluation helpers."""

import json

from bilingual_embeddings.evaluation.lexicon import evaluate_lexicon
from bilingual_embeddings.evaluation.reports import markdown_report, write_json_report
from bilingual_embeddings.evaluation.tokenization import evaluate_tokenization
from bilingual_embeddings.lexicon.io import LexiconEntry


class ToyTokenizer:
    unk_token = "[UNK]"

    def tokenize(self, word):
        if word == "unknown":
            return ["[UNK]"]
        return list(word)


def test_evaluate_lexicon_precision_coverage_and_mrr():
    predicted = [
        LexiconEntry("घर", "home", 0.9, "hin", "eng"),
        LexiconEntry("घर", "house", 0.8, "hin", "eng"),
        LexiconEntry("किताब", "book", 0.7, "hin", "eng"),
    ]
    gold = [
        LexiconEntry("घर", "house", 1.0, "hin", "eng"),
        LexiconEntry("किताब", "book", 1.0, "hin", "eng"),
    ]

    metrics = evaluate_lexicon(predicted, gold, k_values=[1, 2]).to_dict()

    assert metrics["precision@1"] == 0.5
    assert metrics["precision@2"] == 1.0
    assert metrics["coverage"] == 1.0
    assert metrics["mrr"] == 0.75


def test_evaluate_tokenization_reports_fertility_and_unk_rate():
    metrics = evaluate_tokenization(ToyTokenizer(), ["ab unknown"]).to_dict()

    assert metrics["words"] == 2
    assert metrics["subwords"] == 3
    assert metrics["unk_words"] == 1
    assert metrics["fertility"] == 1.5
    assert metrics["unk_rate"] == 0.5


def test_report_helpers_write_json_and_markdown(tmp_path):
    json_path = tmp_path / "report.json"

    write_json_report({"b": 2, "a": 1}, json_path)
    markdown = markdown_report("Experiment", {"baseline": {"aer": 0.2}})

    assert json.loads(json_path.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
    assert "# Experiment" in markdown
    assert "`aer`" in markdown
