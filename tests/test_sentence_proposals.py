import json

import numpy as np
import pytest

from bilingual_embeddings.corpus_repair.proposals import align, SentenceScores
from bilingual_embeddings.corpus_repair.sentence_aligner import DPSentenceAligner
from bilingual_embeddings.data.loaders import (
    ParallelCorpusLoader,
    MonolingualCorpusLoader,
    ComparableCorpusLoader,
)


def row(n, x, y, doc="d"):
    data = dict(format="bhaashik.parallel/1", corpus="c", method="preserve", score=None, flags=[])
    for k, text in zip(("source", "target"), (x, y)):
        data[k] = (
            []
            if text is None
            else [
                dict(
                    id=str(n) + k,
                    record_id=str(n),
                    document_id=doc,
                    paragraph=1,
                    start=0,
                    end=len(text),
                    raw=text,
                    text=text,
                )
            ]
        )
    return dict(id=str(n), source=x or "", target=y or "", parallel=data, document_id=doc)


def test_positions_and_legacy_result():
    dp = DPSentenceAligner(SentenceScores())
    for x, y, expected in [
        (["go"], ["a", "a"], "1:2"),
        (["go", "go"], ["go"], "2:1"),
        (["x"], [], "1:0"),
        ([], ["x"], "0:1"),
    ]:
        path = dp.align_path(x, y)
        assert len(path) == 1 and path[0][3] == expected
        assert path[0][:2] == (tuple(range(len(x))), tuple(range(len(y))))
    assert dp.align(["a"], [], False).unmatched_source == ["a"]
    assert dp.align(["a"], ["b"], False).pairs == [("a", "b")]
    assert dp.align_path([], []) == []


def test_reversal_preserves_original_indices(monkeypatch):
    dp = DPSentenceAligner(SentenceScores())
    monkeypatch.setattr(dp, "_detect_block_reversals", lambda *a: [(0, 2, 0, 2)])
    assert [t for s, t, _, _ in dp.align_path(["a", "b"], ["b", "a"], True)] == [(1,), (0,)]


def test_document_boundaries_repeats_empty_and_gap_accounting():
    rows = [row(1, "go", "a"), row(2, "go", None), row(3, "", ""), row(4, None, "b", "d2")]
    result = align(rows, "dp")
    assert len(result) == 3
    assert [s["record_id"] for s in result[0]["parallel"]["source"]] == ["1", "2"]
    assert "unmatched" in result[2]["parallel"]["flags"]
    assert result == align(rows, "dp")
    assert len(align(rows)) == 4
    assert align(rows, "preserve") == rows
    with pytest.raises(ValueError):
        align(rows, "dp", max_cells=1)
    with pytest.raises(ValueError):
        align([rows[0], rows[0]])
    with pytest.raises(ValueError):
        align([dict(rows[0], links=[[0, 0]])])
    with pytest.raises(ValueError):
        align([dict(rows[0], source="changed")])
    with pytest.raises(ValueError):
        align([dict(rows[0], document_id="other")])


def test_invalid_or_weak_scores():
    class Broken:
        def compute_similarity_matrix(self, *args):
            return np.array([[np.nan]])

    with pytest.raises(ValueError):
        align([row(1, "a", "b")], "dp", Broken())
    result = align([row(1, "a 1", "very long sentence 2")], "dp")
    assert {"numbers", "length-ratio", "low-score"} <= set(result[0]["parallel"]["flags"])
    assert SentenceScores({"a": "b"}).score("a", "b") == 1


def test_pipeline_readers(tmp_path):
    a = tmp_path / "a.txt"
    a.write_text("go home\n", encoding="utf8")
    b = tmp_path / "b.txt"
    b.write_text("घर जाओ\n", encoding="utf8")
    assert MonolingualCorpusLoader().load(a) == [["go", "home"]]
    assert len(ComparableCorpusLoader().load(tmp_path)) == 2
    pair = [(["go", "home"], ["घर", "जाओ"])]
    loader = ParallelCorpusLoader({})
    assert loader.load(dict(source=a, target=b)) == pair
    a.write_text("go\ngo\n")
    with pytest.raises(ValueError):
        loader.load(dict(source=a, target=b))
    f = tmp_path / "train.jsonl"
    f.write_text(json.dumps(dict(source="go home", target="घर जाओ")) + "\n")
    assert loader.load(f) == pair


@pytest.mark.parametrize("lang,text", [("bho","ई बा"),("mai","नहि अछि"),("mag","एगो हइ")])
def test_direction_is_advisory(lang, text):
    item = dict(row(1, "यह है", text), source_lang=lang+"_Deva", target_lang="hin_Deva")
    assert align([item], "preserve") == [item]
    flagged = align([item], "preserve", check_direction=True)[0]
    assert flagged["source"] == item["source"]
    assert "direction-reversed" in flagged["parallel"]["flags"]
    assert not item["parallel"]["flags"]
    item.update(source_lang="hin_Deva", target_lang=lang+"_Deva")
    assert align([item], "preserve", check_direction=True)[0]["parallel"]["direction"]["label"] == "expected"


@pytest.mark.parametrize("reverse", [False,True])
def test_internal_gap(reverse):
    from bilingual_embeddings.corpus_repair.gaps import gap_path
    a = ["first sentence", "missing text", "last sentence"]
    b = a[::2]
    if reverse:
        a,b=b,a
    path = gap_path(a,b,SentenceScores())
    assert [p[3] for p in path] == ["1:1", "0:1" if reverse else "1:0", "1:1"]
    for side, items in enumerate([a,b]):
        assert [i for p in path for i in p[side]] == list(range(len(items)))
    with pytest.raises(ValueError):
        gap_path(a,b,SentenceScores(),max_cells=1)


def test_gap_proposal_retains_identity_and_warnings():
    rows = [row(1, "start", "start"), row(2, "omitted", None), row(3, "end", "end")]
    rows[1]["parallel"]["flags"].append("duplicate-document")
    proposals = align(rows, "dp", gap_aware=True)
    gap = proposals[1]
    assert gap["parallel"]["source"] == rows[1]["parallel"]["source"]
    assert not gap["parallel"]["target"]
    assert {"gap", "unmatched", "duplicate-document"} <= set(gap["parallel"]["flags"])
    with pytest.raises(ValueError):
        align(rows, "line", gap_aware=True)


def test_realignment_retains_recovery_warning():
    item = row(1, "left", "right")
    item["parallel"]["flags"].append("trace-provisional")
    assert "trace-provisional" in align([item], "dp")[0]["parallel"]["flags"]
