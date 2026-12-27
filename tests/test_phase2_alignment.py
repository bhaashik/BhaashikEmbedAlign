import numpy as np
import pytest
from biembed.corpus_repair.assisted import WordVectors
from biembed.corpus_repair.calibration import fit
from biembed.corpus_repair.direction import annotate
from biembed.corpus_repair.proposals import SentenceScores
from biembed.corpus_repair.gaps import gap_path


def test_assistance():
    v = WordVectors(dict(source={"a": [1, 0], "b": [0, 1]}, target={"x": [1, 0], "y": [0, 1]}))
    scores = SentenceScores(embeddings=v, translations={"a": ["x", "also x"], "b": "y"})
    mat = scores.compute_similarity_matrix(["a", "b"], ["x", "y"])
    assert np.allclose(mat, [[1, 0.105], [0.105, 1]])
    assert scores.score("a", "also x") > scores.score("a", "xray")
    assert scores.compute_similarity_matrix(["z"], ["zz"])[0, 0] == pytest.approx(0.5)
    assert gap_path(["a", "b"], ["y"], scores)[0][3] == "1:0"
    with pytest.raises(ValueError):
        WordVectors(dict(source={"a": [1]}, target={"b": [1, 2]}))
    with pytest.raises(ValueError):
        SentenceScores(translations={"a": []})


def test_calibrate():
    row = dict(
        source_lang="bho_Deva",
        target_lang="hin_Deva",
        source="ई बा",
        target="यह है",
        id="a",
        label="expected",
        parallel=dict(flags=[]),
    )
    other = dict(row, id="b", source="बा", target="है", label="mixed")
    profile = fit([row, other], 1, 1)
    assert profile["pairs"]["bho-hin"]["threshold"] == 4
    assert annotate([other], profile)[0]["parallel"]["direction"]["label"] == "uncertain"
    assert annotate([row], profile)[0]["parallel"]["direction"]["label"] == "expected"
    assert annotate([row], fit([row]))[0]["parallel"]["flags"] == ["direction-uncertain"]
    with pytest.raises(ValueError):
        fit([row, row])
    with pytest.raises(ValueError):
        annotate([dict(row, source_lang="mai")], profile)
