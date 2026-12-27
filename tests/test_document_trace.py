import pytest
from biembed.corpus_repair.trace import DocumentIndex


def test_trace():
    doc = dict(
        document_id="a",
        source=["é   one", "", "two", "three", "three"],
        target=["one", "dos", "", "tres"],
    )
    index = DocumentIndex([doc])

    def get(a, b):
        return index.locate(dict(id="r", source=a, target=b))

    assert get("e\u0301 one", "one")["status"] == "same-line"
    assert get("two", "dos")["status"] == "offset"
    assert get("dos", "two")["status"] == "reversed"
    assert get("three", "tres")["status"] == "ambiguous"
    assert get("", "")["status"] == "missing"
    index = DocumentIndex([doc, dict(doc, document_id="b")])
    assert get("two", "dos")["status"] == "ambiguous"
    with pytest.raises(ValueError):
        DocumentIndex([doc, doc])


def test_direction_cohorts():
    from biembed.corpus_repair.cohorts import cohorts

    rows = [
        dict(
            id=str(i),
            source=f"a{i}",
            target=f"b{i}",
            document_id=str(i // 2),
            source_lang="bho_Deva",
            target_lang="hin_Deva",
            parallel={"flags": []},
        )
        for i in range(8)
    ]
    a, b = cohorts(rows, 3)
    assert len(a) == len(b) == 3
    assert not set(r["document_id"] for r in a) & set(r["document_id"] for r in b)
    assert [a, b] == cohorts(rows, 3)
    with pytest.raises(ValueError):
        cohorts(rows, 5)
