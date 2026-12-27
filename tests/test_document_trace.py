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


def test_recover():
    from biembed.corpus_repair.recovery import recover

    def candidate(doc, n):
        return dict(document_id=doc, source_lines=[n], target_lines=[n], order="listed")

    rows = [dict(id=str(i), status="same-line", candidates=[candidate("d", i)]) for i in (1, 2, 3)]
    mid = rows[1]
    mid["status"] = "ambiguous"
    mid["candidates"].append(candidate("b", 4))
    assert recover(rows)[0]["method"] == "adjacent-context"
    assert not recover(rows[1:])
    mid["candidates"].pop()
    mid["candidates"][0]["target_lines"].append(3)
    assert recover(rows)[0]["line"] == 2
    assert not recover(rows + [dict(mid, id="extra")])
    with pytest.raises(ValueError):
        recover(rows + [mid])


def test_repeated_blocks():
    from biembed.corpus_repair.blocks import repeated

    docs = [dict(document_id=d, source=list("abc"), target=list("xyz")) for d in ("A", "B")]
    index = DocumentIndex(docs)
    rows = [dict(id=str(i), source=x, target=y) for i, (x, y) in enumerate(zip("abcabc", "xyzxyz"))]
    trace = [index.locate(r) for r in rows]
    proposals = repeated(trace, rows)
    assert len(proposals) == 3 and proposals[1]["member_ids"] == ["1", "4"]
    assert proposals[0]["documents"] == ["A", "B"]
    assert not repeated(trace[:3], rows[:3])
    with pytest.raises(ValueError):
        repeated(trace, rows[::-1])
    trace[1]["candidates"][0]["order"] = "reversed"
    assert not repeated(trace, rows)
