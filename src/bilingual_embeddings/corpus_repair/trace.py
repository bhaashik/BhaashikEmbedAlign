"""Trace both sides of sentence pairs to original document lines without changing text."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import unicodedata


def key(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


class DocumentIndex:
    def __init__(self, documents):
        self.index = {k: defaultdict(lambda: defaultdict(list)) for k in ("source", "target")}
        seen = set()
        for doc in documents:
            name = doc["document_id"]
            if not isinstance(name, str) or not name.strip() or name in seen:
                raise ValueError("Invalid or repeated document ID")
            seen.add(name)
            for side, table in self.index.items():
                if not isinstance(doc[side], list):
                    raise ValueError("Document sides must be arrays of original lines")
                for i, text in enumerate(doc[side], 1):
                    if key(text):
                        table[key(text)][name].append(i)

    def locate(self, row):
        candidates = []
        for order in ("listed", "reversed"):
            a, b = (key(row[k]) for k in ("source", "target"))
            if order == "reversed":
                a, b = b, a
            left = self.index["source"].get(a, {})
            right = self.index["target"].get(b, {})
            for name in sorted(left.keys() & right.keys()):
                candidates.append(
                    dict(
                        document_id=name,
                        order=order,
                        source_lines=left[name],
                        target_lines=right[name],
                    )
                )
        status = "missing" if not candidates else "ambiguous"
        if len(candidates) == 1:
            c = candidates[0]
            if c["order"] == "reversed":
                status = "reversed"
            elif len(c["source_lines"]) == len(c["target_lines"]) == 1:
                status = "same-line" if c["source_lines"] == c["target_lines"] else "offset"
        return dict(id=row["id"], status=status, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("documents", "pairs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()

    def read(path):
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)

    index = DocumentIndex(read(args.documents))
    seen = set()
    results = []
    for row in read(args.pairs):
        if row["id"] in seen:
            raise ValueError("Duplicate pair identity")
        seen.add(row["id"])
        results.append(json.dumps(index.locate(row), ensure_ascii=False))
    with args.output.open("x", encoding="utf8") as stream:
        for line in results:
            print(line, file=stream)


if __name__ == "__main__":
    main()
