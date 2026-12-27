"""Suggest document positions from complete, ordered bilingual traces."""

import argparse
from collections import Counter
import json
from pathlib import Path


def positions(trace):
    return {
        (c["document_id"], line)
        for c in trace["candidates"]
        if c["order"] == "listed"
        for line in set(c["source_lines"]).intersection(c["target_lines"])
    }


def recover(traces):
    """Only adjacent archive rows can support a consecutive three-line run."""
    if len({t["id"] for t in traces}) != len(traces):
        raise ValueError("Duplicate trace ID")
    options = list(map(positions, traces))
    claims = Counter()
    output = []
    for i, t in enumerate(traces):
        if t["status"] == "same-line":
            claims.update(options[i])
            continue
        if t["status"] != "ambiguous":
            continue
        choices = options[i]
        if any(c["order"] != "listed" for c in t["candidates"]):
            continue
        if len(choices) == 1:
            method = "unique-intersection"
        else:
            if not 0 < i < len(options) - 1:
                continue
            choices = {
                (doc, n)
                for doc, n in choices
                if (doc, n - 1) in options[i - 1] and (doc, n + 1) in options[i + 1]
            }
            if len(choices) != 1:
                continue
            method = "adjacent-context"
        doc, n = next(iter(choices))
        claims[doc, n] += 1
        output.append(
            dict(
                id=t["id"],
                document_id=doc,
                line=n,
                method=method,
                documents=sorted({c["document_id"] for c in t["candidates"]}),
            )
        )
    return [item for item in output if claims[item["document_id"], item["line"]] == 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    items = recover([json.loads(s) for s in args.trace.read_bytes().splitlines() if s.strip()])
    with args.output.open("x", encoding="utf8") as stream:
        for item in items:
            print(json.dumps(item, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
