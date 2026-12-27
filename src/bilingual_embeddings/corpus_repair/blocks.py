"""Find recurring consecutive bilingual blocks for conservative group review."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from .recovery import positions, recover
from .trace import key


def repeated(traces, rows):
    """Return one representative per repeated pair, retaining every possible document."""
    if [r["id"] for r in rows] != [t["id"] for t in traces]:
        raise ValueError("Ordered trace and corpus IDs must match")
    claimed = {item["id"] for item in recover(traces)}
    groups = defaultdict(list)
    opts = [positions(t) for t in traces]
    for i, row in enumerate(rows):
        groups[key(row["source"]), key(row["target"])].append(i)
    result = []
    for texts, indices in groups.items():
        if len(indices) < 2 or "" in texts or texts[0] == texts[1]:
            continue
        if any(
            traces[i]["status"] != "ambiguous"
            or rows[i]["id"] in claimed
            or any(c["order"] != "listed" for c in traces[i]["candidates"])
            for i in indices
        ):
            continue
        candidates = opts[indices[0]]
        if len(candidates) != len(indices) or any(opts[i] != candidates for i in indices):
            continue
        # A repeated sequence may appear anywhere in the archive. Require
        # the same three consecutive matching lines at every possible location.
        for start in (-1, -2, 0):
            if any(i + start < 0 or i + start + 2 >= len(rows) for i in indices):
                continue
            if all(
                (doc, n + delta) in opts[i + delta]
                for i in indices
                for doc, n in candidates
                for delta in range(start, start + 3)
            ):
                doc, n = min(candidates)
                result.append(
                    dict(
                        id=rows[indices[0]]["id"],
                        document_id=doc,
                        line=n,
                        method="repeated-block",
                        documents=sorted(
                            {c["document_id"] for i in indices for c in traces[i]["candidates"]}
                        ),
                        member_ids=[rows[i]["id"] for i in indices],
                        positions=sorted(candidates),
                    )
                )
                break
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("trace", "pairs", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()

    def read(path):
        return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]

    result = repeated(read(args.trace), read(args.pairs))
    with args.output.open("x", encoding="utf8") as stream:
        for row in result:
            print(json.dumps(row, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
