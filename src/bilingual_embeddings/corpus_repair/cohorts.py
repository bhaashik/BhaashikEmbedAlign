"""Sample disjoint direction review queues from reserved, document-traced pairs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from .trace import key
from .direction import pair, evidence, annotate


def cohorts(rows, limit=100, seed=42):
    if not rows or limit < 1:
        raise ValueError("Supply rows and positive quota")
    seen = set()
    docs = defaultdict(list)
    routes = set()
    for row in rows:
        doc = row["document_id"]
        if (
            not doc.strip()
            or doc.startswith("unresolved-")
            or row["id"] in seen
            or evidence(row) is None
        ):
            raise ValueError("Require traced, uniquely identified BMM pairs")
        seen.add(row["id"])
        routes.add(pair(row))
        docs[doc].append(row)
    rng = random.Random(seed)
    names = sorted(docs)
    for _ in range(100):
        rng.shuffle(names)
        used = set()
        result = [[], []]
        for i, queue in enumerate(result):
            pool = [row for doc in names[i::2] for row in docs[doc]]
            rng.shuffle(pool)
            counts = defaultdict(int)
            for row in pool:
                route = pair(row)
                texts = {key(row[k]).casefold() for k in ("source", "target")}
                if counts[route] >= limit or len(texts) != 2 or "" in texts or texts & used:
                    continue
                queue.append(row)
                counts[route] += 1
                used.update(texts)
        if all(len(q) == limit * len(routes) for q in result):
            return [annotate(q) for q in result]
    raise ValueError(
        "Cannot fill document-disjoint cohorts. Reduce the quota or supply more documents."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reserved", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.reserved.read_bytes().splitlines() if s.strip()]
    batches = cohorts(rows, args.limit, args.seed)
    args.output.mkdir()
    for name, batch in zip(("calibration", "validation"), batches):
        with (args.output / (name + ".jsonl")).open("x", encoding="utf8") as stream:
            for row in batch:
                print(json.dumps(row, ensure_ascii=False), file=stream)


if __name__ == "__main__":
    main()
