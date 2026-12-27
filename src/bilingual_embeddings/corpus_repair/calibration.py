"""Fit direction thresholds to independently labeled PyAlign samples."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from .direction import evidence, classify, pair


def fit(rows, minimum=10, precision=0.95):
    if minimum < 1 or not 0 < precision <= 1:
        raise ValueError("Invalid support or precision")
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        votes = evidence(r)
        if votes is None or r["label"] not in ("expected", "reversed", "mixed", "uncertain"):
            raise ValueError("Unsupported language or label")
        if r["id"] in seen:
            raise ValueError("Repeated sample ID")
        seen.add(r["id"])
        groups[pair(r)].append((votes, r["label"]))
    if not groups:
        raise ValueError("Empty calibration set")
    result = {}
    for key, items in groups.items():
        # Lower thresholds have greater coverage. Abstain if none qualifies.
        result[key] = dict(threshold=None, samples=len(items), calls=0, correct=0)
        for limit in sorted({abs(a + b) for (a, b), _ in items if a * b > 0}):
            calls = correct = 0
            for votes, truth in items:
                label = classify(*votes, limit)
                if label in ("expected", "reversed"):
                    calls += 1
                    correct += label == truth
            if calls >= minimum and correct / calls >= precision:
                result[key].update(threshold=limit, calls=calls, correct=correct)
                break
    return dict(format="direction/1", minimum=minimum, precision=precision, pairs=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum", type=int, default=10)
    parser.add_argument("--precision", type=float, default=0.95)
    args = parser.parse_args()
    data = args.labels.read_bytes()
    profile = fit(
        [json.loads(line) for line in data.splitlines() if line.strip()],
        args.minimum,
        args.precision,
    )
    profile["labels_sha256"] = hashlib.sha256(data).hexdigest()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(profile, stream, indent=2)


if __name__ == "__main__":
    main()
