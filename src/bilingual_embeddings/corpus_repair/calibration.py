"""Fit direction thresholds to independently labeled PyAlign samples."""

import argparse
from collections import defaultdict
import hashlib
import json
import unicodedata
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


def validate_sample(training, heldout, profile):
    """Evaluate decisive calls on independently labeled, disjoint examples."""

    def keys(row):
        yield ("id", row["id"])
        yield ("document", row["document_id"])
        for side in ("source", "target"):
            yield ("text", " ".join(unicodedata.normalize("NFC", row[side]).split()))

    used = {k for row in training for k in keys(row)}
    seen = set()
    results = {}
    for row in heldout:
        if row["id"] in seen or used.intersection(keys(row)):
            raise ValueError("Duplicate validation ID or overlap with calibration data")
        seen.add(row["id"])
        name = pair(row)
        if name not in profile["pairs"] or row["label"] not in (
            "expected",
            "reversed",
            "mixed",
            "uncertain",
        ):
            raise ValueError("Missing pair or invalid validation label")
        result = results.setdefault(
            name, dict(samples=0, calls=0, correct=0, missed_reversals=0, false_reversals=0)
        )
        label = classify(*evidence(row), profile["pairs"][name]["threshold"])
        result["samples"] += 1
        result["calls"] += int(label in ("expected", "reversed"))
        result["correct"] += int(label in ("expected", "reversed") and label == row["label"])
        result["missed_reversals"] += int(row["label"] == "reversed" and label != "reversed")
        result["false_reversals"] += int(row["label"] != "reversed" and label == "reversed")
    if not results:
        raise ValueError("Empty validation sample")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--minimum", type=int, default=10)
    parser.add_argument("--precision", type=float, default=0.95)
    parser.add_argument("--validation", type=Path)
    args = parser.parse_args()
    data = args.labels.read_bytes()
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    profile = fit(
        rows,
        args.minimum,
        args.precision,
    )
    profile["labels_sha256"] = hashlib.sha256(data).hexdigest()
    if args.validation:
        raw = args.validation.read_bytes()
        profile["validation"] = validate_sample(
            rows, [json.loads(line) for line in raw.splitlines() if line.strip()], profile
        )
        profile["validation_sha256"] = hashlib.sha256(raw).hexdigest()
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(profile, stream, indent=2)


if __name__ == "__main__":
    main()
