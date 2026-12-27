"""Compare sentence gap recovery on held-out, line-aligned text."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from .assisted import WordVectors
from .gaps import gap_path
from .proposals import SentenceScores


def compare(source, target, dictionary, vectors, blocks=100, seed=42):
    if len(source) != len(target) or not 1 <= blocks <= len(source) // 10:
        raise ValueError("Supply equal-length files with ten rows per block")
    rng = random.Random(seed)
    scorers = {
        "baseline": SentenceScores(),
        "dictionary": SentenceScores(translations=dictionary),
        "vectors": SentenceScores(embeddings=vectors),
        "combined": SentenceScores(translations=dictionary, embeddings=vectors),
    }
    results = {name: dict(recovered=0, proposed=0, intact=0, surviving=0) for name in scorers}
    for index in rng.sample(range(len(source) // 10), blocks):
        start = index * 10
        a, b = source[start : start + 10], target[start : start + 10]
        k = rng.randrange(1, 9)
        for name, scorer in scorers.items():
            stats = results[name]
            stats["intact"] += sum(len(s) == 1 and s == t for s, t, _, _ in gap_path(a, b, scorer))
            for s, t, _, _ in gap_path(a, b[:k] + b[k + 1 :], scorer):
                stats["proposed"] += int(not t)
                stats["recovered"] += int(s == (k,) and not t)
                stats["surviving"] += int(len(s) == len(t) == 1 and s[0] == t[0] + (t[0] >= k))
    return dict(blocks=blocks, seed=seed, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "dictionary", "vectors"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--blocks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    hashes = {}

    def read(key):
        data = getattr(args, key).read_bytes()
        hashes[key] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")

    report = compare(
        read("source").splitlines(),
        read("target").splitlines(),
        json.loads(read("dictionary")),
        WordVectors(json.loads(read("vectors"))),
        args.blocks,
        args.seed,
    )
    print(json.dumps(dict(report, sha256=hashes), indent=2))


if __name__ == "__main__":
    main()
