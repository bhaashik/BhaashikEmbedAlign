"""Tokenized inputs for EmbeddingPipeline. Never silently truncate a parallel pair."""

import csv
from itertools import zip_longest
import json
from pathlib import Path


class MonolingualCorpusLoader:
    def __init__(self, config=None):
        self.config = config or {}

    def load(self, path):
        with Path(path).open(encoding="utf-8-sig") as stream:
            return [line.split() for line in stream]


class ParallelCorpusLoader(MonolingualCorpusLoader):
    def pairs(self, path):
        if isinstance(path, dict):
            mono = MonolingualCorpusLoader(self.config)
            yield from zip_longest(mono.load(path["source"]), mono.load(path["target"]))
            return
        path = Path(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if path.suffix.lower() == ".jsonl":
                for line in stream:
                    if line.strip():
                        row = json.loads(line)
                        yield row["source"].split(), row["target"].split()
            else:
                for columns in csv.reader(
                    stream, delimiter="," if path.suffix.lower() == ".csv" else "\t"
                ):
                    if len(columns) == 1:
                        columns = columns[0].split(" ||| ")
                    if len(columns) != 2:
                        raise ValueError("Expected two parallel text columns")
                    yield columns[0].split(), columns[1].split()

    def load(self, path):
        result = []
        for n, (source, target) in enumerate(self.pairs(path), 1):
            if not source or not target:
                raise ValueError(
                    f"Unmatched parallel record {n}. Review the corpus before training."
                )
            result.append((source, target))
        return result


class ComparableCorpusLoader(MonolingualCorpusLoader):
    """Read one tokenized document per file or one per line in a single file."""

    def load(self, path):
        folder = Path(path)
        if folder.is_dir():
            return [
                p.read_text(encoding="utf-8-sig").split()
                for p in sorted(folder.glob("*.txt"))
                if p.is_file()
            ]
        return super().load(path)
