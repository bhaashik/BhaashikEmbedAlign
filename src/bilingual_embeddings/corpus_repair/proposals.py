"""Align prepared Bhaashik parallel JSONL one document and paragraph at a time."""

import argparse
from collections import Counter
from itertools import groupby, zip_longest
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np

from .direction import annotate
from .assisted import WordVectors, dictionary, tokens
from .gaps import gap_path
from .sentence_aligner import DPSentenceAligner

SIDES = ("source", "target")
FIELDS = (
    "document_id",
    "source_lang",
    "target_lang",
    "domain",
    "license",
    "provenance",
)
VERSION = "bhaashik.parallel/1"


class SentenceScores:
    """Length, optional bilingual glossary and optional embedding similarities."""

    def __init__(self, glossary=None, embeddings=None, *, translations=None):
        self.translations = dictionary(translations) if translations is not None else None
        self.glossary = glossary
        self.embeddings = embeddings

    def score(self, a, b):
        length = min(len(a), len(b)) / max(1, len(a), len(b))
        if self.translations is not None:
            matches = [self.translations[w] for w in set(tokens(a)) if w in self.translations]
            if matches:
                target = " " + " ".join(tokens(b)) + " "
                hits = sum(
                    any(" " + word + " " in target for word in options) for options in matches
                )
                return 0.35 * length + 0.65 * hits / len(matches)
        if self.glossary is None:
            return length
        words = {self.glossary[w] for w in a.split() if w in self.glossary}
        if not words:
            return 0.5 * length
        return 0.35 * length + 0.65 * len(words.intersection(b.split())) / len(words)

    def compute_similarity_matrix(self, source, target):
        scores = np.array([[self.score(a, b) for b in target] for a in source])
        if self.embeddings is not None:
            semantic = self.embeddings.compute_similarity_matrix(source, target)
            if isinstance(self.embeddings, WordVectors):
                semantic = np.where(np.isnan(semantic), scores, semantic)
            scores = 0.3 * scores + 0.7 * semantic
        return scores


def boundary(row):
    info = row["parallel"]
    return (
        info["corpus"],
        *(row.get(k) for k in FIELDS),
        next(s["paragraph"] for k in SIDES for s in info[k]),
        # Explicit blank fields are boundaries. A missing tail (no segment)
        # is still eligible for a 1:2 or 2:1 proposal.
        (row["id"] if any(not s["text"].strip() for k in SIDES for s in info[k]) else None),
    )


def validate(rows, prepared=False):
    seen = set()
    ids = set()
    for row in rows:
        info = row["parallel"]
        if (
            info["format"] != VERSION
            or not row["document_id"]
            or row["id"] in ids
            or not any(info[k] for k in SIDES)
        ):
            raise ValueError("Invalid proposal or duplicate ID")
        ids.add(row["id"])
        for k in SIDES:
            if prepared and (
                info["method"] != "preserve" or "".join(s["text"] for s in info[k]) != row[k]
            ):
                raise ValueError("Realign only original prepared rows with matching text")
            for s in info[k]:
                if unicodedata.normalize("NFC", s["raw"]) != s["text"] or s["end"] - s[
                    "start"
                ] != len(s["raw"]):
                    raise ValueError("Invalid original text or offsets")
                if s["id"] in seen or s["document_id"] != row["document_id"]:
                    raise ValueError("Duplicate or misplaced segment")
                seen.add(s["id"])
    return seen


def align(
    rows,
    method="line",
    scorer=None,
    threshold=0.55,
    reversals=False,
    max_cells=1000000,
    *,
    gap_aware=False,
    band=24,
    check_direction=False,
):
    """Preserve existing links or explicitly opt into local realignment."""
    expected = validate(rows, prepared=method != "preserve")
    if not expected or not math.isfinite(threshold):
        raise ValueError("Empty input or invalid threshold")
    if gap_aware and (method != "dp" or reversals):
        raise ValueError("Gap-aware alignment needs dp without block reversal")
    if method == "preserve":
        return annotate(rows) if check_direction else rows
    if method not in ("line", "dp"):
        raise ValueError("Choose preserve, line or dp")
    scorer = scorer or SentenceScores()
    output = []
    for _, block in groupby(rows, boundary):
        block = list(block)
        if any("links" in r or "prediction" in r for r in block):
            raise ValueError("Use preserve with annotated or prediction records")
        meta = {k: block[0][k] for k in FIELDS if k in block[0]}
        corpus = block[0]["parallel"]["corpus"]
        src, tgt = ([s for r in block for s in r["parallel"][k]] for k in SIDES)
        a, b = ([s["text"].strip() for s in parts] for parts in (src, tgt))
        if method == "line":
            path = [
                (
                    (i,) if i is not None else (),
                    (j,) if j is not None else (),
                    None,
                    "line",
                )
                for i, j in zip_longest(range(len(a)), range(len(b)))
            ]
        elif gap_aware:
            path = gap_path(a, b, scorer, band, max_cells)
        else:
            if (len(a) + 1) * (len(b) + 1) > max_cells:
                raise ValueError("DP matrix too large. Split the document into paragraphs.")
            path = DPSentenceAligner(scorer).align_path(a, b, reversals)
        reordered = [j for _, indices, _, _ in path for j in indices] != list(range(len(tgt)))
        inherited = {
            s["id"]: {
                f
                for f in r["parallel"]["flags"]
                if f == "duplicate-document"
                or f.endswith("-language")
                or f.startswith(("direction-", "trace-"))
            }
            for r in block
            for k in SIDES
            for s in r["parallel"][k]
        }
        for si, ti, score, _ in path:
            parts = {"source": [src[i] for i in si], "target": [tgt[j] for j in ti]}
            key = json.dumps([[s["id"] for s in parts[k]] for k in SIDES])
            row = dict(meta, id=corpus + ":" + hashlib.sha256(key.encode()).hexdigest()[:24])
            for k in SIDES:
                row[k] = " ".join(s["text"].strip() for s in parts[k])
            x, y = row["source"], row["target"]
            flags = {flag for k in SIDES for seg in parts[k] for flag in inherited[seg["id"]]}
            if gap_aware and (not si or not ti):
                flags.add("gap")
            if reordered:
                flags.add("reordered")
            if not x or not y:
                flags.add("unmatched")
                score = None
            else:
                if x == y:
                    flags.add("identical")
                if max(len(x), len(y)) > 3 * min(len(x), len(y)):
                    flags.add("length-ratio")
                if sorted(re.findall(r"\d+", x)) != sorted(re.findall(r"\d+", y)):
                    flags.add("numbers")
                if score is not None and score < threshold:
                    flags.add("low-score")
            if len(si) != 1 or len(ti) != 1:
                flags.add("segmentation")
            for k in SIDES:
                if any(s["text"] != s["raw"] for s in parts[k]):
                    flags.add("unicode")
                if any(
                    s["raw"] != s["raw"].strip() or re.search(r"\s{2,}", s["raw"])
                    for s in parts[k]
                ):
                    flags.add("whitespace")
                if (
                    row.get(k + "_lang", "").endswith("_Deva")
                    and row[k]
                    and not re.search("[\u0900-\u097f]", row[k])
                ):
                    flags.add(k + "-script")
            row["parallel"] = dict(
                parts,
                corpus=corpus,
                method=method,
                format=VERSION,
                score=score,
                flags=sorted(flags),
            )
            output.append(row)
    if validate(output) != expected:
        raise ValueError("Alignment lost or invented a segment")
    counts = Counter((r["source"], r["target"]) for r in output)
    for r in output:
        if counts[r["source"], r["target"]] > 1:
            r["parallel"]["flags"].append("duplicate")
    return annotate(output) if check_direction else output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--method", choices=["line", "preserve", "dp"], default="line")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--gap-aware", action="store_true")
    parser.add_argument("--band", type=int, default=24)
    parser.add_argument("--check-direction", action="store_true")
    parser.add_argument("--reversals", action="store_true")
    parser.add_argument(
        "--glossary", type=Path, help="JSON mapping source words to target words"
    )
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--direction-profile", type=Path)
    args = parser.parse_args()
    if (args.dictionary or args.vectors) and args.method != "dp":
        parser.error("Dictionary and vectors require dp")
    if args.dictionary and args.glossary:
        parser.error("Choose one dictionary format")
    hashes = {}

    def resource(path, name):
        raw = path.read_bytes()
        hashes[name + "_sha256"] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    if (args.glossary or args.reversals) and args.method != "dp":
        parser.error("Glossaries and reversals require dp")
    data = args.input.read_bytes()
    rows = [json.loads(line) for line in data.decode("utf8").split("\n") if line.strip()]
    glossary = args.glossary.read_bytes() if args.glossary else None
    scorer = SentenceScores(
        json.loads(glossary) if glossary is not None else None,
        WordVectors(resource(args.vectors, "vectors")) if args.vectors else None,
        translations=resource(args.dictionary, "dictionary") if args.dictionary else None,
    )
    result = align(
        rows,
        args.method,
        scorer,
        args.threshold,
        args.reversals,
        gap_aware=args.gap_aware,
        band=args.band,
        check_direction=args.check_direction and not args.direction_profile,
    )
    if args.direction_profile:
        profile = resource(args.direction_profile, "profile")
        profile["sha256"] = hashes["profile_sha256"]
        result = annotate(result, profile)
    if args.method != "preserve":
        config = dict(
            input_sha256=hashlib.sha256(data).hexdigest(),
            threshold=args.threshold,
            reversals=args.reversals,
            glossary_sha256=(
                hashlib.sha256(glossary).hexdigest() if glossary is not None else None
            ),
        )
        config.update(hashes)
        if args.gap_aware:
            config.update(gap_aware=True, band=args.band)
        for row in result:
            row["parallel"]["config"] = config
    text = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in result
    )
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(text)
    print(
        json.dumps(
            dict(
                rows=len(result),
                flags=Counter(f for r in result for f in r["parallel"]["flags"]),
            )
        )
    )


if __name__ == "__main__":
    main()
