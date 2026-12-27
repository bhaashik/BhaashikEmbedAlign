"""Report alignment strata and optional local NLLB source token coverage."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from .trace import key


def diagnose(rows, tokenizer=None, limit=128):
    if limit < 1:
        raise ValueError("Positive token limit required")
    groups = defaultdict(Counter)
    seen = set()
    for r in rows:
        if r["id"] in seen:
            raise ValueError("Duplicate ID")
        seen.add(r["id"])
        source, target = key(r["source"]), key(r["target"])
        pred = key(r["prediction"])
        src = r["source_lang"]
        route = src + "-" + r["target_lang"]
        info = r.get("parallel") or {}
        flags = info.get("flags", [])
        strata = ["all", "warnings" if flags else "unflagged" if info else "no-provenance"]
        if info.get("direction"):
            strata.append("direction-" + info["direction"]["label"])
        digits = lambda text: sorted(re.findall(r"\d+", text))
        counts = Counter(
            rows=1,
            empty=int(not pred),
            copied=int(pred == source),
            reference_match=int(pred == target),
            number_change=int(digits(source) != digits(pred)),
            reference_number_change=int(digits(source) != digits(target)),
            source_words=len(source.split()),
        )
        if tokenizer is not None:
            if src not in tokenizer.all_special_tokens:
                raise ValueError("Unsupported NLLB source tag")
            tokenizer.src_lang = src
            ids = tokenizer(source, truncation=False)["input_ids"]
            bare = tokenizer(source, truncation=False, add_special_tokens=False)["input_ids"]
            counts.update(
                source_pieces=len(bare),
                unknown_pieces=bare.count(tokenizer.unk_token_id),
                over_limit=int(len(ids) > limit),
            )
        for group in strata:
            groups[route + "/" + group].update(counts)
    if not seen:
        raise ValueError("No predictions")
    return dict(groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--nllb", type=Path)
    parser.add_argument("--limit", type=int, default=128)
    a = parser.parse_args()
    tok = None
    if a.nllb:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.nllb, local_files_only=True, trust_remote_code=False)
        if "NllbTokenizer" not in type(tok).__name__:
            raise ValueError("Expected NLLB tokenizer")
    with a.predictions.open(encoding="utf8") as stream:
        print(
            json.dumps(
                diagnose((json.loads(s) for s in stream if s.strip()), tok, a.limit), indent=2
            )
        )


if __name__ == "__main__":
    main()
