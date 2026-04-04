#!/usr/bin/env python3
"""Train bilingual word embeddings from NLLB parallel data.

For each language pair, this script:
1. Trains FastText word vectors on the monolingual side of NLLB data.
2. Learns an orthogonal (Procrustes) mapping from source to target space
   using the parallel sentences as a seed dictionary.
3. Saves the vectors (.bin) and mapping (.npz) to models/bilingual/.

Usage:
    python scripts/train_bilingual_embeddings.py [--pair bho-hin|mag-hin|mai-hin]
"""
import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

NLLB_DIR = PROJECT_ROOT / "input" / "nllb-parallel"
MODELS_DIR = PROJECT_ROOT / "models" / "bilingual"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Map pair name -> (src_lang, tgt_lang, src_file, tgt_file)
PAIR_CONFIG = {
    "bho-hin": {
        "src_lang": "bho",
        "tgt_lang": "hi",
        "src_file": NLLB_DIR / "bho-hi" / "NLLB.bho-hi.bho",
        "tgt_file": NLLB_DIR / "bho-hi" / "NLLB.bho-hi.hi",
    },
    "mag-hin": {
        "src_lang": "mag",
        "tgt_lang": "hi",
        "src_file": NLLB_DIR / "hi-mag" / "NLLB.hi-mag.mag",
        "tgt_file": NLLB_DIR / "hi-mag" / "NLLB.hi-mag.hi",
    },
    "mai-hin": {
        "src_lang": "mai",
        "tgt_lang": "hi",
        "src_file": NLLB_DIR / "hi-mai" / "NLLB.hi-mai.mai",
        "tgt_file": NLLB_DIR / "hi-mai" / "NLLB.hi-mai.hi",
    },
}


def train_fasttext(
    corpus_file: Path,
    output_path: Path,
    dim: int = 200,
    epoch: int = 5,
    min_count: int = 5,
) -> Path:
    """Train FastText skip-gram embeddings on a monolingual corpus."""
    bin_path = output_path.with_suffix(".bin")
    if bin_path.exists():
        logger.info("Reusing existing model: %s", bin_path)
        return bin_path

    import fasttext

    logger.info(
        "Training FastText (dim=%d, epoch=%d) on %s ...", dim, epoch, corpus_file
    )
    model = fasttext.train_unsupervised(
        str(corpus_file),
        model="skipgram",
        dim=dim,
        epoch=epoch,
        minCount=min_count,
        thread=os.cpu_count() or 4,
        verbose=2,
    )
    model.save_model(str(bin_path))
    logger.info("Saved FastText model to %s", bin_path)
    return bin_path


def load_fasttext(path: Path):
    import fasttext

    return fasttext.load_model(str(path))


def extract_parallel_word_pairs(
    src_model,
    tgt_model,
    src_file: Path,
    tgt_file: Path,
    max_pairs: int = 100_000,
):
    """Extract aligned word-vector pairs from parallel sentences."""
    src_vecs = []
    tgt_vecs = []
    seen = set()
    count = 0

    with open(src_file, encoding="utf-8") as sf, open(
        tgt_file, encoding="utf-8"
    ) as tf:
        for src_line, tgt_line in zip(sf, tf):
            src_words = src_line.strip().split()
            tgt_words = tgt_line.strip().split()
            if not src_words or not tgt_words:
                continue

            for sw, tw in zip(src_words, tgt_words):
                key = (sw.lower(), tw.lower())
                if key in seen:
                    continue
                seen.add(key)
                src_vecs.append(src_model.get_word_vector(sw))
                tgt_vecs.append(tgt_model.get_word_vector(tw))
                count += 1
                if count >= max_pairs:
                    break
            if count >= max_pairs:
                break

    logger.info("Extracted %d word-pair vectors for Procrustes.", len(src_vecs))
    return np.array(src_vecs, dtype=np.float32), np.array(tgt_vecs, dtype=np.float32)


def train_procrustes(src_vecs: np.ndarray, tgt_vecs: np.ndarray) -> np.ndarray:
    """Learn orthogonal mapping W such that src_vecs @ W ≈ tgt_vecs.

    Returns W of shape (dim, dim).
    """
    from bilingual_embeddings.alignment.mapping import OrthogonalMapper

    mapper = OrthogonalMapper(config={})
    mapper.learn_mapping(src_vecs, tgt_vecs)
    return mapper


def save_mapping(mapper, path: Path) -> None:
    """Save Procrustes mapping to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mapper.save(str(path))
    logger.info("Saved mapping to %s", path)


def process_pair(pair_name: str, dim: int = 200, epoch: int = 5) -> None:
    cfg = PAIR_CONFIG[pair_name]
    src_lang = cfg["src_lang"]
    tgt_lang = cfg["tgt_lang"]
    src_file = cfg["src_file"]
    tgt_file = cfg["tgt_file"]

    if not src_file.exists() or not tgt_file.exists():
        logger.error(
            "NLLB data not found for %s. Expected:\n  %s\n  %s",
            pair_name,
            src_file,
            tgt_file,
        )
        return

    pair_dir = MODELS_DIR / pair_name
    pair_dir.mkdir(parents=True, exist_ok=True)

    # Train FastText for each language
    src_model_path = pair_dir / f"fasttext.{src_lang}.bin"
    tgt_model_path = pair_dir / f"fasttext.{tgt_lang}.bin"

    train_fasttext(src_file, src_model_path, dim=dim, epoch=epoch)
    train_fasttext(tgt_file, tgt_model_path, dim=dim, epoch=epoch)

    # Load models
    logger.info("Loading FastText models ...")
    src_model = load_fasttext(src_model_path)
    tgt_model = load_fasttext(tgt_model_path)

    # Extract word-pair vectors
    src_vecs, tgt_vecs = extract_parallel_word_pairs(
        src_model, tgt_model, src_file, tgt_file
    )

    # Train Procrustes
    logger.info("Training Procrustes mapping (%s -> %s) ...", src_lang, tgt_lang)
    mapper = train_procrustes(src_vecs, tgt_vecs)

    # Save mapping
    mapping_path = pair_dir / f"procrustes.{src_lang}-{tgt_lang}.npz"
    save_mapping(mapper, mapping_path)

    logger.info(
        "Done: %s  ->  models at %s",
        pair_name,
        pair_dir,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train bilingual FastText + Procrustes embeddings from NLLB data."
    )
    parser.add_argument(
        "--pair",
        choices=list(PAIR_CONFIG.keys()) + ["all"],
        default="all",
        help="Language pair to process (default: all)",
    )
    parser.add_argument(
        "--dim",
        type=int,
        default=200,
        help="FastText embedding dimension (default: 200)",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=5,
        help="FastText training epochs (default: 5)",
    )
    args = parser.parse_args()

    pairs = list(PAIR_CONFIG.keys()) if args.pair == "all" else [args.pair]
    for pair in pairs:
        logger.info("=" * 60)
        logger.info("Processing pair: %s", pair)
        logger.info("=" * 60)
        process_pair(pair, dim=args.dim, epoch=args.epoch)


if __name__ == "__main__":
    main()
