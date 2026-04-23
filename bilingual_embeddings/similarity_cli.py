"""CLI entry point for bilingual sentence similarity (``biembed-similarity``).

Computes per-pair cosine similarity between source and target sentences using
either LaBSE (multilingual sentence embeddings) or the project's own bilingual
FastText + Procrustes mapping.

Usage examples::

    # LaBSE similarity (recommended for most language pairs)
    biembed-similarity --src src.txt --tgt tgt.txt --model labse --device cuda

    # Project's bilingual FastText + Procrustes (faster, no GPU required)
    # Models are under $BASE_DIR/models/fasttext/ if trained outside this repo,
    # or models/bilingual/{pair}/ if trained with scripts/train_bilingual_embeddings.py.
    biembed-similarity --src src.txt --tgt tgt.txt \\
        --model bilingual \\
        --src-lang mai --tgt-lang hin \\
        --src-emb models/bilingual/mai-hin/fasttext.mai.bin \\
        --tgt-emb models/bilingual/mai-hin/fasttext.hi.bin \\
        --mapping models/bilingual/mai-hin/procrustes.mai-hi.npz

    # Filter pairs below threshold and write to TSV
    biembed-similarity --src src.txt --tgt tgt.txt --model labse \\
        --threshold 0.5 --output high_quality.tsv --stats
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Model backends
# ---------------------------------------------------------------------------


class _LaBSEBackend:
    """LaBSE (Language-agnostic BERT Sentence Embeddings) via sentence-transformers."""

    def __init__(self, device: str, batch_size: int) -> None:
        self.device = device
        self.batch_size = batch_size
        self._model = None

    def load(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed: "
                "pip install sentence-transformers"
            )
        model_id = "sentence-transformers/LaBSE"
        print(f"Loading LaBSE ({model_id}) on {self.device} ...", file=sys.stderr)
        self._model = SentenceTransformer(model_id, device=self.device)

    def encode(self, sentences: List[str]) -> np.ndarray:
        return self._model.encode(
            sentences,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            device=self.device,
        )

    def score_pairs(self, src_sents: List[str], tgt_sents: List[str]) -> np.ndarray:
        all_sents = src_sents + tgt_sents
        all_embs = self._model.encode(
            all_sents,
            batch_size=self.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            device=self.device,
        )
        n = len(src_sents)
        src_embs = all_embs[:n]
        tgt_embs = all_embs[n:]
        # Already L2-normalised → dot product = cosine similarity
        return (src_embs * tgt_embs).sum(axis=1)


class _BilingualBackend:
    """FastText + Procrustes mapping (project's own bilingual embeddings)."""

    def __init__(
        self,
        src_lang: str,
        tgt_lang: str,
        src_emb_path: str,
        tgt_emb_path: str,
        mapping_path: str,
        batch_size: int,
    ) -> None:
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.src_emb_path = src_emb_path
        self.tgt_emb_path = tgt_emb_path
        self.mapping_path = mapping_path
        self.batch_size = batch_size

        self._src_model = None
        self._tgt_model = None
        self._mapping = None  # dict with W, s_mu, t_mu

    def load(self) -> None:
        try:
            import fasttext
        except ImportError:
            raise ImportError("fasttext not installed: pip install fasttext-wheel")

        print(f"Loading src FastText: {self.src_emb_path}", file=sys.stderr)
        self._src_model = fasttext.load_model(self.src_emb_path)
        print(f"Loading tgt FastText: {self.tgt_emb_path}", file=sys.stderr)
        self._tgt_model = fasttext.load_model(self.tgt_emb_path)

        print(f"Loading Procrustes mapping: {self.mapping_path}", file=sys.stderr)
        data = np.load(self.mapping_path)
        self._mapping = {
            "W": data["mapping_matrix"],
            "s_mu": data.get("source_mean", np.zeros(data["mapping_matrix"].shape[0])),
            "t_mu": data.get("target_mean", np.zeros(data["mapping_matrix"].shape[0])),
        }

    def _encode_and_map(self, sentences: List[str], lang: str) -> np.ndarray:
        """Encode sentences; map src→tgt space if lang is src."""
        model = self._src_model if lang == "src" else self._tgt_model
        vecs = np.array([model.get_sentence_vector(s.replace("\n", " ")) for s in sentences])

        if lang == "src" and self._mapping is not None:
            W = self._mapping["W"]
            s_mu = self._mapping["s_mu"]
            t_mu = self._mapping["t_mu"]
            vecs = (vecs - s_mu) @ W + t_mu

        return vecs

    def score_pairs(self, src_sents: List[str], tgt_sents: List[str]) -> np.ndarray:
        src_embs = self._encode_and_map(src_sents, lang="src")
        tgt_embs = self._encode_and_map(tgt_sents, lang="tgt")

        # Cosine similarity
        src_norms = np.linalg.norm(src_embs, axis=1, keepdims=True)
        tgt_norms = np.linalg.norm(tgt_embs, axis=1, keepdims=True)
        src_norms = np.where(src_norms == 0, 1.0, src_norms)
        tgt_norms = np.where(tgt_norms == 0, 1.0, tgt_norms)
        src_normed = src_embs / src_norms
        tgt_normed = tgt_embs / tgt_norms
        return (src_normed * tgt_normed).sum(axis=1)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="biembed-similarity",
        description="Compute bilingual sentence-pair cosine similarity.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    io_grp = p.add_argument_group("Input / Output")
    io_grp.add_argument("--src", "-s", metavar="FILE", required=True,
                        help="Source-language sentence file (one per line).")
    io_grp.add_argument("--tgt", "-t", metavar="FILE", required=True,
                        help="Target-language sentence file (one per line).")
    io_grp.add_argument("--output", "-o", metavar="FILE",
                        help="Output TSV file (default: stdout). "
                             "Columns: src \\t tgt \\t score.")
    io_grp.add_argument("--append-score", action="store_true",
                        help="If the input is already a TSV, append the score "
                             "as a new column instead of including the full text.")

    model_grp = p.add_argument_group("Model")
    model_grp.add_argument(
        "--model", "-m", choices=["labse", "bilingual"], default="labse",
        help="Similarity model. labse: LaBSE via sentence-transformers "
             "(requires GPU for speed). bilingual: FastText + Procrustes "
             "(project's own models). (default: labse)",
    )
    model_grp.add_argument(
        "--device", "-d", default="cpu", metavar="DEVICE",
        help="PyTorch device: cpu, cuda, cuda:0, etc. (default: cpu)",
    )
    model_grp.add_argument(
        "--batch-size", type=int, default=64, metavar="N",
        help="Encoding batch size. Reduce if OOM. (default: 64)",
    )

    bi_grp = p.add_argument_group("Bilingual model options (--model bilingual)")
    bi_grp.add_argument("--src-lang", metavar="LANG",
                        help="Source language code (e.g. mai, bho, mag).")
    bi_grp.add_argument("--tgt-lang", metavar="LANG", default="hin",
                        help="Target language code. (default: hin)")
    bi_grp.add_argument("--src-emb", metavar="PATH",
                        help="Path to source FastText .bin model. "
                             "Conventional location: $BASE_DIR/models/fasttext/cc.{src}.300.bin "
                             "or models/bilingual/{pair}/fasttext.{src}.bin (project-trained).")
    bi_grp.add_argument("--tgt-emb", metavar="PATH",
                        help="Path to target FastText .bin model. "
                             "Conventional location: $BASE_DIR/models/fasttext/cc.{tgt}.300.bin "
                             "or models/bilingual/{pair}/fasttext.hi.bin (project-trained).")
    bi_grp.add_argument("--mapping", metavar="PATH",
                        help="Path to Procrustes mapping .npz file. "
                             "Conventional location: models/bilingual/{pair}/procrustes.{pair}.npz")

    filt_grp = p.add_argument_group("Filtering and statistics")
    filt_grp.add_argument(
        "--threshold", type=float, default=None, metavar="FLOAT",
        help="If set, only write pairs with score >= threshold.",
    )
    filt_grp.add_argument(
        "--stats", action="store_true",
        help="Print summary statistics (mean, median, std, percentiles) to stderr.",
    )

    p.add_argument("--verbose", "-v", action="store_true")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def similarity_command() -> None:
    """Entry point for ``biembed-similarity``."""
    parser = _build_parser()
    args = parser.parse_args()

    # Load sentence files
    src_lines = Path(args.src).read_text(encoding="utf-8").splitlines()
    tgt_lines = Path(args.tgt).read_text(encoding="utf-8").splitlines()

    if len(src_lines) != len(tgt_lines):
        print(
            f"Error: source has {len(src_lines)} lines, target has {len(tgt_lines)}.",
            file=sys.stderr,
        )
        sys.exit(1)

    n = len(src_lines)
    if args.verbose:
        print(f"Loaded {n} sentence pairs.", file=sys.stderr)

    # Build backend
    if args.model == "labse":
        backend = _LaBSEBackend(device=args.device, batch_size=args.batch_size)
    else:
        for attr, flag in [
            (args.src_emb, "--src-emb"),
            (args.tgt_emb, "--tgt-emb"),
            (args.mapping, "--mapping"),
        ]:
            if not attr:
                print(f"Error: --model bilingual requires {flag}.", file=sys.stderr)
                sys.exit(1)
        backend = _BilingualBackend(
            src_lang=args.src_lang or "src",
            tgt_lang=args.tgt_lang or "tgt",
            src_emb_path=args.src_emb,
            tgt_emb_path=args.tgt_emb,
            mapping_path=args.mapping,
            batch_size=args.batch_size,
        )

    backend.load()

    # Compute scores
    if args.verbose:
        print("Computing similarity scores ...", file=sys.stderr)
    scores = backend.score_pairs(src_lines, tgt_lines)

    # Output
    out_fh = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    n_written = 0
    try:
        for i, (src, tgt, score) in enumerate(zip(src_lines, tgt_lines, scores)):
            if args.threshold is not None and score < args.threshold:
                continue
            print(f"{src}\t{tgt}\t{score:.6f}", file=out_fh)
            n_written += 1
    finally:
        if args.output:
            out_fh.close()

    if args.stats or args.verbose:
        print("\n--- Similarity statistics ---", file=sys.stderr)
        print(f"Pairs total:   {n}", file=sys.stderr)
        print(f"Pairs written: {n_written}", file=sys.stderr)
        print(f"Mean:   {np.mean(scores):.4f}", file=sys.stderr)
        print(f"Median: {np.median(scores):.4f}", file=sys.stderr)
        print(f"Std:    {np.std(scores):.4f}", file=sys.stderr)
        for pct in [5, 10, 25, 75, 90, 95]:
            print(f"P{pct:02d}:    {np.percentile(scores, pct):.4f}", file=sys.stderr)
        neg_frac = (scores < 0).mean() * 100
        print(f"Negative: {neg_frac:.1f}%", file=sys.stderr)
        if args.threshold is not None:
            kept_frac = (scores >= args.threshold).mean() * 100
            print(f"Above threshold ({args.threshold}): {kept_frac:.1f}%", file=sys.stderr)


if __name__ == "__main__":
    similarity_command()
