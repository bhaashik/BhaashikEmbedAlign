"""CLI entry point for neural word alignment (``biembed-word-align``).

.. deprecated::
    ``biembed-word-align`` is a pipeline-internal convenience tool.  For standalone
    word alignment — including this backend (awesome-align / mBERT), fast_align,
    and the Song et al. (2020) dedicated AlignmentLayer trained by ``be-train`` —
    use **BhaashikPyAlign** (the canonical Bhaashik-ecosystem alignment project)::

        bhaashik-align sentence --src "the cat" --tgt "le chat"
        bhaashik-align file --src-file src.txt --tgt-file tgt.txt --output-dir out/
        bhaashik-align sentence --aligner transformer \\
            --checkpoint models/mai-hin/align --src "…" --tgt "…"

    ``biembed-word-align`` will remain for pipeline compatibility but may be removed in
    a future major version.

Aligns words between source and target sentences using the awesome-align model
(fine-tuned mBERT) and outputs Pharaoh-format alignments (``0-0 1-2 2-1``).

The ``aneuraz/awesome-align-with-co`` checkpoint is downloaded automatically from
HuggingFace on first use.

Usage examples::

    # Align a sentence pair file using the default model on CPU
    biembed-word-align --src src.txt --tgt tgt.txt

    # Use GPU for faster processing
    biembed-word-align --src src.txt --tgt tgt.txt --device cuda

    # Use argmax method (every source word gets exactly one target word)
    biembed-word-align --src src.txt --tgt tgt.txt --method argmax

    # Custom model checkpoint, larger batch, output to file
    biembed-word-align --src src.txt --tgt tgt.txt \\
        --model aneuraz/awesome-align-with-co \\
        --device cuda:0 --batch-size 64 --output alignments.txt

    # Full TSV output (src \\t tgt \\t pharaoh)
    biembed-word-align --src src.txt --tgt tgt.txt --format tsv --output out.tsv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from bilingual_embeddings.alignment.word_aligner import AwesomeAligner, pairs_to_pharaoh


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="biembed-word-align",
        description="Neural word alignment using awesome-align (mBERT).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    io_grp = p.add_argument_group("Input / Output")
    io_grp.add_argument("--src", "-s", metavar="FILE", required=True,
                        help="Source-language sentence file (one per line).")
    io_grp.add_argument("--tgt", "-t", metavar="FILE", required=True,
                        help="Target-language sentence file (one per line).")
    io_grp.add_argument("--output", "-o", metavar="FILE",
                        help="Output file (default: stdout).")
    io_grp.add_argument(
        "--format", "-f", choices=["pharaoh", "tsv"], default="pharaoh",
        help="Output format.  pharaoh: one alignment string per line "
             "(e.g. '0-0 1-2 2-1').  tsv: src\\ttgt\\talignment. (default: pharaoh)",
    )

    model_grp = p.add_argument_group("Model")
    model_grp.add_argument(
        "--model", metavar="MODEL",
        default="aneuraz/awesome-align-with-co",
        help="HuggingFace model ID or local path. "
             "(default: aneuraz/awesome-align-with-co)",
    )
    model_grp.add_argument(
        "--device", "-d", default="cpu", metavar="DEVICE",
        help="PyTorch device: cpu, cuda, cuda:0, etc. (default: cpu)",
    )
    model_grp.add_argument(
        "--method", choices=["inter", "argmax"], default="inter",
        help="Alignment extraction method.  inter: intersection of forward and "
             "backward argmax (higher precision).  argmax: forward argmax only "
             "(every source word aligned). (default: inter)",
    )
    model_grp.add_argument(
        "--layer", type=int, default=8, metavar="N",
        help="Transformer layer (0-indexed) from which attention is extracted. "
             "(default: 8)",
    )
    model_grp.add_argument(
        "--threshold", type=float, default=0.001, metavar="FLOAT",
        help="Minimum normalised attention weight to include a link. "
             "(default: 0.001)",
    )

    perf_grp = p.add_argument_group("Performance")
    perf_grp.add_argument(
        "--batch-size", type=int, default=32, metavar="N",
        help="Number of pairs per batch. Reduce if OOM. (default: 32)",
    )

    p.add_argument("--verbose", "-v", action="store_true")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def word_align_command() -> None:
    """Entry point for ``biembed-word-align``."""
    parser = _build_parser()
    args = parser.parse_args()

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
        print(f"Aligning {n} sentence pairs ...", file=sys.stderr)
        print(f"  model:  {args.model}", file=sys.stderr)
        print(f"  device: {args.device}", file=sys.stderr)
        print(f"  method: {args.method}", file=sys.stderr)
        print(f"  layer:  {args.layer}", file=sys.stderr)

    aligner = AwesomeAligner(
        model_name=args.model,
        device=args.device,
        method=args.method,
        align_layer=args.layer,
        softmax_threshold=args.threshold,
    )
    aligner.load_model()

    # Tokenize: split on whitespace (pre-tokenized input assumed)
    src_tokenized = [line.split() for line in src_lines]
    tgt_tokenized = [line.split() for line in tgt_lines]

    out_fh = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout

    try:
        for start in range(0, n, args.batch_size):
            end = min(start + args.batch_size, n)
            src_batch = src_tokenized[start:end]
            tgt_batch = tgt_tokenized[start:end]

            for i, (src_words, tgt_words) in enumerate(zip(src_batch, tgt_batch)):
                pairs = aligner.align(src_words, tgt_words)
                pharaoh = pairs_to_pharaoh(pairs)

                if args.format == "tsv":
                    src_str = " ".join(src_words)
                    tgt_str = " ".join(tgt_words)
                    print(f"{src_str}\t{tgt_str}\t{pharaoh}", file=out_fh)
                else:
                    print(pharaoh, file=out_fh)

            if args.verbose and (end % 500 == 0 or end == n):
                print(f"  {end} / {n} pairs aligned", file=sys.stderr)

    finally:
        if args.output:
            out_fh.close()

    if args.verbose:
        print(f"Done. {n} alignments written.", file=sys.stderr)


if __name__ == "__main__":
    word_align_command()
