"""CLI entry point for neural word alignment (``biembed-word-align``).

.. deprecated::
    ``biembed-word-align`` is a pipeline-internal convenience tool.  For standalone
    word alignment — including this backend (awesome-align / mBERT), fast_align,
    and the Song et al. (2020) dedicated AlignmentLayer trained by ``be-train`` —
    use **BhaashiPyAlign** (the canonical Bhaashik-ecosystem alignment project)::

        bhaashik-align sentence --src "the cat" --tgt "le chat"
        bhaashik-align file --src-file src.txt --tgt-file tgt.txt --output-dir out/
        bhaashik-align sentence --aligner transformer \\
            --checkpoint models/mai-hin/align --src "…" --tgt "…"

    ``biembed-word-align`` will remain for pipeline compatibility but may be removed in
    a future major version.

Aligns words between source and target sentences using the awesome-align model
(fine-tuned mBERT) and outputs Pharaoh-format (``0-0 1-2 2-1``) or A3.final
alignments.

The ``aneuraz/awesome-align-with-co`` checkpoint is downloaded automatically from
HuggingFace on first use.

Usage examples::

    # Align a sentence pair file using the default model on CPU
    biembed-word-align --src src.txt --tgt tgt.txt

    # Use GPU for faster processing
    biembed-word-align --src src.txt --tgt tgt.txt --device cuda

    # Output in GIZA++ A3.final format
    biembed-word-align --src src.txt --tgt tgt.txt --format a3 --output out.A3.final

    # A3.final output + NULL reduction (adjacency heuristic)
    biembed-word-align --src src.txt --tgt tgt.txt --format a3 --reduce-nulls \\
        --output out.A3.final

    # Apply NULL reduction to an existing A3.final file (no AwesomeAligner needed)
    biembed-word-align --a3-input mgiza.A3.final --reduce-nulls \\
        --null-reduce-strategy span --null-reduce-window 3 --output reduced.A3.final

    # Use argmax method (every source word gets exactly one target word)
    biembed-word-align --src src.txt --tgt tgt.txt --method argmax

    # Full TSV output (src \\t tgt \\t pharaoh)
    biembed-word-align --src src.txt --tgt tgt.txt --format tsv --output out.tsv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

from bilingual_embeddings.alignment.null_align import (
    BHAASHIK_ALIGN_AVAILABLE,
    reduce_null_alignments,
    reduce_null_alignments_file,
    pharaoh_to_a3_sentence,
)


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
    io_grp.add_argument("--src", "-s", metavar="FILE",
                        help="Source-language sentence file (one per line, pre-tokenized).")
    io_grp.add_argument("--tgt", "-t", metavar="FILE",
                        help="Target-language sentence file (one per line, pre-tokenized).")
    io_grp.add_argument(
        "--a3-input", metavar="FILE",
        help="Existing GIZA++ A3.final file.  When given, skip AwesomeAligner and apply "
             "--reduce-nulls directly to this file.  Requires BhaashikPyAlign.",
    )
    io_grp.add_argument("--output", "-o", metavar="FILE",
                        help="Output file (default: stdout).")
    io_grp.add_argument(
        "--format", "-f", choices=["pharaoh", "tsv", "a3"], default="pharaoh",
        help="Output format.  pharaoh: one alignment string per line (e.g. '0-0 1-2 2-1').  "
             "tsv: src\\ttgt\\talignment.  a3: GIZA++ A3.final (requires BhaashikPyAlign). "
             "(default: pharaoh)",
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

    null_grp = p.add_argument_group("NULL-alignment reduction")
    null_grp.add_argument(
        "--reduce-nulls", action="store_true",
        help="Apply adjacency heuristics to recover alignments for NULL-aligned target "
             "words after extraction.  Complements GDFA; especially effective for Indic "
             "verbal complexes (e.g. Bhojpuri→Hindi).",
    )
    null_grp.add_argument(
        "--null-reduce-strategy", choices=["adjacent", "window", "span"],
        default="adjacent", metavar="STRATEGY",
        help="NULL reduction strategy: adjacent (default), window, or span.",
    )
    null_grp.add_argument(
        "--null-reduce-window", type=int, default=2, metavar="N",
        help="Neighbourhood radius for window/span strategies. (default: 2)",
    )

    p.add_argument("--verbose", "-v", action="store_true")
    return p


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pairs_to_pharaoh(pairs: list) -> str:
    return " ".join(f"{si}-{ti}" for si, ti in pairs)


def _check_a3_available(flag_name: str) -> None:
    if not BHAASHIK_ALIGN_AVAILABLE:
        print(
            f"Error: {flag_name} requires BhaashikPyAlign (bhaashik.align). "
            "Ensure ../BhaashikPyAlign/src is importable.",
            file=sys.stderr,
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def word_align_command() -> None:
    """Entry point for ``biembed-word-align``."""
    parser = _build_parser()
    args = parser.parse_args()

    # --- mode: reduce existing A3.final file ---
    if args.a3_input:
        _check_a3_available("--a3-input")
        if not args.output:
            print("Error: --a3-input requires --output.", file=sys.stderr)
            sys.exit(1)
        if args.verbose:
            print(f"Applying NULL reduction to {args.a3_input} ...", file=sys.stderr)
        n = reduce_null_alignments_file(
            args.a3_input,
            args.output,
            strategy=args.null_reduce_strategy,
            window=args.null_reduce_window,
        )
        if args.verbose:
            print(f"Done. {n} sentence pairs written to {args.output}.", file=sys.stderr)
        return

    # --- mode: run AwesomeAligner ---
    if not args.src or not args.tgt:
        parser.error("either --src/--tgt or --a3-input is required")

    if args.format == "a3":
        _check_a3_available("--format a3")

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
        print(f"  format: {args.format}", file=sys.stderr)
        if args.reduce_nulls:
            print(f"  null-reduce: {args.null_reduce_strategy} (window={args.null_reduce_window})",
                  file=sys.stderr)

    from bilingual_embeddings.alignment.word_aligner import AwesomeAligner, pairs_to_pharaoh

    aligner = AwesomeAligner(
        model_name=args.model,
        device=args.device,
        method=args.method,
        align_layer=args.layer,
        softmax_threshold=args.threshold,
    )
    aligner.load_model()

    src_tokenized = [line.split() for line in src_lines]
    tgt_tokenized = [line.split() for line in tgt_lines]

    # For A3.final output: collect all sentence pairs, then write via BhaashikPyAlign
    if args.format == "a3":
        from bilingual_embeddings.alignment.null_align import GIZAPPA3FinalFile
        out_file = GIZAPPA3FinalFile(args.output or "stdout.A3.final")

        for idx, (src_words, tgt_words) in enumerate(zip(src_tokenized, tgt_tokenized), start=1):
            pairs = aligner.align(src_words, tgt_words)
            if args.reduce_nulls:
                pairs = reduce_null_alignments(
                    pairs, len(src_words), len(tgt_words),
                    strategy=args.null_reduce_strategy,
                    window=args.null_reduce_window,
                )
            sent_pair = pharaoh_to_a3_sentence(src_words, tgt_words, pairs, sent_idx=idx)
            out_file.add_sentence_pair_at_end(sent_pair)

            if args.verbose and (idx % 500 == 0 or idx == n):
                print(f"  {idx} / {n} pairs aligned", file=sys.stderr)

        out_path = args.output or "out.A3.final"
        if out_file.save_file_as(out_path, "UTF-8") != 0:
            print(f"Error: failed to write {out_path}", file=sys.stderr)
            sys.exit(1)

        if args.verbose:
            print(f"Done. {n} alignments written to {out_path}.", file=sys.stderr)
        return

    # --- pharaoh / tsv output ---
    out_fh = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout

    try:
        for start in range(0, n, args.batch_size):
            end = min(start + args.batch_size, n)
            src_batch = src_tokenized[start:end]
            tgt_batch = tgt_tokenized[start:end]

            for src_words, tgt_words in zip(src_batch, tgt_batch):
                pairs = aligner.align(src_words, tgt_words)
                if args.reduce_nulls:
                    pairs = reduce_null_alignments(
                        pairs, len(src_words), len(tgt_words),
                        strategy=args.null_reduce_strategy,
                        window=args.null_reduce_window,
                    )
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
