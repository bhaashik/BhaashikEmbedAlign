"""CLI for learning a cross-lingual embedding mapping."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from bilingual_embeddings.alignment.mapping import LinearMapper, OrthogonalMapper


def _build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(
        prog="python -m bilingual_embeddings.alignment_cli",
        description="Learn a linear or orthogonal mapping between paired embedding matrices.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python -m bilingual_embeddings.alignment_cli --source src.npy --target tgt.npy --output mapping.npz
  python -m bilingual_embeddings.alignment_cli --source src.npy --target tgt.npy --method linear --output mapping.npy
  python -m bilingual_embeddings.alignment_cli --source src.npy --target tgt.npy --output mapping.npz \\
      --map-input heldout-src.npy --mapped-output heldout-mapped.npy
  biembed-align --source src.npy --target tgt.npy --output mapping.npz

Input matrices must be NumPy .npy files with the same shape:
  source[i] and target[i] are treated as a supervised alignment pair.
""",
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", required=True, help="Source embedding matrix (.npy).")
    parser.add_argument("--target", required=True, help="Target embedding matrix (.npy).")
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output mapping file. Orthogonal mapping saves .npz; linear saves .npy.",
    )
    parser.add_argument(
        "--method",
        choices=["orthogonal", "linear"],
        default="orthogonal",
        help="Mapping method. (default: orthogonal)",
    )
    parser.add_argument(
        "--map-input",
        help="Optional source matrix (.npy) to map after training.",
    )
    parser.add_argument(
        "--mapped-output",
        help="Output .npy for --map-input. Required when --map-input is used.",
    )


def _load_matrix(path: str, label: str) -> np.ndarray:
    matrix = np.load(path)
    if matrix.ndim != 2:
        raise ValueError(f"{label} must be a 2D matrix; got shape {matrix.shape}")
    return matrix


def align_command() -> None:
    parser = _build_parser()
    _add_arguments(parser)
    args = parser.parse_args()

    if args.map_input and not args.mapped_output:
        parser.error("--mapped-output is required when --map-input is provided")

    try:
        source = _load_matrix(args.source, "--source")
        target = _load_matrix(args.target, "--target")
        if source.shape != target.shape:
            raise ValueError(
                f"--source and --target must have the same shape; "
                f"got {source.shape} and {target.shape}"
            )

        mapper = OrthogonalMapper({}) if args.method == "orthogonal" else LinearMapper({})
        mapper.learn_mapping(source, target)

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mapper.save(str(output_path))

        if args.map_input:
            mapped = mapper.map(_load_matrix(args.map_input, "--map-input"))
            mapped_path = Path(args.mapped_output)
            mapped_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(mapped_path, mapped)

        print(f"Saved {args.method} mapping to {output_path}")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    align_command()
