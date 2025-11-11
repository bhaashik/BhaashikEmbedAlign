#!/usr/bin/env python3
"""
Example: Adversarial Alignment for Bilingual Embeddings

This example demonstrates how to use the adversarial alignment approach
(based on MUSE) to align monolingual embeddings in an unsupervised manner.

The approach combines:
1. Adversarial training with a discriminator
2. Iterative Procrustes refinement
3. CSLS-based dictionary generation

Usage:
    python adversarial_alignment.py \
        --src-emb path/to/source.vec \
        --tgt-emb path/to/target.vec \
        --src-lang en \
        --tgt-lang hi \
        --output-dir ./output/adversarial

Requirements:
    pip install torch numpy scipy
"""

import argparse
import os
import sys
import logging
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bilingual_embeddings.alignment import (
    AdversarialAligner,
    CSLSMatcher,
    ADVERSARIAL_AVAILABLE
)
from bilingual_embeddings.utils.io import EmbeddingIO

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_embeddings(file_path, max_vocab=200000, normalize=True):
    """
    Load word embeddings from file.

    Args:
        file_path: Path to embedding file (.vec format)
        max_vocab: Maximum vocabulary size
        normalize: Whether to normalize embeddings

    Returns:
        Tuple of (words, embeddings)
    """
    logger.info(f"Loading embeddings from {file_path}")

    io = EmbeddingIO()
    words, embeddings = io.load_text_embeddings(file_path, max_words=max_vocab)

    if normalize:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)

    logger.info(f"Loaded {len(words)} word vectors of dimension {embeddings.shape[1]}")

    return words, embeddings


def evaluate_alignment(
    src_emb,
    tgt_emb,
    mapping,
    lexicon=None,
    csls_matcher=None
):
    """
    Evaluate alignment quality.

    Args:
        src_emb: Source embeddings
        tgt_emb: Target embeddings
        mapping: Mapping matrix
        lexicon: Optional test lexicon
        csls_matcher: CSLS matcher for evaluation

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Apply mapping
    src_mapped = np.dot(src_emb, mapping)

    # Normalize
    src_mapped = src_mapped / (np.linalg.norm(src_mapped, axis=1, keepdims=True) + 1e-8)

    # Compute mean cosine similarity
    sample_size = min(10000, len(src_mapped), len(tgt_emb))
    sample_src = src_mapped[:sample_size]
    sample_tgt = tgt_emb[:sample_size]

    similarities = np.sum(sample_src * sample_tgt, axis=1)
    mean_cosine = np.mean(similarities)
    metrics['mean_cosine'] = mean_cosine

    # CSLS accuracy if lexicon provided
    if lexicon is not None and csls_matcher is not None:
        csls_acc = csls_matcher.compute_accuracy(
            src_mapped, tgt_emb, lexicon, lexicon_size=5000
        )
        metrics['csls_accuracy'] = csls_acc

    return metrics


def create_seed_dictionary(src_words, tgt_words, n_pairs=5000):
    """
    Create a seed dictionary for evaluation (synthetic example).

    In real use cases, you would load a gold standard dictionary.

    Args:
        src_words: Source vocabulary
        tgt_words: Target vocabulary
        n_pairs: Number of pairs to create

    Returns:
        Dictionary mapping source indices to sets of target indices
    """
    # This is just for demonstration - creates random pairs
    # In practice, you should use a real bilingual dictionary
    lexicon = {}
    for i in range(min(n_pairs, len(src_words), len(tgt_words))):
        lexicon[i] = {i}  # Assuming aligned vocabularies for demo

    return lexicon


def main():
    parser = argparse.ArgumentParser(
        description='Adversarial alignment for bilingual embeddings'
    )
    parser.add_argument(
        '--src-emb',
        type=str,
        required=True,
        help='Path to source embeddings (.vec format)'
    )
    parser.add_argument(
        '--tgt-emb',
        type=str,
        required=True,
        help='Path to target embeddings (.vec format)'
    )
    parser.add_argument(
        '--src-lang',
        type=str,
        default='en',
        help='Source language code'
    )
    parser.add_argument(
        '--tgt-lang',
        type=str,
        default='hi',
        help='Target language code'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./output/adversarial',
        help='Output directory'
    )
    parser.add_argument(
        '--max-vocab',
        type=int,
        default=200000,
        help='Maximum vocabulary size'
    )
    parser.add_argument(
        '--n-epochs',
        type=int,
        default=5,
        help='Number of adversarial training epochs'
    )
    parser.add_argument(
        '--n-refinement',
        type=int,
        default=5,
        help='Number of Procrustes refinement iterations'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for training'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use for training'
    )
    parser.add_argument(
        '--eval-lexicon',
        type=str,
        default=None,
        help='Path to evaluation lexicon (optional)'
    )

    args = parser.parse_args()

    # Check if adversarial methods are available
    if not ADVERSARIAL_AVAILABLE:
        logger.error(
            "Adversarial alignment requires PyTorch. "
            "Install with: pip install torch"
        )
        sys.exit(1)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load embeddings
    logger.info("=" * 80)
    logger.info("Loading embeddings")
    logger.info("=" * 80)

    src_words, src_emb = load_embeddings(args.src_emb, args.max_vocab)
    tgt_words, tgt_emb = load_embeddings(args.tgt_emb, args.max_vocab)

    # Check dimensions match
    if src_emb.shape[1] != tgt_emb.shape[1]:
        logger.error(
            f"Embedding dimensions don't match: "
            f"source={src_emb.shape[1]}, target={tgt_emb.shape[1]}"
        )
        sys.exit(1)

    emb_dim = src_emb.shape[1]
    logger.info(f"Embedding dimension: {emb_dim}")

    # Load evaluation lexicon if provided
    lexicon = None
    if args.eval_lexicon and os.path.exists(args.eval_lexicon):
        logger.info(f"Loading evaluation lexicon from {args.eval_lexicon}")
        # TODO: Implement lexicon loading
        # For now, create synthetic lexicon for demo
        lexicon = create_seed_dictionary(src_words, tgt_words)
    else:
        logger.info("No evaluation lexicon provided (use --eval-lexicon)")

    # Initialize CSLS matcher
    csls_matcher = CSLSMatcher(k=10, verbose=True)

    # Create evaluator function
    def evaluator(src_emb, tgt_emb, mapping):
        return evaluate_alignment(
            src_emb, tgt_emb, mapping, lexicon, csls_matcher
        )

    # Initialize adversarial aligner
    logger.info("=" * 80)
    logger.info("Initializing adversarial aligner")
    logger.info("=" * 80)

    aligner = AdversarialAligner(
        emb_dim=emb_dim,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        n_refinement=args.n_refinement,
        device=args.device,
        verbose=2
    )

    # Train alignment
    logger.info("=" * 80)
    logger.info("Training adversarial alignment")
    logger.info("=" * 80)

    mapping, dictionary = aligner.train(
        src_emb=src_emb,
        tgt_emb=tgt_emb,
        src_words=src_words,
        tgt_words=tgt_words,
        evaluator=evaluator if lexicon else None,
        validation_metric='csls_accuracy'
    )

    # Save results
    logger.info("=" * 80)
    logger.info("Saving results")
    logger.info("=" * 80)

    # Save mapping
    mapping_path = os.path.join(args.output_dir, 'mapping.npy')
    np.save(mapping_path, mapping)
    logger.info(f"Saved mapping to {mapping_path}")

    # Save aligned embeddings
    src_aligned = np.dot(src_emb, mapping)
    aligned_path = os.path.join(args.output_dir, f'{args.src_lang}_aligned.npy')
    np.save(aligned_path, src_aligned)
    logger.info(f"Saved aligned source embeddings to {aligned_path}")

    # Save dictionary
    dict_path = os.path.join(args.output_dir, 'dictionary.txt')
    with open(dict_path, 'w', encoding='utf-8') as f:
        for src_word, tgt_word in dictionary.items():
            f.write(f"{src_word}\t{tgt_word}\n")
    logger.info(f"Saved dictionary ({len(dictionary)} entries) to {dict_path}")

    # Final evaluation
    if lexicon:
        logger.info("=" * 80)
        logger.info("Final evaluation")
        logger.info("=" * 80)

        final_metrics = evaluate_alignment(
            src_emb, tgt_emb, mapping, lexicon, csls_matcher
        )

        for metric, value in final_metrics.items():
            logger.info(f"{metric}: {value:.4f}")

        # Compute precision@k
        for k in [1, 5, 10]:
            precision = csls_matcher.compute_precision_at_k(
                src_aligned, tgt_emb, lexicon, k=k
            )
            logger.info(f"Precision@{k}: {precision:.4f}")

    logger.info("=" * 80)
    logger.info("Done!")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
