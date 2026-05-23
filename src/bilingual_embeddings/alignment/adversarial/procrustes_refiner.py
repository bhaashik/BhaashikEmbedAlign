"""
Procrustes refinement for embedding alignment.

Implements orthogonal Procrustes analysis for finding optimal rotation
between source and target embeddings, with iterative refinement.
"""

import numpy as np
from typing import Dict, Optional, Tuple, Callable
import logging

logger = logging.getLogger(__name__)


class ProcrustesRefiner:
    """
    Iterative Procrustes refinement for embedding alignment.

    The Procrustes solution finds the optimal orthogonal matrix W that
    minimizes ||WX - Y||^2, where X is source embeddings and Y is target
    embeddings.

    Iterative refinement:
    1. Start with initial dictionary (from adversarial training or seed dictionary)
    2. Apply Procrustes to align embeddings
    3. Build new dictionary from aligned embeddings
    4. Repeat until convergence

    Args:
        n_refinement: Number of refinement iterations (default: 5)
        dico_method: Dictionary generation method ('nn', 'csls_knn_10')
        dico_build: Dictionary build strategy ('S2T', 'T2S', 'S2T|T2S', 'S2T&T2S')
        dico_threshold: Confidence threshold for dictionary entries
        dico_max_rank: Maximum word rank to consider (0 = no limit)
        dico_min_size: Minimum dictionary size (0 = no limit)
        dico_max_size: Maximum dictionary size (0 = no limit)
        verbose: Verbosity level
    """

    def __init__(
        self,
        n_refinement: int = 5,
        dico_method: str = 'csls_knn_10',
        dico_build: str = 'S2T',
        dico_threshold: float = 0.0,
        dico_max_rank: int = 15000,
        dico_min_size: int = 0,
        dico_max_size: int = 0,
        verbose: bool = True
    ):
        self.n_refinement = n_refinement
        self.dico_method = dico_method
        self.dico_build = dico_build
        self.dico_threshold = dico_threshold
        self.dico_max_rank = dico_max_rank
        self.dico_min_size = dico_min_size
        self.dico_max_size = dico_max_size
        self.verbose = verbose

    def procrustes(
        self,
        X_src: np.ndarray,
        Y_tgt: np.ndarray
    ) -> np.ndarray:
        """
        Compute orthogonal Procrustes solution.

        Finds the orthogonal matrix W that minimizes ||WX - Y||^2.

        Args:
            X_src: Source embeddings [n, d]
            Y_tgt: Target embeddings [n, d]

        Returns:
            Orthogonal mapping matrix W [d, d]
        """
        # Compute SVD of Y^T X
        U, s, V = np.linalg.svd(np.dot(Y_tgt.T, X_src))

        # Optimal orthogonal mapping
        W = np.dot(U, V)

        return W

    def build_dictionary(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_words: list,
        tgt_words: list,
        mapping: Optional[np.ndarray] = None,
        csls_scorer: Optional[Callable] = None
    ) -> Dict[str, str]:
        """
        Build dictionary from aligned embeddings.

        Args:
            src_emb: Source embeddings [vocab_size, dim]
            tgt_emb: Target embeddings [vocab_size, dim]
            src_words: Source vocabulary
            tgt_words: Target vocabulary
            mapping: Optional mapping matrix to apply to source embeddings
            csls_scorer: Optional CSLS scorer for better matching

        Returns:
            Dictionary mapping source words to target words
        """
        # Apply mapping if provided
        if mapping is not None:
            src_emb_mapped = np.dot(src_emb, mapping)
        else:
            src_emb_mapped = src_emb

        # Normalize embeddings
        src_emb_mapped = self._normalize(src_emb_mapped)
        tgt_emb_norm = self._normalize(tgt_emb)

        # Filter by rank if specified
        if self.dico_max_rank > 0:
            src_emb_mapped = src_emb_mapped[:self.dico_max_rank]
            src_words_filtered = src_words[:self.dico_max_rank]
        else:
            src_words_filtered = src_words

        # Build dictionary based on method
        if self.dico_method.startswith('csls') and csls_scorer is not None:
            dictionary = self._build_csls_dictionary(
                src_emb_mapped,
                tgt_emb_norm,
                src_words_filtered,
                tgt_words,
                csls_scorer
            )
        else:
            dictionary = self._build_nn_dictionary(
                src_emb_mapped,
                tgt_emb_norm,
                src_words_filtered,
                tgt_words
            )

        # Apply size constraints
        dictionary = self._filter_dictionary(dictionary)

        if self.verbose:
            logger.info(f"Built dictionary with {len(dictionary)} entries")

        return dictionary

    def _build_nn_dictionary(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_words: list,
        tgt_words: list
    ) -> Dict[str, str]:
        """Build dictionary using nearest neighbor search."""
        # Compute similarity matrix
        similarities = np.dot(src_emb, tgt_emb.T)

        # Find nearest neighbors
        nn_indices = np.argmax(similarities, axis=1)

        # Build dictionary
        dictionary = {}
        for i, src_word in enumerate(src_words):
            tgt_idx = nn_indices[i]
            confidence = similarities[i, tgt_idx]

            if confidence >= self.dico_threshold:
                dictionary[src_word] = tgt_words[tgt_idx]

        return dictionary

    def _build_csls_dictionary(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_words: list,
        tgt_words: list,
        csls_scorer: Callable
    ) -> Dict[str, str]:
        """Build dictionary using CSLS (Cross-domain Similarity Local Scaling)."""
        # Use CSLS scorer to get matches
        matches = csls_scorer.get_matches(src_emb, tgt_emb)

        # Build dictionary
        dictionary = {}
        for i, src_word in enumerate(src_words):
            if i < len(matches):
                tgt_idx, confidence = matches[i]
                if confidence >= self.dico_threshold:
                    dictionary[src_word] = tgt_words[tgt_idx]

        return dictionary

    def _filter_dictionary(self, dictionary: Dict[str, str]) -> Dict[str, str]:
        """Apply size constraints to dictionary."""
        if self.dico_max_size > 0 and len(dictionary) > self.dico_max_size:
            # Keep top entries (assuming they're already sorted by quality)
            items = list(dictionary.items())[:self.dico_max_size]
            dictionary = dict(items)

        if self.dico_min_size > 0 and len(dictionary) < self.dico_min_size:
            logger.warning(
                f"Dictionary size ({len(dictionary)}) is below minimum "
                f"({self.dico_min_size})"
            )

        return dictionary

    def refine(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_words: list,
        tgt_words: list,
        initial_dictionary: Optional[Dict[str, str]] = None,
        csls_scorer: Optional[Callable] = None,
        evaluator: Optional[Callable] = None
    ) -> Tuple[np.ndarray, Dict[str, str], list]:
        """
        Perform iterative Procrustes refinement.

        Args:
            src_emb: Source embeddings [vocab_size, dim]
            tgt_emb: Target embeddings [vocab_size, dim]
            src_words: Source vocabulary
            tgt_words: Target vocabulary
            initial_dictionary: Initial seed dictionary
            csls_scorer: Optional CSLS scorer
            evaluator: Optional evaluation function

        Returns:
            Tuple of (final_mapping, final_dictionary, metrics_history)
        """
        mapping = None
        dictionary = initial_dictionary or {}
        metrics_history = []

        if self.verbose:
            logger.info(f"Starting Procrustes refinement for {self.n_refinement} iterations")

        for iteration in range(self.n_refinement):
            if self.verbose:
                logger.info(f"Refinement iteration {iteration + 1}/{self.n_refinement}")

            # Get pairs from current dictionary
            pairs = self._dictionary_to_pairs(
                dictionary, src_words, tgt_words, src_emb.shape[0], tgt_emb.shape[0]
            )

            if len(pairs) < 10:
                logger.warning(f"Too few pairs ({len(pairs)}) for Procrustes. Stopping.")
                break

            # Extract corresponding embeddings
            X_src = src_emb[[p[0] for p in pairs]]
            Y_tgt = tgt_emb[[p[1] for p in pairs]]

            # Apply Procrustes
            mapping = self.procrustes(X_src, Y_tgt)

            # Build new dictionary from aligned embeddings
            dictionary = self.build_dictionary(
                src_emb, tgt_emb, src_words, tgt_words, mapping, csls_scorer
            )

            # Evaluate if evaluator provided
            if evaluator is not None:
                metrics = evaluator(src_emb, tgt_emb, mapping)
                metrics_history.append(metrics)
                if self.verbose:
                    logger.info(f"Metrics: {metrics}")

        return mapping, dictionary, metrics_history

    def _dictionary_to_pairs(
        self,
        dictionary: Dict[str, str],
        src_words: list,
        tgt_words: list,
        src_vocab_size: int,
        tgt_vocab_size: int
    ) -> list:
        """Convert dictionary to list of (src_idx, tgt_idx) pairs."""
        # Create word-to-index mappings
        src_w2i = {w: i for i, w in enumerate(src_words)}
        tgt_w2i = {w: i for i, w in enumerate(tgt_words)}

        pairs = []
        for src_word, tgt_word in dictionary.items():
            if src_word in src_w2i and tgt_word in tgt_w2i:
                src_idx = src_w2i[src_word]
                tgt_idx = tgt_w2i[tgt_word]

                # Check indices are valid
                if src_idx < src_vocab_size and tgt_idx < tgt_vocab_size:
                    pairs.append((src_idx, tgt_idx))

        return pairs

    def _normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-8)
