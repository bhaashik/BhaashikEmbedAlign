"""
Cross-domain Similarity Local Scaling (CSLS) for improved cross-lingual matching.

CSLS addresses the "hubness" problem in high-dimensional spaces where some
points (hubs) are nearest neighbors to many other points. It adjusts similarity
scores based on the mean similarity of k-nearest neighbors.

Reference:
Conneau et al. (2018) "Word Translation Without Parallel Data"
https://arxiv.org/abs/1710.04087
"""

import numpy as np
from typing import Tuple, List, Optional
import logging

logger = logging.getLogger(__name__)


class CSLSMatcher:
    """
    Cross-domain Similarity Local Scaling (CSLS) matcher.

    CSLS improves nearest neighbor search in cross-lingual settings by
    correcting for the hubness problem:

    CSLS(x, y) = 2 * cos(x, y) - r_T(x) - r_S(y)

    where r_T(x) is the mean cosine similarity of x to its k nearest
    neighbors in the target space.

    Args:
        k: Number of nearest neighbors for mean similarity (default: 10)
        batch_size: Batch size for similarity computation (default: 1024)
        verbose: Whether to log progress
    """

    def __init__(
        self,
        k: int = 10,
        batch_size: int = 1024,
        verbose: bool = True
    ):
        self.k = k
        self.batch_size = batch_size
        self.verbose = verbose

    def get_matches(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_to_tgt: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Get best matches using CSLS.

        Args:
            src_emb: Source embeddings [n_src, dim]
            tgt_emb: Target embeddings [n_tgt, dim]
            src_to_tgt: If True, find target matches for each source.
                       If False, find source matches for each target.

        Returns:
            List of (match_index, csls_score) tuples
        """
        # Normalize embeddings
        src_emb = self._normalize(src_emb)
        tgt_emb = self._normalize(tgt_emb)

        if src_to_tgt:
            query_emb = src_emb
            candidate_emb = tgt_emb
        else:
            query_emb = tgt_emb
            candidate_emb = src_emb

        # Compute CSLS scores
        csls_scores = self.compute_csls_scores(query_emb, candidate_emb)

        # Get best matches
        matches = []
        for i in range(len(query_emb)):
            best_idx = np.argmax(csls_scores[i])
            best_score = csls_scores[i, best_idx]
            matches.append((best_idx, float(best_score)))

        return matches

    def compute_csls_scores(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray
    ) -> np.ndarray:
        """
        Compute CSLS similarity scores.

        Args:
            src_emb: Source embeddings [n_src, dim] (normalized)
            tgt_emb: Target embeddings [n_tgt, dim] (normalized)

        Returns:
            CSLS scores matrix [n_src, n_tgt]
        """
        if self.verbose:
            logger.info("Computing CSLS scores...")

        # Compute cosine similarity: src -> tgt
        sc_src_tgt = np.dot(src_emb, tgt_emb.T)

        # Compute mean similarity to k-NN in target space for each source
        knn_sim_src = self._compute_knn_mean_similarity(
            sc_src_tgt, axis=1, k=self.k
        )

        # Compute mean similarity to k-NN in source space for each target
        # (need to compute tgt -> src similarities)
        sc_tgt_src = self._compute_tgt_to_src_similarity(src_emb, tgt_emb)
        knn_sim_tgt = self._compute_knn_mean_similarity(
            sc_tgt_src, axis=1, k=self.k
        )

        # CSLS score: 2 * cos(x, y) - mean_sim_src(x) - mean_sim_tgt(y)
        csls_scores = 2 * sc_src_tgt - knn_sim_src[:, np.newaxis] - knn_sim_tgt[np.newaxis, :]

        return csls_scores

    def _compute_tgt_to_src_similarity(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray
    ) -> np.ndarray:
        """
        Compute target-to-source similarity in batches.

        Args:
            src_emb: Source embeddings [n_src, dim]
            tgt_emb: Target embeddings [n_tgt, dim]

        Returns:
            Similarity matrix [n_tgt, n_src]
        """
        n_tgt = tgt_emb.shape[0]
        n_src = src_emb.shape[0]
        similarities = np.zeros((n_tgt, n_src))

        for i in range(0, n_tgt, self.batch_size):
            j = min(i + self.batch_size, n_tgt)
            batch = tgt_emb[i:j]
            similarities[i:j] = np.dot(batch, src_emb.T)

        return similarities

    def _compute_knn_mean_similarity(
        self,
        similarity_matrix: np.ndarray,
        axis: int,
        k: int
    ) -> np.ndarray:
        """
        Compute mean similarity to k nearest neighbors.

        Args:
            similarity_matrix: Similarity matrix
            axis: Axis along which to find k-NN (1 for rows)
            k: Number of nearest neighbors

        Returns:
            Mean k-NN similarities
        """
        # Use partition to find k largest values efficiently
        # (faster than full sort for large arrays)
        knn_sims = np.partition(similarity_matrix, -k, axis=axis)[:, -k:]
        return np.mean(knn_sims, axis=1)

    def compute_accuracy(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        lexicon: dict,
        lexicon_size: int = -1
    ) -> float:
        """
        Compute translation accuracy using CSLS.

        Args:
            src_emb: Source embeddings [vocab_size, dim]
            tgt_emb: Target embeddings [vocab_size, dim]
            lexicon: Dictionary mapping source indices to sets of target indices
            lexicon_size: Number of words to evaluate (-1 for all)

        Returns:
            Accuracy score
        """
        if lexicon_size < 0:
            lexicon_size = len(lexicon)

        # Normalize embeddings
        src_emb = self._normalize(src_emb)
        tgt_emb = self._normalize(tgt_emb)

        # Get source indices from lexicon
        idx_src = list(lexicon.keys())[:lexicon_size]

        # Get source embeddings for lexicon
        src_emb_lex = src_emb[idx_src]

        # Compute CSLS scores
        csls_scores = self.compute_csls_scores(src_emb_lex, tgt_emb)

        # Find nearest neighbors
        nn_indices = np.argmax(csls_scores, axis=1)

        # Check correctness
        correct = 0
        for i, src_idx in enumerate(idx_src):
            tgt_idx = nn_indices[i]
            if tgt_idx in lexicon[src_idx]:
                correct += 1

        accuracy = correct / lexicon_size if lexicon_size > 0 else 0.0

        if self.verbose:
            logger.info(f"CSLS accuracy: {accuracy:.4f} ({correct}/{lexicon_size})")

        return accuracy

    def compute_precision_at_k(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        lexicon: dict,
        k: int = 5,
        lexicon_size: int = -1
    ) -> float:
        """
        Compute Precision@k using CSLS.

        Args:
            src_emb: Source embeddings
            tgt_emb: Target embeddings
            lexicon: Ground truth lexicon
            k: Number of top candidates to consider
            lexicon_size: Number of words to evaluate

        Returns:
            Precision@k score
        """
        if lexicon_size < 0:
            lexicon_size = len(lexicon)

        # Normalize embeddings
        src_emb = self._normalize(src_emb)
        tgt_emb = self._normalize(tgt_emb)

        idx_src = list(lexicon.keys())[:lexicon_size]
        src_emb_lex = src_emb[idx_src]

        # Compute CSLS scores
        csls_scores = self.compute_csls_scores(src_emb_lex, tgt_emb)

        # Get top-k indices
        top_k_indices = np.argsort(-csls_scores, axis=1)[:, :k]

        # Check if any of top-k matches are correct
        correct = 0
        for i, src_idx in enumerate(idx_src):
            if any(idx in lexicon[src_idx] for idx in top_k_indices[i]):
                correct += 1

        precision = correct / lexicon_size if lexicon_size > 0 else 0.0

        if self.verbose:
            logger.info(f"CSLS Precision@{k}: {precision:.4f}")

        return precision

    def _normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-8)


class CSLSDictionaryBuilder:
    """
    Build bilingual dictionaries using CSLS matching.

    Args:
        csls_matcher: CSLSMatcher instance
        bidirectional: Whether to use bidirectional matching (S2T & T2S)
        threshold: Minimum CSLS score threshold
        max_rank: Maximum word rank to consider (0 = no limit)
        max_size: Maximum dictionary size (0 = no limit)
    """

    def __init__(
        self,
        csls_matcher: CSLSMatcher,
        bidirectional: bool = False,
        threshold: float = 0.0,
        max_rank: int = 15000,
        max_size: int = 0
    ):
        self.csls_matcher = csls_matcher
        self.bidirectional = bidirectional
        self.threshold = threshold
        self.max_rank = max_rank
        self.max_size = max_size

    def build(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_words: List[str],
        tgt_words: List[str]
    ) -> dict:
        """
        Build bilingual dictionary using CSLS.

        Args:
            src_emb: Source embeddings
            tgt_emb: Target embeddings
            src_words: Source vocabulary
            tgt_words: Target vocabulary

        Returns:
            Dictionary mapping source words to target words
        """
        # Filter by rank
        if self.max_rank > 0:
            src_emb = src_emb[:self.max_rank]
            src_words = src_words[:self.max_rank]

        # Get S2T matches
        s2t_matches = self.csls_matcher.get_matches(src_emb, tgt_emb, src_to_tgt=True)

        # Build dictionary from S2T
        dictionary = {}
        for i, (tgt_idx, score) in enumerate(s2t_matches):
            if score >= self.threshold:
                src_word = src_words[i]
                tgt_word = tgt_words[tgt_idx]
                dictionary[src_word] = tgt_word

        # If bidirectional, also check T2S
        if self.bidirectional:
            t2s_matches = self.csls_matcher.get_matches(src_emb, tgt_emb, src_to_tgt=False)

            # Keep only mutually nearest neighbors
            filtered_dict = {}
            for src_word, tgt_word in dictionary.items():
                src_idx = src_words.index(src_word)
                tgt_idx = tgt_words.index(tgt_word)

                # Check if T2S also points back to source
                if t2s_matches[tgt_idx][0] == src_idx:
                    filtered_dict[src_word] = tgt_word

            dictionary = filtered_dict

        # Apply max size constraint
        if self.max_size > 0 and len(dictionary) > self.max_size:
            items = list(dictionary.items())[:self.max_size]
            dictionary = dict(items)

        logger.info(f"Built CSLS dictionary with {len(dictionary)} entries")

        return dictionary
