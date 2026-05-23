"""
Refinement Methods for Bilingual Embeddings

Implements Procrustes alignment and CSLS (Cross-domain Similarity Local Scaling)
for refining and evaluating bilingual embeddings.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from scipy.linalg import orthogonal_procrustes


class ProcrustesRefiner:
    """
    Procrustes refinement for bilingual embeddings.

    Uses Orthogonal Procrustes analysis to find the best orthogonal mapping
    between source and target embeddings based on a seed dictionary.
    """

    def __init__(self, verbose: bool = False):
        """
        Initialize the Procrustes refiner.

        Args:
            verbose: Whether to print progress information
        """
        self.verbose = verbose
        self.mapping_matrix = None

    def fit(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        seed_dict: Dict[int, int]
    ) -> np.ndarray:
        """
        Compute Procrustes alignment matrix.

        Args:
            src_embeddings: Source embeddings [vocab_size, dim]
            tgt_embeddings: Target embeddings [vocab_size, dim]
            seed_dict: Dictionary mapping source indices to target indices

        Returns:
            Orthogonal mapping matrix [dim, dim]
        """
        # Extract aligned pairs
        src_indices = list(seed_dict.keys())
        tgt_indices = list(seed_dict.values())

        X_src = src_embeddings[src_indices]
        Y_tgt = tgt_embeddings[tgt_indices]

        # Compute Procrustes solution: X_src @ W ≈ Y_tgt
        # W = argmin ||X_src @ W - Y_tgt||_F subject to W^T W = I
        W, _ = orthogonal_procrustes(X_src, Y_tgt)

        self.mapping_matrix = W

        if self.verbose:
            # Compute alignment error
            aligned = X_src @ W
            error = np.linalg.norm(aligned - Y_tgt, 'fro')
            print(f"Procrustes alignment error: {error:.4f}")

        return W

    def transform(self, src_embeddings: np.ndarray) -> np.ndarray:
        """
        Transform source embeddings using the learned mapping.

        Args:
            src_embeddings: Source embeddings to transform

        Returns:
            Transformed embeddings
        """
        if self.mapping_matrix is None:
            raise ValueError("Must call fit() before transform()")

        return src_embeddings @ self.mapping_matrix

    def fit_transform(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        seed_dict: Dict[int, int]
    ) -> np.ndarray:
        """
        Fit and transform in one step.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            seed_dict: Seed dictionary

        Returns:
            Transformed source embeddings
        """
        self.fit(src_embeddings, tgt_embeddings, seed_dict)
        return self.transform(src_embeddings)

    def iterative_refinement(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        initial_dict: Dict[int, int],
        iterations: int = 5,
        dict_size: int = 5000
    ) -> Tuple[np.ndarray, Dict[int, int]]:
        """
        Iteratively refine the mapping using induced dictionaries.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            initial_dict: Initial seed dictionary
            iterations: Number of refinement iterations
            dict_size: Size of induced dictionary for each iteration

        Returns:
            Tuple of (final mapping matrix, final dictionary)
        """
        current_dict = initial_dict
        csls_scorer = CSLSScorer(k=10)

        for i in range(iterations):
            if self.verbose:
                print(f"\nRefinement iteration {i+1}/{iterations}")

            # Fit Procrustes with current dictionary
            W = self.fit(src_embeddings, tgt_embeddings, current_dict)

            # Transform source embeddings
            src_aligned = self.transform(src_embeddings)

            # Induce new dictionary using CSLS
            current_dict = csls_scorer.induce_dictionary(
                src_aligned,
                tgt_embeddings,
                k=dict_size
            )

            if self.verbose:
                print(f"Induced dictionary size: {len(current_dict)}")

        return self.mapping_matrix, current_dict


class CSLSScorer:
    """
    Cross-domain Similarity Local Scaling (CSLS) for bilingual embeddings.

    CSLS reduces the hubness problem in nearest neighbor search by
    normalizing similarities based on the average similarity to k nearest neighbors.
    """

    def __init__(self, k: int = 10):
        """
        Initialize CSLS scorer.

        Args:
            k: Number of nearest neighbors for CSLS computation
        """
        self.k = k
        self.src_mean_similarity = None
        self.tgt_mean_similarity = None

    def compute_mean_similarity(
        self,
        embeddings: np.ndarray,
        k: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute mean similarity to k nearest neighbors for each embedding.

        Args:
            embeddings: Embeddings matrix [vocab_size, dim]
            k: Number of neighbors (default: self.k)

        Returns:
            Mean similarities [vocab_size]
        """
        if k is None:
            k = self.k

        # Normalize embeddings
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)

        # Compute similarity matrix
        sim_matrix = embeddings @ embeddings.T

        # For each embedding, get mean similarity to k nearest neighbors
        # Note: top neighbor is the word itself, so we take k+1 and skip the first
        top_k_sims = np.partition(sim_matrix, -k-1, axis=1)[:, -k-1:-1]
        mean_sims = top_k_sims.mean(axis=1)

        return mean_sims

    def fit(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray
    ):
        """
        Compute mean similarities for source and target embeddings.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
        """
        self.src_mean_similarity = self.compute_mean_similarity(src_embeddings)
        self.tgt_mean_similarity = self.compute_mean_similarity(tgt_embeddings)

    def compute_csls(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Compute CSLS scores between source and target embeddings.

        Args:
            src_embeddings: Source embeddings [n_src, dim]
            tgt_embeddings: Target embeddings [n_tgt, dim]

        Returns:
            CSLS scores [n_src, n_tgt]
        """
        # Normalize embeddings
        src_norm = src_embeddings / (np.linalg.norm(src_embeddings, axis=1, keepdims=True) + 1e-8)
        tgt_norm = tgt_embeddings / (np.linalg.norm(tgt_embeddings, axis=1, keepdims=True) + 1e-8)

        # Compute cosine similarity
        cosine_sim = src_norm @ tgt_norm.T

        # Compute mean similarities if not already done
        if self.src_mean_similarity is None or self.tgt_mean_similarity is None:
            self.fit(src_embeddings, tgt_embeddings)

        # CSLS(x, y) = 2 * cos(x, y) - r_T(x) - r_S(y)
        # where r_T(x) is mean similarity of x to its k nearest targets
        # and r_S(y) is mean similarity of y to its k nearest sources
        csls = 2 * cosine_sim - self.src_mean_similarity[:, np.newaxis] - self.tgt_mean_similarity[np.newaxis, :]

        return csls

    def induce_dictionary(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        k: int = 5000,
        batch_size: int = 1000
    ) -> Dict[int, int]:
        """
        Induce bilingual dictionary using CSLS.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            k: Number of dictionary entries to induce
            batch_size: Batch size for processing

        Returns:
            Dictionary mapping source indices to target indices
        """
        n_src = min(k, len(src_embeddings))
        induced_dict = {}

        # Process in batches to handle large vocabularies
        for i in range(0, n_src, batch_size):
            end_i = min(i + batch_size, n_src)
            batch_src = src_embeddings[i:end_i]

            # Compute CSLS scores for batch
            csls_scores = self.compute_csls(batch_src, tgt_embeddings)

            # Find best target for each source word
            best_targets = np.argmax(csls_scores, axis=1)

            for j, tgt_idx in enumerate(best_targets):
                induced_dict[i + j] = int(tgt_idx)

        return induced_dict

    def compute_accuracy(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        test_dict: Dict[int, int],
        k: int = 1
    ) -> float:
        """
        Compute P@k accuracy on a test dictionary.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            test_dict: Test dictionary {src_idx: tgt_idx}
            k: Number of top candidates to consider

        Returns:
            Accuracy (proportion of correct translations in top-k)
        """
        src_indices = list(test_dict.keys())
        tgt_indices = list(test_dict.values())

        # Get embeddings for test words
        test_src = src_embeddings[src_indices]

        # Compute CSLS scores
        csls_scores = self.compute_csls(test_src, tgt_embeddings)

        # Get top-k predictions for each source word
        top_k_preds = np.argsort(csls_scores, axis=1)[:, -k:]

        # Check if correct target is in top-k
        correct = 0
        for i, tgt_idx in enumerate(tgt_indices):
            if tgt_idx in top_k_preds[i]:
                correct += 1

        accuracy = correct / len(test_dict)
        return accuracy
