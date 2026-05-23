"""Bilingual embedding mapper."""

from typing import Dict, Any, Optional
import numpy as np
from bilingual_embeddings.core.base import BaseMapper


class BilingualMapper(BaseMapper):
    """Maps source language embeddings to target language space."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize bilingual mapper.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.method = config.get('mapping', {}).get('method', 'orthogonal')

    def learn_mapping(self,
                      source_embeddings: np.ndarray,
                      target_embeddings: np.ndarray,
                      seed_dict: Optional[Dict[str, str]] = None) -> None:
        """
        Learn mapping from source to target space.

        Args:
            source_embeddings: Source language embeddings (n x d)
            target_embeddings: Target language embeddings (m x d)
            seed_dict: Optional seed dictionary {source_word: target_word}
        """
        if self.method == 'orthogonal':
            self._learn_orthogonal_mapping(source_embeddings, target_embeddings)
        elif self.method == 'linear':
            self._learn_linear_mapping(source_embeddings, target_embeddings)
        else:
            raise ValueError(f"Unknown mapping method: {self.method}")

    def _learn_orthogonal_mapping(self,
                                   source_embeddings: np.ndarray,
                                   target_embeddings: np.ndarray) -> None:
        """
        Learn orthogonal (Procrustes) mapping.

        Args:
            source_embeddings: Source embeddings
            target_embeddings: Target embeddings
        """
        # Compute SVD of X^T Y
        U, _, Vt = np.linalg.svd(source_embeddings.T @ target_embeddings)

        # Optimal orthogonal mapping
        self.mapping_matrix = U @ Vt

    def _learn_linear_mapping(self,
                              source_embeddings: np.ndarray,
                              target_embeddings: np.ndarray) -> None:
        """
        Learn linear mapping with least squares.

        Args:
            source_embeddings: Source embeddings
            target_embeddings: Target embeddings
        """
        # W = (X^T X)^{-1} X^T Y
        self.mapping_matrix = np.linalg.lstsq(
            source_embeddings,
            target_embeddings,
            rcond=None
        )[0]

    def map(self, source_embedding: np.ndarray) -> np.ndarray:
        """
        Map source embedding to target space.

        Args:
            source_embedding: Source embedding vector

        Returns:
            Mapped embedding in target space
        """
        if self.mapping_matrix is None:
            raise ValueError("Mapping not learned yet. Call learn_mapping first.")

        return source_embedding @ self.mapping_matrix

    def save(self, path: str) -> None:
        """
        Save mapping to disk.

        Args:
            path: Path to save mapping
        """
        np.save(path, self.mapping_matrix)

    def load(self, path: str) -> None:
        """
        Load mapping from disk.

        Args:
            path: Path to load mapping from
        """
        self.mapping_matrix = np.load(path)
