"""Embedding visualization tools."""

from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt


class EmbeddingVisualizer:
    """Visualize embeddings in 2D/3D space."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize visualizer.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.method = config.get('visualization', {}).get('method', 'tsne')
        self.perplexity = config.get('visualization', {}).get('perplexity', 30)
        self.n_components = config.get('visualization', {}).get('n_components', 2)

    def plot_embeddings(self,
                        source_embedding,
                        target_embedding,
                        words: Optional[List[str]] = None,
                        output_path: Optional[str] = None,
                        show_labels: bool = True) -> None:
        """
        Plot embeddings in 2D space.

        Args:
            source_embedding: Source language embeddings
            target_embedding: Target language embeddings
            words: Optional list of words to visualize
            output_path: Optional path to save plot
            show_labels: Whether to show word labels
        """
        # Collect embeddings
        source_words = words or list(source_embedding.get_vocabulary())[:100]
        target_words = words or list(target_embedding.get_vocabulary())[:100]

        source_vectors = []
        source_labels = []
        for word in source_words:
            vec = source_embedding.get_vector(word)
            if vec is not None:
                source_vectors.append(vec)
                source_labels.append(word)

        target_vectors = []
        target_labels = []
        for word in target_words:
            vec = target_embedding.get_vector(word)
            if vec is not None:
                target_vectors.append(vec)
                target_labels.append(word)

        if not source_vectors or not target_vectors:
            print("No vectors to visualize")
            return

        # Combine vectors
        all_vectors = np.vstack([source_vectors, target_vectors])
        all_labels = source_labels + target_labels

        # Reduce dimensionality
        reduced = self._reduce_dimensions(all_vectors)

        # Split back
        n_source = len(source_vectors)
        source_reduced = reduced[:n_source]
        target_reduced = reduced[n_source:]

        # Plot
        plt.figure(figsize=(12, 8))

        plt.scatter(source_reduced[:, 0], source_reduced[:, 1],
                   c='blue', alpha=0.6, label='Source', s=50)
        plt.scatter(target_reduced[:, 0], target_reduced[:, 1],
                   c='red', alpha=0.6, label='Target', s=50)

        if show_labels:
            for i, label in enumerate(source_labels):
                plt.annotate(label, (source_reduced[i, 0], source_reduced[i, 1]),
                           fontsize=8, alpha=0.7)

            for i, label in enumerate(target_labels):
                plt.annotate(label, (target_reduced[i, 0], target_reduced[i, 1]),
                           fontsize=8, alpha=0.7)

        plt.xlabel(f'{self.method.upper()} Component 1')
        plt.ylabel(f'{self.method.upper()} Component 2')
        plt.title('Bilingual Embedding Visualization')
        plt.legend()
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_aligned_words(self,
                           source_embedding,
                           target_embedding,
                           word_pairs: List[Tuple[str, str]],
                           mapper,
                           output_path: Optional[str] = None) -> None:
        """
        Plot aligned word pairs with arrows.

        Args:
            source_embedding: Source embeddings
            target_embedding: Target embeddings
            word_pairs: List of (source_word, target_word) pairs
            mapper: Cross-lingual mapper
            output_path: Optional output path
        """
        source_vectors = []
        target_vectors = []
        mapped_vectors = []
        labels = []

        for src_word, tgt_word in word_pairs:
            src_vec = source_embedding.get_vector(src_word)
            tgt_vec = target_embedding.get_vector(tgt_word)

            if src_vec is not None and tgt_vec is not None:
                mapped_vec = mapper.map(src_vec)

                source_vectors.append(src_vec)
                target_vectors.append(tgt_vec)
                mapped_vectors.append(mapped_vec)
                labels.append((src_word, tgt_word))

        if not source_vectors:
            print("No valid word pairs to visualize")
            return

        # Combine and reduce
        all_vectors = np.vstack([mapped_vectors, target_vectors])
        reduced = self._reduce_dimensions(all_vectors)

        n_pairs = len(mapped_vectors)
        mapped_reduced = reduced[:n_pairs]
        target_reduced = reduced[n_pairs:]

        # Plot
        plt.figure(figsize=(12, 8))

        for i in range(n_pairs):
            plt.arrow(mapped_reduced[i, 0], mapped_reduced[i, 1],
                     target_reduced[i, 0] - mapped_reduced[i, 0],
                     target_reduced[i, 1] - mapped_reduced[i, 1],
                     head_width=0.1, head_length=0.1, fc='gray', ec='gray', alpha=0.5)

        plt.scatter(mapped_reduced[:, 0], mapped_reduced[:, 1],
                   c='blue', alpha=0.7, label='Mapped Source', s=100)
        plt.scatter(target_reduced[:, 0], target_reduced[:, 1],
                   c='red', alpha=0.7, label='Target', s=100)

        for i, (src, tgt) in enumerate(labels):
            plt.annotate(src, (mapped_reduced[i, 0], mapped_reduced[i, 1]),
                       fontsize=9, fontweight='bold')
            plt.annotate(tgt, (target_reduced[i, 0], target_reduced[i, 1]),
                       fontsize=9, fontweight='bold')

        plt.xlabel(f'{self.method.upper()} Component 1')
        plt.ylabel(f'{self.method.upper()} Component 2')
        plt.title('Cross-lingual Word Alignment')
        plt.legend()
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def _reduce_dimensions(self, vectors: np.ndarray) -> np.ndarray:
        """
        Reduce dimensionality of vectors.

        Args:
            vectors: Input vectors (n x d)

        Returns:
            Reduced vectors (n x n_components)
        """
        if self.method == 'tsne':
            return self._tsne(vectors)
        elif self.method == 'umap':
            return self._umap(vectors)
        elif self.method == 'pca':
            return self._pca(vectors)
        else:
            raise ValueError(f"Unknown visualization method: {self.method}")

    def _tsne(self, vectors: np.ndarray) -> np.ndarray:
        """Apply t-SNE dimensionality reduction."""
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            raise ImportError("scikit-learn required. Install with: pip install scikit-learn")

        tsne = TSNE(n_components=self.n_components,
                   perplexity=min(self.perplexity, len(vectors) - 1),
                   random_state=42)
        return tsne.fit_transform(vectors)

    def _umap(self, vectors: np.ndarray) -> np.ndarray:
        """Apply UMAP dimensionality reduction."""
        try:
            import umap
        except ImportError:
            raise ImportError("UMAP required. Install with: pip install umap-learn")

        reducer = umap.UMAP(n_components=self.n_components, random_state=42)
        return reducer.fit_transform(vectors)

    def _pca(self, vectors: np.ndarray) -> np.ndarray:
        """Apply PCA dimensionality reduction."""
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            raise ImportError("scikit-learn required. Install with: pip install scikit-learn")

        pca = PCA(n_components=self.n_components)
        return pca.fit_transform(vectors)

    def plot_3d(self,
                source_embedding,
                target_embedding,
                words: Optional[List[str]] = None,
                output_path: Optional[str] = None) -> None:
        """
        Plot embeddings in 3D space.

        Args:
            source_embedding: Source embeddings
            target_embedding: Target embeddings
            words: Optional list of words
            output_path: Optional output path
        """
        from mpl_toolkits.mplot3d import Axes3D

        # Temporarily set to 3D
        original_components = self.n_components
        self.n_components = 3

        # Collect vectors (similar to plot_embeddings)
        source_words = words or list(source_embedding.get_vocabulary())[:100]
        target_words = words or list(target_embedding.get_vocabulary())[:100]

        source_vectors = [source_embedding.get_vector(w) for w in source_words
                         if source_embedding.get_vector(w) is not None]
        target_vectors = [target_embedding.get_vector(w) for w in target_words
                         if target_embedding.get_vector(w) is not None]

        if not source_vectors or not target_vectors:
            print("No vectors to visualize")
            self.n_components = original_components
            return

        all_vectors = np.vstack([source_vectors, target_vectors])
        reduced = self._reduce_dimensions(all_vectors)

        n_source = len(source_vectors)
        source_reduced = reduced[:n_source]
        target_reduced = reduced[n_source:]

        # Plot 3D
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(source_reduced[:, 0], source_reduced[:, 1], source_reduced[:, 2],
                  c='blue', alpha=0.6, label='Source', s=50)
        ax.scatter(target_reduced[:, 0], target_reduced[:, 1], target_reduced[:, 2],
                  c='red', alpha=0.6, label='Target', s=50)

        ax.set_xlabel(f'{self.method.upper()} 1')
        ax.set_ylabel(f'{self.method.upper()} 2')
        ax.set_zlabel(f'{self.method.upper()} 3')
        ax.set_title('3D Bilingual Embedding Visualization')
        ax.legend()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

        # Restore original
        self.n_components = original_components
