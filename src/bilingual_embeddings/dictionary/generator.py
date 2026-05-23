"""Bilingual dictionary generation."""

from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import json


class DictionaryGenerator:
    """Generate bilingual dictionaries from embeddings."""

    def __init__(self,
                 source_embedding,
                 target_embedding,
                 mapper,
                 config: Dict[str, Any]):
        """
        Initialize dictionary generator.

        Args:
            source_embedding: Source language embedding model
            target_embedding: Target language embedding model
            mapper: Cross-lingual mapper
            config: Configuration dictionary
        """
        self.source_embedding = source_embedding
        self.target_embedding = target_embedding
        self.mapper = mapper
        self.top_k = config.get('dictionary', {}).get('top_k', 10)
        self.similarity_threshold = config.get('dictionary', {}).get('similarity_threshold', 0.0)
        self.use_csls = config.get('dictionary', {}).get('use_csls', True)

    def generate(self, source_words: Optional[List[str]] = None) -> Dict[str, List[Tuple[str, float]]]:
        """
        Generate bilingual dictionary.

        Args:
            source_words: Optional list of source words (if None, use all vocabulary)

        Returns:
            Dictionary mapping source words to list of (target_word, score) tuples
        """
        if source_words is None:
            source_words = self.source_embedding.get_vocabulary()

        dictionary = {}

        for source_word in source_words:
            source_vec = self.source_embedding.get_vector(source_word)

            if source_vec is None:
                continue

            # Map to target space
            mapped_vec = self.mapper.map(source_vec)

            # Find nearest neighbors
            if self.use_csls:
                translations = self._csls_search(mapped_vec, source_word)
            else:
                translations = self._nearest_neighbor_search(mapped_vec)

            # Filter by threshold
            translations = [
                (word, score) for word, score in translations
                if score >= self.similarity_threshold
            ]

            if translations:
                dictionary[source_word] = translations[:self.top_k]

        return dictionary

    def _nearest_neighbor_search(self, query_vec: np.ndarray) -> List[Tuple[str, float]]:
        """
        Find nearest neighbors using cosine similarity.

        Args:
            query_vec: Query vector

        Returns:
            List of (word, similarity) tuples
        """
        similarities = []
        target_vocab = self.target_embedding.get_vocabulary()

        for target_word in target_vocab:
            target_vec = self.target_embedding.get_vector(target_word)

            if target_vec is not None:
                similarity = self._cosine_similarity(query_vec, target_vec)
                similarities.append((target_word, float(similarity)))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities

    def _csls_search(self, query_vec: np.ndarray, source_word: str) -> List[Tuple[str, float]]:
        """
        Cross-domain Similarity Local Scaling (CSLS) for better retrieval.

        Args:
            query_vec: Query vector
            source_word: Source word

        Returns:
            List of (word, score) tuples
        """
        k = 10  # Number of neighbors for CSLS

        # Compute nearest neighbors
        nn_results = self._nearest_neighbor_search(query_vec)

        # Compute mean similarity to k nearest neighbors for each target word
        target_vocab = self.target_embedding.get_vocabulary()
        mean_similarities = {}

        for target_word in target_vocab[:min(len(target_vocab), 1000)]:  # Limit for efficiency
            target_vec = self.target_embedding.get_vector(target_word)

            if target_vec is not None:
                # Find k nearest source words to this target
                source_sims = []
                for src_word in list(self.source_embedding.get_vocabulary())[:min(1000, len(target_vocab))]:
                    src_vec = self.source_embedding.get_vector(src_word)
                    if src_vec is not None:
                        mapped_src = self.mapper.map(src_vec)
                        sim = self._cosine_similarity(mapped_src, target_vec)
                        source_sims.append(sim)

                if source_sims:
                    source_sims.sort(reverse=True)
                    mean_similarities[target_word] = np.mean(source_sims[:k])

        # Compute CSLS scores
        csls_scores = []
        for target_word, cos_sim in nn_results[:100]:  # Top 100 candidates
            mean_sim = mean_similarities.get(target_word, 0.0)
            csls_score = 2 * cos_sim - mean_sim
            csls_scores.append((target_word, float(csls_score)))

        csls_scores.sort(key=lambda x: x[1], reverse=True)
        return csls_scores

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Cosine similarity
        """
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return np.dot(vec1, vec2) / (norm1 * norm2)

    def save(self, dictionary: Dict[str, List[Tuple[str, float]]], path: str) -> None:
        """
        Save dictionary to file.

        Args:
            dictionary: Dictionary to save
            path: Output path
        """
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(dictionary, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> Dict[str, List[Tuple[str, float]]]:
        """
        Load dictionary from file.

        Args:
            path: Input path

        Returns:
            Loaded dictionary
        """
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
