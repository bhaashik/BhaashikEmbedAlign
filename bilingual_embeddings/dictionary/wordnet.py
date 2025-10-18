"""WordNet data creation from bilingual embeddings."""

from typing import Dict, List, Set, Tuple, Any, Optional
import json


class WordNetBuilder:
    """Build WordNet-like data from bilingual embeddings and dictionary."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize WordNet builder.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.synsets = {}
        self.word_to_synsets = {}

    def build_from_dictionary(self,
                              dictionary: Dict[str, List[Tuple[str, float]]],
                              source_embedding,
                              target_embedding,
                              similarity_threshold: float = 0.7) -> None:
        """
        Build WordNet structure from bilingual dictionary.

        Args:
            dictionary: Bilingual dictionary
            source_embedding: Source language embeddings
            target_embedding: Target language embeddings
            similarity_threshold: Minimum similarity for grouping
        """
        synset_id = 0

        # Group words into synsets based on translation similarity
        processed = set()

        for source_word, translations in dictionary.items():
            if source_word in processed:
                continue

            # Create synset
            synset = {
                'id': f'synset_{synset_id:06d}',
                'source_words': {source_word},
                'target_words': set(),
                'definition': '',
                'examples': []
            }

            # Add target words
            for target_word, score in translations:
                if score >= similarity_threshold:
                    synset['target_words'].add(target_word)

            # Find similar source words
            source_vec = source_embedding.get_vector(source_word)
            if source_vec is not None:
                similar_words = source_embedding.get_similar_words(source_word, top_k=10)

                for similar_word, sim_score in similar_words:
                    if sim_score >= similarity_threshold and similar_word in dictionary:
                        # Check if translations overlap
                        similar_translations = {w for w, _ in dictionary[similar_word]}
                        if len(synset['target_words'] & similar_translations) > 0:
                            synset['source_words'].add(similar_word)
                            processed.add(similar_word)

            self.synsets[synset['id']] = synset

            # Update word to synset mapping
            for word in synset['source_words']:
                if word not in self.word_to_synsets:
                    self.word_to_synsets[word] = []
                self.word_to_synsets[word].append(synset['id'])

            processed.add(source_word)
            synset_id += 1

    def add_relations(self,
                      source_embedding,
                      relation_type: str = 'similarity') -> None:
        """
        Add lexical relations between synsets.

        Args:
            source_embedding: Source language embeddings
            relation_type: Type of relation to add
        """
        for synset_id, synset in self.synsets.items():
            synset['relations'] = {
                'hypernyms': [],
                'hyponyms': [],
                'similar_to': [],
                'antonyms': []
            }

            # Find similar synsets
            if relation_type == 'similarity':
                for other_id, other_synset in self.synsets.items():
                    if other_id == synset_id:
                        continue

                    # Compute similarity between synsets
                    similarity = self._compute_synset_similarity(
                        synset,
                        other_synset,
                        source_embedding
                    )

                    if similarity > 0.6:
                        synset['relations']['similar_to'].append(other_id)

    def _compute_synset_similarity(self,
                                    synset1: Dict[str, Any],
                                    synset2: Dict[str, Any],
                                    embedding) -> float:
        """
        Compute similarity between two synsets.

        Args:
            synset1: First synset
            synset2: Second synset
            embedding: Embedding model

        Returns:
            Similarity score
        """
        words1 = list(synset1['source_words'])
        words2 = list(synset2['source_words'])

        if not words1 or not words2:
            return 0.0

        # Average pairwise similarity
        similarities = []

        for word1 in words1:
            vec1 = embedding.get_vector(word1)
            if vec1 is None:
                continue

            for word2 in words2:
                vec2 = embedding.get_vector(word2)
                if vec2 is None:
                    continue

                import numpy as np
                sim = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
                similarities.append(sim)

        return float(np.mean(similarities)) if similarities else 0.0

    def get_synsets(self, word: str) -> List[Dict[str, Any]]:
        """
        Get synsets containing a word.

        Args:
            word: Query word

        Returns:
            List of synsets
        """
        synset_ids = self.word_to_synsets.get(word, [])
        return [self.synsets[sid] for sid in synset_ids]

    def get_translations(self, word: str) -> Set[str]:
        """
        Get all translations for a word across all synsets.

        Args:
            word: Query word

        Returns:
            Set of translations
        """
        translations = set()

        for synset in self.get_synsets(word):
            translations.update(synset['target_words'])

        return translations

    def save(self, path: str) -> None:
        """
        Save WordNet data.

        Args:
            path: Output path
        """
        data = {
            'synsets': {k: {
                **v,
                'source_words': list(v['source_words']),
                'target_words': list(v['target_words'])
            } for k, v in self.synsets.items()},
            'word_to_synsets': self.word_to_synsets
        }

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        """
        Load WordNet data.

        Args:
            path: Input path
        """
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.synsets = {k: {
            **v,
            'source_words': set(v['source_words']),
            'target_words': set(v['target_words'])
        } for k, v in data['synsets'].items()}

        self.word_to_synsets = data['word_to_synsets']
