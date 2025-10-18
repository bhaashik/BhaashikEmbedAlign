"""
WordNet data creation module for less-resourced languages.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WordNetCreator:
    """
    Create WordNet-like semantic networks for less-resourced languages.
    
    Uses:
    - Bilingual embeddings for semantic similarity
    - Dictionaries for translation links
    - Monolingual resources for synonymy
    """
    
    def __init__(self, language: str):
        """
        Initialize WordNetCreator.
        
        Args:
            language: Target language code
        """
        self.language = language
        self.synsets: Dict[str, Set[str]] = {}
        self.hypernyms: Dict[str, Set[str]] = defaultdict(set)
        self.hyponyms: Dict[str, Set[str]] = defaultdict(set)
        self.word_to_synsets: Dict[str, Set[str]] = defaultdict(set)
        
        logger.info(f"Initialized WordNetCreator for language={language}")
    
    def create_from_embeddings(
        self,
        embeddings: Dict[str, np.ndarray],
        similarity_threshold: float = 0.7,
        min_cluster_size: int = 2,
        max_cluster_size: int = 10
    ):
        """
        Create synsets from word embeddings using clustering.
        
        Args:
            embeddings: Dictionary of word embeddings
            similarity_threshold: Minimum similarity for same synset
            min_cluster_size: Minimum words per synset
            max_cluster_size: Maximum words per synset
        """
        logger.info("Creating synsets from embeddings")
        
        words = list(embeddings.keys())
        used_words = set()
        synset_id = 0
        
        for i, word1 in enumerate(words):
            if word1 in used_words:
                continue
            
            # Find similar words
            similar_words = [word1]
            vec1 = embeddings[word1]
            
            for word2 in words[i+1:]:
                if word2 in used_words:
                    continue
                
                vec2 = embeddings[word2]
                similarity = self._cosine_similarity(vec1, vec2)
                
                if similarity >= similarity_threshold:
                    similar_words.append(word2)
                
                if len(similar_words) >= max_cluster_size:
                    break
            
            # Create synset if meets criteria
            if len(similar_words) >= min_cluster_size:
                synset_name = f"{self.language}_synset_{synset_id:05d}"
                self.synsets[synset_name] = set(similar_words)
                
                for word in similar_words:
                    self.word_to_synsets[word].add(synset_name)
                    used_words.add(word)
                
                synset_id += 1
        
        logger.info(f"Created {len(self.synsets)} synsets from embeddings")
        
        return self
    
    def transfer_from_source_wordnet(
        self,
        source_wordnet: Dict[str, Set[str]],
        dictionary,
        min_confidence: float = 0.5
    ):
        """
        Transfer WordNet structure from source language using dictionary.
        
        Args:
            source_wordnet: Source language WordNet (synset_id -> words)
            dictionary: DictionaryGenerator instance
            min_confidence: Minimum translation confidence
        """
        logger.info("Transferring WordNet structure from source language")
        
        transferred_synsets = 0
        
        for src_synset_id, src_words in source_wordnet.items():
            target_words = set()
            
            # Translate all words in synset
            for src_word in src_words:
                translations = dictionary.get_translations(src_word)
                
                for tgt_word, confidence in translations:
                    if confidence >= min_confidence:
                        target_words.add(tgt_word)
            
            # Create target synset if we have translations
            if target_words:
                # Generate new synset ID for target language
                tgt_synset_id = f"{self.language}_{src_synset_id}"
                self.synsets[tgt_synset_id] = target_words
                
                for word in target_words:
                    self.word_to_synsets[word].add(tgt_synset_id)
                
                transferred_synsets += 1
        
        logger.info(f"Transferred {transferred_synsets} synsets to {self.language}")
        
        return self
    
    def add_semantic_relations(
        self,
        embeddings: Dict[str, np.ndarray],
        relation_type: str = "hypernym",
        threshold: float = 0.6
    ):
        """
        Add semantic relations between synsets using embeddings.
        
        Args:
            embeddings: Word embeddings dictionary
            relation_type: Type of relation ('hypernym', 'hyponym')
            threshold: Similarity threshold
        """
        logger.info(f"Adding {relation_type} relations")
        
        synset_list = list(self.synsets.items())
        
        for i, (synset1_id, words1) in enumerate(synset_list):
            # Compute average embedding for synset1
            vecs1 = [embeddings[w] for w in words1 if w in embeddings]
            if not vecs1:
                continue
            
            avg_vec1 = np.mean(vecs1, axis=0)
            
            for synset2_id, words2 in synset_list[i+1:]:
                # Compute average embedding for synset2
                vecs2 = [embeddings[w] for w in words2 if w in embeddings]
                if not vecs2:
                    continue
                
                avg_vec2 = np.mean(vecs2, axis=0)
                
                # Check similarity
                similarity = self._cosine_similarity(avg_vec1, avg_vec2)
                
                if similarity >= threshold:
                    if relation_type == "hypernym":
                        # Heuristic: more general terms have more similar words
                        if len(words1) < len(words2):
                            self.hypernyms[synset1_id].add(synset2_id)
                            self.hyponyms[synset2_id].add(synset1_id)
                        else:
                            self.hypernyms[synset2_id].add(synset1_id)
                            self.hyponyms[synset1_id].add(synset2_id)
        
        logger.info(
            f"Added {sum(len(v) for v in self.hypernyms.values())} hypernym relations"
        )
        
        return self
    
    def get_synsets_for_word(self, word: str) -> List[str]:
        """
        Get all synsets containing the word.
        
        Args:
            word: Word to look up
            
        Returns:
            List of synset IDs
        """
        return list(self.word_to_synsets.get(word, set()))
    
    def get_synonyms(self, word: str) -> Set[str]:
        """
        Get synonyms for a word from all its synsets.
        
        Args:
            word: Word to find synonyms for
            
        Returns:
            Set of synonym words
        """
        synonyms = set()
        
        for synset_id in self.word_to_synsets.get(word, set()):
            synonyms.update(self.synsets[synset_id])
        
        # Remove the word itself
        synonyms.discard(word)
        
        return synonyms
    
    def get_hypernyms(self, word: str) -> Set[str]:
        """
        Get hypernyms (more general terms) for a word.
        
        Args:
            word: Word to find hypernyms for
            
        Returns:
            Set of hypernym words
        """
        hypernym_words = set()
        
        for synset_id in self.word_to_synsets.get(word, set()):
            for hypernym_synset in self.hypernyms[synset_id]:
                hypernym_words.update(self.synsets[hypernym_synset])
        
        return hypernym_words
    
    def get_hyponyms(self, word: str) -> Set[str]:
        """
        Get hyponyms (more specific terms) for a word.
        
        Args:
            word: Word to find hyponyms for
            
        Returns:
            Set of hyponym words
        """
        hyponym_words = set()
        
        for synset_id in self.word_to_synsets.get(word, set()):
            for hyponym_synset in self.hyponyms[synset_id]:
                hyponym_words.update(self.synsets[hyponym_synset])
        
        return hyponym_words
    
    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))
    
    def save(self, filepath: str):
        """Save WordNet data to file."""
        data = {
            "language": self.language,
            "synsets": {k: list(v) for k, v in self.synsets.items()},
            "hypernyms": {k: list(v) for k, v in self.hypernyms.items()},
            "hyponyms": {k: list(v) for k, v in self.hyponyms.items()},
            "word_to_synsets": {k: list(v) for k, v in self.word_to_synsets.items()}
        }
        np.save(filepath, data, allow_pickle=True)
        logger.info(f"Saved WordNet data to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> "WordNetCreator":
        """Load WordNet data from file."""
        data = np.load(filepath, allow_pickle=True).item()
        
        creator = cls(language=data["language"])
        creator.synsets = {k: set(v) for k, v in data["synsets"].items()}
        creator.hypernyms = defaultdict(
            set,
            {k: set(v) for k, v in data["hypernyms"].items()}
        )
        creator.hyponyms = defaultdict(
            set,
            {k: set(v) for k, v in data["hyponyms"].items()}
        )
        creator.word_to_synsets = defaultdict(
            set,
            {k: set(v) for k, v in data["word_to_synsets"].items()}
        )
        
        logger.info(f"Loaded WordNet data from {filepath}")
        return creator
    
    def export_to_wordnet_format(self, output_dir: str):
        """
        Export to standard WordNet format files.
        
        Args:
            output_dir: Output directory path
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Export synsets
        synsets_file = os.path.join(output_dir, "synsets.txt")
        with open(synsets_file, "w", encoding="utf-8") as f:
            for synset_id, words in sorted(self.synsets.items()):
                words_str = ", ".join(sorted(words))
                f.write(f"{synset_id}\t{words_str}\n")
        
        # Export relations
        relations_file = os.path.join(output_dir, "relations.txt")
        with open(relations_file, "w", encoding="utf-8") as f:
            for synset_id, hypernym_ids in sorted(self.hypernyms.items()):
                for hypernym_id in sorted(hypernym_ids):
                    f.write(f"{synset_id}\thypernym\t{hypernym_id}\n")
            
            for synset_id, hyponym_ids in sorted(self.hyponyms.items()):
                for hyponym_id in sorted(hyponym_ids):
                    f.write(f"{synset_id}\thyponym\t{hyponym_id}\n")
        
        logger.info(f"Exported WordNet data to {output_dir}")
