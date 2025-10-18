"""
Dictionary generation module using bilingual embeddings and word alignment.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DictionaryGenerator:
    """
    Generate bilingual dictionaries using various methods.
    
    Supports:
    - Alignment-based dictionary extraction
    - Embedding-based translation discovery
    - Combined approaches
    """
    
    def __init__(self, method: str = "alignment"):
        """
        Initialize DictionaryGenerator.
        
        Args:
            method: Generation method ('alignment', 'embedding', 'combined')
        """
        self.method = method
        self.dictionary: Dict[str, List[Tuple[str, float]]] = {}
        
        logger.info(f"Initialized DictionaryGenerator with method={method}")
    
    def generate_from_alignment(
        self,
        aligner,
        min_count: int = 2,
        min_confidence: float = 0.1,
        top_k: int = 5
    ):
        """
        Generate dictionary from word alignment model.
        
        Args:
            aligner: Trained WordAligner instance
            min_count: Minimum co-occurrence count
            min_confidence: Minimum translation probability
            top_k: Maximum translations per word
        """
        logger.info("Generating dictionary from word alignments")
        
        # Extract translations from alignment probabilities
        for src_word in aligner.translation_probs:
            translations = []
            
            for tgt_word, prob in aligner.translation_probs[src_word].items():
                if prob >= min_confidence:
                    translations.append((tgt_word, prob))
            
            if translations:
                # Sort by probability and keep top k
                translations.sort(key=lambda x: x[1], reverse=True)
                self.dictionary[src_word] = translations[:top_k]
        
        logger.info(f"Generated dictionary with {len(self.dictionary)} entries")
        
        return self
    
    def generate_from_embeddings(
        self,
        bilingual_embedding,
        top_k: int = 5,
        min_similarity: float = 0.3
    ):
        """
        Generate dictionary from bilingual embeddings.
        
        Args:
            bilingual_embedding: Trained BilingualEmbedding instance
            top_k: Maximum translations per word
            min_similarity: Minimum cosine similarity threshold
        """
        logger.info("Generating dictionary from bilingual embeddings")
        
        if not bilingual_embedding.source_embeddings:
            logger.error("No source embeddings available")
            return self
        
        # For each source word, find nearest neighbors in target space
        for src_word in bilingual_embedding.source_embeddings:
            neighbors = bilingual_embedding.get_nearest_neighbors(
                word=src_word,
                language="source",
                k=top_k,
                cross_lingual=True
            )
            
            # Filter by minimum similarity
            translations = [
                (word, score) for word, score in neighbors
                if score >= min_similarity
            ]
            
            if translations:
                self.dictionary[src_word] = translations
        
        logger.info(f"Generated dictionary with {len(self.dictionary)} entries")
        
        return self
    
    def generate_combined(
        self,
        aligner,
        bilingual_embedding,
        top_k: int = 5,
        alignment_weight: float = 0.5
    ):
        """
        Generate dictionary using combined alignment and embedding scores.
        
        Args:
            aligner: Trained WordAligner instance
            bilingual_embedding: Trained BilingualEmbedding instance
            top_k: Maximum translations per word
            alignment_weight: Weight for alignment scores (0-1)
        """
        logger.info("Generating dictionary using combined method")
        
        embedding_weight = 1.0 - alignment_weight
        
        # Get all source words
        source_words = set()
        if bilingual_embedding.source_embeddings:
            source_words.update(bilingual_embedding.source_embeddings.keys())
        source_words.update(aligner.translation_probs.keys())
        
        for src_word in source_words:
            combined_scores = defaultdict(float)
            
            # Get alignment-based translations
            if src_word in aligner.translation_probs:
                for tgt_word, prob in aligner.translation_probs[src_word].items():
                    combined_scores[tgt_word] += alignment_weight * prob
            
            # Get embedding-based translations
            if bilingual_embedding.source_embeddings and src_word in bilingual_embedding.source_embeddings:
                neighbors = bilingual_embedding.get_nearest_neighbors(
                    word=src_word,
                    language="source",
                    k=top_k * 2,
                    cross_lingual=True
                )
                
                for tgt_word, sim in neighbors:
                    # Normalize similarity to [0, 1]
                    normalized_sim = (sim + 1) / 2
                    combined_scores[tgt_word] += embedding_weight * normalized_sim
            
            # Sort and keep top k
            if combined_scores:
                translations = sorted(
                    combined_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:top_k]
                
                self.dictionary[src_word] = translations
        
        logger.info(f"Generated combined dictionary with {len(self.dictionary)} entries")
        
        return self
    
    def get_translations(
        self,
        word: str,
        k: Optional[int] = None
    ) -> List[Tuple[str, float]]:
        """
        Get translations for a word.
        
        Args:
            word: Source word
            k: Number of translations to return (None for all)
            
        Returns:
            List of (translation, score) tuples
        """
        translations = self.dictionary.get(word, [])
        
        if k is not None:
            return translations[:k]
        return translations
    
    def add_entry(
        self,
        source_word: str,
        target_word: str,
        score: float = 1.0
    ):
        """
        Manually add a dictionary entry.
        
        Args:
            source_word: Source word
            target_word: Target word
            score: Translation score/confidence
        """
        if source_word not in self.dictionary:
            self.dictionary[source_word] = []
        
        # Check if translation already exists
        existing = [
            (tw, s) for tw, s in self.dictionary[source_word]
            if tw != target_word
        ]
        existing.append((target_word, score))
        
        # Re-sort
        existing.sort(key=lambda x: x[1], reverse=True)
        self.dictionary[source_word] = existing
    
    def save_to_file(self, filepath: str, format: str = "tsv"):
        """
        Save dictionary to file.
        
        Args:
            filepath: Output file path
            format: Output format ('tsv', 'json')
        """
        logger.info(f"Saving dictionary to {filepath} in {format} format")
        
        if format == "tsv":
            with open(filepath, "w", encoding="utf-8") as f:
                for src_word, translations in sorted(self.dictionary.items()):
                    for tgt_word, score in translations:
                        f.write(f"{src_word}\t{tgt_word}\t{score:.4f}\n")
        
        elif format == "json":
            import json
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(self.dictionary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Dictionary saved with {len(self.dictionary)} entries")
    
    @classmethod
    def load_from_file(cls, filepath: str, format: str = "tsv") -> "DictionaryGenerator":
        """
        Load dictionary from file.
        
        Args:
            filepath: Input file path
            format: Input format ('tsv', 'json')
            
        Returns:
            DictionaryGenerator instance
        """
        logger.info(f"Loading dictionary from {filepath}")
        
        generator = cls()
        
        if format == "tsv":
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        src_word = parts[0]
                        tgt_word = parts[1]
                        score = float(parts[2]) if len(parts) >= 3 else 1.0
                        
                        generator.add_entry(src_word, tgt_word, score)
        
        elif format == "json":
            import json
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                generator.dictionary = data
        
        logger.info(f"Loaded dictionary with {len(generator.dictionary)} entries")
        return generator
    
    def evaluate(
        self,
        gold_dictionary: Dict[str, Set[str]],
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Evaluate dictionary against gold standard.
        
        Args:
            gold_dictionary: Gold standard dictionary
            k_values: List of k values for precision@k
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating dictionary")
        
        results = {}
        
        for k in k_values:
            correct = 0
            total = 0
            
            for src_word, gold_translations in gold_dictionary.items():
                if src_word in self.dictionary:
                    predicted = set([
                        tgt for tgt, _ in self.dictionary[src_word][:k]
                    ])
                    
                    if predicted & gold_translations:
                        correct += 1
                    total += 1
            
            precision = correct / total if total > 0 else 0.0
            results[f"precision@{k}"] = precision
            logger.info(f"Precision@{k}: {precision:.4f}")
        
        return results
