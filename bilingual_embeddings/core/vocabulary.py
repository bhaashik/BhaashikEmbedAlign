"""
Vocabulary class for managing word-to-index mappings.

This module provides functionality for building and managing vocabularies
for both source and target languages.
"""

from typing import List, Dict, Optional, Set
import logging
from collections import Counter

logger = logging.getLogger(__name__)


class Vocabulary:
    """
    A class to manage vocabulary for a language.
    
    This class handles word-to-index and index-to-word mappings,
    vocabulary building from corpus, and special tokens.
    
    Attributes:
        word_to_idx (Dict[str, int]): Mapping from words to indices
        idx_to_word (Dict[int, str]): Mapping from indices to words
        word_freq (Counter): Word frequency counter
    """
    
    def __init__(
        self,
        special_tokens: Optional[List[str]] = None
    ):
        """
        Initialize a Vocabulary instance.
        
        Args:
            special_tokens: List of special tokens (e.g., <PAD>, <UNK>)
        """
        self.word_to_idx: Dict[str, int] = {}
        self.idx_to_word: Dict[int, str] = {}
        self.word_freq: Counter = Counter()
        
        # Add special tokens
        if special_tokens is None:
            special_tokens = ['<PAD>', '<UNK>']
        
        for token in special_tokens:
            self.add_word(token)
        
        logger.info(f"Initialized vocabulary with {len(special_tokens)} special tokens")
    
    def add_word(self, word: str) -> int:
        """
        Add a word to the vocabulary.
        
        Args:
            word: The word to add
        
        Returns:
            Index of the word
        """
        if word not in self.word_to_idx:
            idx = len(self.word_to_idx)
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
        
        self.word_freq[word] += 1
        return self.word_to_idx[word]
    
    def build_from_corpus(
        self,
        corpus: List[List[str]],
        min_freq: int = 1,
        max_vocab_size: Optional[int] = None
    ) -> None:
        """
        Build vocabulary from a corpus.
        
        Args:
            corpus: List of tokenized sentences
            min_freq: Minimum frequency for a word to be included
            max_vocab_size: Maximum vocabulary size (None for unlimited)
        """
        # Count all words
        word_counts = Counter()
        for sentence in corpus:
            word_counts.update(sentence)
        
        # Filter by frequency and limit size
        sorted_words = sorted(
            word_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        if max_vocab_size is not None:
            # Reserve space for special tokens
            num_special = len([w for w in self.word_to_idx if w.startswith('<')])
            max_new_words = max_vocab_size - num_special
            sorted_words = sorted_words[:max_new_words]
        
        # Add words to vocabulary
        for word, freq in sorted_words:
            if freq >= min_freq:
                self.add_word(word)
        
        logger.info(
            f"Built vocabulary with {len(self.word_to_idx)} words "
            f"from corpus with {len(word_counts)} unique words"
        )
    
    def get_index(self, word: str, default: Optional[int] = None) -> Optional[int]:
        """
        Get the index of a word.
        
        Args:
            word: The word to look up
            default: Default value if word not found (uses <UNK> if None)
        
        Returns:
            Index of the word or default value
        """
        if word in self.word_to_idx:
            return self.word_to_idx[word]
        
        if default is not None:
            return default
        
        # Return <UNK> index if available
        return self.word_to_idx.get('<UNK>')
    
    def get_word(self, idx: int) -> Optional[str]:
        """
        Get the word at a given index.
        
        Args:
            idx: The index to look up
        
        Returns:
            The word at the index or None if not found
        """
        return self.idx_to_word.get(idx)
    
    def __len__(self) -> int:
        """Return the size of the vocabulary."""
        return len(self.word_to_idx)
    
    def __contains__(self, word: str) -> bool:
        """Check if a word is in the vocabulary."""
        return word in self.word_to_idx
    
    def get_most_common(self, n: int = 10) -> List[tuple]:
        """
        Get the n most common words.
        
        Args:
            n: Number of words to return
        
        Returns:
            List of (word, frequency) tuples
        """
        return self.word_freq.most_common(n)
    
    def save(self, filepath: str) -> None:
        """
        Save vocabulary to file.
        
        Args:
            filepath: Path to save the vocabulary
        """
        import json
        
        data = {
            'word_to_idx': self.word_to_idx,
            'word_freq': dict(self.word_freq)
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved vocabulary to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'Vocabulary':
        """
        Load vocabulary from file.
        
        Args:
            filepath: Path to the saved vocabulary
        
        Returns:
            Vocabulary instance with loaded data
        """
        import json
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        vocab = cls(special_tokens=[])
        vocab.word_to_idx = data['word_to_idx']
        vocab.idx_to_word = {int(idx): word for word, idx in vocab.word_to_idx.items()}
        vocab.word_freq = Counter(data.get('word_freq', {}))
        
        logger.info(f"Loaded vocabulary from {filepath}")
        return vocab
