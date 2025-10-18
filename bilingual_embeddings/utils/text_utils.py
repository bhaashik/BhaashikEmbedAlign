"""
Text processing utilities.

This module provides functions for text preprocessing, tokenization,
and normalization.
"""

from typing import List
import re
import logging

logger = logging.getLogger(__name__)


def tokenize(text: str, method: str = "whitespace") -> List[str]:
    """
    Tokenize text into words.
    
    Args:
        text: Input text to tokenize
        method: Tokenization method ('whitespace', 'simple', 'punctuation')
    
    Returns:
        List of tokens
    """
    if method == "whitespace":
        return text.split()
    
    elif method == "simple":
        # Split on whitespace and basic punctuation
        return re.findall(r'\w+', text.lower())
    
    elif method == "punctuation":
        # Keep punctuation as separate tokens
        tokens = re.findall(r'\w+|[^\w\s]', text)
        return tokens
    
    else:
        logger.warning(f"Unknown tokenization method: {method}, using whitespace")
        return text.split()


def preprocess_text(
    text: str,
    lowercase: bool = True,
    remove_digits: bool = False,
    remove_punctuation: bool = False
) -> str:
    """
    Preprocess text with various options.
    
    Args:
        text: Input text to preprocess
        lowercase: Whether to convert to lowercase
        remove_digits: Whether to remove digits
        remove_punctuation: Whether to remove punctuation
    
    Returns:
        Preprocessed text
    """
    if lowercase:
        text = text.lower()
    
    if remove_digits:
        text = re.sub(r'\d+', '', text)
    
    if remove_punctuation:
        text = re.sub(r'[^\w\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def normalize_text(text: str) -> str:
    """
    Normalize text (remove extra spaces, normalize unicode, etc.).
    
    Args:
        text: Input text to normalize
    
    Returns:
        Normalized text
    """
    import unicodedata
    
    # Normalize unicode characters
    text = unicodedata.normalize('NFKC', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text


def remove_stopwords(
    tokens: List[str],
    stopwords: List[str]
) -> List[str]:
    """
    Remove stopwords from token list.
    
    Args:
        tokens: List of tokens
        stopwords: List of stopwords to remove
    
    Returns:
        Filtered list of tokens
    """
    stopword_set = set(stopwords)
    return [token for token in tokens if token.lower() not in stopword_set]


def compute_ngrams(
    tokens: List[str],
    n: int = 2
) -> List[Tuple[str, ...]]:
    """
    Compute n-grams from token list.
    
    Args:
        tokens: List of tokens
        n: N-gram size
    
    Returns:
        List of n-grams
    """
    from typing import Tuple
    
    if n < 1:
        raise ValueError(f"N-gram size must be >= 1, got {n}")
    
    if len(tokens) < n:
        return []
    
    ngrams = []
    for i in range(len(tokens) - n + 1):
        ngram = tuple(tokens[i:i+n])
        ngrams.append(ngram)
    
    return ngrams


def split_train_test(
    data: List,
    train_ratio: float = 0.8,
    shuffle: bool = True,
    seed: int = 42
) -> Tuple[List, List]:
    """
    Split data into train and test sets.
    
    Args:
        data: List of data items
        train_ratio: Ratio of training data (0 to 1)
        shuffle: Whether to shuffle before splitting
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_data, test_data)
    """
    import random
    from typing import Tuple
    
    if not 0 < train_ratio < 1:
        raise ValueError(f"Train ratio must be between 0 and 1, got {train_ratio}")
    
    data_copy = data.copy()
    
    if shuffle:
        random.seed(seed)
        random.shuffle(data_copy)
    
    split_idx = int(len(data_copy) * train_ratio)
    train_data = data_copy[:split_idx]
    test_data = data_copy[split_idx:]
    
    return train_data, test_data
