"""
I/O utilities for loading and saving data.

This module provides functions for loading parallel corpora,
saving and loading embeddings, and other I/O operations.
"""

from typing import List, Tuple, Dict
import numpy as np
import logging

logger = logging.getLogger(__name__)


def load_parallel_corpus(
    source_file: str,
    target_file: str,
    max_sentences: int = None
) -> Tuple[List[List[str]], List[List[str]]]:
    """
    Load parallel corpus from two files.
    
    Args:
        source_file: Path to source language corpus
        target_file: Path to target language corpus
        max_sentences: Maximum number of sentences to load (None for all)
    
    Returns:
        Tuple of (source_corpus, target_corpus)
    
    Raises:
        ValueError: If files have different number of lines
    """
    logger.info(f"Loading parallel corpus from {source_file} and {target_file}")
    
    with open(source_file, 'r', encoding='utf-8') as f:
        source_lines = f.readlines()
    
    with open(target_file, 'r', encoding='utf-8') as f:
        target_lines = f.readlines()
    
    if len(source_lines) != len(target_lines):
        raise ValueError(
            f"Parallel corpus files must have the same number of lines: "
            f"{len(source_lines)} != {len(target_lines)}"
        )
    
    if max_sentences is not None:
        source_lines = source_lines[:max_sentences]
        target_lines = target_lines[:max_sentences]
    
    # Tokenize sentences (simple whitespace tokenization)
    source_corpus = [line.strip().split() for line in source_lines]
    target_corpus = [line.strip().split() for line in target_lines]
    
    logger.info(f"Loaded {len(source_corpus)} sentence pairs")
    
    return source_corpus, target_corpus


def save_embeddings(
    embeddings: np.ndarray,
    vocab: Dict[str, int],
    filepath: str,
    binary: bool = True
) -> None:
    """
    Save embeddings to file.
    
    Args:
        embeddings: Embedding matrix
        vocab: Vocabulary dictionary
        filepath: Path to save embeddings
        binary: Whether to save in binary format
    """
    logger.info(f"Saving embeddings to {filepath}")
    
    if binary:
        # Save in NumPy binary format
        np.savez(
            filepath,
            embeddings=embeddings,
            vocab=vocab
        )
    else:
        # Save in text format (word2vec style)
        reverse_vocab = {idx: word for word, idx in vocab.items()}
        
        with open(filepath, 'w', encoding='utf-8') as f:
            # Write header
            vocab_size, embed_dim = embeddings.shape
            f.write(f"{vocab_size} {embed_dim}\n")
            
            # Write embeddings
            for idx in range(vocab_size):
                word = reverse_vocab.get(idx, f"<UNK_{idx}>")
                vector_str = ' '.join(str(x) for x in embeddings[idx])
                f.write(f"{word} {vector_str}\n")
    
    logger.info("Embeddings saved successfully")


def load_embeddings(
    filepath: str,
    binary: bool = True
) -> Tuple[np.ndarray, Dict[str, int]]:
    """
    Load embeddings from file.
    
    Args:
        filepath: Path to embeddings file
        binary: Whether file is in binary format
    
    Returns:
        Tuple of (embeddings, vocab)
    """
    logger.info(f"Loading embeddings from {filepath}")
    
    if binary:
        # Load from NumPy binary format
        data = np.load(filepath, allow_pickle=True)
        embeddings = data['embeddings']
        vocab = data['vocab'].item()
    else:
        # Load from text format (word2vec style)
        embeddings_list = []
        vocab = {}
        
        with open(filepath, 'r', encoding='utf-8') as f:
            # Read header
            header = f.readline().strip().split()
            vocab_size, embed_dim = int(header[0]), int(header[1])
            
            # Read embeddings
            for idx, line in enumerate(f):
                parts = line.strip().split()
                word = parts[0]
                vector = np.array([float(x) for x in parts[1:]])
                
                vocab[word] = idx
                embeddings_list.append(vector)
        
        embeddings = np.array(embeddings_list)
    
    logger.info(
        f"Loaded embeddings: {len(vocab)} words, "
        f"dimension {embeddings.shape[1]}"
    )
    
    return embeddings, vocab


def load_dictionary(filepath: str) -> Dict[str, str]:
    """
    Load bilingual dictionary from file.
    
    Args:
        filepath: Path to dictionary file (format: source_word target_word)
    
    Returns:
        Dictionary mapping source words to target words
    """
    logger.info(f"Loading dictionary from {filepath}")
    
    dictionary = {}
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                source_word = parts[0]
                target_word = parts[1]
                dictionary[source_word] = target_word
    
    logger.info(f"Loaded dictionary with {len(dictionary)} entries")
    
    return dictionary


def save_dictionary(
    dictionary: Dict[str, str],
    filepath: str
) -> None:
    """
    Save bilingual dictionary to file.
    
    Args:
        dictionary: Dictionary mapping source to target words
        filepath: Path to save dictionary
    """
    logger.info(f"Saving dictionary to {filepath}")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        for source_word, target_word in sorted(dictionary.items()):
            f.write(f"{source_word} {target_word}\n")
    
    logger.info(f"Saved dictionary with {len(dictionary)} entries")
