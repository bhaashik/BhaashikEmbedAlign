"""Input/output utilities for embeddings."""

from typing import Dict, Any, Optional
import pickle
import json
import numpy as np
from pathlib import Path


def save_embeddings(embeddings,
                    path: str,
                    format: str = 'pickle') -> None:
    """
    Save embeddings to disk.

    Args:
        embeddings: Embedding model
        path: Output path
        format: Format (pickle, numpy, word2vec)
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    if format == 'pickle':
        with open(path, 'wb') as f:
            pickle.dump({
                'vocab': embeddings.get_vocabulary(),
                'vectors': embeddings.vectors,
                'config': embeddings.config
            }, f)

    elif format == 'numpy':
        np.savez(path,
                 vectors=embeddings.vectors,
                 vocab=embeddings.get_vocabulary())

    elif format == 'word2vec':
        _save_word2vec_format(embeddings, path)

    else:
        raise ValueError(f"Unknown format: {format}")


def load_embeddings(path: str,
                    format: str = 'pickle') -> Dict[str, Any]:
    """
    Load embeddings from disk.

    Args:
        path: Input path
        format: Format (pickle, numpy, word2vec)

    Returns:
        Dictionary with vocab and vectors
    """
    if format == 'pickle':
        with open(path, 'rb') as f:
            return pickle.load(f)

    elif format == 'numpy':
        data = np.load(path, allow_pickle=True)
        return {
            'vocab': data['vocab'].tolist(),
            'vectors': data['vectors']
        }

    elif format == 'word2vec':
        return _load_word2vec_format(path)

    else:
        raise ValueError(f"Unknown format: {format}")


def _save_word2vec_format(embeddings, path: str) -> None:
    """Save in Word2Vec text format."""
    vocab = embeddings.get_vocabulary()
    vectors = embeddings.vectors

    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"{len(vocab)} {vectors.shape[1]}\n")

        for word, vector in zip(vocab, vectors):
            vector_str = ' '.join(map(str, vector))
            f.write(f"{word} {vector_str}\n")


def _load_word2vec_format(path: str) -> Dict[str, Any]:
    """Load from Word2Vec text format."""
    vocab = []
    vectors = []

    with open(path, 'r', encoding='utf-8') as f:
        header = f.readline().strip()
        vocab_size, dimension = map(int, header.split())

        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue

            word = parts[0]
            vector = np.array([float(x) for x in parts[1:]])

            vocab.append(word)
            vectors.append(vector)

    return {
        'vocab': vocab,
        'vectors': np.array(vectors)
    }


def save_dictionary(dictionary: Dict[str, Any],
                    path: str,
                    format: str = 'json') -> None:
    """
    Save dictionary to disk.

    Args:
        dictionary: Dictionary to save
        path: Output path
        format: Format (json, tsv)
    """
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)

    if format == 'json':
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(dictionary, f, ensure_ascii=False, indent=2)

    elif format == 'tsv':
        with open(path, 'w', encoding='utf-8') as f:
            for source, targets in dictionary.items():
                if isinstance(targets, list):
                    # Handle list of tuples (word, score)
                    if targets and isinstance(targets[0], (list, tuple)):
                        target_str = ','.join([f"{w}:{s:.3f}" for w, s in targets])
                    else:
                        target_str = ','.join(targets)
                else:
                    target_str = str(targets)

                f.write(f"{source}\t{target_str}\n")

    else:
        raise ValueError(f"Unknown format: {format}")


def load_dictionary(path: str,
                    format: str = 'json') -> Dict[str, Any]:
    """
    Load dictionary from disk.

    Args:
        path: Input path
        format: Format (json, tsv)

    Returns:
        Loaded dictionary
    """
    if format == 'json':
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    elif format == 'tsv':
        dictionary = {}

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    source = parts[0]
                    targets = parts[1].split(',')
                    dictionary[source] = targets

        return dictionary

    else:
        raise ValueError(f"Unknown format: {format}")


def create_output_directory(base_path: str,
                            experiment_name: Optional[str] = None) -> Path:
    """
    Create output directory with timestamp.

    Args:
        base_path: Base output path
        experiment_name: Optional experiment name

    Returns:
        Path to created directory
    """
    from datetime import datetime

    base = Path(base_path)

    if experiment_name:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = base / f"{experiment_name}_{timestamp}"
    else:
        output_dir = base

    output_dir.mkdir(parents=True, exist_ok=True)

    return output_dir
