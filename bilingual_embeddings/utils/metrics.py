"""Evaluation metrics for bilingual embeddings."""

from typing import Dict, List, Set, Tuple, Any
import numpy as np


def calculate_metrics(generated_dict: Dict[str, List[Tuple[str, float]]],
                      gold_dict: Dict[str, Set[str]],
                      k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """
    Calculate evaluation metrics.

    Args:
        generated_dict: Generated dictionary
        gold_dict: Gold standard dictionary
        k_values: Values of k for precision@k

    Returns:
        Dictionary of metrics
    """
    metrics = {}

    # Precision@k
    for k in k_values:
        metrics[f'precision@{k}'] = precision_at_k(generated_dict, gold_dict, k)

    # Mean Reciprocal Rank
    metrics['mrr'] = mean_reciprocal_rank(generated_dict, gold_dict)

    # Coverage
    metrics['coverage'] = coverage(generated_dict, gold_dict)

    # Accuracy (same as precision@1)
    metrics['accuracy'] = metrics.get('precision@1', 0.0)

    return metrics


def precision_at_k(generated_dict: Dict[str, List[Tuple[str, float]]],
                   gold_dict: Dict[str, Set[str]],
                   k: int) -> float:
    """
    Calculate precision@k.

    Args:
        generated_dict: Generated dictionary
        gold_dict: Gold dictionary
        k: Number of predictions

    Returns:
        Precision@k score
    """
    correct = 0
    total = 0

    for source_word, gold_translations in gold_dict.items():
        if source_word not in generated_dict:
            continue

        predictions = [word for word, _ in generated_dict[source_word][:k]]

        if any(pred in gold_translations for pred in predictions):
            correct += 1

        total += 1

    return correct / total if total > 0 else 0.0


def mean_reciprocal_rank(generated_dict: Dict[str, List[Tuple[str, float]]],
                          gold_dict: Dict[str, Set[str]]) -> float:
    """
    Calculate Mean Reciprocal Rank.

    Args:
        generated_dict: Generated dictionary
        gold_dict: Gold dictionary

    Returns:
        MRR score
    """
    reciprocal_ranks = []

    for source_word, gold_translations in gold_dict.items():
        if source_word not in generated_dict:
            continue

        predictions = [word for word, _ in generated_dict[source_word]]

        for rank, pred in enumerate(predictions, 1):
            if pred in gold_translations:
                reciprocal_ranks.append(1.0 / rank)
                break
        else:
            reciprocal_ranks.append(0.0)

    return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0


def coverage(generated_dict: Dict[str, List[Tuple[str, float]]],
             gold_dict: Dict[str, Set[str]]) -> float:
    """
    Calculate coverage.

    Args:
        generated_dict: Generated dictionary
        gold_dict: Gold dictionary

    Returns:
        Coverage score
    """
    covered = sum(1 for word in gold_dict if word in generated_dict)
    return covered / len(gold_dict) if gold_dict else 0.0


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate cosine similarity.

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

    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def euclidean_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """
    Calculate Euclidean distance.

    Args:
        vec1: First vector
        vec2: Second vector

    Returns:
        Euclidean distance
    """
    return float(np.linalg.norm(vec1 - vec2))


def alignment_error_rate(predicted_alignments: List[Tuple[int, int]],
                          gold_alignments: List[Tuple[int, int]]) -> float:
    """
    Calculate Alignment Error Rate (AER).

    Args:
        predicted_alignments: Predicted alignments
        gold_alignments: Gold alignments

    Returns:
        AER score
    """
    pred_set = set(predicted_alignments)
    gold_set = set(gold_alignments)

    if not pred_set and not gold_set:
        return 0.0

    intersection = len(pred_set & gold_set)
    union = len(pred_set) + len(gold_set)

    if union == 0:
        return 1.0

    return 1.0 - (2.0 * intersection / union)


def embedding_quality_metrics(embeddings,
                               similarity_threshold: float = 0.5) -> Dict[str, float]:
    """
    Calculate embedding quality metrics.

    Args:
        embeddings: Embedding model
        similarity_threshold: Threshold for considering words similar

    Returns:
        Dictionary of quality metrics
    """
    vectors = embeddings.vectors

    if vectors is None or len(vectors) == 0:
        return {}

    # Calculate average norm
    norms = np.linalg.norm(vectors, axis=1)
    avg_norm = float(np.mean(norms))
    std_norm = float(np.std(norms))

    # Calculate average pairwise similarity (sample for efficiency)
    n_samples = min(1000, len(vectors))
    sample_indices = np.random.choice(len(vectors), n_samples, replace=False)
    sample_vectors = vectors[sample_indices]

    similarities = []
    for i in range(len(sample_vectors)):
        for j in range(i + 1, len(sample_vectors)):
            sim = cosine_similarity(sample_vectors[i], sample_vectors[j])
            similarities.append(sim)

    return {
        'vocab_size': len(embeddings.get_vocabulary()),
        'dimension': vectors.shape[1],
        'avg_norm': avg_norm,
        'std_norm': std_norm,
        'avg_similarity': float(np.mean(similarities)),
        'std_similarity': float(np.std(similarities))
    }
