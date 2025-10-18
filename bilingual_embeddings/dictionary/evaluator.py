"""Dictionary evaluation metrics."""

from typing import Dict, List, Tuple, Set, Any
import numpy as np


class DictionaryEvaluator:
    """Evaluate bilingual dictionary quality."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize evaluator.

        Args:
            config: Configuration dictionary
        """
        self.config = config

    def evaluate(self,
                 generated_dict: Dict[str, List[Tuple[str, float]]],
                 gold_dict: Dict[str, Set[str]],
                 k_values: List[int] = [1, 5, 10]) -> Dict[str, float]:
        """
        Evaluate dictionary against gold standard.

        Args:
            generated_dict: Generated dictionary {source: [(target, score), ...]}
            gold_dict: Gold dictionary {source: {target1, target2, ...}}
            k_values: Values of k for precision@k

        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}

        # Precision@k
        for k in k_values:
            precision = self.precision_at_k(generated_dict, gold_dict, k)
            metrics[f'precision@{k}'] = precision

        # Mean Reciprocal Rank
        metrics['mrr'] = self.mean_reciprocal_rank(generated_dict, gold_dict)

        # Coverage
        metrics['coverage'] = self.coverage(generated_dict, gold_dict)

        return metrics

    def precision_at_k(self,
                       generated_dict: Dict[str, List[Tuple[str, float]]],
                       gold_dict: Dict[str, Set[str]],
                       k: int) -> float:
        """
        Compute precision@k.

        Args:
            generated_dict: Generated dictionary
            gold_dict: Gold dictionary
            k: Number of top predictions to consider

        Returns:
            Precision@k score
        """
        correct = 0
        total = 0

        for source_word, gold_translations in gold_dict.items():
            if source_word not in generated_dict:
                continue

            predictions = [word for word, _ in generated_dict[source_word][:k]]

            # Check if any prediction is correct
            if any(pred in gold_translations for pred in predictions):
                correct += 1

            total += 1

        return correct / total if total > 0 else 0.0

    def mean_reciprocal_rank(self,
                              generated_dict: Dict[str, List[Tuple[str, float]]],
                              gold_dict: Dict[str, Set[str]]) -> float:
        """
        Compute Mean Reciprocal Rank.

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

            # Find rank of first correct prediction
            for rank, pred in enumerate(predictions, 1):
                if pred in gold_translations:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                reciprocal_ranks.append(0.0)

        return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0

    def coverage(self,
                 generated_dict: Dict[str, List[Tuple[str, float]]],
                 gold_dict: Dict[str, Set[str]]) -> float:
        """
        Compute coverage (percentage of gold words with translations).

        Args:
            generated_dict: Generated dictionary
            gold_dict: Gold dictionary

        Returns:
            Coverage score
        """
        covered = sum(1 for word in gold_dict if word in generated_dict)
        return covered / len(gold_dict) if gold_dict else 0.0

    def accuracy_at_k(self,
                      generated_dict: Dict[str, List[Tuple[str, float]]],
                      gold_dict: Dict[str, Set[str]],
                      k: int = 1) -> float:
        """
        Compute accuracy@k (percentage of correct translations in top-k).

        Args:
            generated_dict: Generated dictionary
            gold_dict: Gold dictionary
            k: Number of top predictions

        Returns:
            Accuracy@k score
        """
        return self.precision_at_k(generated_dict, gold_dict, k)
