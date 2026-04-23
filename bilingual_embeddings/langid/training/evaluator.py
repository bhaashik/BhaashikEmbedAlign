"""
Language ID Model Evaluation

Comprehensive evaluation and benchmarking tools for language identification models.
"""

import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from collections import defaultdict, Counter
import numpy as np


class LanguageIDEvaluator:
    """
    Evaluate language identification models.

    Provides metrics like:
    - Accuracy (overall and per-language)
    - Precision, Recall, F1-score
    - Confusion matrix
    - Inference speed
    """

    def __init__(self, verbose: bool = True):
        """
        Initialize evaluator.

        Args:
            verbose: Whether to print results
        """
        self.verbose = verbose
        self.results = {}

    def evaluate(
        self,
        test_data: Dict[str, List[str]],
        predict_fn: Callable[[str], Tuple[str, float]],
        threshold: float = 0.0
    ) -> Dict:
        """
        Evaluate a language ID model.

        Args:
            test_data: Dictionary of {language: [texts]}
            predict_fn: Function that takes text and returns (language, confidence)
            threshold: Minimum confidence threshold

        Returns:
            Dictionary with evaluation metrics
        """
        if self.verbose:
            print("="*70)
            print("Language ID Model Evaluation")
            print("="*70)

        predictions = []
        ground_truth = []
        confidences = []
        inference_times = []

        total_samples = sum(len(texts) for texts in test_data.values())
        processed = 0

        for true_lang, texts in test_data.items():
            for text in texts:
                # Time the prediction
                start_time = time.time()
                pred_lang, confidence = predict_fn(text)
                inference_time = time.time() - start_time

                predictions.append(pred_lang)
                ground_truth.append(true_lang)
                confidences.append(confidence)
                inference_times.append(inference_time)

                processed += 1
                if self.verbose and processed % 100 == 0:
                    print(f"Processed {processed}/{total_samples} samples...", end='\r')

        if self.verbose:
            print()

        # Compute metrics
        metrics = self._compute_metrics(
            ground_truth,
            predictions,
            confidences,
            inference_times
        )

        self.results = metrics

        if self.verbose:
            self.print_results()

        return metrics

    def _compute_metrics(
        self,
        ground_truth: List[str],
        predictions: List[str],
        confidences: List[float],
        inference_times: List[float]
    ) -> Dict:
        """Compute evaluation metrics."""
        metrics = {}

        # Overall accuracy
        correct = sum(1 for gt, pred in zip(ground_truth, predictions) if gt == pred)
        total = len(ground_truth)
        metrics['accuracy'] = correct / total if total > 0 else 0.0

        # Per-language metrics
        languages = sorted(set(ground_truth))
        per_lang_metrics = {}

        for lang in languages:
            # Get samples for this language
            lang_indices = [i for i, gt in enumerate(ground_truth) if gt == lang]

            if not lang_indices:
                continue

            # True positives, false positives, false negatives
            tp = sum(1 for i in lang_indices if predictions[i] == lang)
            fp = sum(1 for i, pred in enumerate(predictions) if pred == lang and ground_truth[i] != lang)
            fn = len(lang_indices) - tp

            # Precision, recall, F1
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

            per_lang_metrics[lang] = {
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': len(lang_indices)
            }

        metrics['per_language'] = per_lang_metrics

        # Macro-averaged metrics
        if per_lang_metrics:
            metrics['macro_precision'] = np.mean([m['precision'] for m in per_lang_metrics.values()])
            metrics['macro_recall'] = np.mean([m['recall'] for m in per_lang_metrics.values()])
            metrics['macro_f1'] = np.mean([m['f1'] for m in per_lang_metrics.values()])

        # Confidence statistics
        metrics['avg_confidence'] = np.mean(confidences)
        metrics['confidence_std'] = np.std(confidences)

        # Speed metrics
        metrics['avg_inference_time'] = np.mean(inference_times) * 1000  # ms
        metrics['total_time'] = sum(inference_times)
        metrics['throughput'] = len(predictions) / sum(inference_times) if sum(inference_times) > 0 else 0

        # Confusion matrix
        metrics['confusion_matrix'] = self._compute_confusion_matrix(
            ground_truth,
            predictions,
            languages
        )

        return metrics

    def _compute_confusion_matrix(
        self,
        ground_truth: List[str],
        predictions: List[str],
        languages: List[str]
    ) -> Dict:
        """Compute confusion matrix."""
        matrix = defaultdict(lambda: defaultdict(int))

        for gt, pred in zip(ground_truth, predictions):
            matrix[gt][pred] += 1

        # Convert to regular dict
        confusion = {lang: dict(matrix[lang]) for lang in languages}

        return confusion

    def print_results(self):
        """Print evaluation results."""
        if not self.results:
            print("No results to print")
            return

        print("\n" + "="*70)
        print("Overall Metrics")
        print("="*70)
        print(f"Accuracy:          {self.results['accuracy']:.4f}")
        print(f"Macro Precision:   {self.results.get('macro_precision', 0):.4f}")
        print(f"Macro Recall:      {self.results.get('macro_recall', 0):.4f}")
        print(f"Macro F1:          {self.results.get('macro_f1', 0):.4f}")
        print(f"Avg Confidence:    {self.results['avg_confidence']:.4f} ± {self.results['confidence_std']:.4f}")

        print("\n" + "="*70)
        print("Speed Metrics")
        print("="*70)
        print(f"Avg Inference Time: {self.results['avg_inference_time']:.2f} ms")
        print(f"Throughput:         {self.results['throughput']:.1f} samples/sec")

        print("\n" + "="*70)
        print("Per-Language Metrics")
        print("="*70)
        print(f"{'Language':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
        print("-"*70)

        per_lang = self.results['per_language']
        for lang in sorted(per_lang.keys()):
            metrics = per_lang[lang]
            print(f"{lang:<12} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} "
                  f"{metrics['f1']:<12.4f} {metrics['support']:<10}")

    def print_confusion_matrix(self, max_languages: int = 10):
        """Print confusion matrix."""
        if 'confusion_matrix' not in self.results:
            print("No confusion matrix available")
            return

        confusion = self.results['confusion_matrix']
        languages = sorted(confusion.keys())[:max_languages]

        print("\n" + "="*70)
        print("Confusion Matrix")
        print("="*70)

        # Header
        header = "True \\ Pred"
        print(f"{header:<12}", end='')
        for lang in languages:
            print(f"{lang:<8}", end='')
        print()
        print("-"*70)

        # Rows
        for true_lang in languages:
            print(f"{true_lang:<12}", end='')
            for pred_lang in languages:
                count = confusion[true_lang].get(pred_lang, 0)
                print(f"{count:<8}", end='')
            print()

    def compare_models(
        self,
        test_data: Dict[str, List[str]],
        models: Dict[str, Callable]
    ) -> Dict:
        """
        Compare multiple models.

        Args:
            test_data: Test dataset
            models: Dictionary of {model_name: predict_fn}

        Returns:
            Comparison results
        """
        print("="*70)
        print("Model Comparison")
        print("="*70)

        results = {}

        for model_name, predict_fn in models.items():
            print(f"\nEvaluating: {model_name}")
            print("-"*70)

            evaluator = LanguageIDEvaluator(verbose=False)
            metrics = evaluator.evaluate(test_data, predict_fn)

            results[model_name] = metrics

            # Print summary
            print(f"Accuracy:  {metrics['accuracy']:.4f}")
            print(f"F1 Score:  {metrics.get('macro_f1', 0):.4f}")
            print(f"Speed:     {metrics['avg_inference_time']:.2f} ms/sample")

        # Print comparison table
        print("\n" + "="*70)
        print("Comparison Summary")
        print("="*70)
        print(f"{'Model':<20} {'Accuracy':<12} {'F1':<12} {'Speed (ms)':<12}")
        print("-"*70)

        for model_name, metrics in results.items():
            print(f"{model_name:<20} {metrics['accuracy']:<12.4f} "
                  f"{metrics.get('macro_f1', 0):<12.4f} "
                  f"{metrics['avg_inference_time']:<12.2f}")

        return results


class BenchmarkSuite:
    """
    Comprehensive benchmark suite for language ID models.

    Tests models on various scenarios:
    - Short texts
    - Long texts
    - Mixed scripts
    - Similar languages
    - Code-switched texts
    """

    def __init__(self, output_dir: str = './benchmark_results'):
        """
        Initialize benchmark suite.

        Args:
            output_dir: Directory to save results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def create_length_test(
        self,
        test_data: Dict[str, List[str]],
        length_bins: List[Tuple[int, int]] = None
    ) -> Dict:
        """
        Create test sets binned by text length.

        Args:
            test_data: Original test data
            length_bins: List of (min_len, max_len) tuples

        Returns:
            Dictionary of {bin_name: test_data}
        """
        if length_bins is None:
            length_bins = [
                (0, 20),      # Very short
                (20, 50),     # Short
                (50, 100),    # Medium
                (100, 500),   # Long
                (500, 10000)  # Very long
            ]

        binned_data = {}

        for min_len, max_len in length_bins:
            bin_name = f"{min_len}-{max_len}_chars"
            binned_data[bin_name] = {}

            for lang, texts in test_data.items():
                filtered = [
                    t for t in texts
                    if min_len <= len(t) < max_len
                ]
                if filtered:
                    binned_data[bin_name][lang] = filtered

        return binned_data

    def benchmark_by_length(
        self,
        test_data: Dict[str, List[str]],
        predict_fn: Callable,
        length_bins: Optional[List[Tuple[int, int]]] = None
    ) -> Dict:
        """
        Benchmark model performance across different text lengths.

        Args:
            test_data: Test dataset
            predict_fn: Prediction function
            length_bins: Length bins to test

        Returns:
            Results by length bin
        """
        print("="*70)
        print("Benchmarking by Text Length")
        print("="*70)

        binned_data = self.create_length_test(test_data, length_bins)
        results = {}

        for bin_name, bin_data in binned_data.items():
            if not bin_data:
                continue

            print(f"\n{bin_name}:")
            evaluator = LanguageIDEvaluator(verbose=False)
            metrics = evaluator.evaluate(bin_data, predict_fn)

            results[bin_name] = metrics

            print(f"  Samples: {sum(len(texts) for texts in bin_data.values())}")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1: {metrics.get('macro_f1', 0):.4f}")

        return results

    def benchmark_similar_languages(
        self,
        test_data: Dict[str, List[str]],
        predict_fn: Callable,
        similar_pairs: List[Tuple[str, str]]
    ) -> Dict:
        """
        Benchmark on similar language pairs.

        Args:
            test_data: Test dataset
            predict_fn: Prediction function
            similar_pairs: List of (lang1, lang2) tuples

        Returns:
            Results for each pair
        """
        print("="*70)
        print("Benchmarking Similar Language Pairs")
        print("="*70)

        results = {}

        for lang1, lang2 in similar_pairs:
            pair_name = f"{lang1}-{lang2}"

            # Extract data for this pair
            pair_data = {}
            if lang1 in test_data:
                pair_data[lang1] = test_data[lang1]
            if lang2 in test_data:
                pair_data[lang2] = test_data[lang2]

            if not pair_data or len(pair_data) < 2:
                continue

            print(f"\n{pair_name}:")
            evaluator = LanguageIDEvaluator(verbose=False)
            metrics = evaluator.evaluate(pair_data, predict_fn)

            results[pair_name] = metrics

            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  F1: {metrics.get('macro_f1', 0):.4f}")

            # Print confusion for this pair
            confusion = metrics['confusion_matrix']
            if lang1 in confusion and lang2 in confusion[lang1]:
                lang1_as_lang2 = confusion[lang1].get(lang2, 0)
                lang1_total = sum(confusion[lang1].values())
                error_rate = lang1_as_lang2 / lang1_total if lang1_total > 0 else 0
                print(f"  {lang1} misclassified as {lang2}: {error_rate:.2%}")

            if lang2 in confusion and lang1 in confusion[lang2]:
                lang2_as_lang1 = confusion[lang2].get(lang1, 0)
                lang2_total = sum(confusion[lang2].values())
                error_rate = lang2_as_lang1 / lang2_total if lang2_total > 0 else 0
                print(f"  {lang2} misclassified as {lang1}: {error_rate:.2%}")

        return results

    def save_results(self, results: Dict, filename: str):
        """Save benchmark results to file."""
        import json

        output_file = self.output_dir / filename
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to: {output_file}")
