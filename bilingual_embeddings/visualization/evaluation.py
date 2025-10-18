"""Evaluation visualization tools."""

from typing import Dict, List, Any, Optional
import matplotlib.pyplot as plt
import numpy as np


class EvaluationVisualizer:
    """Visualize evaluation metrics and results."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize evaluation visualizer.

        Args:
            config: Configuration dictionary
        """
        self.config = config

    def plot_precision_curve(self,
                             metrics: Dict[str, float],
                             output_path: Optional[str] = None) -> None:
        """
        Plot precision@k curve.

        Args:
            metrics: Dictionary with precision@k values
            output_path: Optional output path
        """
        # Extract precision@k values
        k_values = []
        precisions = []

        for key, value in sorted(metrics.items()):
            if key.startswith('precision@'):
                k = int(key.split('@')[1])
                k_values.append(k)
                precisions.append(value)

        if not k_values:
            print("No precision@k metrics found")
            return

        plt.figure(figsize=(10, 6))
        plt.plot(k_values, precisions, 'bo-', linewidth=2, markersize=8)
        plt.xlabel('k', fontsize=12)
        plt.ylabel('Precision@k', fontsize=12)
        plt.title('Precision@k Curve', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1.0)

        # Add value labels
        for k, p in zip(k_values, precisions):
            plt.annotate(f'{p:.3f}', (k, p), textcoords="offset points",
                       xytext=(0, 10), ha='center', fontsize=9)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_metrics_comparison(self,
                                results: Dict[str, Dict[str, float]],
                                output_path: Optional[str] = None) -> None:
        """
        Compare metrics across different methods/configurations.

        Args:
            results: Dictionary of {method_name: {metric: value}}
            output_path: Optional output path
        """
        if not results:
            print("No results to visualize")
            return

        # Extract metric names
        all_metrics = set()
        for metrics in results.values():
            all_metrics.update(metrics.keys())

        # Filter to common metrics
        metric_names = sorted([m for m in all_metrics
                              if all(m in r for r in results.values())])

        if not metric_names:
            print("No common metrics found")
            return

        # Prepare data
        methods = list(results.keys())
        n_methods = len(methods)
        n_metrics = len(metric_names)

        fig, ax = plt.subplots(figsize=(max(10, n_metrics * 2), 6))

        x = np.arange(n_metrics)
        width = 0.8 / n_methods

        for i, method in enumerate(methods):
            values = [results[method][metric] for metric in metric_names]
            offset = (i - n_methods / 2) * width + width / 2
            ax.bar(x + offset, values, width, label=method, alpha=0.8)

        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.0)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_confusion_matrix(self,
                              predictions: List[str],
                              gold: List[str],
                              labels: List[str],
                              output_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix.

        Args:
            predictions: Predicted labels
            gold: Gold labels
            labels: List of label names
            output_path: Optional output path
        """
        try:
            from sklearn.metrics import confusion_matrix
        except ImportError:
            raise ImportError("scikit-learn required. Install with: pip install scikit-learn")

        cm = confusion_matrix(gold, predictions, labels=labels)

        fig, ax = plt.subplots(figsize=(10, 8))

        im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        ax.figure.colorbar(im, ax=ax)

        ax.set(xticks=np.arange(cm.shape[1]),
              yticks=np.arange(cm.shape[0]),
              xticklabels=labels,
              yticklabels=labels,
              xlabel='Predicted',
              ylabel='True',
              title='Confusion Matrix')

        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

        # Add text annotations
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                       ha='center', va='center',
                       color='white' if cm[i, j] > thresh else 'black')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_learning_curve(self,
                            train_scores: List[float],
                            val_scores: List[float],
                            output_path: Optional[str] = None) -> None:
        """
        Plot learning curve.

        Args:
            train_scores: Training scores over epochs
            val_scores: Validation scores over epochs
            output_path: Optional output path
        """
        epochs = range(1, len(train_scores) + 1)

        plt.figure(figsize=(10, 6))
        plt.plot(epochs, train_scores, 'b-', label='Training', linewidth=2)
        plt.plot(epochs, val_scores, 'r-', label='Validation', linewidth=2)

        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Learning Curve', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()
