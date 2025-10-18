"""Alignment visualization tools."""

from typing import List, Tuple, Optional, Dict, Any
import matplotlib.pyplot as plt
import numpy as np


class AlignmentVisualizer:
    """Visualize word alignments."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize alignment visualizer.

        Args:
            config: Configuration dictionary
        """
        self.config = config

    def plot_alignment_matrix(self,
                               source_sentence: List[str],
                               target_sentence: List[str],
                               alignments: List[Tuple[int, int]],
                               output_path: Optional[str] = None) -> None:
        """
        Plot alignment matrix for a sentence pair.

        Args:
            source_sentence: Source sentence tokens
            target_sentence: Target sentence tokens
            alignments: List of (source_idx, target_idx) pairs
            output_path: Optional output path
        """
        # Create alignment matrix
        matrix = np.zeros((len(source_sentence), len(target_sentence)))

        for src_idx, tgt_idx in alignments:
            if 0 <= src_idx < len(source_sentence) and 0 <= tgt_idx < len(target_sentence):
                matrix[src_idx, tgt_idx] = 1

        # Plot
        fig, ax = plt.subplots(figsize=(max(10, len(target_sentence) * 0.5),
                                        max(8, len(source_sentence) * 0.5)))

        im = ax.imshow(matrix, cmap='Blues', aspect='auto')

        # Set ticks and labels
        ax.set_xticks(range(len(target_sentence)))
        ax.set_yticks(range(len(source_sentence)))
        ax.set_xticklabels(target_sentence, rotation=45, ha='right')
        ax.set_yticklabels(source_sentence)

        # Add grid
        ax.set_xticks(np.arange(len(target_sentence)) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(source_sentence)) - 0.5, minor=True)
        ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)

        ax.set_xlabel('Target Sentence')
        ax.set_ylabel('Source Sentence')
        ax.set_title('Word Alignment Matrix')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_alignment_bipartite(self,
                                  source_sentence: List[str],
                                  target_sentence: List[str],
                                  alignments: List[Tuple[int, int]],
                                  output_path: Optional[str] = None) -> None:
        """
        Plot alignment as bipartite graph.

        Args:
            source_sentence: Source sentence tokens
            target_sentence: Target sentence tokens
            alignments: List of (source_idx, target_idx) pairs
            output_path: Optional output path
        """
        fig, ax = plt.subplots(figsize=(12, 8))

        # Position source words on left
        source_y = np.linspace(1, 0, len(source_sentence))
        source_x = np.zeros(len(source_sentence))

        # Position target words on right
        target_y = np.linspace(1, 0, len(target_sentence))
        target_x = np.ones(len(target_sentence))

        # Draw connections
        for src_idx, tgt_idx in alignments:
            if 0 <= src_idx < len(source_sentence) and 0 <= tgt_idx < len(target_sentence):
                ax.plot([source_x[src_idx], target_x[tgt_idx]],
                       [source_y[src_idx], target_y[tgt_idx]],
                       'b-', alpha=0.3, linewidth=2)

        # Draw words
        for i, word in enumerate(source_sentence):
            ax.plot(source_x[i], source_y[i], 'bo', markersize=10)
            ax.text(source_x[i] - 0.05, source_y[i], word,
                   ha='right', va='center', fontsize=10)

        for i, word in enumerate(target_sentence):
            ax.plot(target_x[i], target_y[i], 'ro', markersize=10)
            ax.text(target_x[i] + 0.05, target_y[i], word,
                   ha='left', va='center', fontsize=10)

        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.1, 1.1)
        ax.axis('off')
        ax.set_title('Word Alignment (Bipartite Graph)')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()

    def plot_alignment_statistics(self,
                                   all_alignments: List[List[Tuple[int, int]]],
                                   output_path: Optional[str] = None) -> None:
        """
        Plot statistics about alignments.

        Args:
            all_alignments: List of alignment lists
            output_path: Optional output path
        """
        # Compute statistics
        alignment_counts = [len(aligns) for aligns in all_alignments]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Distribution of alignment counts
        axes[0, 0].hist(alignment_counts, bins=30, edgecolor='black')
        axes[0, 0].set_xlabel('Number of Alignments')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Alignment Counts')

        # Box plot
        axes[0, 1].boxplot(alignment_counts)
        axes[0, 1].set_ylabel('Number of Alignments')
        axes[0, 1].set_title('Alignment Count Statistics')

        # Alignment density (alignments per word)
        # This would require sentence lengths - placeholder
        axes[1, 0].text(0.5, 0.5, 'Alignment Density\n(requires sentence lengths)',
                       ha='center', va='center', fontsize=12)
        axes[1, 0].axis('off')

        # Summary statistics
        stats_text = f"""
        Total Sentences: {len(all_alignments)}
        Mean Alignments: {np.mean(alignment_counts):.2f}
        Median Alignments: {np.median(alignment_counts):.2f}
        Std Dev: {np.std(alignment_counts):.2f}
        Min: {np.min(alignment_counts)}
        Max: {np.max(alignment_counts)}
        """
        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=11, family='monospace')
        axes[1, 1].axis('off')

        plt.suptitle('Alignment Statistics', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()

        plt.close()
