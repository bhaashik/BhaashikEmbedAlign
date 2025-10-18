"""
Basic usage example for BilingualEmbeddings.

This script demonstrates:
1. Loading parallel corpus
2. Training embeddings
3. Aligning embeddings
4. Generating dictionary
5. Visualizing results
"""

from bilingual_embeddings import Config, EmbeddingPipeline
from pathlib import Path


def main():
    """Run basic bilingual embedding pipeline."""

    # Create configuration
    config = Config()

    # Configure languages
    config.set('languages.source', 'en')
    config.set('languages.target', 'hi')

    # Configure data paths (adjust these to your actual data)
    config.set('data.parallel_corpus_path', './data/parallel_corpus.txt')
    config.set('data.output_dir', './output/basic_example')

    # Configure embeddings
    config.set('embedding.model_type', 'word2vec')
    config.set('embedding.dimension', 300)
    config.set('embedding.window', 5)

    # Configure mapping
    config.set('mapping.method', 'orthogonal')

    # Configure dictionary generation
    config.set('dictionary.top_k', 10)
    config.set('dictionary.use_csls', True)

    # Initialize pipeline
    pipeline = EmbeddingPipeline(config)

    print("=" * 80)
    print("BilingualEmbeddings - Basic Usage Example")
    print("=" * 80)

    try:
        # Run complete pipeline
        results = pipeline.run()

        print("\nPipeline completed successfully!")
        print(f"Source vocabulary size: {results['source_vocab_size']}")
        print(f"Target vocabulary size: {results['target_vocab_size']}")
        print(f"Dictionary size: {len(results['dictionary'])}")
        print(f"Output directory: {results['output_dir']}")

        # Show some example translations
        print("\nExample translations:")
        for i, (word, translations) in enumerate(list(results['dictionary'].items())[:5]):
            trans_str = ', '.join([f"{w} ({s:.3f})" for w, s in translations[:3]])
            print(f"  {word} -> {trans_str}")

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease make sure you have data files in the correct location.")
        print("You can create sample data using the create_sample_data.py script.")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
