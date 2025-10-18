"""
Advanced usage example with custom configuration.

This example demonstrates:
1. Using configuration file
2. Custom preprocessing
3. Multiple embedding models
4. Evaluation metrics
5. Advanced visualization
"""

from bilingual_embeddings import Config, EmbeddingPipeline
from bilingual_embeddings.dictionary.evaluator import DictionaryEvaluator
from bilingual_embeddings.visualization.evaluation import EvaluationVisualizer
from bilingual_embeddings.utils.logging import setup_logger
from pathlib import Path


def main():
    """Run advanced bilingual embedding pipeline."""

    # Setup logging
    logger = setup_logger(
        name='bilingual_embeddings',
        level='INFO',
        log_file='./output/advanced_example/experiment.log'
    )

    # Load configuration from file
    config = Config()

    # Or load from YAML/JSON if you have a config file
    # config = Config('config.yaml')

    # Configure for advanced usage
    config.set('languages.source', 'en')
    config.set('languages.target', 'hi')

    # Data paths
    config.set('data.parallel_corpus_path', './data/parallel_corpus.txt')
    config.set('data.monolingual_corpus_path', {
        'source': './data/mono_en.txt',
        'target': './data/mono_hi.txt'
    })
    config.set('data.output_dir', './output/advanced_example')

    # Advanced embedding configuration
    config.set('embedding.model_type', 'fasttext')  # Use FastText for OOV handling
    config.set('embedding.dimension', 300)
    config.set('embedding.min_n', 3)
    config.set('embedding.max_n', 6)

    # Advanced alignment
    config.set('alignment.method', 'statistical')
    config.set('alignment.num_iterations', 5)

    # Advanced mapping
    config.set('mapping.method', 'orthogonal')

    # Dictionary generation with CSLS
    config.set('dictionary.top_k', 10)
    config.set('dictionary.use_csls', True)
    config.set('dictionary.similarity_threshold', 0.3)

    # Visualization
    config.set('visualization.method', 'tsne')
    config.set('visualization.perplexity', 30)

    logger.info("Starting advanced bilingual embedding pipeline")

    # Initialize pipeline
    pipeline = EmbeddingPipeline(config)

    try:
        # Step-by-step execution with logging
        logger.info("Loading data...")
        pipeline.load_data()

        logger.info("Training embeddings...")
        pipeline.train_embeddings()

        logger.info("Aligning embeddings...")
        pipeline.align_embeddings()

        logger.info("Generating dictionary...")
        output_dir = Path(config.get('data.output_dir'))
        output_dir.mkdir(parents=True, exist_ok=True)

        dictionary = pipeline.generate_dictionary(
            str(output_dir / 'dictionary.json')
        )

        logger.info("Creating visualizations...")
        pipeline.visualize(output_path=str(output_dir / 'embeddings.png'))

        # Evaluate if gold dictionary is available
        gold_dict_path = './data/gold_dictionary.json'
        if Path(gold_dict_path).exists():
            logger.info("Evaluating dictionary...")

            import json
            with open(gold_dict_path, 'r') as f:
                gold_dict = json.load(f)

            # Convert to required format
            gold_dict_sets = {k: set(v) for k, v in gold_dict.items()}

            evaluator = DictionaryEvaluator(config.config)
            metrics = evaluator.evaluate(dictionary, gold_dict_sets, k_values=[1, 5, 10])

            logger.info("Evaluation metrics:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.4f}")

            # Visualize metrics
            eval_viz = EvaluationVisualizer(config.config)
            eval_viz.plot_precision_curve(
                metrics,
                str(output_dir / 'precision_curve.png')
            )

        logger.info("Pipeline completed successfully!")

        # Save configuration for reproducibility
        config.save(str(output_dir / 'config.yaml'))

    except Exception as e:
        logger.error(f"Error in pipeline: {e}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
