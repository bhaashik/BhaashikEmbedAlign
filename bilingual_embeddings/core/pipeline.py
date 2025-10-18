"""Main pipeline for bilingual embedding generation."""

from typing import Optional, Dict, Any, List
import logging
from pathlib import Path

from bilingual_embeddings.core.config import Config
from bilingual_embeddings.data.loaders import (
    ParallelCorpusLoader,
    ComparableCorpusLoader,
    MonolingualCorpusLoader
)
from bilingual_embeddings.models import (
    Word2VecEmbedding,
    FastTextEmbedding,
    TransformerEmbedding
)
from bilingual_embeddings.alignment.aligners import StatisticalAligner
from bilingual_embeddings.alignment.mapping import OrthogonalMapper
from bilingual_embeddings.dictionary.generator import DictionaryGenerator
from bilingual_embeddings.visualization.embeddings import EmbeddingVisualizer


class EmbeddingPipeline:
    """Main pipeline for generating and evaluating bilingual embeddings."""

    def __init__(self, config: Optional[Config] = None):
        """
        Initialize pipeline.

        Args:
            config: Configuration object
        """
        self.config = config or Config()
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.source_embedding = None
        self.target_embedding = None
        self.aligner = None
        self.mapper = None
        self.dictionary_generator = None
        self.visualizer = None

        # Data
        self.source_corpus = None
        self.target_corpus = None
        self.parallel_corpus = None

    def load_data(self) -> None:
        """Load all configured data sources."""
        self.logger.info("Loading data...")

        # Load parallel corpus
        if self.config.get('data.parallel_corpus_path'):
            loader = ParallelCorpusLoader(self.config.config)
            self.parallel_corpus = loader.load(
                self.config.get('data.parallel_corpus_path')
            )
            self.logger.info(f"Loaded {len(self.parallel_corpus)} parallel sentences")

        # Load monolingual corpora
        if self.config.get('data.monolingual_corpus_path'):
            mono_loader = MonolingualCorpusLoader(self.config.config)
            source_path = self.config.get('data.monolingual_corpus_path.source')
            target_path = self.config.get('data.monolingual_corpus_path.target')

            if source_path:
                self.source_corpus = mono_loader.load(source_path)
                self.logger.info(f"Loaded {len(self.source_corpus)} source sentences")

            if target_path:
                self.target_corpus = mono_loader.load(target_path)
                self.logger.info(f"Loaded {len(self.target_corpus)} target sentences")

        # Load comparable corpus if configured
        if self.config.get('data.comparable_corpus_path'):
            comp_loader = ComparableCorpusLoader(self.config.config)
            comparable_corpus = comp_loader.load(
                self.config.get('data.comparable_corpus_path')
            )
            self.logger.info(f"Loaded {len(comparable_corpus)} comparable documents")

    def train_embeddings(self) -> None:
        """Train monolingual embeddings for both languages."""
        self.logger.info("Training embeddings...")

        model_type = self.config.get('embedding.model_type', 'word2vec')

        # Select model class
        model_class = {
            'word2vec': Word2VecEmbedding,
            'fasttext': FastTextEmbedding,
            'transformer': TransformerEmbedding
        }.get(model_type, Word2VecEmbedding)

        # Train source embeddings
        self.source_embedding = model_class(self.config.config)
        source_data = self.source_corpus or [s for s, _ in self.parallel_corpus]
        self.source_embedding.train(source_data)
        self.logger.info(f"Trained source embeddings: {len(self.source_embedding.get_vocabulary())} words")

        # Train target embeddings
        self.target_embedding = model_class(self.config.config)
        target_data = self.target_corpus or [t for _, t in self.parallel_corpus]
        self.target_embedding.train(target_data)
        self.logger.info(f"Trained target embeddings: {len(self.target_embedding.get_vocabulary())} words")

    def align_embeddings(self) -> None:
        """Align source and target embeddings."""
        self.logger.info("Aligning embeddings...")

        alignment_method = self.config.get('alignment.method', 'statistical')

        if alignment_method == 'statistical' and self.parallel_corpus:
            self.aligner = StatisticalAligner(self.config.config)
            source_sents = [s for s, _ in self.parallel_corpus]
            target_sents = [t for _, t in self.parallel_corpus]
            self.aligner.train(source_sents, target_sents)

        # Learn mapping
        mapping_method = self.config.get('mapping.method', 'orthogonal')
        self.mapper = OrthogonalMapper(self.config.config)

        # Extract seed dictionary from alignments or use provided seed
        seed_dict = self._extract_seed_dictionary()

        self.mapper.learn_mapping(
            self.source_embedding.vectors,
            self.target_embedding.vectors,
            seed_dict=seed_dict
        )
        self.logger.info("Learned cross-lingual mapping")

    def generate_dictionary(self, output_path: Optional[str] = None) -> Dict[str, List[str]]:
        """
        Generate bilingual dictionary.

        Args:
            output_path: Optional path to save dictionary

        Returns:
            Dictionary mapping source words to target words
        """
        self.logger.info("Generating bilingual dictionary...")

        self.dictionary_generator = DictionaryGenerator(
            self.source_embedding,
            self.target_embedding,
            self.mapper,
            self.config.config
        )

        dictionary = self.dictionary_generator.generate()

        if output_path:
            self.dictionary_generator.save(dictionary, output_path)
            self.logger.info(f"Saved dictionary to {output_path}")

        return dictionary

    def visualize(self, words: Optional[List[str]] = None, output_path: Optional[str] = None) -> None:
        """
        Visualize embeddings.

        Args:
            words: Optional list of words to visualize
            output_path: Optional path to save visualization
        """
        self.logger.info("Creating visualizations...")

        self.visualizer = EmbeddingVisualizer(self.config.config)

        self.visualizer.plot_embeddings(
            self.source_embedding,
            self.target_embedding,
            words=words,
            output_path=output_path
        )

        self.logger.info("Visualization complete")

    def run(self, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Run complete pipeline.

        Args:
            output_dir: Directory to save outputs

        Returns:
            Dictionary with pipeline results
        """
        if output_dir:
            self.config.set('data.output_dir', output_dir)

        output_dir = Path(self.config.get('data.output_dir', './output'))
        output_dir.mkdir(parents=True, exist_ok=True)

        # Run pipeline steps
        self.load_data()
        self.train_embeddings()
        self.align_embeddings()
        dictionary = self.generate_dictionary(str(output_dir / 'dictionary.json'))
        self.visualize(output_path=str(output_dir / 'embeddings.png'))

        # Save embeddings
        self.source_embedding.save(str(output_dir / 'source_embeddings.bin'))
        self.target_embedding.save(str(output_dir / 'target_embeddings.bin'))

        return {
            'dictionary': dictionary,
            'source_vocab_size': len(self.source_embedding.get_vocabulary()),
            'target_vocab_size': len(self.target_embedding.get_vocabulary()),
            'output_dir': str(output_dir)
        }

    def _extract_seed_dictionary(self) -> Optional[Dict[str, str]]:
        """Extract seed dictionary from alignments or configuration."""
        seed_dict_path = self.config.get('alignment.seed_dictionary_path')

        if seed_dict_path:
            import json
            with open(seed_dict_path, 'r') as f:
                return json.load(f)

        # Could extract from alignment model if available
        return None
