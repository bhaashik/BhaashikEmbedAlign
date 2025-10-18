"""
Command-line interface for BilingualEmbeddings toolkit.
"""

import argparse
import sys
import logging
from pathlib import Path

from .embeddings import BilingualEmbedding
from .alignment import WordAligner
from .dictionary import DictionaryGenerator
from .wordnet import WordNetCreator
from .corpus import ParallelCorpusReader, MonolingualCorpusReader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def train_embeddings(args):
    """Train bilingual embeddings."""
    logger.info("Training bilingual embeddings")
    
    # Read corpus
    if args.method == "parallel":
        reader = ParallelCorpusReader(args.source_corpus, args.target_corpus)
        parallel_sentences = reader.read_sentences(max_lines=args.max_lines)
        
        # Train embeddings
        embedding = BilingualEmbedding(
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            embedding_dim=args.dim,
            method="parallel"
        )
        
        embedding.train_from_parallel_corpus(
            parallel_sentences=parallel_sentences,
            window=args.window,
            min_count=args.min_count,
            epochs=args.epochs
        )
    
    elif args.method == "monolingual":
        src_reader = MonolingualCorpusReader(args.source_corpus)
        tgt_reader = MonolingualCorpusReader(args.target_corpus)
        
        source_sentences = src_reader.read_sentences(max_lines=args.max_lines)
        target_sentences = tgt_reader.read_sentences(max_lines=args.max_lines)
        
        # Load seed dictionary
        seed_dict = {}
        if args.seed_dict:
            with open(args.seed_dict, "r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        seed_dict[parts[0]] = parts[1]
        
        # Train embeddings
        embedding = BilingualEmbedding(
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            embedding_dim=args.dim,
            method="monolingual"
        )
        
        embedding.train_from_monolingual(
            source_sentences=source_sentences,
            target_sentences=target_sentences,
            seed_dictionary=seed_dict,
            window=args.window,
            min_count=args.min_count,
            epochs=args.epochs
        )
    
    # Save embeddings
    embedding.save(args.output)
    logger.info(f"Embeddings saved to {args.output}")


def train_alignment(args):
    """Train word alignment model."""
    logger.info("Training word alignment")
    
    # Read corpus
    reader = ParallelCorpusReader(args.source_corpus, args.target_corpus)
    parallel_sentences = reader.read_sentences(max_lines=args.max_lines)
    
    # Train aligner
    aligner = WordAligner(method=args.method)
    aligner.train_statistical(
        parallel_sentences=parallel_sentences,
        iterations=args.iterations
    )
    
    # Save aligner
    aligner.save(args.output)
    logger.info(f"Alignment model saved to {args.output}")


def generate_dictionary(args):
    """Generate bilingual dictionary."""
    logger.info("Generating bilingual dictionary")
    
    generator = DictionaryGenerator(method=args.method)
    
    if args.method == "alignment":
        # Load aligner
        aligner = WordAligner.load(args.alignment_model)
        generator.generate_from_alignment(
            aligner=aligner,
            min_confidence=args.min_confidence,
            top_k=args.top_k
        )
    
    elif args.method == "embedding":
        # Load embeddings
        embedding = BilingualEmbedding.load(args.embedding_model)
        generator.generate_from_embeddings(
            bilingual_embedding=embedding,
            top_k=args.top_k,
            min_similarity=args.min_similarity
        )
    
    elif args.method == "combined":
        # Load both models
        aligner = WordAligner.load(args.alignment_model)
        embedding = BilingualEmbedding.load(args.embedding_model)
        
        generator.generate_combined(
            aligner=aligner,
            bilingual_embedding=embedding,
            top_k=args.top_k,
            alignment_weight=args.alignment_weight
        )
    
    # Save dictionary
    generator.save_to_file(args.output, format=args.format)
    logger.info(f"Dictionary saved to {args.output}")


def create_wordnet(args):
    """Create WordNet for target language."""
    logger.info("Creating WordNet data")
    
    creator = WordNetCreator(language=args.language)
    
    if args.method == "embeddings":
        # Load embeddings and create synsets
        embedding = BilingualEmbedding.load(args.embedding_model)
        
        if args.language == embedding.target_lang:
            embeddings_dict = embedding.target_embeddings
        else:
            embeddings_dict = embedding.source_embeddings
        
        creator.create_from_embeddings(
            embeddings=embeddings_dict,
            similarity_threshold=args.similarity_threshold,
            min_cluster_size=args.min_cluster_size
        )
    
    elif args.method == "transfer":
        # Transfer from source WordNet
        import json
        with open(args.source_wordnet, "r") as f:
            source_wordnet = json.load(f)
        
        dictionary = DictionaryGenerator.load_from_file(
            args.dictionary,
            format="tsv"
        )
        
        creator.transfer_from_source_wordnet(
            source_wordnet=source_wordnet,
            dictionary=dictionary,
            min_confidence=args.min_confidence
        )
    
    # Save WordNet
    creator.save(args.output)
    
    # Export to standard format if requested
    if args.export_dir:
        creator.export_to_wordnet_format(args.export_dir)
    
    logger.info(f"WordNet saved to {args.output}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="BilingualEmbeddings - Toolkit for creating bilingual embeddings"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Train embeddings command
    train_embed_parser = subparsers.add_parser(
        "train-embeddings",
        help="Train bilingual embeddings"
    )
    train_embed_parser.add_argument("--source-corpus", required=True)
    train_embed_parser.add_argument("--target-corpus", required=True)
    train_embed_parser.add_argument("--source-lang", required=True)
    train_embed_parser.add_argument("--target-lang", required=True)
    train_embed_parser.add_argument("--method", choices=["parallel", "monolingual"], default="parallel")
    train_embed_parser.add_argument("--seed-dict", help="Seed dictionary for monolingual method")
    train_embed_parser.add_argument("--dim", type=int, default=300)
    train_embed_parser.add_argument("--window", type=int, default=5)
    train_embed_parser.add_argument("--min-count", type=int, default=5)
    train_embed_parser.add_argument("--epochs", type=int, default=10)
    train_embed_parser.add_argument("--max-lines", type=int)
    train_embed_parser.add_argument("--output", required=True)
    train_embed_parser.set_defaults(func=train_embeddings)
    
    # Train alignment command
    train_align_parser = subparsers.add_parser(
        "train-alignment",
        help="Train word alignment model"
    )
    train_align_parser.add_argument("--source-corpus", required=True)
    train_align_parser.add_argument("--target-corpus", required=True)
    train_align_parser.add_argument("--method", default="statistical")
    train_align_parser.add_argument("--iterations", type=int, default=5)
    train_align_parser.add_argument("--max-lines", type=int)
    train_align_parser.add_argument("--output", required=True)
    train_align_parser.set_defaults(func=train_alignment)
    
    # Generate dictionary command
    dict_parser = subparsers.add_parser(
        "generate-dictionary",
        help="Generate bilingual dictionary"
    )
    dict_parser.add_argument("--method", choices=["alignment", "embedding", "combined"], required=True)
    dict_parser.add_argument("--alignment-model")
    dict_parser.add_argument("--embedding-model")
    dict_parser.add_argument("--top-k", type=int, default=5)
    dict_parser.add_argument("--min-confidence", type=float, default=0.1)
    dict_parser.add_argument("--min-similarity", type=float, default=0.3)
    dict_parser.add_argument("--alignment-weight", type=float, default=0.5)
    dict_parser.add_argument("--format", choices=["tsv", "json"], default="tsv")
    dict_parser.add_argument("--output", required=True)
    dict_parser.set_defaults(func=generate_dictionary)
    
    # Create WordNet command
    wordnet_parser = subparsers.add_parser(
        "create-wordnet",
        help="Create WordNet data"
    )
    wordnet_parser.add_argument("--language", required=True)
    wordnet_parser.add_argument("--method", choices=["embeddings", "transfer"], required=True)
    wordnet_parser.add_argument("--embedding-model")
    wordnet_parser.add_argument("--source-wordnet")
    wordnet_parser.add_argument("--dictionary")
    wordnet_parser.add_argument("--similarity-threshold", type=float, default=0.7)
    wordnet_parser.add_argument("--min-cluster-size", type=int, default=2)
    wordnet_parser.add_argument("--min-confidence", type=float, default=0.5)
    wordnet_parser.add_argument("--export-dir")
    wordnet_parser.add_argument("--output", required=True)
    wordnet_parser.set_defaults(func=create_wordnet)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    args.func(args)


if __name__ == "__main__":
    main()
