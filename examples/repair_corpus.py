"""
Example of repairing mixed-up parallel corpus.

This demonstrates:
1. Loading mixed-up corpus with various issues
2. Detecting and fixing orientation
3. Detecting and normalizing delimiters
4. Removing noise and duplicates
5. Fixing missing, split, and joined sentences
6. Realigning using similarity matching
7. Saving in standard SMT format
"""

import argparse
from pathlib import Path

from bilingual_embeddings.corpus_repair import (
    CorpusRepairPipeline,
    RepairConfig
)
from bilingual_embeddings.utils.logging import setup_logger


def example_basic_repair():
    """Demonstrate basic corpus repair."""
    print("=" * 80)
    print("Basic Corpus Repair Example")
    print("=" * 80)

    # Create configuration
    config = RepairConfig()
    config.set('source_lang', 'en')
    config.set('target_lang', 'hi')
    config.set('similarity_model', 'labse')  # Use LaBSE for best results
    config.set('similarity_threshold', 0.5)

    # Initialize pipeline
    pipeline = CorpusRepairPipeline(config)

    # Example mixed-up pairs
    pairs = [
        # Normal pairs
        ("Hello world", "नमस्ते दुनिया"),
        ("Machine learning", "मशीन लर्निंग"),

        # Reversed pair
        ("प्राकृतिक भाषा", "Natural language"),  # Wrong order

        # Pair with noise
        ("A", "ब"),  # Too short

        # Joined sentences
        ("This is sentence one. This is sentence two.", "यह वाक्य एक है। यह वाक्य दो है।"),

        # Duplicate
        ("Hello world", "नमस्ते दुनिया"),  # Duplicate of first
    ]

    print(f"\nInput: {len(pairs)} pairs")
    print("\nRepairing corpus...")

    # Repair
    repaired = pipeline.repair(pairs)

    print(f"\nOutput: {len(repaired)} pairs")

    print("\nRepaired pairs:")
    for i, (src, tgt) in enumerate(repaired, 1):
        print(f"{i}. EN: {src}")
        print(f"   HI: {tgt}")
        print()

    # Show statistics
    print("Statistics:")
    for key, value in pipeline.stats.items():
        print(f"  {key}: {value}")


def example_file_repair(input_file: str,
                        output_dir: str,
                        source_lang: str = 'en',
                        target_lang: str = 'hi',
                        use_langid: bool = False):
    """
    Repair corpus from file.

    Args:
        input_file: Input corpus file
        output_dir: Output directory
        source_lang: Source language code
        target_lang: Target language code
        use_langid: Use language identification
    """
    logger = setup_logger('corpus_repair')

    logger.info(f"Repairing corpus: {input_file}")
    logger.info(f"Source language: {source_lang}")
    logger.info(f"Target language: {target_lang}")

    # Create configuration
    config = RepairConfig()
    config.set('source_lang', source_lang)
    config.set('target_lang', target_lang)

    # Optional: Use language identification
    lang_identifier = None
    if use_langid:
        try:
            from bilingual_embeddings.langid import LanguageIdentifier
            lang_identifier = LanguageIdentifier(backend='langid')
            config.set('lang_identifier', lang_identifier.identify)
            logger.info("Language identification enabled")
        except ImportError:
            logger.warning("Could not load language identifier")

    # Initialize pipeline
    pipeline = CorpusRepairPipeline(config, lang_identifier=lang_identifier.identify if lang_identifier else None)

    # Generate output filenames
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    base_name = Path(input_file).stem

    output_source = output_path / pipeline.get_filename_with_lang_code(base_name, source_lang)
    output_target = output_path / pipeline.get_filename_with_lang_code(base_name, target_lang)

    # Repair and save
    pipeline.repair_file(input_file, str(output_source), str(output_target))

    # Save statistics
    stats_file = output_path / f"{base_name}_repair_stats.json"
    pipeline.save_stats(str(stats_file))

    logger.info(f"Repair complete! Statistics saved to: {stats_file}")


def example_with_custom_model():
    """Demonstrate using custom similarity model."""
    print("\n" + "=" * 80)
    print("Corpus Repair with Custom Similarity Model")
    print("=" * 80)

    # Create configuration with different model
    config = RepairConfig()
    config.set('source_lang', 'en')
    config.set('target_lang', 'hi')
    config.set('similarity_model', 'sentence-transformers')  # Use sentence-transformers
    config.set('similarity_threshold', 0.6)
    config.set('realign_pairs', True)

    # Initialize pipeline
    pipeline = CorpusRepairPipeline(config)

    # Example pairs with misalignment
    source_sentences = [
        "Hello world",
        "Machine learning is interesting",
        "Natural language processing",
        "Deep learning models"
    ]

    target_sentences = [
        "मशीन लर्निंग दिलचस्प है",  # Misaligned
        "नमस्ते दुनिया",
        "डीप लर्निंग मॉडल",
        "प्राकृतिक भाषा प्रसंस्करण"
    ]

    # Create pairs (misaligned)
    pairs = list(zip(source_sentences, target_sentences))

    print("\nMisaligned input:")
    for src, tgt in pairs:
        print(f"  {src} -> {tgt}")

    # Repair
    repaired = pipeline.repair(pairs)

    print("\nRealigned output:")
    for src, tgt in repaired:
        print(f"  {src} -> {tgt}")


def main():
    """Main function with command-line interface."""

    parser = argparse.ArgumentParser(
        description='Repair mixed-up parallel corpus'
    )

    parser.add_argument('--input', '-i',
                       help='Input corpus file')

    parser.add_argument('--output', '-o',
                       default='./repaired',
                       help='Output directory')

    parser.add_argument('--source-lang', '-s',
                       default='en',
                       help='Source language code')

    parser.add_argument('--target-lang', '-t',
                       default='hi',
                       help='Target language code')

    parser.add_argument('--model', '-m',
                       default='labse',
                       choices=['labse', 'laser', 'sentence-transformers'],
                       help='Similarity model to use')

    parser.add_argument('--threshold',
                       type=float,
                       default=0.5,
                       help='Similarity threshold')

    parser.add_argument('--use-langid',
                       action='store_true',
                       help='Use language identification')

    parser.add_argument('--example',
                       action='store_true',
                       help='Run example instead of processing file')

    args = parser.parse_args()

    if args.example:
        # Run examples
        example_basic_repair()
        example_with_custom_model()

    elif args.input:
        # Process file
        example_file_repair(
            input_file=args.input,
            output_dir=args.output,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            use_langid=args.use_langid
        )

    else:
        parser.print_help()
        print("\nTo run examples:")
        print("  python repair_corpus.py --example")
        print("\nTo process a file:")
        print("  python repair_corpus.py --input corpus.txt --output ./repaired")


if __name__ == '__main__':
    main()
