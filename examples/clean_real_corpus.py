"""
Example of cleaning a real corpus file using language identification.

This script demonstrates:
1. Reading corpus from file
2. Identifying and separating languages
3. Cleaning based on language
4. Saving cleaned corpus
"""

import argparse
from pathlib import Path

from bilingual_embeddings.langid import (
    LanguageIdentifier,
    CorpusCleaner,
    ParallelCorpusCleaner,
    ComparableCorpusCleaner
)
from bilingual_embeddings.utils.logging import setup_logger


def clean_monolingual_file(input_file: str,
                            output_file: str,
                            language: str,
                            backend: str = 'langid',
                            min_confidence: float = 0.7):
    """
    Clean monolingual corpus file.

    Args:
        input_file: Input corpus file
        output_file: Output cleaned corpus file
        language: Target language code
        backend: Language identification backend
        min_confidence: Minimum confidence threshold
    """
    logger = setup_logger('corpus_cleaner')

    logger.info(f"Cleaning monolingual corpus: {input_file}")
    logger.info(f"Target language: {language}")

    # Initialize identifier and cleaner
    identifier = LanguageIdentifier(backend=backend)
    cleaner = CorpusCleaner(
        language=language,
        identifier=identifier,
        min_confidence=min_confidence
    )

    # Clean file
    cleaner.clean_file(input_file, output_file)

    logger.info(f"Cleaned corpus saved to: {output_file}")


def clean_parallel_files(source_input: str,
                         target_input: str,
                         source_output: str,
                         target_output: str,
                         source_lang: str,
                         target_lang: str,
                         backend: str = 'langid',
                         min_confidence: float = 0.7):
    """
    Clean parallel corpus files.

    Args:
        source_input: Source input file
        target_input: Target input file
        source_output: Source output file
        target_output: Target output file
        source_lang: Source language code
        target_lang: Target language code
        backend: Language identification backend
        min_confidence: Minimum confidence threshold
    """
    logger = setup_logger('corpus_cleaner')

    logger.info(f"Cleaning parallel corpus:")
    logger.info(f"  Source: {source_input} ({source_lang})")
    logger.info(f"  Target: {target_input} ({target_lang})")

    # Initialize cleaner
    identifier = LanguageIdentifier(backend=backend)
    cleaner = ParallelCorpusCleaner(
        source_lang=source_lang,
        target_lang=target_lang,
        identifier=identifier,
        min_confidence=min_confidence
    )

    # Clean files
    cleaner.clean_file(source_input, target_input, source_output, target_output)

    logger.info("Cleaning complete!")


def separate_mixed_file(input_file: str,
                        output_dir: str,
                        languages: list,
                        backend: str = 'langid',
                        min_confidence: float = 0.7):
    """
    Separate mixed-language file.

    Args:
        input_file: Input mixed file
        output_dir: Output directory
        languages: List of expected languages
        backend: Language identification backend
        min_confidence: Minimum confidence threshold
    """
    logger = setup_logger('corpus_cleaner')

    logger.info(f"Separating mixed corpus: {input_file}")
    logger.info(f"Expected languages: {', '.join(languages)}")

    # Initialize cleaner
    identifier = LanguageIdentifier(backend=backend)
    cleaner = ComparableCorpusCleaner(
        languages=languages,
        identifier=identifier,
        min_confidence=min_confidence
    )

    # Separate by language
    output_paths = cleaner.clean_mixed_file(input_file, output_dir)

    logger.info("Separation complete!")
    logger.info("Output files:")
    for lang, path in output_paths.items():
        logger.info(f"  {lang}: {path}")


def main():
    """Main function with command-line interface."""

    parser = argparse.ArgumentParser(
        description='Clean corpus using language identification'
    )

    parser.add_argument('mode',
                       choices=['mono', 'parallel', 'mixed'],
                       help='Cleaning mode')

    parser.add_argument('--input', '-i',
                       required=True,
                       help='Input file(s)')

    parser.add_argument('--output', '-o',
                       required=True,
                       help='Output file(s) or directory')

    parser.add_argument('--source-lang', '-s',
                       help='Source language code')

    parser.add_argument('--target-lang', '-t',
                       help='Target language code')

    parser.add_argument('--languages', '-l',
                       nargs='+',
                       help='List of languages (for mixed mode)')

    parser.add_argument('--backend', '-b',
                       default='langid',
                       choices=['glotlid', 'langid', 'fasttext', 'lingua'],
                       help='Language identification backend')

    parser.add_argument('--min-confidence', '-c',
                       type=float,
                       default=0.7,
                       help='Minimum confidence threshold')

    parser.add_argument('--target-input',
                       help='Target input file (for parallel mode)')

    parser.add_argument('--target-output',
                       help='Target output file (for parallel mode)')

    args = parser.parse_args()

    try:
        if args.mode == 'mono':
            if not args.source_lang:
                parser.error('--source-lang required for mono mode')

            clean_monolingual_file(
                input_file=args.input,
                output_file=args.output,
                language=args.source_lang,
                backend=args.backend,
                min_confidence=args.min_confidence
            )

        elif args.mode == 'parallel':
            if not all([args.source_lang, args.target_lang,
                       args.target_input, args.target_output]):
                parser.error('--source-lang, --target-lang, --target-input, '
                           '--target-output required for parallel mode')

            clean_parallel_files(
                source_input=args.input,
                target_input=args.target_input,
                source_output=args.output,
                target_output=args.target_output,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
                backend=args.backend,
                min_confidence=args.min_confidence
            )

        elif args.mode == 'mixed':
            if not args.languages:
                parser.error('--languages required for mixed mode')

            separate_mixed_file(
                input_file=args.input,
                output_dir=args.output,
                languages=args.languages,
                backend=args.backend,
                min_confidence=args.min_confidence
            )

        print("\nCleaning successful!")

    except ImportError as e:
        print(f"Error: {e}")
        print(f"\nPlease install required backend: pip install {args.backend}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
