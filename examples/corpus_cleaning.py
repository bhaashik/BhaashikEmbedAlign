"""
Example of corpus cleaning using language identification.

This demonstrates:
1. Language identification with multiple backends
2. Cleaning monolingual corpus
3. Cleaning parallel corpus
4. Alignment of mixed corpus
"""

from biembed.langid import (
    LanguageIdentifier,
    CorpusCleaner,
    ParallelCorpusCleaner,
    LanguageBasedAligner
)
from biembed.utils.logging import setup_logger


def example_language_identification():
    """Demonstrate language identification."""
    print("=" * 80)
    print("Language Identification Example")
    print("=" * 80)

    # Sample texts in different languages
    texts = [
        "Hello, how are you?",
        "नमस्ते, आप कैसे हैं?",
        "Bonjour, comment allez-vous?",
        "This is English text",
        "यह हिंदी पाठ है",
    ]

    # Try different backends
    backends = ['glotlid', 'langid']  # Add more if installed

    for backend in backends:
        print(f"\nUsing backend: {backend}")
        print("-" * 40)

        try:
            identifier = LanguageIdentifier(backend=backend)

            for text in texts:
                lang, conf = identifier.identify(text)
                print(f"{text[:50]:50s} -> {lang:5s} ({conf:.3f})")

        except ImportError as e:
            print(f"Backend {backend} not available: {e}")
            print(f"Install with: pip install {backend}")


def example_corpus_cleaning():
    """Demonstrate monolingual corpus cleaning."""
    print("\n" + "=" * 80)
    print("Monolingual Corpus Cleaning Example")
    print("=" * 80)

    # Sample corpus with mixed languages and noise
    corpus = [
        "This is English text.",
        "यह हिंदी है।",
        "Another English sentence.",
        "Short",  # Too short
        "A" * 1500,  # Too long
        "This is English text.",  # Duplicate
        "More English content here.",
        "और हिंदी पाठ।",
    ]

    print(f"\nOriginal corpus size: {len(corpus)}")

    # Clean for English
    try:
        identifier = LanguageIdentifier(backend='langid')  # Use langid as fallback
        cleaner = CorpusCleaner(
            language='en',
            identifier=identifier,
            min_confidence=0.7,
            min_length=10,
            max_length=1000,
            remove_duplicates=True
        )

        cleaned = cleaner.clean(corpus)

        print(f"\nCleaned corpus size: {len(cleaned)}")
        print("\nCleaned texts:")
        for text in cleaned:
            print(f"  - {text}")

        print("\nCleaning statistics:")
        stats = cleaner.get_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")

    except ImportError as e:
        print(f"Error: {e}")
        print("Install required packages: pip install langid")


def example_parallel_corpus_cleaning():
    """Demonstrate parallel corpus cleaning."""
    print("\n" + "=" * 80)
    print("Parallel Corpus Cleaning Example")
    print("=" * 80)

    # Sample parallel corpus with misalignments
    source_texts = [
        "Hello world",
        "यह गलत है",  # Wrong language in source
        "Machine learning is fascinating",
        "A",  # Too short
        "This is a good translation pair",
    ]

    target_texts = [
        "नमस्ते दुनिया",
        "This is wrong",  # Wrong language in target
        "मशीन लर्निंग रोचक है",
        "ब",  # Too short
        "यह एक अच्छा अनुवाद जोड़ी है",
    ]

    print(f"\nOriginal parallel corpus size: {len(source_texts)}")

    try:
        identifier = LanguageIdentifier(backend='langid')
        cleaner = ParallelCorpusCleaner(
            source_lang='en',
            target_lang='hi',
            identifier=identifier,
            min_confidence=0.7,
            min_length=10,
            max_length=1000,
            max_length_ratio=3.0
        )

        cleaned_source, cleaned_target = cleaner.clean(source_texts, target_texts)

        print(f"\nCleaned parallel corpus size: {len(cleaned_source)}")
        print("\nCleaned pairs:")
        for src, tgt in zip(cleaned_source, cleaned_target):
            print(f"  EN: {src}")
            print(f"  HI: {tgt}")
            print()

        print("Cleaning statistics:")
        stats = cleaner.get_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")

    except ImportError as e:
        print(f"Error: {e}")
        print("Install required packages: pip install langid")


def example_mixed_corpus_alignment():
    """Demonstrate alignment of mixed corpus."""
    print("\n" + "=" * 80)
    print("Mixed Corpus Alignment Example")
    print("=" * 80)

    # Mixed corpus with interleaved source and target
    mixed_texts = [
        "Hello world",                      # EN
        "नमस्ते दुनिया",                      # HI
        "Machine learning",                 # EN
        "मशीन लर्निंग",                      # HI
        "Natural language processing",      # EN
        "प्राकृतिक भाषा प्रसंस्करण",         # HI
    ]

    print(f"\nMixed corpus size: {len(mixed_texts)}")
    print("Mixed texts:")
    for text in mixed_texts:
        print(f"  - {text}")

    try:
        identifier = LanguageIdentifier(backend='langid')
        aligner = LanguageBasedAligner(
            source_lang='en',
            target_lang='hi',
            identifier=identifier
        )

        # Align using alternating pattern
        source_aligned, target_aligned = aligner.align_interleaved_corpus(
            mixed_texts,
            pattern='alternating'
        )

        print(f"\nAligned pairs: {len(source_aligned)}")
        print("\nSource texts:")
        for text in source_aligned:
            print(f"  - {text}")

        print("\nTarget texts:")
        for text in target_aligned:
            print(f"  - {text}")

    except ImportError as e:
        print(f"Error: {e}")
        print("Install required packages: pip install langid")


def example_language_statistics():
    """Demonstrate language statistics."""
    print("\n" + "=" * 80)
    print("Language Statistics Example")
    print("=" * 80)

    # Mixed multilingual corpus
    corpus = [
        "English text 1",
        "English text 2",
        "English text 3",
        "हिंदी पाठ 1",
        "हिंदी पाठ 2",
        "Texte français",
        "More English",
    ]

    try:
        identifier = LanguageIdentifier(backend='langid')

        stats = identifier.get_language_stats(corpus)

        print(f"\nTotal texts: {len(corpus)}")
        print("\nLanguage statistics:")
        print(f"{'Language':<10} {'Count':<10} {'Percentage':<12} {'Avg Conf':<12}")
        print("-" * 50)

        for lang, lang_stats in sorted(stats.items(), key=lambda x: x[1]['count'], reverse=True):
            print(f"{lang:<10} {lang_stats['count']:<10} "
                  f"{lang_stats['percentage']:<12.1f} "
                  f"{lang_stats['avg_confidence']:<12.3f}")

    except ImportError as e:
        print(f"Error: {e}")
        print("Install required packages: pip install langid")


def main():
    """Run all examples."""

    # Setup logging
    logger = setup_logger(
        name='corpus_cleaning',
        level='INFO'
    )

    logger.info("Starting corpus cleaning examples")

    # Run examples
    example_language_identification()
    example_corpus_cleaning()
    example_parallel_corpus_cleaning()
    example_mixed_corpus_alignment()
    example_language_statistics()

    print("\n" + "=" * 80)
    print("Examples Complete!")
    print("=" * 80)
    print("\nNote: These examples work best with 'langid' as it requires no additional setup.")
    print("For GlotLID accuracy, use the upstream GlotLID repo/HF model with fasttext-wheel:")
    print("  pip install fasttext-wheel huggingface_hub")
    print("\nOther options:")
    print("  pip install fasttext  # Requires downloading model")
    print("  pip install lingua-language-detector  # More accurate but slower")


if __name__ == '__main__':
    main()
