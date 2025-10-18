#!/usr/bin/env python3
"""
Example script demonstrating basic usage of BilingualEmbeddings.
"""

from bilingual_embeddings import (
    BilingualEmbedding,
    WordAligner,
    DictionaryGenerator,
    WordNetCreator
)

# Example 1: Train bilingual embeddings from parallel corpus
def example_parallel_embeddings():
    """Train embeddings from parallel sentences."""
    print("=" * 60)
    print("Example 1: Training from parallel corpus")
    print("=" * 60)
    
    # Sample parallel sentences (English-Hindi)
    parallel_sentences = [
        ("the cat sits on the mat", "बिल्ली चटाई पर बैठी है"),
        ("the dog runs in the park", "कुत्ता पार्क में दौड़ता है"),
        ("i love to eat apples", "मुझे सेब खाना पसंद है"),
        ("she reads a book", "वह एक किताब पढ़ती है"),
        ("the sun shines brightly", "सूरज चमकता है"),
    ]
    
    # Train embeddings
    embedding = BilingualEmbedding(
        source_lang="en",
        target_lang="hi",
        embedding_dim=100,
        method="parallel"
    )
    
    embedding.train_from_parallel_corpus(
        parallel_sentences=parallel_sentences,
        window=3,
        min_count=1,
        epochs=50
    )
    
    # Get nearest neighbors
    if "cat" in embedding.source_embeddings:
        neighbors = embedding.get_nearest_neighbors("cat", language="source", k=3)
        print(f"\nNearest neighbors of 'cat': {neighbors}")
    
    print("\nExample 1 complete!")


# Example 2: Word alignment
def example_word_alignment():
    """Train and use word alignment."""
    print("\n" + "=" * 60)
    print("Example 2: Word alignment")
    print("=" * 60)
    
    parallel_sentences = [
        ("the cat sits", "बिल्ली बैठी है"),
        ("the dog runs", "कुत्ता दौड़ता है"),
        ("i eat apples", "मैं सेब खाता हूं"),
        ("she reads books", "वह किताबें पढ़ती है"),
    ]
    
    # Train aligner
    aligner = WordAligner(method="statistical")
    aligner.train_statistical(parallel_sentences, iterations=10)
    
    # Align a sentence pair
    alignments = aligner.align_sentence_pair(
        "the cat sits",
        "बिल्ली बैठी है",
        threshold=0.05
    )
    
    print(f"\nAlignments for 'the cat sits' <-> 'बिल्ली बैठी है':")
    print(f"  {alignments}")
    
    # Get translations
    if aligner.translation_probs.get("cat"):
        translations = aligner.get_best_translations("cat", k=3)
        print(f"\nBest translations for 'cat': {translations}")
    
    print("\nExample 2 complete!")


# Example 3: Dictionary generation
def example_dictionary():
    """Generate bilingual dictionary."""
    print("\n" + "=" * 60)
    print("Example 3: Dictionary generation")
    print("=" * 60)
    
    parallel_sentences = [
        ("the cat sits on the mat", "बिल्ली चटाई पर बैठी है"),
        ("the dog runs in the park", "कुत्ता पार्क में दौड़ता है"),
        ("i love to eat apples", "मुझे सेब खाना पसंद है"),
        ("she reads a book every day", "वह हर दिन एक किताब पढ़ती है"),
    ]
    
    # Train aligner
    aligner = WordAligner(method="statistical")
    aligner.train_statistical(parallel_sentences, iterations=10)
    
    # Generate dictionary
    generator = DictionaryGenerator(method="alignment")
    generator.generate_from_alignment(
        aligner=aligner,
        min_confidence=0.05,
        top_k=3
    )
    
    # Look up translations
    words_to_check = ["cat", "dog", "book"]
    for word in words_to_check:
        translations = generator.get_translations(word)
        if translations:
            print(f"\nTranslations for '{word}':")
            for tgt_word, score in translations:
                print(f"  {tgt_word}: {score:.4f}")
    
    print("\nExample 3 complete!")


# Example 4: WordNet creation
def example_wordnet():
    """Create WordNet-like structure."""
    print("\n" + "=" * 60)
    print("Example 4: WordNet creation")
    print("=" * 60)
    
    # Sample embeddings (normally loaded from trained model)
    import numpy as np
    
    embeddings = {
        "cat": np.random.randn(50),
        "dog": np.random.randn(50),
        "pet": np.random.randn(50),
        "animal": np.random.randn(50),
        "book": np.random.randn(50),
        "novel": np.random.randn(50),
    }
    
    # Make cat and dog similar
    embeddings["dog"] = embeddings["cat"] + 0.1 * np.random.randn(50)
    embeddings["pet"] = embeddings["cat"] + 0.15 * np.random.randn(50)
    
    # Make book and novel similar
    embeddings["novel"] = embeddings["book"] + 0.1 * np.random.randn(50)
    
    # Create WordNet
    creator = WordNetCreator(language="en")
    creator.create_from_embeddings(
        embeddings=embeddings,
        similarity_threshold=0.85,
        min_cluster_size=2,
        max_cluster_size=5
    )
    
    print(f"\nCreated {len(creator.synsets)} synsets")
    
    # Show synsets
    for synset_id, words in list(creator.synsets.items())[:5]:
        print(f"\n{synset_id}: {', '.join(words)}")
    
    print("\nExample 4 complete!")


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("BilingualEmbeddings Examples")
    print("=" * 60)
    
    try:
        example_parallel_embeddings()
    except Exception as e:
        print(f"Example 1 error: {e}")
    
    try:
        example_word_alignment()
    except Exception as e:
        print(f"Example 2 error: {e}")
    
    try:
        example_dictionary()
    except Exception as e:
        print(f"Example 3 error: {e}")
    
    try:
        example_wordnet()
    except Exception as e:
        print(f"Example 4 error: {e}")
    
    print("\n" + "=" * 60)
    print("All examples complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
