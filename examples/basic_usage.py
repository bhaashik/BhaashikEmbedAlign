"""
Basic usage example for BilingualEmbeddings.

This example demonstrates the fundamental operations of the framework:
- Creating bilingual embeddings
- Loading embeddings
- Computing similarities
- Finding translations
"""

import numpy as np
from bilingual_embeddings import BilingualEmbedding, Vocabulary


def create_dummy_embeddings(vocab_size: int, embedding_dim: int):
    """Create random embeddings for demonstration."""
    return np.random.randn(vocab_size, embedding_dim) * 0.1


def main():
    print("=" * 60)
    print("BilingualEmbeddings - Basic Usage Example")
    print("=" * 60)
    
    # Step 1: Initialize bilingual embedding
    print("\n1. Initializing BilingualEmbedding...")
    embedding = BilingualEmbedding(
        source_lang='en',
        target_lang='hi',
        embedding_dim=50
    )
    print(f"   Created embedding for {embedding.source_lang}-{embedding.target_lang}")
    print(f"   Embedding dimension: {embedding.embedding_dim}")
    
    # Step 2: Create vocabularies
    print("\n2. Creating vocabularies...")
    source_words = ['hello', 'world', 'good', 'morning', 'thank', 'you']
    target_words = ['नमस्ते', 'दुनिया', 'अच्छा', 'सुबह', 'धन्यवाद', 'तुम']
    
    source_vocab = {word: idx for idx, word in enumerate(source_words)}
    target_vocab = {word: idx for idx, word in enumerate(target_words)}
    
    print(f"   Source vocabulary size: {len(source_vocab)}")
    print(f"   Target vocabulary size: {len(target_vocab)}")
    
    # Step 3: Create dummy embeddings
    print("\n3. Creating embeddings...")
    source_embeddings = create_dummy_embeddings(len(source_vocab), 50)
    target_embeddings = create_dummy_embeddings(len(target_vocab), 50)
    
    # Make some words similar for demonstration
    target_embeddings[0] = source_embeddings[0] + np.random.randn(50) * 0.05
    target_embeddings[1] = source_embeddings[1] + np.random.randn(50) * 0.05
    
    print("   Embeddings created successfully")
    
    # Step 4: Load embeddings
    print("\n4. Loading embeddings into BilingualEmbedding...")
    embedding.load_embeddings(
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_vocab=source_vocab,
        target_vocab=target_vocab
    )
    print("   Embeddings loaded successfully")
    
    # Step 5: Get word vectors
    print("\n5. Getting word vectors...")
    hello_vec = embedding.get_source_vector('hello')
    print(f"   Vector for 'hello': shape {hello_vec.shape}")
    print(f"   First 5 dimensions: {hello_vec[:5]}")
    
    # Step 6: Compute similarities
    print("\n6. Computing cross-lingual similarities...")
    for src_word, tgt_word in [('hello', 'नमस्ते'), ('world', 'दुनिया')]:
        similarity = embedding.compute_similarity(src_word, tgt_word)
        print(f"   Similarity('{src_word}', '{tgt_word}'): {similarity:.4f}")
    
    # Step 7: Find nearest neighbors
    print("\n7. Finding nearest neighbors...")
    for word in ['hello', 'world']:
        print(f"\n   Nearest neighbors for '{word}':")
        neighbors = embedding.find_nearest_neighbors(
            word=word,
            k=3,
            source_to_target=True
        )
        for neighbor_word, score in neighbors:
            print(f"      {neighbor_word}: {score:.4f}")
    
    # Step 8: Save and load
    print("\n8. Saving embeddings...")
    filepath = '/tmp/bilingual_embeddings_demo.npz'
    embedding.save(filepath)
    print(f"   Saved to {filepath}")
    
    print("\n9. Loading embeddings...")
    loaded_embedding = BilingualEmbedding.load(filepath)
    print(f"   Loaded embedding for {loaded_embedding.source_lang}-{loaded_embedding.target_lang}")
    
    # Verify loaded embeddings
    similarity = loaded_embedding.compute_similarity('hello', 'नमस्ते')
    print(f"   Similarity after loading: {similarity:.4f}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
