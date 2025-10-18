"""
Evaluation example for BilingualEmbeddings.

This example demonstrates:
- Loading bilingual embeddings
- Evaluating with dictionary induction
- Computing cross-lingual similarities
- Analyzing nearest neighbors
"""

import numpy as np
from bilingual_embeddings import BilingualEmbedding, Vocabulary
from bilingual_embeddings.evaluation import EmbeddingEvaluator


def create_sample_embeddings():
    """Create sample embeddings for demonstration."""
    # Create vocabularies
    source_vocab = {
        'hello': 0, 'world': 1, 'good': 2, 'morning': 3,
        'night': 4, 'thank': 5, 'you': 6, 'friend': 7
    }
    
    target_vocab = {
        'नमस्ते': 0, 'दुनिया': 1, 'शुभ': 2, 'प्रभात': 3,
        'रात्रि': 4, 'धन्यवाद': 5, 'तुम': 6, 'दोस्त': 7
    }
    
    # Create embeddings (in practice, these would be trained)
    np.random.seed(42)
    source_embeddings = np.random.randn(8, 50) * 0.1
    target_embeddings = np.random.randn(8, 50) * 0.1
    
    # Make some pairs more similar for demonstration
    for i in range(8):
        # Add correlation between paired words
        target_embeddings[i] = source_embeddings[i] * 0.7 + np.random.randn(50) * 0.3
    
    return source_embeddings, target_embeddings, source_vocab, target_vocab


def main():
    print("=" * 60)
    print("BilingualEmbeddings - Evaluation Example")
    print("=" * 60)
    
    # Step 1: Create sample embeddings
    print("\n1. Creating sample embeddings...")
    source_embeddings, target_embeddings, source_vocab, target_vocab = create_sample_embeddings()
    print(f"   Source embeddings: {source_embeddings.shape}")
    print(f"   Target embeddings: {target_embeddings.shape}")
    
    # Step 2: Create bilingual embedding
    print("\n2. Creating bilingual embedding...")
    bilingual = BilingualEmbedding('en', 'hi', embedding_dim=50)
    bilingual.load_embeddings(
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_vocab=source_vocab,
        target_vocab=target_vocab
    )
    print("   Bilingual embedding created")
    
    # Step 3: Initialize evaluator
    print("\n3. Initializing evaluator...")
    evaluator = EmbeddingEvaluator()
    print("   Evaluator initialized")
    
    # Step 4: Dictionary induction evaluation
    print("\n4. Dictionary Induction Evaluation...")
    
    # Create test dictionary (gold standard translations)
    test_dict = {
        0: 0,  # hello -> नमस्ते
        1: 1,  # world -> दुनिया
        2: 2,  # good -> शुभ
        3: 3,  # morning -> प्रभात
        4: 4,  # night -> रात्रि
    }
    
    print(f"   Test dictionary size: {len(test_dict)} word pairs")
    
    # Evaluate at different k values
    for k in [1, 3, 5]:
        precision = evaluator.evaluate_dictionary_induction(
            source_embeddings=source_embeddings,
            target_embeddings=target_embeddings,
            test_dict=test_dict,
            k=k
        )
        print(f"   P@{k}: {precision:.4f}")
    
    # Step 5: Cross-lingual similarity evaluation
    print("\n5. Cross-lingual Similarity Evaluation...")
    
    word_pairs = [(i, i) for i in range(len(test_dict))]
    avg_similarity = evaluator.evaluate_cross_lingual_similarity(
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        word_pairs=word_pairs
    )
    print(f"   Average cross-lingual similarity: {avg_similarity:.4f}")
    
    # Step 6: Nearest neighbor analysis
    print("\n6. Nearest Neighbor Analysis...")
    
    reverse_source_vocab = {idx: word for word, idx in source_vocab.items()}
    reverse_target_vocab = {idx: word for word, idx in target_vocab.items()}
    
    # Create gold translations dictionary
    gold_translations = {}
    for src_idx, tgt_idx in test_dict.items():
        src_word = reverse_source_vocab[src_idx]
        tgt_word = reverse_target_vocab[tgt_idx]
        gold_translations[src_word] = tgt_word
    
    nn_results = evaluator.evaluate_nearest_neighbors(
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        source_vocab=source_vocab,
        target_vocab=target_vocab,
        gold_translations=gold_translations,
        k=5
    )
    
    print(f"   Precision: {nn_results['precision']:.4f}")
    print(f"   Recall: {nn_results['recall']:.4f}")
    print(f"   F1 Score: {nn_results['f1']:.4f}")
    
    # Step 7: Detailed translation analysis
    print("\n7. Detailed Translation Analysis...")
    
    test_words = ['hello', 'world', 'good', 'morning']
    print("\n   Top 3 translations for test words:")
    print("   " + "-" * 50)
    
    for word in test_words:
        if word in source_vocab:
            neighbors = bilingual.find_nearest_neighbors(word, k=3)
            print(f"\n   '{word}':")
            for i, (neighbor, score) in enumerate(neighbors, 1):
                print(f"      {i}. {neighbor:15s} (similarity: {score:.4f})")
    
    # Step 8: Similarity matrix analysis
    print("\n8. Computing Similarity Matrix...")
    
    # Compute similarities between all test word pairs
    print("\n   Similarity Matrix:")
    print("   " + "-" * 60)
    print(f"   {'Source':<12s}", end='')
    for tgt_word in ['नमस्ते', 'दुनिया', 'शुभ', 'प्रभात']:
        print(f"{tgt_word:<12s}", end='')
    print()
    print("   " + "-" * 60)
    
    for src_word in ['hello', 'world', 'good', 'morning']:
        if src_word in source_vocab:
            print(f"   {src_word:<12s}", end='')
            for tgt_word in ['नमस्ते', 'दुनिया', 'शुभ', 'प्रभात']:
                if tgt_word in target_vocab:
                    sim = bilingual.compute_similarity(src_word, tgt_word)
                    if sim is not None:
                        print(f"{sim:11.4f} ", end='')
                    else:
                        print(f"{'N/A':<12s}", end='')
            print()
    
    # Step 9: Print all metrics
    print("\n9. Summary of All Metrics...")
    evaluator.print_metrics()
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
