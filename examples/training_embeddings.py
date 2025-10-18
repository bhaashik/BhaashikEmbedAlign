"""
Training embeddings example for BilingualEmbeddings.

This example demonstrates:
- Creating vocabularies from corpus
- Training monolingual embeddings
- Creating bilingual embeddings space
- Evaluating the results
"""

import numpy as np
from bilingual_embeddings import BilingualEmbedding, Vocabulary
from bilingual_embeddings.models import EmbeddingModel
from bilingual_embeddings.data import ParallelCorpus


def main():
    print("=" * 60)
    print("BilingualEmbeddings - Training Example")
    print("=" * 60)
    
    # Step 1: Create sample parallel corpus
    print("\n1. Creating sample parallel corpus...")
    corpus = ParallelCorpus(source_lang='en', target_lang='hi')
    
    # Add sample data (normally you'd load from files)
    sample_pairs = [
        (['hello', 'world'], ['नमस्ते', 'दुनिया']),
        (['good', 'morning'], ['शुभ', 'प्रभात']),
        (['good', 'night'], ['शुभ', 'रात्रि']),
        (['thank', 'you'], ['धन्यवाद']),
        (['hello', 'friend'], ['नमस्ते', 'दोस्त']),
        (['world', 'peace'], ['विश्व', 'शांति']),
        (['good', 'day'], ['शुभ', 'दिन']),
        (['hello'], ['नमस्ते']),
        (['thank', 'you', 'very', 'much'], ['बहुत', 'धन्यवाद']),
        (['good', 'luck'], ['शुभ', 'कामना']),
    ]
    
    for src, tgt in sample_pairs:
        corpus.add_sentence_pair(src, tgt)
    
    stats = corpus.get_statistics()
    print(f"   Corpus size: {stats['num_sentence_pairs']} sentence pairs")
    print(f"   Source vocab: {stats['source_vocab_size']} words")
    print(f"   Target vocab: {stats['target_vocab_size']} words")
    
    # Step 2: Build vocabularies
    print("\n2. Building vocabularies...")
    source_vocab = Vocabulary()
    target_vocab = Vocabulary()
    
    source_vocab.build_from_corpus(
        corpus=corpus.source_sentences,
        min_freq=1
    )
    
    target_vocab.build_from_corpus(
        corpus=corpus.target_sentences,
        min_freq=1
    )
    
    print(f"   Source vocabulary: {len(source_vocab)} words")
    print(f"   Target vocabulary: {len(target_vocab)} words")
    
    print("\n   Most common source words:")
    for word, freq in source_vocab.get_most_common(5):
        if not word.startswith('<'):
            print(f"      {word}: {freq}")
    
    # Step 3: Train source embeddings
    print("\n3. Training source language embeddings...")
    source_model = EmbeddingModel(
        embedding_dim=50,
        learning_rate=0.025,
        model_type='skipgram'
    )
    
    source_embeddings = source_model.train_monolingual(
        corpus=corpus.source_sentences,
        vocab=source_vocab.word_to_idx,
        epochs=3,
        window_size=2
    )
    print(f"   Trained embeddings shape: {source_embeddings.shape}")
    
    # Step 4: Train target embeddings
    print("\n4. Training target language embeddings...")
    target_model = EmbeddingModel(
        embedding_dim=50,
        learning_rate=0.025,
        model_type='skipgram'
    )
    
    target_embeddings = target_model.train_monolingual(
        corpus=corpus.target_sentences,
        vocab=target_vocab.word_to_idx,
        epochs=3,
        window_size=2
    )
    print(f"   Trained embeddings shape: {target_embeddings.shape}")
    
    # Step 5: Create projection to align embedding spaces
    print("\n5. Learning cross-lingual projection...")
    
    # Create word pairs from parallel corpus (simple approach)
    word_pairs = []
    for src_sent, tgt_sent in corpus:
        if len(src_sent) > 0 and len(tgt_sent) > 0:
            # Simple 1-to-1 alignment for first words
            src_word = src_sent[0]
            tgt_word = tgt_sent[0]
            
            src_idx = source_vocab.get_index(src_word)
            tgt_idx = target_vocab.get_index(tgt_word)
            
            if src_idx is not None and tgt_idx is not None:
                word_pairs.append((src_idx, tgt_idx))
    
    print(f"   Using {len(word_pairs)} word pairs for projection")
    
    # Learn projection matrix
    projection_matrix = source_model.train_projection(
        source_embeddings=source_embeddings,
        target_embeddings=target_embeddings,
        word_pairs=word_pairs
    )
    
    # Project source embeddings
    projected_source = source_model.project_embeddings(
        source_embeddings,
        projection_matrix
    )
    print(f"   Projected embeddings shape: {projected_source.shape}")
    
    # Step 6: Create bilingual embedding
    print("\n6. Creating bilingual embedding...")
    bilingual = BilingualEmbedding('en', 'hi', embedding_dim=50)
    bilingual.load_embeddings(
        source_embeddings=projected_source,
        target_embeddings=target_embeddings,
        source_vocab=source_vocab.word_to_idx,
        target_vocab=target_vocab.word_to_idx
    )
    print("   Bilingual embedding created successfully")
    
    # Step 7: Test translations
    print("\n7. Testing translations...")
    test_words = ['hello', 'good', 'world', 'thank']
    
    for word in test_words:
        if word in source_vocab:
            print(f"\n   Translations for '{word}':")
            neighbors = bilingual.find_nearest_neighbors(word, k=3)
            for neighbor, score in neighbors:
                print(f"      {neighbor:15s} : {score:.4f}")
    
    # Step 8: Compute cross-lingual similarities
    print("\n8. Computing cross-lingual similarities...")
    word_pairs_to_test = [
        ('hello', 'नमस्ते'),
        ('good', 'शुभ'),
        ('world', 'दुनिया'),
        ('thank', 'धन्यवाद'),
    ]
    
    print("\n   Word Pair Similarities:")
    print("   " + "-" * 50)
    for src_word, tgt_word in word_pairs_to_test:
        similarity = bilingual.compute_similarity(src_word, tgt_word)
        if similarity is not None:
            print(f"   {src_word:10s} ↔ {tgt_word:15s} : {similarity:.4f}")
    
    # Step 9: Save models
    print("\n9. Saving models...")
    bilingual.save('/tmp/bilingual_embeddings_trained.npz')
    source_vocab.save('/tmp/source_vocab.json')
    target_vocab.save('/tmp/target_vocab.json')
    print("   Models saved successfully")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
