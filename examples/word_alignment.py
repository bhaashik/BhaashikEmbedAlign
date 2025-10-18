"""
Word alignment example for BilingualEmbeddings.

This example demonstrates:
- Creating a parallel corpus
- Training a word alignment model
- Aligning sentence pairs
- Getting alignment scores
"""

from bilingual_embeddings.alignment import WordAligner
from bilingual_embeddings.data import ParallelCorpus


def main():
    print("=" * 60)
    print("BilingualEmbeddings - Word Alignment Example")
    print("=" * 60)
    
    # Step 1: Create sample parallel corpus
    print("\n1. Creating sample parallel corpus...")
    corpus = ParallelCorpus(source_lang='en', target_lang='hi')
    
    # Add sample sentence pairs
    sentence_pairs = [
        (['hello', 'world'], ['नमस्ते', 'दुनिया']),
        (['good', 'morning'], ['शुभ', 'प्रभात']),
        (['thank', 'you'], ['धन्यवाद']),
        (['hello', 'friend'], ['नमस्ते', 'दोस्त']),
        (['good', 'night'], ['शुभ', 'रात्रि']),
    ]
    
    for src_tokens, tgt_tokens in sentence_pairs:
        corpus.add_sentence_pair(src_tokens, tgt_tokens)
    
    print(f"   Added {len(corpus)} sentence pairs")
    
    # Step 2: Initialize word aligner
    print("\n2. Initializing WordAligner...")
    aligner = WordAligner(alignment_method='statistical')
    print("   WordAligner initialized with statistical method")
    
    # Step 3: Train alignment model
    print("\n3. Training alignment model...")
    aligner.train_from_parallel_corpus(
        source_corpus=corpus.source_sentences,
        target_corpus=corpus.target_sentences,
        num_iterations=5
    )
    print("   Training completed")
    
    # Step 4: Get alignment scores for word pairs
    print("\n4. Getting alignment scores...")
    word_pairs = [
        ('hello', 'नमस्ते'),
        ('world', 'दुनिया'),
        ('good', 'शुभ'),
        ('morning', 'प्रभात'),
        ('thank', 'धन्यवाद'),
    ]
    
    print("\n   Word Pair Alignment Scores:")
    print("   " + "-" * 50)
    for src_word, tgt_word in word_pairs:
        score = aligner.get_alignment_score(src_word, tgt_word)
        print(f"   {src_word:15s} → {tgt_word:15s} : {score:.4f}")
    
    # Step 5: Align a new sentence pair
    print("\n5. Aligning a new sentence pair...")
    new_source = ['hello', 'good', 'friend']
    new_target = ['नमस्ते', 'अच्छा', 'दोस्त']
    
    print(f"   Source: {' '.join(new_source)}")
    print(f"   Target: {' '.join(new_target)}")
    
    alignments = aligner.align_sentence_pair(new_source, new_target)
    
    print("\n   Alignments (source_idx, target_idx):")
    for src_idx, tgt_idx in alignments:
        src_word = new_source[src_idx]
        tgt_word = new_target[tgt_idx]
        print(f"   {src_idx} → {tgt_idx} : {src_word:10s} → {tgt_word}")
    
    # Step 6: Save and load alignment model
    print("\n6. Saving alignment model...")
    filepath = '/tmp/word_aligner_demo.json'
    aligner.save(filepath)
    print(f"   Saved to {filepath}")
    
    print("\n7. Loading alignment model...")
    loaded_aligner = WordAligner.load(filepath)
    print("   Model loaded successfully")
    
    # Verify loaded model
    score = loaded_aligner.get_alignment_score('hello', 'नमस्ते')
    print(f"   Alignment score after loading: {score:.4f}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
