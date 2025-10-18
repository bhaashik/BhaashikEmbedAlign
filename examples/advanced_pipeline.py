#!/usr/bin/env python3
"""
Advanced example: Complete pipeline for bilingual resource creation.

This script demonstrates:
1. Training embeddings from parallel corpus
2. Word alignment
3. Dictionary generation using combined methods
4. WordNet creation
5. Evaluation and analysis
"""

import sys
import os
from pathlib import Path

# Add src to path for direct execution
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from bilingual_embeddings import (
        BilingualEmbedding,
        WordAligner,
        DictionaryGenerator,
        WordNetCreator
    )
    from bilingual_embeddings.corpus import ParallelCorpusReader
    
    DEPENDENCIES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Dependencies not available: {e}")
    print("This example requires: numpy, scipy, scikit-learn, gensim")
    print("Install with: pip install -r requirements.txt")
    DEPENDENCIES_AVAILABLE = False
    sys.exit(1)


def create_sample_data():
    """Create sample parallel corpus for demonstration."""
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
    
    # English sentences
    en_sentences = [
        "the cat sits on the mat",
        "the dog runs in the park",
        "she reads a book every day",
        "i love to eat apples and oranges",
        "the sun shines brightly in the sky",
        "he writes letters to his friends",
        "they play soccer on weekends",
        "we travel to new places every year",
        "birds fly high in the sky",
        "fish swim deep in the ocean",
        "children play in the garden",
        "students study hard for exams",
        "the teacher explains the lesson clearly",
        "farmers grow crops in the fields",
        "doctors help sick people get better",
    ]
    
    # Spanish sentences (parallel translations)
    es_sentences = [
        "el gato se sienta en la alfombra",
        "el perro corre en el parque",
        "ella lee un libro todos los días",
        "me encanta comer manzanas y naranjas",
        "el sol brilla intensamente en el cielo",
        "él escribe cartas a sus amigos",
        "juegan al fútbol los fines de semana",
        "viajamos a lugares nuevos cada año",
        "los pájaros vuelan alto en el cielo",
        "los peces nadan profundo en el océano",
        "los niños juegan en el jardín",
        "los estudiantes estudian duro para los exámenes",
        "el profesor explica la lección claramente",
        "los agricultores cultivan cosechas en los campos",
        "los doctores ayudan a las personas enfermas a mejorar",
    ]
    
    en_file = data_dir / "demo_en.txt"
    es_file = data_dir / "demo_es.txt"
    
    with open(en_file, "w", encoding="utf-8") as f:
        f.write("\n".join(en_sentences))
    
    with open(es_file, "w", encoding="utf-8") as f:
        f.write("\n".join(es_sentences))
    
    print(f"✓ Created sample data: {en_file} and {es_file}")
    return str(en_file), str(es_file)


def main():
    """Run complete bilingual embeddings pipeline."""
    print("=" * 70)
    print("Advanced BilingualEmbeddings Pipeline Demo")
    print("=" * 70)
    
    # Setup
    base_dir = Path(__file__).parent.parent
    models_dir = base_dir / "models"
    dicts_dir = base_dir / "dictionaries"
    wordnets_dir = base_dir / "wordnets"
    
    models_dir.mkdir(exist_ok=True)
    dicts_dir.mkdir(exist_ok=True)
    wordnets_dir.mkdir(exist_ok=True)
    
    # Step 1: Prepare data
    print("\n" + "=" * 70)
    print("Step 1: Data Preparation")
    print("=" * 70)
    
    en_file, es_file = create_sample_data()
    
    reader = ParallelCorpusReader(en_file, es_file)
    parallel_sentences = reader.read_sentences()
    
    print(f"✓ Loaded {len(parallel_sentences)} parallel sentences")
    print(f"  Example: {parallel_sentences[0]}")
    
    # Step 2: Train bilingual embeddings
    print("\n" + "=" * 70)
    print("Step 2: Training Bilingual Embeddings")
    print("=" * 70)
    
    embedding = BilingualEmbedding(
        source_lang="en",
        target_lang="es",
        embedding_dim=100,  # Smaller for demo
        method="parallel"
    )
    
    print("Training embeddings (this may take a moment)...")
    embedding.train_from_parallel_corpus(
        parallel_sentences=parallel_sentences,
        window=3,
        min_count=1,  # Low for small corpus
        epochs=50
    )
    
    embedding_file = models_dir / "en-es-demo.embeddings"
    embedding.save(str(embedding_file))
    
    print(f"✓ Embeddings trained and saved to {embedding_file}")
    print(f"  Source vocab size: {len(embedding.source_embeddings)}")
    print(f"  Target vocab size: {len(embedding.target_embeddings)}")
    
    # Step 3: Word alignment
    print("\n" + "=" * 70)
    print("Step 3: Word Alignment")
    print("=" * 70)
    
    aligner = WordAligner(method="statistical")
    
    print("Training alignment model...")
    aligner.train_statistical(parallel_sentences, iterations=10)
    
    alignment_file = models_dir / "en-es-demo.alignment"
    aligner.save(str(alignment_file))
    
    print(f"✓ Alignment model trained and saved to {alignment_file}")
    
    # Example alignment
    test_sent_en = "the cat sits"
    test_sent_es = "el gato se sienta"
    
    alignments = aligner.align_sentence_pair(
        test_sent_en, test_sent_es, threshold=0.05
    )
    
    print(f"\n  Example alignment:")
    print(f"  EN: {test_sent_en}")
    print(f"  ES: {test_sent_es}")
    print(f"  Alignments: {alignments}")
    
    # Step 4: Dictionary generation
    print("\n" + "=" * 70)
    print("Step 4: Dictionary Generation")
    print("=" * 70)
    
    # Method 1: From alignment
    print("\n  Method A: From word alignment")
    dict_align = DictionaryGenerator(method="alignment")
    dict_align.generate_from_alignment(
        aligner=aligner,
        min_confidence=0.05,
        top_k=3
    )
    
    dict_align_file = dicts_dir / "en-es-alignment.tsv"
    dict_align.save_to_file(str(dict_align_file), format="tsv")
    print(f"  ✓ Saved to {dict_align_file}")
    
    # Method 2: From embeddings
    print("\n  Method B: From embeddings")
    dict_emb = DictionaryGenerator(method="embedding")
    dict_emb.generate_from_embeddings(
        bilingual_embedding=embedding,
        top_k=3,
        min_similarity=0.2
    )
    
    dict_emb_file = dicts_dir / "en-es-embeddings.tsv"
    dict_emb.save_to_file(str(dict_emb_file), format="tsv")
    print(f"  ✓ Saved to {dict_emb_file}")
    
    # Method 3: Combined
    print("\n  Method C: Combined approach")
    dict_combined = DictionaryGenerator(method="combined")
    dict_combined.generate_combined(
        aligner=aligner,
        bilingual_embedding=embedding,
        top_k=5,
        alignment_weight=0.5
    )
    
    dict_combined_file = dicts_dir / "en-es-combined.tsv"
    dict_combined.save_to_file(str(dict_combined_file), format="tsv")
    print(f"  ✓ Saved to {dict_combined_file}")
    
    # Show example translations
    print("\n  Example translations (combined method):")
    test_words = ["cat", "dog", "sun", "book"]
    for word in test_words:
        translations = dict_combined.get_translations(word, k=3)
        if translations:
            trans_str = ", ".join([f"{t} ({s:.3f})" for t, s in translations])
            print(f"    {word} → {trans_str}")
    
    # Step 5: WordNet creation
    print("\n" + "=" * 70)
    print("Step 5: WordNet Creation")
    print("=" * 70)
    
    wordnet = WordNetCreator(language="es")
    
    print("Creating synsets from Spanish embeddings...")
    wordnet.create_from_embeddings(
        embeddings=embedding.target_embeddings,
        similarity_threshold=0.8,
        min_cluster_size=2,
        max_cluster_size=5
    )
    
    wordnet_file = wordnets_dir / "es-demo.wordnet"
    wordnet.save(str(wordnet_file))
    
    wordnet_export_dir = wordnets_dir / "es_demo_export"
    wordnet.export_to_wordnet_format(str(wordnet_export_dir))
    
    print(f"✓ WordNet created with {len(wordnet.synsets)} synsets")
    print(f"  Saved to {wordnet_file}")
    print(f"  Exported to {wordnet_export_dir}")
    
    # Show example synsets
    if wordnet.synsets:
        print("\n  Example synsets:")
        for synset_id, words in list(wordnet.synsets.items())[:3]:
            print(f"    {synset_id}: {', '.join(words)}")
    
    # Step 6: Analysis
    print("\n" + "=" * 70)
    print("Step 6: Results Analysis")
    print("=" * 70)
    
    print(f"\n  Summary:")
    print(f"  - Embeddings: {len(embedding.source_embeddings)} EN words, "
          f"{len(embedding.target_embeddings)} ES words")
    print(f"  - Dictionary: {len(dict_combined.dictionary)} entries")
    print(f"  - WordNet: {len(wordnet.synsets)} synsets")
    
    print(f"\n  Files created:")
    print(f"  - {embedding_file}")
    print(f"  - {alignment_file}")
    print(f"  - {dict_align_file}")
    print(f"  - {dict_emb_file}")
    print(f"  - {dict_combined_file}")
    print(f"  - {wordnet_file}")
    print(f"  - {wordnet_export_dir}/")
    
    print("\n" + "=" * 70)
    print("Pipeline Complete!")
    print("=" * 70)
    print("\nYou can now:")
    print("  1. Load and use the embeddings")
    print("  2. Query the dictionary for translations")
    print("  3. Explore the WordNet for semantic relations")
    print("  4. Use these resources in downstream NLP tasks")


if __name__ == "__main__":
    if DEPENDENCIES_AVAILABLE:
        main()
    else:
        print("Cannot run demo without dependencies.")
        print("Please install: pip install -r requirements.txt")
