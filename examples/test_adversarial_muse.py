"""
Test Script for Adversarial Alignment (MUSE-style)

Comprehensive test of the adversarial alignment package with:
- Sample data generation
- Adversarial training
- Procrustes refinement
- CSLS dictionary induction
- Word sense disambiguation
- Visualization
"""

import numpy as np
import torch
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bilingual_embeddings.adversarial import (
    AdversarialTrainer,
    ProcrustesRefiner,
    CSLSScorer,
    WordSenseDisambiguator
)


def create_sample_embeddings(
    vocab_size: int = 5000,
    embedding_dim: int = 300,
    seed: int = 42
):
    """
    Create sample embeddings for testing.

    Creates source and target embeddings with a known orthogonal transformation.
    """
    np.random.seed(seed)

    print(f"Creating sample embeddings...")
    print(f"  Vocabulary size: {vocab_size}")
    print(f"  Embedding dimension: {embedding_dim}")

    # Create source embeddings
    src_embeddings = np.random.randn(vocab_size, embedding_dim).astype(np.float32)
    src_embeddings = src_embeddings / np.linalg.norm(src_embeddings, axis=1, keepdims=True)

    # Create target embeddings with a known transformation
    # Target = Source @ Rotation + Noise
    rotation = np.random.randn(embedding_dim, embedding_dim)
    U, _, Vt = np.linalg.svd(rotation)
    rotation = U @ Vt  # Orthogonal matrix

    tgt_embeddings = src_embeddings @ rotation
    # Add noise
    noise = np.random.randn(vocab_size, embedding_dim) * 0.1
    tgt_embeddings = tgt_embeddings + noise
    tgt_embeddings = tgt_embeddings / np.linalg.norm(tgt_embeddings, axis=1, keepdims=True)

    # Create seed dictionary (first 500 words)
    seed_dict = {i: i for i in range(500)}

    # Create test dictionary (next 500 words)
    test_dict = {i: i for i in range(500, 1000)}

    print(f"  Seed dictionary: {len(seed_dict)} pairs")
    print(f"  Test dictionary: {len(test_dict)} pairs")

    return src_embeddings, tgt_embeddings, seed_dict, test_dict, rotation


def test_adversarial_training():
    """Test adversarial training."""
    print("\n" + "="*70)
    print("TEST 1: Adversarial Training")
    print("="*70)

    # Create sample data
    src_emb, tgt_emb, seed_dict, test_dict, _ = create_sample_embeddings(
        vocab_size=5000,
        embedding_dim=300
    )

    # Initialize trainer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")

    trainer = AdversarialTrainer(
        embedding_dim=300,
        discriminator_hidden_dims=[2048, 2048],
        learning_rate_discriminator=0.001,
        learning_rate_mapping=0.001,
        device=device,
        verbose=True
    )

    # Train
    print("\nTraining adversarial alignment...")
    results = trainer.train(
        src_embeddings=src_emb,
        tgt_embeddings=tgt_emb,
        seed_dict=seed_dict,
        adversarial_epochs=5,
        procrustes_iterations=3,
        batch_size=32,
        n_disc_steps=5
    )

    # Evaluate
    print("\nEvaluating on test dictionary...")
    eval_results = trainer.evaluate(
        src_embeddings=src_emb,
        tgt_embeddings=tgt_emb,
        test_dict=test_dict,
        k_values=[1, 5, 10]
    )

    print("\nResults:")
    for metric, value in eval_results.items():
        print(f"  {metric}: {value:.4f}")

    return trainer, results, eval_results


def test_procrustes_refinement():
    """Test Procrustes refinement."""
    print("\n" + "="*70)
    print("TEST 2: Procrustes Refinement")
    print("="*70)

    # Create sample data
    src_emb, tgt_emb, seed_dict, test_dict, _ = create_sample_embeddings(
        vocab_size=5000,
        embedding_dim=300
    )

    # Initialize refiner
    refiner = ProcrustesRefiner(verbose=True)

    # Iterative refinement
    print("\nPerforming iterative Procrustes refinement...")
    mapping_matrix, refined_dict = refiner.iterative_refinement(
        src_embeddings=src_emb,
        tgt_embeddings=tgt_emb,
        initial_dict=seed_dict,
        iterations=5,
        dict_size=2000
    )

    # Align and evaluate
    print("\nEvaluating alignment...")
    src_aligned = refiner.transform(src_emb)

    csls = CSLSScorer(k=10)
    results = {}
    for k in [1, 5, 10]:
        acc = csls.compute_accuracy(src_aligned, tgt_emb, test_dict, k=k)
        results[f'P@{k}'] = acc
        print(f"  P@{k}: {acc:.4f}")

    return refiner, mapping_matrix, results


def test_csls_scoring():
    """Test CSLS scoring and dictionary induction."""
    print("\n" + "="*70)
    print("TEST 3: CSLS Scoring and Dictionary Induction")
    print("="*70)

    # Create sample data
    src_emb, tgt_emb, seed_dict, test_dict, _ = create_sample_embeddings(
        vocab_size=5000,
        embedding_dim=300
    )

    # Align with Procrustes first
    print("\nAligning with Procrustes...")
    refiner = ProcrustesRefiner(verbose=False)
    src_aligned = refiner.fit_transform(src_emb, tgt_emb, seed_dict)

    # CSLS scoring
    print("\nComputing CSLS scores...")
    csls = CSLSScorer(k=10)
    csls.fit(src_aligned, tgt_emb)

    # Induce dictionary
    print("\nInducing dictionary with CSLS...")
    induced_dict = csls.induce_dictionary(
        src_aligned,
        tgt_emb,
        k=2000,
        batch_size=500
    )
    print(f"  Induced dictionary size: {len(induced_dict)}")

    # Evaluate
    print("\nEvaluating induced dictionary...")
    correct = sum(1 for k, v in test_dict.items()
                  if k in induced_dict and induced_dict[k] == v)
    accuracy = correct / len(test_dict)
    print(f"  Exact match accuracy: {accuracy:.4f}")

    # P@k evaluation
    print("\nP@k evaluation:")
    results = {}
    for k in [1, 5, 10]:
        acc = csls.compute_accuracy(src_aligned, tgt_emb, test_dict, k=k)
        results[f'P@{k}'] = acc
        print(f"  P@{k}: {acc:.4f}")

    return csls, induced_dict, results


def test_wsd():
    """Test word sense disambiguation."""
    print("\n" + "="*70)
    print("TEST 4: Word Sense Disambiguation")
    print("="*70)

    try:
        wsd = WordSenseDisambiguator()

        # Test with different contexts for "bank"
        print("\nTesting WSD with word 'bank':")
        contexts = [
            "I have bank account.",
            "He was sitting on the river bank.",
            "The bank approved my loan application."
        ]

        for context in contexts:
            print(f"\nContext: '{context}'")
            result = wsd.disambiguate(
                word='bank',
                context=context,
                pos_tag='NN',
                return_all=False
            )

            if result:
                print(f"  Best sense: {result['best_sense']}")
                print(f"  Probability: {result['best_probability']:.4f}")

        # Test with "novel"
        print("\n\nTesting WSD with word 'novel':")
        contexts = [
            "He had a novel idea for the project.",
            "I just finished reading a great novel."
        ]

        for context in contexts:
            print(f"\nContext: '{context}'")
            result = wsd.disambiguate(
                word='novel',
                context=context,
                return_all=False
            )

            if result:
                print(f"  Best sense: {result['best_sense']}")
                print(f"  Probability: {result['best_probability']:.4f}")

        return wsd

    except ImportError as e:
        print(f"\nSkipping WSD test: {e}")
        return None


def test_visualization():
    """Test embedding visualization."""
    print("\n" + "="*70)
    print("TEST 5: Embedding Visualization")
    print("="*70)

    # Create sample data
    src_emb, tgt_emb, seed_dict, test_dict, true_rotation = create_sample_embeddings(
        vocab_size=1000,  # Smaller for visualization
        embedding_dim=300
    )

    # Train alignment
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = AdversarialTrainer(
        embedding_dim=300,
        device=device,
        verbose=False
    )

    print("\nTraining alignment for visualization...")
    results = trainer.train(
        src_embeddings=src_emb,
        tgt_embeddings=tgt_emb,
        seed_dict=seed_dict,
        adversarial_epochs=3,
        procrustes_iterations=2
    )

    # Align embeddings
    src_aligned = trainer.align_embeddings(src_emb)

    # Visualize with t-SNE
    print("\nCreating t-SNE visualization...")

    # Take a sample for visualization
    n_samples = 500
    sample_src = src_emb[:n_samples]
    sample_tgt = tgt_emb[:n_samples]
    sample_src_aligned = src_aligned[:n_samples]

    # Combine for t-SNE
    combined = np.vstack([sample_src, sample_tgt, sample_src_aligned])

    # Run t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embedded = tsne.fit_transform(combined)

    # Split back
    src_2d = embedded[:n_samples]
    tgt_2d = embedded[n_samples:2*n_samples]
    src_aligned_2d = embedded[2*n_samples:]

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Before alignment
    axes[0].scatter(src_2d[:, 0], src_2d[:, 1], alpha=0.5, label='Source', s=20)
    axes[0].scatter(tgt_2d[:, 0], tgt_2d[:, 1], alpha=0.5, label='Target', s=20)
    axes[0].set_title('Before Alignment')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # After alignment
    axes[1].scatter(src_aligned_2d[:, 0], src_aligned_2d[:, 1], alpha=0.5, label='Source (Aligned)', s=20)
    axes[1].scatter(tgt_2d[:, 0], tgt_2d[:, 1], alpha=0.5, label='Target', s=20)
    axes[1].set_title('After Alignment')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    output_path = Path(__file__).parent.parent / 'output' / 'adversarial_alignment_visualization.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {output_path}")

    plt.close()

    return embedded


def test_method_comparison():
    """Compare different alignment methods."""
    print("\n" + "="*70)
    print("TEST 6: Method Comparison")
    print("="*70)

    # Create sample data
    src_emb, tgt_emb, seed_dict, test_dict, _ = create_sample_embeddings(
        vocab_size=5000,
        embedding_dim=300
    )

    methods = {}

    # Method 1: Procrustes (1 iteration)
    print("\n1. Testing: Procrustes (single iteration)...")
    refiner1 = ProcrustesRefiner(verbose=False)
    src_aligned1 = refiner1.fit_transform(src_emb, tgt_emb, seed_dict)
    csls1 = CSLSScorer(k=10)
    acc1 = csls1.compute_accuracy(src_aligned1, tgt_emb, test_dict, k=1)
    methods['Procrustes (1 iter)'] = acc1
    print(f"   P@1: {acc1:.4f}")

    # Method 2: Procrustes (5 iterations)
    print("\n2. Testing: Procrustes (5 iterations)...")
    refiner2 = ProcrustesRefiner(verbose=False)
    mapping2, _ = refiner2.iterative_refinement(
        src_emb, tgt_emb, seed_dict, iterations=5
    )
    src_aligned2 = refiner2.transform(src_emb)
    csls2 = CSLSScorer(k=10)
    acc2 = csls2.compute_accuracy(src_aligned2, tgt_emb, test_dict, k=1)
    methods['Procrustes (5 iters)'] = acc2
    print(f"   P@1: {acc2:.4f}")

    # Method 3: Adversarial + Procrustes
    print("\n3. Testing: Adversarial + Procrustes...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = AdversarialTrainer(
        embedding_dim=300,
        device=device,
        verbose=False
    )
    trainer.train(
        src_emb, tgt_emb, seed_dict,
        adversarial_epochs=3,
        procrustes_iterations=3
    )
    src_aligned3 = trainer.align_embeddings(src_emb)
    csls3 = CSLSScorer(k=10)
    acc3 = csls3.compute_accuracy(src_aligned3, tgt_emb, test_dict, k=1)
    methods['Adversarial + Procrustes'] = acc3
    print(f"   P@1: {acc3:.4f}")

    # Print comparison
    print("\n" + "="*70)
    print("Method Comparison Results (P@1)")
    print("="*70)
    for method, acc in sorted(methods.items(), key=lambda x: -x[1]):
        bar = '█' * int(acc * 50)
        print(f"{method:30s}: {acc:.4f} {bar}")

    return methods


def run_all_tests():
    """Run all tests."""
    print("\n" + "#"*70)
    print("# Adversarial Alignment - Comprehensive Test Suite")
    print("#"*70)

    results = {}

    # Test 1: Adversarial training
    try:
        trainer, train_results, eval_results = test_adversarial_training()
        results['adversarial_training'] = eval_results
    except Exception as e:
        print(f"\nTest 1 failed: {e}")
        import traceback
        traceback.print_exc()

    # Test 2: Procrustes refinement
    try:
        refiner, mapping, proc_results = test_procrustes_refinement()
        results['procrustes'] = proc_results
    except Exception as e:
        print(f"\nTest 2 failed: {e}")
        import traceback
        traceback.print_exc()

    # Test 3: CSLS scoring
    try:
        csls, induced_dict, csls_results = test_csls_scoring()
        results['csls'] = csls_results
    except Exception as e:
        print(f"\nTest 3 failed: {e}")
        import traceback
        traceback.print_exc()

    # Test 4: WSD
    try:
        wsd = test_wsd()
        if wsd:
            results['wsd'] = 'Success'
    except Exception as e:
        print(f"\nTest 4 failed: {e}")
        import traceback
        traceback.print_exc()

    # Test 5: Visualization
    try:
        embedded = test_visualization()
        results['visualization'] = 'Success'
    except Exception as e:
        print(f"\nTest 5 failed: {e}")
        import traceback
        traceback.print_exc()

    # Test 6: Method comparison
    try:
        comparison = test_method_comparison()
        results['comparison'] = comparison
    except Exception as e:
        print(f"\nTest 6 failed: {e}")
        import traceback
        traceback.print_exc()

    # Summary
    print("\n" + "#"*70)
    print("# Test Summary")
    print("#"*70)
    for test_name, result in results.items():
        print(f"\n{test_name}:")
        if isinstance(result, dict):
            for metric, value in result.items():
                if isinstance(value, float):
                    print(f"  {metric}: {value:.4f}")
                else:
                    print(f"  {metric}: {value}")
        else:
            print(f"  {result}")

    print("\n" + "#"*70)
    print("# All tests completed!")
    print("#"*70)

    return results


if __name__ == "__main__":
    results = run_all_tests()
