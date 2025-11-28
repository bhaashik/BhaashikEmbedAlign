"""
Word Sense Disambiguation Example

Similar to the reference implementation, this demonstrates WSD using WordNet
for improving bilingual dictionary quality.

Usage:
    python wsd_example.py

Requirements:
    pip install nltk scikit-learn
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from bilingual_embeddings.adversarial import WordSenseDisambiguator
except ImportError as e:
    print(f"Error importing WSD module: {e}")
    print("Make sure required packages are installed:")
    print("  pip install nltk scikit-learn")
    sys.exit(1)


def test_bank():
    """Test WSD with the word 'bank' - similar to reference."""
    print("="*70)
    print("Testing Word Sense Disambiguation with 'bank'")
    print("="*70)

    wsd = WordSenseDisambiguator()

    # Train classifier for "bank"
    print("\nTraining WSD classifier for word 'bank' (noun)...")
    clf, senses = wsd.train_classifier('bank', 'NN')

    if clf is None:
        print("Failed to train classifier - insufficient training data")
        return

    print(f"Found {len(senses)} senses for 'bank'")
    print("\nSenses:")
    for i, syn in enumerate(senses, 1):
        print(f"  {i}. {syn.name()}: {syn.definition()}")

    # Test contexts - matching the reference test data
    test_contexts = [
        "I have bank account.",
        "Loan amount is approved by the bank.",
        "He returned to office after he deposited cash in the bank.",
        "They started using new software in their bank.",
        "he went to bank balance inquiry.",
        "I wonder why some bank have more interest rate than others.",
        "You have to deposit certain percentage of your salary in the bank.",
        "He took loan from a Bank.",
        "he is waking along the river bank.",
        "The red boat in the bank is already sold.",
        "Spending time on the bank of Kaligandaki river was his way of enjoying in his childhood.",
        "He was sitting on sea bank with his friend",
        "She has always dreamed of spending a vacation on a bank of Caribbean sea.",
        "Bank of a river is very pleasant place to enjoy.",
        "I am going to the bank.",
    ]

    print("\n" + "-"*70)
    print("Disambiguating test contexts:")
    print("-"*70)

    for context in test_contexts:
        print(f"\nContext: {context}")
        result = wsd.disambiguate('bank', context, pos_tag='NN', return_all=True)

        if result:
            print("Predicted senses:")
            for sense in result['all_senses'][:3]:  # Show top 3
                print(f"  {sense['sense_id']} ({sense['definition']}): {sense['probability']*100:.2f}%")


def test_bat():
    """Test WSD with the word 'bat' - from reference."""
    print("\n\n" + "="*70)
    print("Testing Word Sense Disambiguation with 'bat'")
    print("="*70)

    wsd = WordSenseDisambiguator()

    print("\nTraining WSD classifier for word 'bat' (noun)...")
    clf, senses = wsd.train_classifier('bat', 'NN')

    if clf is None:
        print("Failed to train classifier")
        return

    print(f"Found {len(senses)} senses for 'bat'")

    test_context = "He went to play with his bat."
    print(f"\nContext: {test_context}")

    result = wsd.disambiguate('bat', test_context, pos_tag='NN', return_all=True)

    if result:
        print("Predicted senses:")
        for sense in result['all_senses']:
            print(f"  {sense['sense_id']} ({sense['definition']}): {sense['probability']*100:.2f}%")


def test_novel():
    """Test WSD with the word 'novel' - from reference."""
    print("\n\n" + "="*70)
    print("Testing Word Sense Disambiguation with 'novel' (adjective)")
    print("="*70)

    wsd = WordSenseDisambiguator()

    print("\nTraining WSD classifier for word 'novel' (adjective)...")
    clf, senses = wsd.train_classifier('novel', 'JJ')

    if clf is None:
        print("Failed to train classifier")
        return

    print(f"Found {len(senses)} senses for 'novel'")

    test_context = "He had a novel idea ."
    print(f"\nContext: {test_context}")

    result = wsd.disambiguate('novel', test_context, pos_tag='JJ', return_all=True)

    if result:
        print("Predicted senses:")
        for sense in result['all_senses']:
            print(f"  {sense['sense_id']} ({sense['definition']}): {sense['probability']*100:.2f}%")


def main():
    """Run all WSD tests."""
    print("\n" + "#"*70)
    print("# Word Sense Disambiguation Examples")
    print("# (Based on reference implementation)")
    print("#"*70)

    try:
        # Test 1: bat
        test_bat()

        # Test 2: novel
        test_novel()

        # Test 3: bank (extensive test from reference)
        test_bank()

        print("\n" + "#"*70)
        print("# All examples completed!")
        print("#"*70)

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        print("\nMake sure you have installed the required packages:")
        print("  pip install nltk scikit-learn")


if __name__ == "__main__":
    main()
