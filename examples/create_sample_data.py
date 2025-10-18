"""
Create sample data for testing the bilingual embeddings pipeline.

This script generates:
1. Sample parallel corpus
2. Sample monolingual corpora
3. Sample gold dictionary
"""

from pathlib import Path
import json


def create_sample_parallel_corpus(output_path: str, num_sentences: int = 100):
    """Create sample parallel corpus."""

    # Sample English-Hindi parallel sentences
    sample_pairs = [
        ("hello world", "नमस्ते दुनिया"),
        ("machine learning", "मशीन लर्निंग"),
        ("natural language processing", "प्राकृतिक भाषा प्रसंस्करण"),
        ("artificial intelligence", "कृत्रिम बुद्धिमत्ता"),
        ("computer science", "कंप्यूटर विज्ञान"),
        ("data analysis", "डेटा विश्लेषण"),
        ("deep learning", "गहन शिक्षा"),
        ("neural network", "तंत्रिका नेटवर्क"),
        ("word embedding", "शब्द एम्बेडिंग"),
        ("bilingual dictionary", "द्विभाषी शब्दकोश"),
    ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for i in range(num_sentences):
            en, hi = sample_pairs[i % len(sample_pairs)]
            f.write(f"{en}\t{hi}\n")

    print(f"Created parallel corpus: {output_path}")


def create_sample_monolingual_corpus(output_path: str, language: str, num_sentences: int = 200):
    """Create sample monolingual corpus."""

    if language == 'en':
        sentences = [
            "this is a sample sentence",
            "machine learning is fascinating",
            "natural language processing has many applications",
            "computers can understand human language",
            "artificial intelligence is transforming the world",
        ]
    else:  # Hindi
        sentences = [
            "यह एक नमूना वाक्य है",
            "मशीन लर्निंग रोचक है",
            "प्राकृतिक भाषा प्रसंस्करण के कई अनुप्रयोग हैं",
            "कंप्यूटर मानव भाषा को समझ सकते हैं",
            "कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है",
        ]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for i in range(num_sentences):
            f.write(sentences[i % len(sentences)] + '\n')

    print(f"Created monolingual corpus: {output_path}")


def create_sample_gold_dictionary(output_path: str):
    """Create sample gold dictionary for evaluation."""

    gold_dict = {
        "hello": ["नमस्ते", "हैलो"],
        "world": ["दुनिया", "विश्व"],
        "machine": ["मशीन"],
        "learning": ["लर्निंग", "सीखना"],
        "natural": ["प्राकृतिक"],
        "language": ["भाषा"],
        "processing": ["प्रसंस्करण"],
        "artificial": ["कृत्रिम"],
        "intelligence": ["बुद्धिमत्ता"],
        "computer": ["कंप्यूटर"],
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(gold_dict, f, ensure_ascii=False, indent=2)

    print(f"Created gold dictionary: {output_path}")


def main():
    """Create all sample data files."""

    print("=" * 80)
    print("Creating Sample Data for BilingualEmbeddings")
    print("=" * 80)

    data_dir = Path('./data')
    data_dir.mkdir(parents=True, exist_ok=True)

    # Create parallel corpus
    print("\n1. Creating parallel corpus...")
    create_sample_parallel_corpus(str(data_dir / 'parallel_corpus.txt'), num_sentences=100)

    # Create monolingual corpora
    print("\n2. Creating monolingual corpora...")
    create_sample_monolingual_corpus(str(data_dir / 'mono_en.txt'), 'en', num_sentences=200)
    create_sample_monolingual_corpus(str(data_dir / 'mono_hi.txt'), 'hi', num_sentences=200)

    # Create gold dictionary
    print("\n3. Creating gold dictionary...")
    create_sample_gold_dictionary(str(data_dir / 'gold_dictionary.json'))

    print("\n" + "=" * 80)
    print("Sample data creation complete!")
    print("=" * 80)
    print(f"\nData files created in: {data_dir.absolute()}")
    print("\nYou can now run the example scripts:")
    print("  python examples/basic_usage.py")
    print("  python examples/advanced_usage.py")


if __name__ == '__main__':
    main()
