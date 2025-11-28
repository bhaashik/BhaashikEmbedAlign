"""
Train Custom Language ID Model

This example demonstrates how to train a custom FastText language identification
model with your own data.

Use cases:
- Add support for new languages
- Improve accuracy for specific languages
- Create domain-specific language ID models
- Train models for language varieties/dialects

Usage:
    python train_langid_model.py --data-dir ./langid_data --output ./models/my_langid.bin

Requirements:
    pip install fasttext
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bilingual_embeddings.langid.training import (
    LanguageIDDataPreparer,
    FastTextLangIDTrainer,
    LanguageIDEvaluator,
    ModelManager
)


def example_basic_training():
    """Example 1: Basic training from scratch."""
    print("\n" + "="*70)
    print("Example 1: Basic Training from Scratch")
    print("="*70)

    # Step 1: Prepare training data
    print("\n1. Preparing training data...")
    preparer = LanguageIDDataPreparer(
        min_length=10,
        max_length=500,
        clean_text=True
    )

    # Add sample data for demonstration
    # In practice, you would load from files
    sample_data = {
        'en': [
            "Hello, how are you?",
            "This is a sample English sentence.",
            "The weather is nice today.",
            "Machine learning is fascinating.",
            "I enjoy reading books."
        ] * 100,  # Repeat to have more samples
        'es': [
            "Hola, ¿cómo estás?",
            "Esta es una oración de muestra en español.",
            "El clima está agradable hoy.",
            "El aprendizaje automático es fascinante.",
            "Disfruto leyendo libros."
        ] * 100,
        'fr': [
            "Bonjour, comment allez-vous?",
            "Ceci est un exemple de phrase en français.",
            "Le temps est agréable aujourd'hui.",
            "L'apprentissage automatique est fascinant.",
            "J'aime lire des livres."
        ] * 100
    }

    for lang, texts in sample_data.items():
        preparer.add_samples(lang, texts)

    preparer.print_statistics()

    # Step 2: Split data
    print("\n2. Splitting into train/dev/test...")
    train_data, dev_data, test_data = preparer.split_data(
        train_ratio=0.8,
        dev_ratio=0.1,
        test_ratio=0.1
    )

    # Step 3: Save in FastText format
    print("\n3. Saving training data...")
    preparer.save_fasttext_format('train.txt', train_data)
    preparer.save_fasttext_format('dev.txt', dev_data)
    preparer.save_fasttext_format('test.txt', test_data)

    # Step 4: Train model
    print("\n4. Training FastText model...")
    trainer = FastTextLangIDTrainer()

    model_path = trainer.train(
        training_file='train.txt',
        model_output='langid_model.bin',
        epoch=25,
        lr=0.1,
        dim=100,
        word_ngrams=2
    )

    # Step 5: Evaluate
    print("\n5. Evaluating model...")
    metrics = trainer.test('test.txt')

    # Step 6: Test predictions
    print("\n6. Testing predictions...")
    test_texts = [
        "This is an English sentence.",
        "Esta es una frase en español.",
        "C'est une phrase en français."
    ]

    for text in test_texts:
        predictions = trainer.predict(text, k=3)
        print(f"\nText: {text}")
        print("Predictions:")
        for lang, prob in predictions:
            print(f"  {lang}: {prob:.4f}")

    return trainer


def example_incremental_training():
    """Example 2: Adding new language to existing model."""
    print("\n" + "="*70)
    print("Example 2: Incremental Training - Adding New Language")
    print("="*70)

    # Prepare new data for a new language
    print("\n1. Preparing new language data...")
    preparer = LanguageIDDataPreparer()

    # Add new language (e.g., Hindi)
    hi_data = [
        "नमस्ते, आप कैसे हैं?",
        "यह एक नमूना हिंदी वाक्य है।",
        "आज मौसम अच्छा है।",
        "मशीन लर्निंग रोचक है।",
        "मुझे किताबें पढ़ना पसंद है।"
    ] * 100

    preparer.add_samples('hi', hi_data)
    preparer.print_statistics()

    # Split and save
    train_data, _, test_data = preparer.split_data()
    preparer.save_fasttext_format('hi_train.txt', train_data)
    preparer.save_fasttext_format('hi_test.txt', test_data)

    # Fine-tune existing model
    print("\n2. Fine-tuning existing model with new language...")
    trainer = FastTextLangIDTrainer()

    # Check if base model exists
    base_model = 'langid_model.bin'
    if Path(base_model).exists():
        new_model = trainer.train_incremental(
            base_model=base_model,
            new_training_file='hi_train.txt',
            output_model='langid_model_with_hindi.bin',
            epochs=10,
            lr=0.01
        )

        # Test on new language
        print("\n3. Testing on new language...")
        test_text = "यह एक हिंदी वाक्य है।"
        predictions = trainer.predict(test_text, k=3)
        print(f"\nText: {test_text}")
        print("Predictions:")
        for lang, prob in predictions:
            print(f"  {lang}: {prob:.4f}")

    else:
        print(f"Base model not found: {base_model}")
        print("Train a base model first using example_basic_training()")


def example_from_parallel_corpus():
    """Example 3: Extract training data from parallel corpus."""
    print("\n" + "="*70)
    print("Example 3: Training Data from Parallel Corpus")
    print("="*70)

    from bilingual_embeddings.langid.training import CorpusCollector

    collector = CorpusCollector(output_dir='./langid_training_data')

    # Collect from parallel corpus
    print("\n1. Extracting monolingual data from parallel corpus...")

    # Create sample parallel corpus
    parallel_file = 'sample_parallel.txt'
    with open(parallel_file, 'w', encoding='utf-8') as f:
        f.write("Hello world\tHola mundo\n")
        f.write("Good morning\tBuenos días\n")
        f.write("How are you?\t¿Cómo estás?\n")

    src_texts, tgt_texts = collector.collect_from_parallel_corpus(
        parallel_file=parallel_file,
        src_lang='en',
        tgt_lang='es',
        delimiter='\t'
    )

    print(f"  Extracted {len(src_texts)} English texts")
    print(f"  Extracted {len(tgt_texts)} Spanish texts")

    # Prepare for training
    print("\n2. Preparing training data...")
    preparer = LanguageIDDataPreparer()
    preparer.add_samples('en', src_texts)
    preparer.add_samples('es', tgt_texts)

    # Create augmented samples
    print("\n3. Creating augmented samples...")
    en_augmented = collector.create_sentence_samples(
        src_texts,
        min_sentences=1,
        max_sentences=3,
        samples_per_text=5
    )
    preparer.add_samples('en', en_augmented)

    preparer.print_statistics()


def example_hyperparameter_search():
    """Example 4: Hyperparameter optimization."""
    print("\n" + "="*70)
    print("Example 4: Hyperparameter Search")
    print("="*70)

    # Prepare data
    preparer = LanguageIDDataPreparer()

    sample_data = {
        'en': ["This is English."] * 200,
        'es': ["Esto es español."] * 200,
        'fr': ["C'est français."] * 200
    }

    for lang, texts in sample_data.items():
        preparer.add_samples(lang, texts)

    train_data, dev_data, _ = preparer.split_data()
    preparer.save_fasttext_format('hp_train.txt', train_data)
    preparer.save_fasttext_format('hp_dev.txt', dev_data)

    # Hyperparameter search
    print("\nSearching for best hyperparameters...")
    trainer = FastTextLangIDTrainer()

    param_grid = {
        'lr': [0.1, 0.2],
        'dim': [50, 100],
        'epoch': [10, 25]
    }

    best_params, best_score = trainer.hyperparameter_search(
        training_file='hp_train.txt',
        validation_file='hp_dev.txt',
        param_grid=param_grid,
        metric='f1'
    )

    print(f"\nBest parameters: {best_params}")
    print(f"Best F1 score: {best_score:.4f}")


def example_model_management():
    """Example 5: Model registry and management."""
    print("\n" + "="*70)
    print("Example 5: Model Management")
    print("="*70)

    manager = ModelManager(models_dir='./langid_models')

    # Register a model
    print("\n1. Registering model...")
    if Path('langid_model.bin').exists():
        model_id = manager.register_model(
            model_path='langid_model.bin',
            model_name='multilingual_base',
            version='1.0',
            backend='fasttext',
            languages=['en', 'es', 'fr'],
            training_samples={'en': 400, 'es': 400, 'fr': 400},
            metrics={'accuracy': 0.95, 'macro_f1': 0.94},
            description='Basic multilingual model for English, Spanish, and French'
        )

        # List models
        print("\n2. Listing registered models...")
        manager.print_registry()

        # Get best model
        print("\n3. Finding best model for languages...")
        best = manager.get_best_model(
            backend='fasttext',
            languages=['en', 'es'],
            metric='accuracy'
        )
        print(f"Best model: {best}")

    else:
        print("No trained model found. Train a model first.")


def example_evaluation():
    """Example 6: Comprehensive evaluation."""
    print("\n" + "="*70)
    print("Example 6: Model Evaluation")
    print("="*70)

    # Prepare test data
    test_data = {
        'en': [
            "This is a test.",
            "English language detection.",
            "Hello world!"
        ],
        'es': [
            "Esta es una prueba.",
            "Detección de idioma español.",
            "¡Hola mundo!"
        ]
    }

    # Load model and create prediction function
    if not Path('langid_model.bin').exists():
        print("No trained model found. Train a model first.")
        return

    trainer = FastTextLangIDTrainer()
    trainer.load('langid_model.bin')

    def predict_fn(text):
        results = trainer.predict(text, k=1)
        if results:
            return results[0]
        return ('unknown', 0.0)

    # Evaluate
    print("\n1. Running evaluation...")
    evaluator = LanguageIDEvaluator(verbose=True)
    metrics = evaluator.evaluate(test_data, predict_fn)

    # Print confusion matrix
    print("\n2. Confusion Matrix:")
    evaluator.print_confusion_matrix()


def main():
    """Main function with CLI."""
    parser = argparse.ArgumentParser(
        description='Train custom language identification models'
    )
    parser.add_argument(
        '--example',
        type=str,
        choices=['basic', 'incremental', 'parallel', 'hyperparam', 'management', 'evaluation', 'all'],
        default='basic',
        help='Which example to run'
    )

    args = parser.parse_args()

    print("\n" + "#"*70)
    print("# Custom Language ID Model Training Examples")
    print("#"*70)

    if args.example == 'basic' or args.example == 'all':
        example_basic_training()

    if args.example == 'incremental' or args.example == 'all':
        example_incremental_training()

    if args.example == 'parallel' or args.example == 'all':
        example_from_parallel_corpus()

    if args.example == 'hyperparam' or args.example == 'all':
        example_hyperparameter_search()

    if args.example == 'management' or args.example == 'all':
        example_model_management()

    if args.example == 'evaluation' or args.example == 'all':
        example_evaluation()

    print("\n" + "#"*70)
    print("# Examples completed!")
    print("#"*70)


if __name__ == "__main__":
    main()
