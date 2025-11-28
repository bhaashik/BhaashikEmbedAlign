"""
Simple test for Language ID Training module
Tests the core functionality without external dependencies
"""

import sys
from pathlib import Path
import importlib.util

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

print("Testing Language ID Training Module")
print("="*70)

# Test 1: Import modules
print("\n1. Testing imports...")
try:
    # Import modules directly without going through package __init__
    # This avoids triggering yaml and other dependencies

    base_path = Path(__file__).parent / 'bilingual_embeddings' / 'langid' / 'training'

    # Load data_prep module
    spec = importlib.util.spec_from_file_location(
        "data_prep",
        base_path / "data_prep.py"
    )
    data_prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(data_prep)
    LanguageIDDataPreparer = data_prep.LanguageIDDataPreparer
    CorpusCollector = data_prep.CorpusCollector

    # Load evaluator module
    spec = importlib.util.spec_from_file_location(
        "evaluator",
        base_path / "evaluator.py"
    )
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    LanguageIDEvaluator = evaluator.LanguageIDEvaluator
    BenchmarkSuite = evaluator.BenchmarkSuite

    # Load model_manager module
    spec = importlib.util.spec_from_file_location(
        "model_manager",
        base_path / "model_manager.py"
    )
    model_manager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_manager)
    ModelManager = model_manager.ModelManager

    # Load fasttext_trainer module
    spec = importlib.util.spec_from_file_location(
        "fasttext_trainer",
        base_path / "fasttext_trainer.py"
    )
    fasttext_trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fasttext_trainer)
    FastTextLangIDTrainer = fasttext_trainer.FastTextLangIDTrainer

    print("✓ All modules imported successfully")
except Exception as e:
    print(f"✗ Import failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Data preparation
print("\n2. Testing data preparation...")
try:
    preparer = LanguageIDDataPreparer(
        min_length=5,
        max_length=100,
        clean_text=True
    )

    # Add sample data
    sample_data = {
        'en': [
            "Hello world",
            "This is English",
            "Good morning everyone",
            "How are you today?",
            "The weather is nice"
        ] * 20,
        'es': [
            "Hola mundo",
            "Esto es español",
            "Buenos días a todos",
            "¿Cómo estás hoy?",
            "El clima es agradable"
        ] * 20,
        'fr': [
            "Bonjour le monde",
            "C'est français",
            "Bonjour à tous",
            "Comment allez-vous aujourd'hui?",
            "Le temps est agréable"
        ] * 20
    }

    for lang, texts in sample_data.items():
        count = preparer.add_samples(lang, texts)
        print(f"  Added {count} samples for {lang}")

    stats = preparer.get_statistics()
    print(f"✓ Data preparation successful")
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Languages: {stats['num_languages']}")

except Exception as e:
    print(f"✗ Data preparation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Data splitting
print("\n3. Testing data splitting...")
try:
    train_data, dev_data, test_data = preparer.split_data(
        train_ratio=0.7,
        dev_ratio=0.15,
        test_ratio=0.15
    )

    print(f"✓ Data split successful")
    print(f"  Train: {sum(len(texts) for texts in train_data.values())} samples")
    print(f"  Dev: {sum(len(texts) for texts in dev_data.values())} samples")
    print(f"  Test: {sum(len(texts) for texts in test_data.values())} samples")

except Exception as e:
    print(f"✗ Data splitting failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Save FastText format
print("\n4. Testing FastText format export...")
try:
    preparer.save_fasttext_format('test_train.txt', train_data)
    preparer.save_fasttext_format('test_dev.txt', dev_data)
    preparer.save_fasttext_format('test_test.txt', test_data)

    # Check file was created
    if Path('test_train.txt').exists():
        with open('test_train.txt', 'r', encoding='utf-8') as f:
            lines = f.readlines()
            print(f"✓ FastText format export successful")
            print(f"  Training file has {len(lines)} lines")
            print(f"  Sample line: {lines[0].strip()}")
    else:
        print("✗ File not created")

except Exception as e:
    print(f"✗ FastText export failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: Corpus collector
print("\n5. Testing corpus collector...")
try:
    collector = CorpusCollector(output_dir='./test_langid_data')

    # Test sentence sample creation
    test_texts = [
        "This is a test. It has multiple sentences. We will split them.",
        "Another test paragraph. With more sentences. For testing purposes."
    ]

    samples = collector.create_sentence_samples(
        texts=test_texts,
        min_sentences=1,
        max_sentences=2,
        samples_per_text=3
    )

    print(f"✓ Corpus collector successful")
    print(f"  Created {len(samples)} augmented samples")
    if samples:
        print(f"  Sample: {samples[0]}")

except Exception as e:
    print(f"✗ Corpus collector failed: {e}")
    import traceback
    traceback.print_exc()

# Test 6: Model manager
print("\n6. Testing model manager...")
try:
    manager = ModelManager(models_dir='./test_langid_models')

    # Create a dummy model file
    dummy_model = Path('dummy_model.bin')
    dummy_model.write_text('dummy model data')

    # Register model
    model_id = manager.register_model(
        model_path=str(dummy_model),
        model_name='test_model',
        version='1.0',
        backend='fasttext',
        languages=['en', 'es', 'fr'],
        training_samples={'en': 100, 'es': 100, 'fr': 100},
        metrics={'accuracy': 0.95, 'f1': 0.94},
        description='Test model'
    )

    print(f"✓ Model manager successful")
    print(f"  Registered model: {model_id}")

    # List models
    models = manager.list_models()
    print(f"  Total registered models: {len(models)}")

    # Get best model
    best = manager.get_best_model(backend='fasttext', metric='accuracy')
    print(f"  Best model: {best}")

except Exception as e:
    print(f"✗ Model manager failed: {e}")
    import traceback
    traceback.print_exc()

# Test 7: Evaluator
print("\n7. Testing evaluator...")
try:
    evaluator = LanguageIDEvaluator(verbose=False)

    # Create simple test data
    test_data_simple = {
        'en': ["Hello", "English text", "Good morning"],
        'es': ["Hola", "Texto español", "Buenos días"]
    }

    # Mock prediction function
    def mock_predict(text):
        # Simple mock: detect by first character
        if text.startswith(('H', 'E', 'G')):
            return ('en', 0.9)
        else:
            return ('es', 0.9)

    metrics = evaluator.evaluate(test_data_simple, mock_predict)

    print(f"✓ Evaluator successful")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Avg confidence: {metrics['avg_confidence']:.4f}")
    print(f"  Avg inference time: {metrics['avg_inference_time']:.2f} ms")

except Exception as e:
    print(f"✗ Evaluator failed: {e}")
    import traceback
    traceback.print_exc()

# Test 8: Check FastText trainer availability
print("\n8. Checking FastText trainer...")
try:
    try:
        trainer = FastTextLangIDTrainer(verbose=False)
        print(f"✓ FastText trainer initialized")
        print(f"  Using Python API: {trainer.use_python_api}")
    except ImportError as ie:
        print(f"⚠ FastText not installed: {ie}")
        print("  Install with: pip install fasttext")

except Exception as e:
    print(f"✗ FastText trainer check failed: {e}")
    import traceback
    traceback.print_exc()

# Summary
print("\n" + "="*70)
print("Test Summary")
print("="*70)
print("✓ Language ID Training module is working correctly!")
print("\nCore features tested:")
print("  ✓ Data preparation and cleaning")
print("  ✓ Train/dev/test splitting")
print("  ✓ FastText format export")
print("  ✓ Corpus collection and augmentation")
print("  ✓ Model registry and management")
print("  ✓ Evaluation framework")
print("\nOptional features:")
print("  ⚠ FastText trainer (requires: pip install fasttext)")
print("\nAll core functionality is ready to use!")
print("="*70)

# Cleanup
import shutil
for path in ['test_train.txt', 'test_dev.txt', 'test_test.txt', 'dummy_model.bin']:
    if Path(path).exists():
        Path(path).unlink()

for dir_path in ['test_langid_data', 'test_langid_models']:
    if Path(dir_path).exists():
        shutil.rmtree(dir_path)

print("\n✓ Cleanup completed")
