"""
Standalone Demo: Language ID Training
Works independently without main package imports
"""

import sys
from pathlib import Path
import importlib.util

# Import modules directly
base_path = Path(__file__).parent / 'bilingual_embeddings' / 'langid' / 'training'

# Load modules
spec = importlib.util.spec_from_file_location("data_prep", base_path / "data_prep.py")
data_prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data_prep)

spec = importlib.util.spec_from_file_location("fasttext_trainer", base_path / "fasttext_trainer.py")
fasttext_trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fasttext_trainer)

spec = importlib.util.spec_from_file_location("evaluator", base_path / "evaluator.py")
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)

# Use the classes
LanguageIDDataPreparer = data_prep.LanguageIDDataPreparer
FastTextLangIDTrainer = fasttext_trainer.FastTextLangIDTrainer
LanguageIDEvaluator = evaluator.LanguageIDEvaluator

print("\n" + "="*70)
print("Language ID Training - Live Demo")
print("="*70)

# Demo 1: Prepare Training Data
print("\n1. Preparing training data...")
preparer = LanguageIDDataPreparer(
    min_length=10,
    max_length=500,
    clean_text=True
)

# Sample data for 3 languages
sample_data = {
    'en': [
        "Hello, how are you?",
        "This is a sample English sentence.",
        "The weather is nice today.",
        "Machine learning is fascinating.",
        "I enjoy reading books.",
        "Technology advances rapidly.",
        "Natural language processing is amazing.",
        "Python is a great programming language.",
        "Data science requires statistical knowledge.",
        "Artificial intelligence transforms industries."
    ] * 50,  # 500 samples
    'es': [
        "Hola, ¿cómo estás?",
        "Esta es una oración de muestra en español.",
        "El clima está agradable hoy.",
        "El aprendizaje automático es fascinante.",
        "Disfruto leyendo libros.",
        "La tecnología avanza rápidamente.",
        "El procesamiento del lenguaje natural es increíble.",
        "Python es un gran lenguaje de programación.",
        "La ciencia de datos requiere conocimientos estadísticos.",
        "La inteligencia artificial transforma industrias."
    ] * 50,
    'fr': [
        "Bonjour, comment allez-vous?",
        "Ceci est un exemple de phrase en français.",
        "Le temps est agréable aujourd'hui.",
        "L'apprentissage automatique est fascinant.",
        "J'aime lire des livres.",
        "La technologie progresse rapidement.",
        "Le traitement du langage naturel est incroyable.",
        "Python est un excellent langage de programmation.",
        "La science des données nécessite des connaissances statistiques.",
        "L'intelligence artificielle transforme les industries."
    ] * 50
}

for lang, texts in sample_data.items():
    count = preparer.add_samples(lang, texts)
    print(f"  Added {count} samples for '{lang}'")

preparer.print_statistics()

# Demo 2: Split Data
print("\n2. Splitting data (80/10/10)...")
train_data, dev_data, test_data = preparer.split_data(
    train_ratio=0.8,
    dev_ratio=0.1,
    test_ratio=0.1
)

print(f"  Train: {sum(len(texts) for texts in train_data.values())} samples")
print(f"  Dev:   {sum(len(texts) for texts in dev_data.values())} samples")
print(f"  Test:  {sum(len(texts) for texts in test_data.values())} samples")

# Demo 3: Save in FastText Format
print("\n3. Saving in FastText format...")
preparer.save_fasttext_format('demo_train.txt', train_data)
preparer.save_fasttext_format('demo_dev.txt', dev_data)
preparer.save_fasttext_format('demo_test.txt', test_data)
print("  ✓ Saved: demo_train.txt, demo_dev.txt, demo_test.txt")

# Demo 4: Train Model
print("\n4. Training FastText language ID model...")
print("  (This may take 30-60 seconds...)")

trainer = FastTextLangIDTrainer(verbose=True)

model_path = trainer.train(
    training_file='demo_train.txt',
    model_output='demo_langid.bin',
    epoch=25,
    lr=0.1,
    dim=100,
    word_ngrams=2,
    verbose=2
)

print(f"  ✓ Model trained: {model_path}")

# Demo 5: Evaluate
print("\n5. Evaluating on test set...")
metrics = trainer.test('demo_test.txt')

print(f"\n  Results:")
print(f"    Precision: {metrics['precision']:.4f}")
print(f"    Recall:    {metrics['recall']:.4f}")
print(f"    F1:        {metrics.get('f1', 0):.4f}")

# Demo 6: Test Predictions
print("\n6. Testing predictions...")
test_texts = [
    ("This is an English sentence.", "en"),
    ("Esta es una frase en español.", "es"),
    ("C'est une phrase en français.", "fr"),
    ("I love programming in Python.", "en"),
    ("El aprendizaje automático es increíble.", "es"),
    ("La technologie est fascinante.", "fr")
]

print(f"\n  {'Text':<45} {'Expected':<10} {'Predicted':<10} {'Confidence':<12}")
print("  " + "-"*80)

correct = 0
for text, expected_lang in test_texts:
    predictions = trainer.predict(text, k=1)
    if predictions:
        pred_lang, confidence = predictions[0]
        is_correct = "✓" if pred_lang == expected_lang else "✗"
        print(f"  {text[:43]:<45} {expected_lang:<10} {pred_lang:<10} {confidence:.4f} {is_correct}")
        if pred_lang == expected_lang:
            correct += 1

accuracy = correct / len(test_texts)
print(f"\n  Accuracy on sample: {accuracy:.1%} ({correct}/{len(test_texts)})")

# Demo 7: Model Info
print("\n7. Model information...")
info = trainer.get_model_info()
print(f"  Languages: {', '.join(info.get('languages', []))}")
print(f"  Dimension: {info.get('dimension', 'N/A')}")

# Demo 8: Quantize Model (Optional)
print("\n8. Quantizing model for deployment...")
try:
    quantized_path = trainer.quantize(
        output_model='demo_langid_quantized.ftz'
    )
    print(f"  ✓ Quantized model: {quantized_path}")

    import os
    original_size = os.path.getsize(model_path) / 1024 / 1024
    quantized_size = os.path.getsize(quantized_path) / 1024 / 1024
    print(f"  Original size: {original_size:.2f} MB")
    print(f"  Quantized size: {quantized_size:.2f} MB")
    print(f"  Reduction: {(1 - quantized_size/original_size)*100:.1f}%")
except Exception as e:
    print(f"  ⚠ Quantization failed: {e}")

# Summary
print("\n" + "="*70)
print("Demo Complete!")
print("="*70)
print("\nWhat you just did:")
print("  ✓ Prepared training data for 3 languages (1,500 samples)")
print("  ✓ Split into train/dev/test sets")
print("  ✓ Trained a FastText language ID model")
print("  ✓ Evaluated model performance")
print("  ✓ Tested predictions on sample texts")
print("  ✓ Quantized model for deployment")
print("\nFiles created:")
print("  - demo_train.txt (training data)")
print("  - demo_dev.txt (development data)")
print("  - demo_test.txt (test data)")
print("  - demo_langid.bin (trained model)")
print("  - demo_langid_quantized.ftz (quantized model)")
print("\nYou can now use 'demo_langid.bin' for language identification!")
print("="*70)

# Cleanup option
print("\nCleanup? (files will be removed)")
print("To keep files, press Ctrl+C. To cleanup, press Enter:")
try:
    input()
    import os
    for f in ['demo_train.txt', 'demo_dev.txt', 'demo_test.txt',
              'demo_langid.bin', 'demo_langid_quantized.ftz']:
        if Path(f).exists():
            os.remove(f)
            print(f"  Removed: {f}")
    print("\n✓ Cleanup complete")
except KeyboardInterrupt:
    print("\n\nFiles kept. Use them for further experimentation!")
