"""
Language Identification Training Module

This module provides tools for training and fine-tuning language identification models
with custom data. Supports:
- Training FastText language ID models from scratch
- Fine-tuning existing models with additional data
- Adding support for new languages
- Improving accuracy for specific languages or domains
- Model evaluation and benchmarking
"""

from .data_prep import LanguageIDDataPreparer, CorpusCollector
from .fasttext_trainer import FastTextLangIDTrainer
from .evaluator import LanguageIDEvaluator, BenchmarkSuite
from .model_manager import ModelManager

__all__ = [
    'LanguageIDDataPreparer',
    'CorpusCollector',
    'FastTextLangIDTrainer',
    'LanguageIDEvaluator',
    'BenchmarkSuite',
    'ModelManager'
]
