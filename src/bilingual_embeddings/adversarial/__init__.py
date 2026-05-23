"""
Adversarial Alignment Module

This module provides adversarial training-based alignment for bilingual embeddings,
based on Facebook's MUSE approach. It includes:
- Discriminator-based adversarial training
- Procrustes refinement
- CSLS (Cross-domain Similarity Local Scaling)
- Word sense disambiguation
"""

from .discriminator import Discriminator
from .trainer import AdversarialTrainer
from .refinement import ProcrustesRefiner, CSLSScorer
from .wsd import WordSenseDisambiguator

__all__ = [
    'Discriminator',
    'AdversarialTrainer',
    'ProcrustesRefiner',
    'CSLSScorer',
    'WordSenseDisambiguator'
]
