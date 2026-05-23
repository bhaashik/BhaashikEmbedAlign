"""
Adversarial alignment module for bilingual embeddings.

This module implements adversarial training approaches for cross-lingual
embedding alignment, based on methods like MUSE (Multilingual Unsupervised
and Supervised Embeddings).

Key components:
- AdversarialAligner: GAN-style discriminator training for alignment
- ProcrustesRefiner: Iterative orthogonal Procrustes refinement
- CSLSMatcher: Cross-domain Similarity Local Scaling for better retrieval
- Discriminator: Neural network discriminator for adversarial training
"""

from .adversarial_aligner import AdversarialAligner
from .procrustes_refiner import ProcrustesRefiner
from .csls_matcher import CSLSMatcher
from .discriminator import Discriminator

__all__ = [
    'AdversarialAligner',
    'ProcrustesRefiner',
    'CSLSMatcher',
    'Discriminator',
]
