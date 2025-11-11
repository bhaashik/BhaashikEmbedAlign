"""Word alignment and mapping modules."""

from bilingual_embeddings.alignment.aligners import (
    StatisticalAligner,
    NeuralAligner,
    HybridAligner
)
from bilingual_embeddings.alignment.mapping import (
    LinearMapper,
    OrthogonalMapper,
    NonLinearMapper
)

# Adversarial alignment methods (requires PyTorch)
try:
    from bilingual_embeddings.alignment.adversarial import (
        AdversarialAligner,
        ProcrustesRefiner,
        CSLSMatcher,
        Discriminator
    )
    ADVERSARIAL_AVAILABLE = True
except ImportError:
    ADVERSARIAL_AVAILABLE = False
    AdversarialAligner = None
    ProcrustesRefiner = None
    CSLSMatcher = None
    Discriminator = None

__all__ = [
    "StatisticalAligner",
    "NeuralAligner",
    "HybridAligner",
    "LinearMapper",
    "OrthogonalMapper",
    "NonLinearMapper",
    "AdversarialAligner",
    "ProcrustesRefiner",
    "CSLSMatcher",
    "Discriminator",
    "ADVERSARIAL_AVAILABLE"
]
