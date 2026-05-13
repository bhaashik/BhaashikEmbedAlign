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
from bilingual_embeddings.alignment.concentration_loss import concentration_loss
from bilingual_embeddings.alignment.supervision import lexical_alignment_loss
from bilingual_embeddings.alignment.null_align import (
    reduce_null_alignments,
    reduce_null_alignments_file,
    pharaoh_to_a3_sentence,
    BHAASHIK_ALIGN_AVAILABLE,
    GIZAPPA3FinalFile,
    GIZAPPUtils,
)

try:
    from bilingual_embeddings.alignment.dedicated_layer import (
        AlignmentLayer,
        TransformerWordAligner,
    )
    from bilingual_embeddings.alignment.alignment_trainer import (
        AlignmentTrainer,
        AlignmentTrainerConfig,
    )
    DEDICATED_ALIGNMENT_AVAILABLE = True
except ImportError:
    AlignmentLayer = None
    TransformerWordAligner = None
    AlignmentTrainer = None
    AlignmentTrainerConfig = None
    DEDICATED_ALIGNMENT_AVAILABLE = False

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
    "concentration_loss",
    "lexical_alignment_loss",
    "AlignmentLayer",
    "TransformerWordAligner",
    "AlignmentTrainer",
    "AlignmentTrainerConfig",
    "DEDICATED_ALIGNMENT_AVAILABLE",
    "AdversarialAligner",
    "ProcrustesRefiner",
    "CSLSMatcher",
    "Discriminator",
    "ADVERSARIAL_AVAILABLE",
    "reduce_null_alignments",
    "reduce_null_alignments_file",
    "pharaoh_to_a3_sentence",
    "BHAASHIK_ALIGN_AVAILABLE",
    "GIZAPPA3FinalFile",
    "GIZAPPUtils",
]
