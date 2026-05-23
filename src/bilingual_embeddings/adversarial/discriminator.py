"""
Discriminator for Adversarial Training

Implements a neural discriminator to distinguish between source and target embeddings
during adversarial alignment training (MUSE-style).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class Discriminator(nn.Module):
    """
    Neural discriminator for adversarial training.

    Distinguishes between source and target language embeddings to help
    learn a language-invariant embedding space.

    Attributes:
        input_dim: Dimension of input embeddings
        hidden_dims: List of hidden layer dimensions
        dropout: Dropout probability
        leaky_relu_slope: Slope for LeakyReLU activation
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[list] = None,
        dropout: float = 0.1,
        leaky_relu_slope: float = 0.2
    ):
        """
        Initialize the discriminator.

        Args:
            input_dim: Dimension of input embeddings
            hidden_dims: List of hidden layer dimensions (default: [2048, 2048])
            dropout: Dropout probability (default: 0.1)
            leaky_relu_slope: Slope for LeakyReLU (default: 0.2)
        """
        super(Discriminator, self).__init__()

        if hidden_dims is None:
            hidden_dims = [2048, 2048]

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.leaky_relu_slope = leaky_relu_slope

        # Build the network layers
        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LeakyReLU(leaky_relu_slope),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        # Output layer (binary classification: source vs target)
        layers.append(nn.Linear(prev_dim, 1))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the discriminator.

        Args:
            x: Input embeddings [batch_size, input_dim]

        Returns:
            Logits for source/target classification [batch_size, 1]
        """
        return self.model(x)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict probabilities for input embeddings.

        Args:
            x: Input embeddings [batch_size, input_dim]

        Returns:
            Probabilities [batch_size, 1]
        """
        logits = self.forward(x)
        return torch.sigmoid(logits)

    def get_loss(
        self,
        src_embeddings: torch.Tensor,
        tgt_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute discriminator loss.

        Args:
            src_embeddings: Source language embeddings [batch_size, input_dim]
            tgt_embeddings: Target language embeddings [batch_size, input_dim]

        Returns:
            Binary cross-entropy loss
        """
        # Labels: 1 for source, 0 for target
        src_preds = self.forward(src_embeddings)
        tgt_preds = self.forward(tgt_embeddings)

        src_labels = torch.ones_like(src_preds)
        tgt_labels = torch.zeros_like(tgt_preds)

        src_loss = F.binary_cross_entropy_with_logits(src_preds, src_labels)
        tgt_loss = F.binary_cross_entropy_with_logits(tgt_preds, tgt_labels)

        return (src_loss + tgt_loss) / 2

    def get_accuracy(
        self,
        src_embeddings: torch.Tensor,
        tgt_embeddings: torch.Tensor
    ) -> float:
        """
        Compute discriminator accuracy.

        Args:
            src_embeddings: Source language embeddings
            tgt_embeddings: Target language embeddings

        Returns:
            Accuracy as a float
        """
        with torch.no_grad():
            src_preds = self.predict(src_embeddings) > 0.5
            tgt_preds = self.predict(tgt_embeddings) <= 0.5

            src_acc = src_preds.float().mean()
            tgt_acc = tgt_preds.float().mean()

            return ((src_acc + tgt_acc) / 2).item()


class MappingNetwork(nn.Module):
    """
    Mapping network to transform source embeddings to target space.

    Can be linear (orthogonal) or non-linear depending on configuration.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: Optional[int] = None,
        orthogonal: bool = True
    ):
        """
        Initialize the mapping network.

        Args:
            input_dim: Input embedding dimension
            output_dim: Output embedding dimension (default: same as input)
            orthogonal: Whether to use orthogonal mapping (default: True)
        """
        super(MappingNetwork, self).__init__()

        if output_dim is None:
            output_dim = input_dim

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.orthogonal = orthogonal

        # Linear mapping
        self.mapping = nn.Linear(input_dim, output_dim, bias=False)

        # Initialize with orthogonal weights if specified
        if orthogonal:
            nn.init.orthogonal_(self.mapping.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map source embeddings to target space.

        Args:
            x: Source embeddings [batch_size, input_dim]

        Returns:
            Mapped embeddings [batch_size, output_dim]
        """
        mapped = self.mapping(x)

        # Apply orthogonalization if required
        if self.orthogonal and self.training:
            W = self.mapping.weight
            # Ensure W remains approximately orthogonal during training
            # This is handled by the Procrustes refinement step
            pass

        return mapped

    def get_adversarial_loss(
        self,
        discriminator: Discriminator,
        src_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute adversarial loss for the mapping network.

        The mapping tries to fool the discriminator by making source
        embeddings look like target embeddings.

        Args:
            discriminator: The discriminator network
            src_embeddings: Source language embeddings

        Returns:
            Adversarial loss
        """
        # Map source embeddings
        mapped_src = self.forward(src_embeddings)

        # Try to fool discriminator (want discriminator to predict 0/target)
        preds = discriminator(mapped_src)
        tgt_labels = torch.zeros_like(preds)

        loss = F.binary_cross_entropy_with_logits(preds, tgt_labels)
        return loss
