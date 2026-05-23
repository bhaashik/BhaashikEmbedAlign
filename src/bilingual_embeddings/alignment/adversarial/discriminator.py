"""
Neural network discriminator for adversarial training.

Based on the discriminator architecture used in MUSE (Facebook Research).
"""

import numpy as np
from typing import Optional, List

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class Discriminator(nn.Module if TORCH_AVAILABLE else object):
    """
    Discriminator network for adversarial training.

    The discriminator tries to distinguish between source and target embeddings,
    while the mapping network tries to fool the discriminator by making the
    mapped source embeddings indistinguishable from target embeddings.

    Args:
        input_dim: Dimension of input embeddings
        hidden_dims: List of hidden layer dimensions (default: [2048, 2048])
        dropout: Dropout rate (default: 0.0)
        input_dropout: Input dropout rate (default: 0.1)
        activation: Activation function ('relu', 'leaky_relu', 'tanh')
        smooth: Label smoothing factor (default: 0.1)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.0,
        input_dropout: float = 0.1,
        activation: str = 'leaky_relu',
        smooth: float = 0.1
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for adversarial training. "
                            "Install with: pip install torch")

        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [2048, 2048]
        self.dropout = dropout
        self.input_dropout = input_dropout
        self.smooth = smooth

        # Build layers
        layers = []

        # Input dropout
        if input_dropout > 0:
            layers.append(nn.Dropout(p=input_dropout))

        # Hidden layers
        prev_dim = input_dim
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))

            # Activation
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'leaky_relu':
                layers.append(nn.LeakyReLU(0.2))
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            else:
                raise ValueError(f"Unknown activation: {activation}")

            # Dropout
            if dropout > 0:
                layers.append(nn.Dropout(p=dropout))

            prev_dim = hidden_dim

        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        """
        Forward pass through the discriminator.

        Args:
            x: Input embeddings tensor [batch_size, input_dim]

        Returns:
            Probabilities [batch_size, 1] (1 = source, 0 = target)
        """
        return self.model(x)

    def get_loss(self, predictions, labels):
        """
        Compute discriminator loss with optional label smoothing.

        Args:
            predictions: Discriminator output probabilities
            labels: True labels (1 for source, 0 for target)

        Returns:
            Binary cross-entropy loss
        """
        # Apply label smoothing
        if self.smooth > 0:
            labels = labels * (1 - self.smooth) + (1 - labels) * self.smooth

        criterion = nn.BCELoss()
        return criterion(predictions, labels)


class DiscriminatorTrainer:
    """
    Helper class for training the discriminator.

    Args:
        discriminator: Discriminator model
        learning_rate: Learning rate for optimizer
        optimizer_type: Type of optimizer ('sgd', 'adam')
        clip_weights: Clip discriminator weights to [-clip, clip] (0 to disable)
        device: Device to use ('cpu', 'cuda')
    """

    def __init__(
        self,
        discriminator: 'Discriminator',
        learning_rate: float = 0.1,
        optimizer_type: str = 'sgd',
        clip_weights: float = 0.0,
        device: str = 'cpu'
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for adversarial training.")

        self.discriminator = discriminator
        self.clip_weights = clip_weights
        self.device = device

        # Setup optimizer
        if optimizer_type == 'sgd':
            self.optimizer = torch.optim.SGD(
                discriminator.parameters(),
                lr=learning_rate
            )
        elif optimizer_type == 'adam':
            self.optimizer = torch.optim.Adam(
                discriminator.parameters(),
                lr=learning_rate
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")

    def train_step(
        self,
        source_emb: np.ndarray,
        target_emb: np.ndarray
    ) -> float:
        """
        Perform one training step on the discriminator.

        Args:
            source_emb: Source embeddings [batch_size, emb_dim]
            target_emb: Target embeddings [batch_size, emb_dim]

        Returns:
            Discriminator loss value
        """
        self.discriminator.train()
        self.optimizer.zero_grad()

        # Convert to tensors
        source_tensor = torch.FloatTensor(source_emb).to(self.device)
        target_tensor = torch.FloatTensor(target_emb).to(self.device)

        # Forward pass
        source_pred = self.discriminator(source_tensor)
        target_pred = self.discriminator(target_tensor)

        # Labels: 1 for source, 0 for target
        source_labels = torch.ones(source_tensor.size(0), 1).to(self.device)
        target_labels = torch.zeros(target_tensor.size(0), 1).to(self.device)

        # Compute loss
        loss_source = self.discriminator.get_loss(source_pred, source_labels)
        loss_target = self.discriminator.get_loss(target_pred, target_labels)
        loss = loss_source + loss_target

        # Backward pass
        loss.backward()
        self.optimizer.step()

        # Clip weights if specified
        if self.clip_weights > 0:
            for param in self.discriminator.parameters():
                param.data.clamp_(-self.clip_weights, self.clip_weights)

        return loss.item()

    def get_predictions(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Get discriminator predictions for embeddings.

        Args:
            embeddings: Embeddings to classify

        Returns:
            Predictions [num_samples, 1]
        """
        self.discriminator.eval()

        with torch.no_grad():
            tensor = torch.FloatTensor(embeddings).to(self.device)
            predictions = self.discriminator(tensor)
            return predictions.cpu().numpy()
