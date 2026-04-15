"""Cross-lingual mapping implementations."""

from typing import Dict, Any, Optional
import numpy as np
from bilingual_embeddings.core.base import BaseMapper


class LinearMapper(BaseMapper):
    """Linear mapping using least squares."""

    def learn_mapping(self,
                      source_embeddings: np.ndarray,
                      target_embeddings: np.ndarray,
                      seed_dict: Optional[Dict[str, str]] = None) -> None:
        """
        Learn linear mapping.

        Args:
            source_embeddings: Source embeddings (n x d)
            target_embeddings: Target embeddings (n x d)
            seed_dict: Not used for unsupervised linear mapping
        """
        # W = (X^T X)^{-1} X^T Y
        self.mapping_matrix = np.linalg.lstsq(
            source_embeddings,
            target_embeddings,
            rcond=None
        )[0]

    def map(self, source_embedding: np.ndarray) -> np.ndarray:
        """Map source embedding to target space."""
        if self.mapping_matrix is None:
            raise ValueError("Mapping not learned yet")

        return source_embedding @ self.mapping_matrix

    def save(self, path: str) -> None:
        """Save mapping matrix."""
        np.save(path, self.mapping_matrix)

    def load(self, path: str) -> None:
        """Load mapping matrix."""
        # np.save appends .npy automatically; accept both forms
        load_path = path if path.endswith('.npy') else path + '.npy'
        self.mapping_matrix = np.load(load_path)


class OrthogonalMapper(BaseMapper):
    """Orthogonal (Procrustes) mapping."""

    def learn_mapping(self,
                      source_embeddings: np.ndarray,
                      target_embeddings: np.ndarray,
                      seed_dict: Optional[Dict[str, str]] = None) -> None:
        """
        Learn orthogonal mapping via Procrustes analysis.

        Args:
            source_embeddings: Source embeddings (n x d)
            target_embeddings: Target embeddings (n x d)
            seed_dict: Not used for unsupervised orthogonal mapping
        """
        # Center the embeddings
        source_mean = source_embeddings.mean(axis=0)
        target_mean = target_embeddings.mean(axis=0)

        source_centered = source_embeddings - source_mean
        target_centered = target_embeddings - target_mean

        # SVD of X^T Y
        U, _, Vt = np.linalg.svd(source_centered.T @ target_centered)

        # Optimal orthogonal matrix
        self.mapping_matrix = U @ Vt

        # Store means for centering
        self.source_mean = source_mean
        self.target_mean = target_mean

    def map(self, source_embedding: np.ndarray) -> np.ndarray:
        """Map source embedding to target space."""
        if self.mapping_matrix is None:
            raise ValueError("Mapping not learned yet")

        # Center, map, and recenter
        centered = source_embedding - self.source_mean
        mapped = centered @ self.mapping_matrix
        return mapped + self.target_mean

    def save(self, path: str) -> None:
        """Save mapping matrix and means."""
        np.savez(
            path,
            mapping_matrix=self.mapping_matrix,
            source_mean=self.source_mean,
            target_mean=self.target_mean
        )

    def load(self, path: str) -> None:
        """Load mapping matrix and means."""
        # np.savez appends .npz automatically; accept both forms
        load_path = path if path.endswith('.npz') else path + '.npz'
        data = np.load(load_path)
        self.mapping_matrix = data['mapping_matrix']
        self.source_mean = data['source_mean']
        self.target_mean = data['target_mean']


class NonLinearMapper(BaseMapper):
    """Non-linear mapping using neural network."""

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize non-linear mapper.

        Args:
            config: Configuration dictionary
        """
        super().__init__(config)
        self.learning_rate = config.get('mapping', {}).get('learn_rate', 0.001)
        self.epochs = config.get('mapping', {}).get('epochs', 100)
        self.hidden_dim = config.get('mapping', {}).get('hidden_dim', 512)

    def learn_mapping(self,
                      source_embeddings: np.ndarray,
                      target_embeddings: np.ndarray,
                      seed_dict: Optional[Dict[str, str]] = None) -> None:
        """
        Learn non-linear mapping with neural network.

        Args:
            source_embeddings: Source embeddings (n x d)
            target_embeddings: Target embeddings (n x d)
            seed_dict: Optional seed dictionary
        """
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
        except ImportError:
            raise ImportError("PyTorch required for non-linear mapping. Install with: pip install torch")

        input_dim = source_embeddings.shape[1]
        output_dim = target_embeddings.shape[1]
        self.input_dim = input_dim
        self.output_dim = output_dim

        # Define neural network
        class MappingNetwork(nn.Module):
            def __init__(self, input_dim, hidden_dim, output_dim):
                super().__init__()
                self.network = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, output_dim)
                )

            def forward(self, x):
                return self.network(x)

        self.model = MappingNetwork(input_dim, self.hidden_dim, output_dim)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss()

        # Convert to tensors
        source_tensor = torch.FloatTensor(source_embeddings)
        target_tensor = torch.FloatTensor(target_embeddings)

        # Training loop
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            outputs = self.model(source_tensor)
            loss = criterion(outputs, target_tensor)
            loss.backward()
            optimizer.step()

        self.model.eval()

    def map(self, source_embedding: np.ndarray) -> np.ndarray:
        """Map source embedding using neural network."""
        if self.model is None:
            raise ValueError("Mapping not learned yet")

        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch required. Install with: pip install torch")

        with torch.no_grad():
            source_tensor = torch.FloatTensor(source_embedding)
            mapped = self.model(source_tensor)
            return mapped.numpy()

    def save(self, path: str) -> None:
        """Save neural network model."""
        try:
            import torch
        except ImportError:
            raise ImportError("PyTorch required. Install with: pip install torch")

        if self.model:
            payload = {
                'state_dict': self.model.state_dict(),
                'input_dim': getattr(self, 'input_dim', None),
                'output_dim': getattr(self, 'output_dim', None),
                'hidden_dim': self.hidden_dim
            }
            torch.save(payload, path)

    def load(self, path: str) -> None:
        """Load neural network model."""
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            raise ImportError("PyTorch required. Install with: pip install torch")

        checkpoint = torch.load(path, map_location='cpu')
        input_dim = checkpoint.get('input_dim')
        output_dim = checkpoint.get('output_dim')
        hidden_dim = checkpoint.get('hidden_dim', self.hidden_dim)

        if input_dim is None or output_dim is None:
            raise ValueError("Saved mapping is missing dimension metadata; cannot load.")

        class MappingNetwork(nn.Module):
            def __init__(self, in_dim, hid_dim, out_dim):
                super().__init__()
                self.network = nn.Sequential(
                    nn.Linear(in_dim, hid_dim),
                    nn.ReLU(),
                    nn.Linear(hid_dim, hid_dim),
                    nn.ReLU(),
                    nn.Linear(hid_dim, out_dim)
                )

            def forward(self, x):
                return self.network(x)

        self.model = MappingNetwork(input_dim, hidden_dim, output_dim)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        self.input_dim = input_dim
        self.output_dim = output_dim
