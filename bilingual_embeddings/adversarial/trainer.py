"""
Adversarial Training for Bilingual Embeddings

Implements the adversarial training loop for learning cross-lingual embeddings
based on the MUSE approach (Conneau et al., 2018).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from .discriminator import Discriminator, MappingNetwork
from .refinement import ProcrustesRefiner, CSLSScorer


class AdversarialTrainer:
    """
    Adversarial training for cross-lingual embedding alignment.

    Implements the MUSE-style adversarial training with:
    1. Adversarial training phase: Discriminator vs Mapping
    2. Procrustes refinement phase: Orthogonal alignment
    3. Optional iterative refinement with induced dictionaries
    """

    def __init__(
        self,
        embedding_dim: int,
        discriminator_hidden_dims: Optional[List[int]] = None,
        discriminator_dropout: float = 0.1,
        learning_rate_discriminator: float = 0.001,
        learning_rate_mapping: float = 0.001,
        orthogonal_mapping: bool = True,
        device: str = 'cpu',
        verbose: bool = True
    ):
        """
        Initialize the adversarial trainer.

        Args:
            embedding_dim: Dimension of embeddings
            discriminator_hidden_dims: Hidden layer dimensions for discriminator
            discriminator_dropout: Dropout for discriminator
            learning_rate_discriminator: Learning rate for discriminator
            learning_rate_mapping: Learning rate for mapping network
            orthogonal_mapping: Whether to use orthogonal mapping
            device: Device to use ('cpu' or 'cuda')
            verbose: Whether to print progress
        """
        self.embedding_dim = embedding_dim
        self.device = device
        self.verbose = verbose
        self.orthogonal_mapping = orthogonal_mapping

        # Initialize networks
        self.discriminator = Discriminator(
            input_dim=embedding_dim,
            hidden_dims=discriminator_hidden_dims,
            dropout=discriminator_dropout
        ).to(device)

        self.mapping = MappingNetwork(
            input_dim=embedding_dim,
            output_dim=embedding_dim,
            orthogonal=orthogonal_mapping
        ).to(device)

        # Initialize optimizers
        self.disc_optimizer = optim.Adam(
            self.discriminator.parameters(),
            lr=learning_rate_discriminator,
            betas=(0.5, 0.999)
        )

        self.map_optimizer = optim.Adam(
            self.mapping.parameters(),
            lr=learning_rate_mapping,
            betas=(0.5, 0.999)
        )

        # Refinement tools
        self.procrustes_refiner = ProcrustesRefiner(verbose=verbose)
        self.csls_scorer = CSLSScorer(k=10)

    def train_step(
        self,
        src_batch: torch.Tensor,
        tgt_batch: torch.Tensor,
        n_disc_steps: int = 5
    ) -> Dict[str, float]:
        """
        Perform one training step.

        Args:
            src_batch: Source embeddings batch
            tgt_batch: Target embeddings batch
            n_disc_steps: Number of discriminator steps per mapping step

        Returns:
            Dictionary of losses
        """
        losses = {}

        # Train discriminator for n_disc_steps
        for _ in range(n_disc_steps):
            self.disc_optimizer.zero_grad()

            # Map source embeddings
            with torch.no_grad():
                mapped_src = self.mapping(src_batch)

            # Discriminator loss
            disc_loss = self.discriminator.get_loss(mapped_src, tgt_batch)
            disc_loss.backward()
            self.disc_optimizer.step()

        losses['discriminator'] = disc_loss.item()

        # Train mapping network (generator)
        self.map_optimizer.zero_grad()

        mapped_src = self.mapping(src_batch)
        map_loss = self.mapping.get_adversarial_loss(self.discriminator, src_batch)
        map_loss.backward()
        self.map_optimizer.step()

        losses['mapping'] = map_loss.item()

        # Compute discriminator accuracy
        with torch.no_grad():
            mapped_src = self.mapping(src_batch)
            disc_acc = self.discriminator.get_accuracy(mapped_src, tgt_batch)
            losses['discriminator_accuracy'] = disc_acc

        return losses

    def train_adversarial(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        epochs: int = 10,
        batch_size: int = 32,
        n_disc_steps: int = 5,
        sample_size: int = 10000
    ) -> Dict[str, List[float]]:
        """
        Train the adversarial alignment.

        Args:
            src_embeddings: Source embeddings [vocab_size, dim]
            tgt_embeddings: Target embeddings [vocab_size, dim]
            epochs: Number of training epochs
            batch_size: Batch size
            n_disc_steps: Discriminator steps per mapping step
            sample_size: Number of embeddings to sample per epoch

        Returns:
            Training history
        """
        history = {
            'discriminator': [],
            'mapping': [],
            'discriminator_accuracy': []
        }

        # Normalize embeddings
        src_norm = src_embeddings / (np.linalg.norm(src_embeddings, axis=1, keepdims=True) + 1e-8)
        tgt_norm = tgt_embeddings / (np.linalg.norm(tgt_embeddings, axis=1, keepdims=True) + 1e-8)

        for epoch in range(epochs):
            if self.verbose:
                print(f"\nEpoch {epoch + 1}/{epochs}")

            # Sample embeddings for this epoch
            src_indices = np.random.choice(len(src_norm), size=min(sample_size, len(src_norm)), replace=False)
            tgt_indices = np.random.choice(len(tgt_norm), size=min(sample_size, len(tgt_norm)), replace=False)

            src_sample = src_norm[src_indices]
            tgt_sample = tgt_norm[tgt_indices]

            # Create batches
            n_batches = min(len(src_sample), len(tgt_sample)) // batch_size
            epoch_losses = {'discriminator': [], 'mapping': [], 'discriminator_accuracy': []}

            iterator = range(n_batches)
            if self.verbose:
                iterator = tqdm(iterator, desc="Training")

            for i in iterator:
                src_batch = torch.FloatTensor(
                    src_sample[i * batch_size:(i + 1) * batch_size]
                ).to(self.device)

                tgt_batch = torch.FloatTensor(
                    tgt_sample[i * batch_size:(i + 1) * batch_size]
                ).to(self.device)

                losses = self.train_step(src_batch, tgt_batch, n_disc_steps)

                for key, value in losses.items():
                    epoch_losses[key].append(value)

            # Record epoch averages
            for key in epoch_losses:
                avg_loss = np.mean(epoch_losses[key])
                history[key].append(avg_loss)

                if self.verbose:
                    print(f"{key}: {avg_loss:.4f}")

        return history

    def refine_with_procrustes(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        seed_dict: Dict[int, int],
        iterations: int = 5
    ) -> Tuple[np.ndarray, Dict[int, int]]:
        """
        Refine alignment using Procrustes analysis.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            seed_dict: Initial seed dictionary
            iterations: Number of refinement iterations

        Returns:
            Tuple of (mapping matrix, refined dictionary)
        """
        if self.verbose:
            print(f"\n{'='*50}")
            print("Procrustes Refinement")
            print(f"{'='*50}")

        mapping_matrix, refined_dict = self.procrustes_refiner.iterative_refinement(
            src_embeddings,
            tgt_embeddings,
            seed_dict,
            iterations=iterations
        )

        # Update the mapping network with the Procrustes solution
        with torch.no_grad():
            self.mapping.mapping.weight.copy_(
                torch.FloatTensor(mapping_matrix.T).to(self.device)
            )

        return mapping_matrix, refined_dict

    def train(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        seed_dict: Dict[int, int],
        adversarial_epochs: int = 10,
        procrustes_iterations: int = 5,
        batch_size: int = 32,
        n_disc_steps: int = 5
    ) -> Dict:
        """
        Full training pipeline: adversarial + Procrustes refinement.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            seed_dict: Seed dictionary for refinement
            adversarial_epochs: Number of adversarial training epochs
            procrustes_iterations: Number of Procrustes refinement iterations
            batch_size: Batch size for adversarial training
            n_disc_steps: Discriminator steps per mapping step

        Returns:
            Training results dictionary
        """
        results = {}

        # Phase 1: Adversarial training
        if self.verbose:
            print(f"\n{'='*50}")
            print("Phase 1: Adversarial Training")
            print(f"{'='*50}")

        adv_history = self.train_adversarial(
            src_embeddings,
            tgt_embeddings,
            epochs=adversarial_epochs,
            batch_size=batch_size,
            n_disc_steps=n_disc_steps
        )
        results['adversarial_history'] = adv_history

        # Phase 2: Procrustes refinement
        if self.verbose:
            print(f"\n{'='*50}")
            print("Phase 2: Procrustes Refinement")
            print(f"{'='*50}")

        mapping_matrix, refined_dict = self.refine_with_procrustes(
            src_embeddings,
            tgt_embeddings,
            seed_dict,
            iterations=procrustes_iterations
        )
        results['mapping_matrix'] = mapping_matrix
        results['refined_dict'] = refined_dict

        return results

    def align_embeddings(self, src_embeddings: np.ndarray) -> np.ndarray:
        """
        Align source embeddings to target space using the learned mapping.

        Args:
            src_embeddings: Source embeddings to align

        Returns:
            Aligned embeddings
        """
        self.mapping.eval()
        with torch.no_grad():
            src_tensor = torch.FloatTensor(src_embeddings).to(self.device)
            aligned = self.mapping(src_tensor).cpu().numpy()
        return aligned

    def evaluate(
        self,
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        test_dict: Dict[int, int],
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Evaluate alignment quality using a test dictionary.

        Args:
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            test_dict: Test dictionary {src_idx: tgt_idx}
            k_values: K values for P@k evaluation

        Returns:
            Evaluation metrics
        """
        # Align source embeddings
        src_aligned = self.align_embeddings(src_embeddings)

        # Compute accuracy for different k values
        results = {}
        for k in k_values:
            acc = self.csls_scorer.compute_accuracy(
                src_aligned,
                tgt_embeddings,
                test_dict,
                k=k
            )
            results[f'P@{k}'] = acc

            if self.verbose:
                print(f"P@{k}: {acc:.4f}")

        return results

    def save(self, path: str):
        """Save the trained models."""
        torch.save({
            'discriminator': self.discriminator.state_dict(),
            'mapping': self.mapping.state_dict(),
            'procrustes_matrix': self.procrustes_refiner.mapping_matrix
        }, path)

    def load(self, path: str):
        """Load trained models."""
        checkpoint = torch.load(path, map_location=self.device)
        self.discriminator.load_state_dict(checkpoint['discriminator'])
        self.mapping.load_state_dict(checkpoint['mapping'])
        if 'procrustes_matrix' in checkpoint:
            self.procrustes_refiner.mapping_matrix = checkpoint['procrustes_matrix']
