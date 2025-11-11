"""
Adversarial alignment for cross-lingual embeddings.

Based on MUSE (Multilingual Unsupervised and Supervised Embeddings) approach
from Facebook Research. Uses a GAN-style discriminator to learn alignment
between source and target embeddings in an unsupervised manner.

Reference:
Conneau et al. (2018) "Word Translation Without Parallel Data"
https://arxiv.org/abs/1710.04087
"""

import numpy as np
from typing import Optional, Dict, Tuple, Callable
import logging
import time
from collections import OrderedDict

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .discriminator import Discriminator, DiscriminatorTrainer
from .procrustes_refiner import ProcrustesRefiner
from .csls_matcher import CSLSMatcher

logger = logging.getLogger(__name__)


class AdversarialAligner:
    """
    Adversarial alignment for bilingual embeddings.

    Uses a discriminator network to distinguish between source and target
    embeddings, while simultaneously training a mapping to make mapped source
    embeddings indistinguishable from target embeddings.

    Training procedure:
    1. Adversarial training: Alternately train discriminator and mapping
    2. Procrustes refinement: Iteratively refine alignment using orthogonal mapping

    Args:
        emb_dim: Embedding dimension
        n_epochs: Number of adversarial training epochs (default: 5)
        epoch_size: Number of batches per epoch (default: 1000000)
        batch_size: Batch size (default: 32)
        dis_steps: Discriminator training steps per iteration (default: 5)
        map_optimizer: Mapping optimizer config (default: "sgd,lr=0.1")
        dis_optimizer: Discriminator optimizer config (default: "sgd,lr=0.1")
        lr_decay: Learning rate decay per epoch (default: 0.98)
        min_lr: Minimum learning rate (default: 1e-6)
        lr_shrink: Learning rate shrink factor if validation decreases (default: 0.5)
        dis_layers: Number of discriminator layers (default: 2)
        dis_hidden_dim: Discriminator hidden dimension (default: 2048)
        dis_dropout: Discriminator dropout (default: 0.0)
        dis_input_dropout: Discriminator input dropout (default: 0.1)
        dis_smooth: Label smoothing factor (default: 0.1)
        dis_clip_weights: Clip discriminator weights (0 to disable)
        dis_lambda: Discriminator loss coefficient (default: 1.0)
        dis_most_frequent: Use only k most frequent words for discrimination (0 = all)
        map_beta: Orthogonalization coefficient (default: 0.001)
        map_id_init: Initialize mapping as identity (default: True)
        n_refinement: Number of Procrustes refinement iterations (default: 5)
        dico_method: Dictionary generation method (default: 'csls_knn_10')
        dico_build: Dictionary build strategy (default: 'S2T')
        dico_threshold: Dictionary confidence threshold (default: 0.0)
        dico_max_rank: Maximum word rank for dictionary (default: 15000)
        device: Device to use ('cpu' or 'cuda')
        verbose: Verbosity level (0: warning, 1: info, 2: debug)
    """

    def __init__(
        self,
        emb_dim: int,
        n_epochs: int = 5,
        epoch_size: int = 1000000,
        batch_size: int = 32,
        dis_steps: int = 5,
        map_optimizer: str = "sgd,lr=0.1",
        dis_optimizer: str = "sgd,lr=0.1",
        lr_decay: float = 0.98,
        min_lr: float = 1e-6,
        lr_shrink: float = 0.5,
        dis_layers: int = 2,
        dis_hidden_dim: int = 2048,
        dis_dropout: float = 0.0,
        dis_input_dropout: float = 0.1,
        dis_smooth: float = 0.1,
        dis_clip_weights: float = 0.0,
        dis_lambda: float = 1.0,
        dis_most_frequent: int = 75000,
        map_beta: float = 0.001,
        map_id_init: bool = True,
        n_refinement: int = 5,
        dico_method: str = 'csls_knn_10',
        dico_build: str = 'S2T',
        dico_threshold: float = 0.0,
        dico_max_rank: int = 15000,
        device: str = 'cpu',
        verbose: int = 2
    ):
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for adversarial training. "
                            "Install with: pip install torch")

        self.emb_dim = emb_dim
        self.n_epochs = n_epochs
        self.epoch_size = epoch_size
        self.batch_size = batch_size
        self.dis_steps = dis_steps
        self.lr_decay = lr_decay
        self.min_lr = min_lr
        self.lr_shrink = lr_shrink
        self.dis_lambda = dis_lambda
        self.dis_most_frequent = dis_most_frequent
        self.map_beta = map_beta
        self.device = device
        self.verbose = verbose

        # Setup logging
        if verbose >= 2:
            logger.setLevel(logging.DEBUG)
        elif verbose >= 1:
            logger.setLevel(logging.INFO)
        else:
            logger.setLevel(logging.WARNING)

        # Build discriminator
        hidden_dims = [dis_hidden_dim] * dis_layers
        self.discriminator = Discriminator(
            input_dim=emb_dim,
            hidden_dims=hidden_dims,
            dropout=dis_dropout,
            input_dropout=dis_input_dropout,
            smooth=dis_smooth
        ).to(device)

        # Build discriminator trainer
        dis_lr = self._parse_optimizer_config(dis_optimizer)
        self.dis_trainer = DiscriminatorTrainer(
            discriminator=self.discriminator,
            learning_rate=dis_lr,
            optimizer_type='sgd',
            clip_weights=dis_clip_weights,
            device=device
        )

        # Initialize mapping matrix
        if map_id_init:
            self.mapping = torch.eye(emb_dim, dtype=torch.float, device=device)
        else:
            self.mapping = torch.randn(emb_dim, emb_dim, dtype=torch.float, device=device)
            self.mapping = self._orthogonalize(self.mapping)

        self.mapping.requires_grad = True

        # Setup mapping optimizer
        map_lr = self._parse_optimizer_config(map_optimizer)
        self.map_optimizer = torch.optim.SGD([self.mapping], lr=map_lr)

        # Setup refinement
        self.refiner = ProcrustesRefiner(
            n_refinement=n_refinement,
            dico_method=dico_method,
            dico_build=dico_build,
            dico_threshold=dico_threshold,
            dico_max_rank=dico_max_rank,
            verbose=verbose >= 1
        )

        # Setup CSLS matcher
        self.csls_matcher = CSLSMatcher(k=10, verbose=verbose >= 1)

        # Training state
        self.best_mapping = None
        self.best_score = -1e9

    def _parse_optimizer_config(self, config: str) -> float:
        """Parse optimizer config string to extract learning rate."""
        # Format: "sgd,lr=0.1"
        parts = config.split(',')
        for part in parts:
            if part.startswith('lr='):
                return float(part.split('=')[1])
        return 0.1  # default

    def _orthogonalize(self, W: torch.Tensor) -> torch.Tensor:
        """Orthogonalize matrix using SVD."""
        U, _, V = torch.svd(W)
        return torch.mm(U, V.t())

    def train(
        self,
        src_emb: np.ndarray,
        tgt_emb: np.ndarray,
        src_words: list,
        tgt_words: list,
        evaluator: Optional[Callable] = None,
        validation_metric: str = 'csls_accuracy'
    ) -> Tuple[np.ndarray, Dict[str, str]]:
        """
        Train adversarial alignment.

        Args:
            src_emb: Source embeddings [vocab_size, emb_dim]
            tgt_emb: Target embeddings [vocab_size, emb_dim]
            src_words: Source vocabulary
            tgt_words: Target vocabulary
            evaluator: Optional evaluation function
            validation_metric: Metric name for best model selection

        Returns:
            Tuple of (mapping_matrix, dictionary)
        """
        logger.info('Starting adversarial training...')

        # Normalize embeddings
        src_emb = self._normalize(src_emb)
        tgt_emb = self._normalize(tgt_emb)

        # Convert to tensors
        src_tensor = torch.FloatTensor(src_emb).to(self.device)
        tgt_tensor = torch.FloatTensor(tgt_emb).to(self.device)

        # Limit to most frequent words for discrimination if specified
        if self.dis_most_frequent > 0:
            n_dis = min(self.dis_most_frequent, len(src_emb))
            src_dis = src_tensor[:n_dis]
            tgt_dis = tgt_tensor[:n_dis]
        else:
            src_dis = src_tensor
            tgt_dis = tgt_tensor

        # Adversarial training loop
        for n_epoch in range(self.n_epochs):
            logger.info(f'Epoch {n_epoch + 1}/{self.n_epochs}')
            tic = time.time()
            n_words_proc = 0
            stats = {'DIS_COSTS': []}

            for n_iter in range(0, self.epoch_size, self.batch_size):
                # Sample batches
                src_batch, tgt_batch = self._sample_batches(
                    src_dis, tgt_dis, self.batch_size
                )

                # Discriminator training
                for _ in range(self.dis_steps):
                    # Map source embeddings
                    src_mapped = torch.mm(src_batch, self.mapping)

                    # Train discriminator
                    dis_loss = self.dis_trainer.train_step(
                        src_mapped.detach().cpu().numpy(),
                        tgt_batch.cpu().numpy()
                    )
                    stats['DIS_COSTS'].append(dis_loss)

                # Mapping training (fool discriminator)
                map_loss = self._mapping_step(src_batch, tgt_batch)
                n_words_proc += self.batch_size

                # Log stats
                if n_iter % 500 == 0 and n_iter > 0:
                    avg_dis_loss = np.mean(stats['DIS_COSTS'])
                    samples_per_sec = int(n_words_proc / (time.time() - tic))
                    logger.info(
                        f'  {n_iter:06d} - DIS_LOSS: {avg_dis_loss:.4f} - '
                        f'{samples_per_sec} samples/s'
                    )

                    # Reset stats
                    tic = time.time()
                    n_words_proc = 0
                    stats['DIS_COSTS'] = []

            # Evaluation
            to_log = OrderedDict({'n_epoch': n_epoch})
            if evaluator is not None:
                mapping_np = self.mapping.detach().cpu().numpy()
                metrics = evaluator(src_emb, tgt_emb, mapping_np)
                to_log.update(metrics)
                logger.info(f'Metrics: {metrics}')

                # Save best model
                if validation_metric in metrics:
                    score = metrics[validation_metric]
                    if score > self.best_score:
                        self.best_score = score
                        self.best_mapping = self.mapping.clone()
                        logger.info(f'New best {validation_metric}: {score:.4f}')

            # Update learning rate
            self._update_lr(to_log, validation_metric)

            # Check for early stopping
            current_lr = self.map_optimizer.param_groups[0]['lr']
            if current_lr < self.min_lr:
                logger.info('Learning rate < min_lr. Stopping adversarial training.')
                break

        # Load best mapping
        if self.best_mapping is not None:
            self.mapping = self.best_mapping

        # Procrustes refinement
        logger.info('Starting Procrustes refinement...')
        mapping_np = self.mapping.detach().cpu().numpy()

        final_mapping, dictionary, _ = self.refiner.refine(
            src_emb=src_emb,
            tgt_emb=tgt_emb,
            src_words=src_words,
            tgt_words=tgt_words,
            initial_dictionary=None,
            csls_scorer=self.csls_matcher,
            evaluator=evaluator
        )

        if final_mapping is not None:
            mapping_np = final_mapping

        logger.info('Training complete!')

        return mapping_np, dictionary

    def _sample_batches(
        self,
        src_tensor: torch.Tensor,
        tgt_tensor: torch.Tensor,
        batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample random batches from source and target embeddings."""
        n_src = src_tensor.size(0)
        n_tgt = tgt_tensor.size(0)

        src_indices = torch.randint(0, n_src, (batch_size,))
        tgt_indices = torch.randint(0, n_tgt, (batch_size,))

        return src_tensor[src_indices], tgt_tensor[tgt_indices]

    def _mapping_step(
        self,
        src_batch: torch.Tensor,
        tgt_batch: torch.Tensor
    ) -> float:
        """
        Perform one mapping optimization step.

        The mapping tries to fool the discriminator by making mapped source
        embeddings look like target embeddings.
        """
        self.map_optimizer.zero_grad()

        # Map source embeddings
        src_mapped = torch.mm(src_batch, self.mapping)

        # Get discriminator predictions (should predict "target" = 0)
        dis_pred = self.discriminator(src_mapped)

        # Loss: want discriminator to predict 0 (target)
        target_labels = torch.zeros(src_batch.size(0), 1).to(self.device)
        map_loss = self.dis_lambda * nn.BCELoss()(dis_pred, target_labels)

        # Add orthogonality constraint
        if self.map_beta > 0:
            W = self.mapping
            orth_loss = self.map_beta * torch.norm(
                torch.mm(W.t(), W) - torch.eye(self.emb_dim).to(self.device)
            )
            map_loss = map_loss + orth_loss

        # Backward pass
        map_loss.backward()
        self.map_optimizer.step()

        # Orthogonalize mapping
        with torch.no_grad():
            self.mapping.data = self._orthogonalize(self.mapping.data)

        return map_loss.item()

    def _update_lr(self, metrics: dict, validation_metric: str):
        """Update learning rate based on validation metric."""
        if validation_metric in metrics:
            score = metrics[validation_metric]

            # Decay learning rate
            for param_group in self.map_optimizer.param_groups:
                old_lr = param_group['lr']
                new_lr = max(old_lr * self.lr_decay, self.min_lr)

                # Shrink if validation decreased
                if hasattr(self, 'prev_score') and score < self.prev_score:
                    new_lr = max(old_lr * self.lr_shrink, self.min_lr)
                    logger.info(f'Validation decreased. Shrinking LR: {old_lr:.6f} -> {new_lr:.6f}')

                param_group['lr'] = new_lr

            self.prev_score = score
        else:
            # Just apply decay
            for param_group in self.map_optimizer.param_groups:
                param_group['lr'] = max(
                    param_group['lr'] * self.lr_decay,
                    self.min_lr
                )

    def _normalize(self, embeddings: np.ndarray) -> np.ndarray:
        """Normalize embeddings to unit length."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-8)
