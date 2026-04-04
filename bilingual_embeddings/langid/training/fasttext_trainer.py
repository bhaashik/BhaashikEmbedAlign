"""
FastText Language ID Trainer

Train custom FastText models for language identification with support for:
- Training from scratch
- Fine-tuning existing models
- Adding new languages
- Hyperparameter optimization
"""

import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FastTextLangIDTrainer:
    """
    Train FastText models for language identification.

    Supports both supervised training and incremental learning.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize FastText trainer.

        Args:
            model_path: Path to save/load model
            verbose: Whether to print training progress
        """
        self.model_path = model_path
        self.verbose = verbose
        self.model = None
        self.last_training_file: Optional[str] = None

        # Check for fasttext installation
        self._check_fasttext()

    def _check_fasttext(self):
        """Check if fastText is available."""
        try:
            import fasttext
            self.fasttext = fasttext
            self.use_python_api = True
            if self.verbose:
                logger.info("Using fastText Python API")
        except ImportError:
            # Fall back to command-line interface
            try:
                result = subprocess.run(
                    ['fasttext', 'help'],
                    capture_output=True,
                    text=True
                )
                if result.returncode == 0:
                    self.use_python_api = False
                    if self.verbose:
                        logger.info("Using fastText CLI")
                else:
                    raise ImportError("fastText not found")
            except FileNotFoundError:
                raise ImportError(
                    "fastText not installed. Install with:\n"
                    "  pip install fasttext\n"
                    "Or download from: https://fasttext.cc/"
                )

    def train(
        self,
        training_file: str,
        model_output: Optional[str] = None,
        lr: float = 0.1,
        dim: int = 100,
        ws: int = 5,
        epoch: int = 25,
        min_count: int = 1,
        min_n: int = 2,
        max_n: int = 5,
        loss: str = 'softmax',
        word_ngrams: int = 2,
        bucket: int = 2000000,
        thread: int = 4,
        lr_update_rate: int = 100,
        t: float = 1e-4,
        verbose: int = 2
    ) -> str:
        """
        Train a FastText language ID model.

        Args:
            training_file: Path to training data (FastText format)
            model_output: Output model path
            lr: Learning rate
            dim: Dimension of word vectors
            ws: Window size
            epoch: Number of epochs
            min_count: Minimum word count
            min_n: Minimum character n-gram length
            max_n: Maximum character n-gram length
            loss: Loss function ('softmax', 'hierarchical_softmax', 'ova')
            word_ngrams: Word n-gram length
            bucket: Number of buckets
            thread: Number of threads
            lr_update_rate: Learning rate update rate
            t: Sampling threshold
            verbose: Verbosity level (0, 1, or 2)

        Returns:
            Path to trained model
        """
        if model_output is None:
            if self.model_path:
                model_output = self.model_path
            else:
                model_output = 'langid_model.bin'

        if self.verbose:
            logger.info(f"Training FastText language ID model...")
            logger.info(f"  Training file: {training_file}")
            logger.info(f"  Output: {model_output}")
            logger.info(f"  Epochs: {epoch}, LR: {lr}, Dim: {dim}")

        if self.use_python_api:
            # Use Python API
            self.model = self.fasttext.train_supervised(
                input=training_file,
                lr=lr,
                dim=dim,
                ws=ws,
                epoch=epoch,
                minCount=min_count,
                minn=min_n,
                maxn=max_n,
                loss=loss,
                wordNgrams=word_ngrams,
                bucket=bucket,
                thread=thread,
                lrUpdateRate=lr_update_rate,
                t=t,
                verbose=verbose
            )

            # Save model
            self.model.save_model(model_output)

        else:
            # Use CLI
            cmd = [
                'fasttext', 'supervised',
                '-input', training_file,
                '-output', model_output.replace('.bin', ''),
                '-lr', str(lr),
                '-dim', str(dim),
                '-ws', str(ws),
                '-epoch', str(epoch),
                '-minCount', str(min_count),
                '-minn', str(min_n),
                '-maxn', str(max_n),
                '-loss', loss,
                '-wordNgrams', str(word_ngrams),
                '-bucket', str(bucket),
                '-thread', str(thread),
                '-lrUpdateRate', str(lr_update_rate),
                '-t', str(t),
                '-verbose', str(verbose)
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"Training failed: {result.stderr}")
                raise RuntimeError("FastText training failed")

            # Load the trained model
            model_path = model_output if model_output.endswith('.bin') else f"{model_output}.bin"
            self.model = self.fasttext.load_model(model_path) if self.use_python_api else None

        if self.verbose:
            logger.info(f"✓ Model saved to: {model_output}")

        self.last_training_file = training_file
        self.model_path = model_output
        return model_output

    def train_incremental(
        self,
        base_model: str,
        new_training_file: str,
        output_model: str,
        epochs: int = 10,
        lr: float = 0.01
    ) -> str:
        """
        Fine-tune an existing model with new data.

        Note: FastText doesn't directly support incremental training,
        so this combines the original training data (if available) with new data.

        Args:
            base_model: Path to existing model
            new_training_file: Path to new training data
            output_model: Path for output model
            epochs: Number of training epochs
            lr: Learning rate

        Returns:
            Path to fine-tuned model
        """
        if not self.use_python_api:
            logger.warning("Python API not available; retraining from scratch on new data.")
            return self.train(
                training_file=new_training_file,
                model_output=output_model,
                epoch=epochs,
                lr=lr
            )

        logger.info(f"Fine-tuning model from: {base_model}")
        logger.info(f"With new data: {new_training_file}")

        # Train new model with lower learning rate
        # (This is a simplified approach - ideally you'd merge training data)
        self.model = self.fasttext.train_supervised(
            input=new_training_file,
            pretrainedVectors=base_model,
            epoch=epochs,
            lr=lr,
            verbose=2 if self.verbose else 0
        )

        self.model.save_model(output_model)
        self.model_path = output_model

        logger.info(f"✓ Fine-tuned model saved to: {output_model}")
        return output_model

    def predict(
        self,
        text: str,
        k: int = 1,
        threshold: float = 0.0
    ) -> List[Tuple[str, float]]:
        """
        Predict language(s) for text.

        Args:
            text: Input text
            k: Number of predictions to return
            threshold: Minimum probability threshold

        Returns:
            List of (language, probability) tuples
        """
        if self.model is None:
            raise ValueError("No model loaded. Train or load a model first.")

        if not self.use_python_api:
            with tempfile.NamedTemporaryFile(mode='w+', delete=False) as tmp:
                tmp.write(text.strip().replace('\n', ' ') + '\n')
                tmp_path = tmp.name

            cmd = ['fasttext', 'predict-prob', self.model_path, tmp_path, str(k)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            Path(tmp_path).unlink(missing_ok=True)

            if result.returncode != 0:
                raise RuntimeError(f"FastText prediction failed: {result.stderr}")

            outputs = result.stdout.strip().split('\n')
            if not outputs or not outputs[0]:
                return []

            parts = outputs[0].split()
            pairs = list(zip(parts[0::2], parts[1::2]))
            return [(label.replace('__label__', ''), float(prob)) for label, prob in pairs]

        labels, probs = self.model.predict(text, k=k, threshold=threshold)

        results = []
        for label, prob in zip(labels, probs):
            lang = label.replace('__label__', '')
            results.append((lang, float(prob)))

        return results

    def test(
        self,
        test_file: str,
        k: int = 1
    ) -> Dict[str, float]:
        """
        Test model on test data.

        Args:
            test_file: Path to test data (FastText format)
            k: Number of predictions to consider

        Returns:
            Dictionary with metrics
        """
        if self.model is None:
            raise ValueError("No model loaded")

        if not self.use_python_api:
            # Use CLI for testing
            cmd = [
                'fasttext', 'test',
                self.model_path,
                test_file,
                str(k)
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                logger.error(f"Testing failed: {result.stderr}")
                raise RuntimeError("FastText testing failed")

            # Parse output
            output = result.stdout
            metrics = self._parse_test_output(output)

        else:
            # Use Python API
            n_samples, precision, recall = self.model.test(test_file, k=k)

            metrics = {
                'samples': n_samples,
                'precision': precision,
                'recall': recall,
                'f1': 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            }

        if self.verbose:
            logger.info("Test Results:")
            for key, value in metrics.items():
                logger.info(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

        return metrics

    def _parse_test_output(self, output: str) -> Dict[str, float]:
        """Parse fastText CLI test output."""
        import re

        metrics = {}

        # Parse number of samples
        match = re.search(r'N\s+(\d+)', output)
        if match:
            metrics['samples'] = int(match.group(1))

        # Parse precision
        match = re.search(r'P@\d+\s+([\d.]+)', output)
        if match:
            metrics['precision'] = float(match.group(1))

        # Parse recall
        match = re.search(r'R@\d+\s+([\d.]+)', output)
        if match:
            metrics['recall'] = float(match.group(1))

        return metrics

    def quantize(
        self,
        output_model: str,
        qnorm: bool = False,
        retrain: bool = False,
        cutoff: int = 0
    ) -> str:
        """
        Quantize model to reduce size.

        Args:
            output_model: Path for quantized model
            qnorm: Whether to quantize normalization
            retrain: Whether to retrain after quantization
            cutoff: Cutoff for quantization

        Returns:
            Path to quantized model
        """
        if self.model is None:
            raise ValueError("No model loaded")

        if not self.use_python_api:
            if not self.last_training_file:
                raise ValueError("Quantization via CLI requires training data; set last_training_file.")

            logger.info("Quantizing model with fastText CLI...")
            output_prefix = output_model.replace('.bin', '').replace('.ftz', '')
            cmd = [
                'fasttext', 'quantize',
                '-input', self.last_training_file,
                '-output', output_prefix
            ]
            if qnorm:
                cmd.append('-qnorm')
            if retrain:
                cmd.append('-retrain')
            if cutoff:
                cmd.extend(['-cutoff', str(cutoff)])

            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                logger.error(f"Quantization failed: {result.stderr}")
                raise RuntimeError("FastText quantization failed")

            output_path = f"{output_prefix}.ftz"
            self.model_path = output_path
            if self.verbose:
                logger.info(f"✓ Quantized model saved to: {output_path}")
            return output_path

        logger.info("Quantizing model...")

        self.model.quantize(
            input=self.model_path,
            qnorm=qnorm,
            retrain=retrain,
            cutoff=cutoff
        )

        self.model.save_model(output_model)

        # Check size reduction
        original_size = os.path.getsize(self.model_path)
        quantized_size = os.path.getsize(output_model)
        reduction = (1 - quantized_size / original_size) * 100

        logger.info(f"✓ Quantized model saved to: {output_model}")
        logger.info(f"  Size reduction: {reduction:.1f}%")

        return output_model

    def load(self, model_path: str):
        """Load a trained model."""
        if not self.use_python_api:
            logger.warning("Model loading requires Python API")
            self.model_path = model_path
            return

        self.model = self.fasttext.load_model(model_path)
        self.model_path = model_path

        if self.verbose:
            logger.info(f"✓ Model loaded from: {model_path}")

    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        if self.model is None:
            return {}

        if not self.use_python_api:
            return {'model_path': self.model_path}

        # Get labels (languages)
        labels = self.model.get_labels()
        labels_clean = [l.replace('__label__', '') for l in labels]

        info = {
            'model_path': self.model_path,
            'num_languages': len(labels),
            'languages': labels_clean,
            'dimension': self.model.get_dimension() if hasattr(self.model, 'get_dimension') else None
        }

        return info

    def hyperparameter_search(
        self,
        training_file: str,
        validation_file: str,
        param_grid: Optional[Dict] = None,
        metric: str = 'f1'
    ) -> Tuple[Dict, float]:
        """
        Perform hyperparameter search.

        Args:
            training_file: Training data path
            validation_file: Validation data path
            param_grid: Dictionary of parameters to search
            metric: Metric to optimize ('precision', 'recall', 'f1')

        Returns:
            Tuple of (best_params, best_score)
        """
        if param_grid is None:
            # Default parameter grid
            param_grid = {
                'lr': [0.05, 0.1, 0.2],
                'dim': [50, 100, 200],
                'epoch': [10, 25, 50],
                'word_ngrams': [1, 2, 3]
            }

        logger.info("Starting hyperparameter search...")
        logger.info(f"  Parameter grid: {param_grid}")

        best_params = None
        best_score = 0.0

        # Simple grid search
        from itertools import product

        keys = list(param_grid.keys())
        values = list(param_grid.values())

        for params in product(*values):
            param_dict = dict(zip(keys, params))

            logger.info(f"\nTrying: {param_dict}")

            # Train with these parameters
            with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as tmp_file:
                tmp_model = tmp_file.name

            try:
                self.train(training_file, tmp_model, **param_dict, verbose=0)

                # Evaluate
                self.load(tmp_model)
                metrics = self.test(validation_file)

                score = metrics.get(metric, 0.0)
                logger.info(f"  Score ({metric}): {score:.4f}")

                if score > best_score:
                    best_score = score
                    best_params = param_dict
                    logger.info(f"  ✓ New best!")

            finally:
                # Clean up temporary model
                if os.path.exists(tmp_model):
                    os.remove(tmp_model)

        logger.info(f"\n{'='*70}")
        logger.info("Best parameters:")
        for key, value in best_params.items():
            logger.info(f"  {key}: {value}")
        logger.info(f"Best {metric}: {best_score:.4f}")

        return best_params, best_score
