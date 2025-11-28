"""
Language ID Model Manager

Manages trained language identification models including:
- Model registry
- Versioning
- Metadata tracking
- Model deployment
"""

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime


class ModelManager:
    """
    Manage language identification models.

    Features:
    - Model registry with metadata
    - Versioning
    - Model comparison
    - Deployment helpers
    """

    def __init__(self, models_dir: str = './langid_models'):
        """
        Initialize model manager.

        Args:
            models_dir: Directory to store models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.registry_file = self.models_dir / 'registry.json'
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict:
        """Load model registry."""
        if self.registry_file.exists():
            with open(self.registry_file, 'r') as f:
                return json.load(f)
        return {}

    def _save_registry(self):
        """Save model registry."""
        with open(self.registry_file, 'w') as f:
            json.dump(self.registry, f, indent=2)

    def register_model(
        self,
        model_path: str,
        model_name: str,
        version: str,
        backend: str,
        languages: List[str],
        training_samples: Optional[Dict[str, int]] = None,
        metrics: Optional[Dict] = None,
        description: Optional[str] = None,
        hyperparameters: Optional[Dict] = None
    ) -> str:
        """
        Register a trained model.

        Args:
            model_path: Path to model file
            model_name: Name of the model
            version: Version string (e.g., '1.0.0', 'v2')
            backend: Backend type ('fasttext', 'glotlid', etc.)
            languages: List of supported languages
            training_samples: Number of training samples per language
            metrics: Evaluation metrics
            description: Model description
            hyperparameters: Training hyperparameters

        Returns:
            Model ID
        """
        # Generate model ID
        model_id = f"{model_name}_{version}_{backend}"

        # Copy model to models directory
        model_filename = Path(model_path).name
        dest_path = self.models_dir / model_id / model_filename
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_path, dest_path)

        # Create metadata
        metadata = {
            'model_id': model_id,
            'model_name': model_name,
            'version': version,
            'backend': backend,
            'languages': languages,
            'num_languages': len(languages),
            'model_path': str(dest_path),
            'registered_at': datetime.now().isoformat(),
            'description': description,
            'training_samples': training_samples,
            'metrics': metrics,
            'hyperparameters': hyperparameters
        }

        # Add to registry
        self.registry[model_id] = metadata
        self._save_registry()

        print(f"✓ Model registered: {model_id}")
        print(f"  Path: {dest_path}")
        print(f"  Languages: {len(languages)}")

        return model_id

    def list_models(
        self,
        backend: Optional[str] = None,
        language: Optional[str] = None
    ) -> List[Dict]:
        """
        List registered models.

        Args:
            backend: Filter by backend
            language: Filter by supported language

        Returns:
            List of model metadata
        """
        models = []

        for model_id, metadata in self.registry.items():
            # Apply filters
            if backend and metadata.get('backend') != backend:
                continue

            if language and language not in metadata.get('languages', []):
                continue

            models.append(metadata)

        return models

    def get_model(self, model_id: str) -> Optional[Dict]:
        """
        Get model metadata by ID.

        Args:
            model_id: Model ID

        Returns:
            Model metadata or None
        """
        return self.registry.get(model_id)

    def get_best_model(
        self,
        backend: Optional[str] = None,
        languages: Optional[List[str]] = None,
        metric: str = 'accuracy'
    ) -> Optional[str]:
        """
        Get the best model based on metrics.

        Args:
            backend: Filter by backend
            languages: Required languages
            metric: Metric to compare ('accuracy', 'f1', etc.)

        Returns:
            Model ID of best model or None
        """
        candidates = self.list_models(backend=backend)

        # Filter by languages
        if languages:
            candidates = [
                m for m in candidates
                if all(lang in m.get('languages', []) for lang in languages)
            ]

        if not candidates:
            return None

        # Find best by metric
        best_model = None
        best_score = -1

        for model in candidates:
            metrics = model.get('metrics', {})
            score = metrics.get(metric, -1)

            if score > best_score:
                best_score = score
                best_model = model['model_id']

        return best_model

    def compare_models(
        self,
        model_ids: List[str],
        metrics: Optional[List[str]] = None
    ):
        """
        Compare multiple models.

        Args:
            model_ids: List of model IDs to compare
            metrics: Metrics to compare
        """
        if metrics is None:
            metrics = ['accuracy', 'macro_f1', 'avg_inference_time']

        print("="*70)
        print("Model Comparison")
        print("="*70)

        # Header
        print(f"{'Model ID':<30}", end='')
        for metric in metrics:
            print(f"{metric:<15}", end='')
        print()
        print("-"*70)

        # Rows
        for model_id in model_ids:
            metadata = self.get_model(model_id)
            if not metadata:
                continue

            print(f"{model_id:<30}", end='')

            model_metrics = metadata.get('metrics', {})
            for metric in metrics:
                value = model_metrics.get(metric, 'N/A')
                if isinstance(value, float):
                    print(f"{value:<15.4f}", end='')
                else:
                    print(f"{str(value):<15}", end='')
            print()

    def delete_model(self, model_id: str) -> bool:
        """
        Delete a model.

        Args:
            model_id: Model ID to delete

        Returns:
            True if deleted, False otherwise
        """
        if model_id not in self.registry:
            print(f"Model not found: {model_id}")
            return False

        metadata = self.registry[model_id]

        # Delete model files
        model_dir = Path(metadata['model_path']).parent
        if model_dir.exists():
            shutil.rmtree(model_dir)

        # Remove from registry
        del self.registry[model_id]
        self._save_registry()

        print(f"✓ Model deleted: {model_id}")
        return True

    def export_model(
        self,
        model_id: str,
        export_path: str,
        include_metadata: bool = True
    ) -> str:
        """
        Export a model for deployment.

        Args:
            model_id: Model ID to export
            export_path: Export destination
            include_metadata: Whether to include metadata file

        Returns:
            Path to exported model
        """
        metadata = self.get_model(model_id)
        if not metadata:
            raise ValueError(f"Model not found: {model_id}")

        export_dir = Path(export_path)
        export_dir.mkdir(parents=True, exist_ok=True)

        # Copy model file
        model_path = Path(metadata['model_path'])
        dest_model = export_dir / model_path.name
        shutil.copy2(model_path, dest_model)

        # Copy metadata if requested
        if include_metadata:
            metadata_file = export_dir / 'metadata.json'
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)

        print(f"✓ Model exported to: {export_dir}")
        return str(export_dir)

    def print_registry(self):
        """Print all registered models."""
        if not self.registry:
            print("No models registered")
            return

        print("="*70)
        print("Registered Language ID Models")
        print("="*70)

        for model_id, metadata in self.registry.items():
            print(f"\nModel: {model_id}")
            print(f"  Backend: {metadata.get('backend')}")
            print(f"  Languages: {len(metadata.get('languages', []))}")
            print(f"  Registered: {metadata.get('registered_at')}")

            if metadata.get('metrics'):
                metrics = metadata['metrics']
                print(f"  Accuracy: {metrics.get('accuracy', 'N/A')}")
                print(f"  F1: {metrics.get('macro_f1', 'N/A')}")

            if metadata.get('description'):
                print(f"  Description: {metadata['description']}")

    def update_metrics(self, model_id: str, metrics: Dict):
        """
        Update metrics for a model.

        Args:
            model_id: Model ID
            metrics: New metrics
        """
        if model_id not in self.registry:
            raise ValueError(f"Model not found: {model_id}")

        self.registry[model_id]['metrics'] = metrics
        self.registry[model_id]['updated_at'] = datetime.now().isoformat()
        self._save_registry()

        print(f"✓ Metrics updated for: {model_id}")

    def get_model_for_languages(
        self,
        languages: List[str],
        backend: Optional[str] = None
    ) -> Optional[str]:
        """
        Find a model that supports all specified languages.

        Args:
            languages: Required languages
            backend: Preferred backend

        Returns:
            Model ID or None
        """
        candidates = self.list_models(backend=backend)

        for model in candidates:
            model_langs = set(model.get('languages', []))
            if set(languages).issubset(model_langs):
                return model['model_id']

        return None
