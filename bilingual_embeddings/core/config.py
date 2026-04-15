"""Configuration management for bilingual embeddings."""

from typing import Dict, Any, Optional
import json
import yaml
from pathlib import Path


class Config:
    """Configuration class for managing embedding pipeline settings."""

    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.

        Args:
            config_path: Path to configuration file (JSON or YAML)
        """
        self.config: Dict[str, Any] = self._default_config()

        if config_path:
            self.load(config_path)

    def _default_config(self) -> Dict[str, Any]:
        """Return default configuration."""
        return {
            "languages": {
                "source": "en",
                "target": "hi"
            },
            "data": {
                "parallel_corpus_path": None,
                "comparable_corpus_path": None,
                "monolingual_corpus_path": None,
                "alignment_path": None,
                "output_dir": "./output"
            },
            "embedding": {
                "model_type": "word2vec",  # word2vec, fasttext, transformer
                "dimension": 300,
                "min_count": 5,
                "window": 5,
                "algorithm": "skipgram"  # skipgram or cbow
            },
            "alignment": {
                "method": "statistical",  # statistical, neural, hybrid
                "use_supervised": False,
                "seed_dictionary_path": None
            },
            "mapping": {
                "method": "orthogonal",  # linear, orthogonal, nonlinear
                "learn_rate": 0.001,
                "epochs": 100
            },
            "dictionary": {
                "top_k": 10,
                "similarity_threshold": 0.5,
                "use_csls": True
            },
            "visualization": {
                "method": "tsne",  # tsne, umap, pca
                "perplexity": 30,
                "n_components": 2
            },
            "java_interop": {
                "enabled": False,
                "java_home": None,
                "classpath": None,
                "bridge_class": None
            },
            "django_api": {
                "enabled": False,
                "host": "localhost",
                "port": 8000,
                "export_format": "json"  # json, pickle, hdf5
            }
        }

    def load(self, config_path: str) -> None:
        """
        Load configuration from file.

        Args:
            config_path: Path to configuration file
        """
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as f:
            if config_path.endswith('.json'):
                loaded_config = json.load(f)
            elif config_path.endswith(('.yaml', '.yml')):
                loaded_config = yaml.safe_load(f)
            else:
                raise ValueError("Configuration file must be JSON or YAML")

        self._update_config(loaded_config)

    def _update_config(self, updates: Dict[str, Any]) -> None:
        """
        Recursively update configuration.

        Args:
            updates: Dictionary with configuration updates
        """
        def recursive_update(base: Dict, update: Dict) -> Dict:
            for key, value in update.items():
                if isinstance(value, dict) and isinstance(base.get(key), dict):
                    base[key] = recursive_update(base[key], value)
                else:
                    base[key] = value
            return base

        self.config = recursive_update(self.config, updates)

    def save(self, output_path: str) -> None:
        """
        Save configuration to file.

        Args:
            output_path: Path to save configuration
        """
        with open(output_path, 'w') as f:
            if output_path.endswith('.json'):
                json.dump(self.config, f, indent=2)
            elif output_path.endswith(('.yaml', '.yml')):
                yaml.dump(self.config, f, default_flow_style=False)
            else:
                raise ValueError("Output file must be JSON or YAML")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-separated key.

        Args:
            key: Dot-separated key (e.g., 'embedding.dimension')
            default: Default value if key not found

        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by dot-separated key.

        Args:
            key: Dot-separated key (e.g., 'embedding.dimension')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def __getitem__(self, key: str) -> Any:
        """Enable dictionary-style access."""
        return self.get(key)

    def __setitem__(self, key: str, value: Any) -> None:
        """Enable dictionary-style assignment."""
        self.set(key, value)
