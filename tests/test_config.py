"""Tests for configuration module."""

import pytest
from bilingual_embeddings.core.config import Config
import tempfile
import json


class TestConfig:
    """Test configuration functionality."""

    def test_default_config(self):
        """Test default configuration."""
        config = Config()
        assert config.get('languages.source') == 'en'
        assert config.get('languages.target') == 'hi'
        assert config.get('embedding.dimension') == 300

    def test_get_set(self):
        """Test getting and setting values."""
        config = Config()
        config.set('embedding.dimension', 200)
        assert config.get('embedding.dimension') == 200

    def test_nested_keys(self):
        """Test nested key access."""
        config = Config()
        assert config.get('embedding.model_type') == 'word2vec'

    def test_save_load_json(self):
        """Test saving and loading JSON config."""
        config = Config()
        config.set('test.value', 42)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            config.save(f.name)

            # Load it back
            new_config = Config(f.name)
            assert new_config.get('test.value') == 42

    def test_dict_access(self):
        """Test dictionary-style access."""
        config = Config()
        config['embedding.dimension'] = 250
        assert config['embedding.dimension'] == 250
