"""Tests for configuration module."""

import json
import tempfile

import pytest

from bilingual_embeddings.core.config import Config


class TestConfig:
    """Test configuration functionality."""

    def test_default_config(self):
        config = Config()
        assert config.get('languages.source') == 'en'
        assert config.get('languages.target') == 'hi'
        assert config.get('embedding.dimension') == 300

    def test_get_set(self):
        config = Config()
        config.set('embedding.dimension', 200)
        assert config.get('embedding.dimension') == 200

    def test_nested_keys(self):
        config = Config()
        assert config.get('embedding.model_type') == 'word2vec'

    def test_save_load_json(self):
        config = Config()
        config.set('test.value', 42)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            config.save(f.name)
            new_config = Config(f.name)
            assert new_config.get('test.value') == 42

    def test_dict_access(self):
        config = Config()
        config['embedding.dimension'] = 250
        assert config['embedding.dimension'] == 250

    def test_missing_key_returns_default(self):
        config = Config()
        assert config.get('nonexistent.key') is None
        assert config.get('nonexistent.key', 99) == 99

    def test_set_creates_nested_path(self):
        config = Config()
        config.set('new.nested.value', 'hello')
        assert config.get('new.nested.value') == 'hello'

    def test_save_load_yaml(self):
        config = Config()
        config.set('languages.source', 'bho')
        config.set('embedding.dimension', 200)
        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as f:
            config.save(f.name)
            loaded = Config(f.name)
            assert loaded.get('languages.source') == 'bho'
            assert loaded.get('embedding.dimension') == 200

    def test_load_unknown_format_raises(self):
        config = Config()
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            with pytest.raises(ValueError):
                config.save(f.name)

    def test_load_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            Config('/nonexistent/path/config.yaml')

    # ── Bug regression: YAML with null values and unknown top-level keys ──────

    def test_yaml_with_null_dict_value(self):
        """Config must not crash when a null default is overridden with a dict."""
        import yaml
        yaml_content = {
            'data': {
                'monolingual_corpus_path': {'source': None, 'target': None},
                'output_dir': './out',
            }
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml',
                                         delete=False) as f:
            yaml.dump(yaml_content, f)
            f.flush()
            c = Config(f.name)
            val = c.get('data.monolingual_corpus_path')
            assert isinstance(val, dict)
            assert val['source'] is None

    def test_yaml_with_new_top_level_section(self):
        """Config must accept top-level keys absent from defaults (e.g. gpu)."""
        import yaml
        yaml_content = {
            'gpu': {
                'device': 'cuda',
                'amp_dtype': 'float16',
                'batch_sizes': {'word_alignment': 8, 'sentence_similarity_labse': 16},
            }
        }
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml',
                                         delete=False) as f:
            yaml.dump(yaml_content, f)
            f.flush()
            c = Config(f.name)
            assert c.get('gpu.device') == 'cuda'
            assert c.get('gpu.amp_dtype') == 'float16'
            assert c.get('gpu.batch_sizes.word_alignment') == 8

    def test_laptop_config_loads_correctly(self):
        """config-laptop-gtx1070.yaml must load and expose key GPU settings."""
        c = Config('config-laptop-gtx1070.yaml')
        assert c.get('gpu.device') == 'cuda'
        assert c.get('gpu.amp_dtype') == 'float16'
        assert c.get('gpu.hardware.bf16_support') is False
        assert c.get('gpu.hardware.fp16_support') is True
        assert c.get('gpu.batch_sizes.word_alignment') == 8
        assert c.get('gpu.batch_sizes.sentence_similarity_labse') == 16
        assert c.get('languages.source') == 'bho'
        assert c.get('languages.target') == 'hin'
