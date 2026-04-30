"""Tests for language identification module."""

import pytest
from pathlib import Path

from bilingual_embeddings.langid import LanguageIdentifier


class TestLanguageIdentifierLangid:
    """Tests using the built-in langid backend (no extra downloads required)."""

    @pytest.fixture
    def identifier(self):
        return LanguageIdentifier(backend='langid')

    def test_identify_hindi(self, identifier):
        lang, conf = identifier.identify('यह एक हिंदी वाक्य है।')
        assert lang == 'hi'

    def test_identify_english(self, identifier):
        lang, conf = identifier.identify('This is an English sentence.')
        assert lang == 'en'

    def test_identify_french(self, identifier):
        lang, conf = identifier.identify('Ceci est une phrase en français.')
        assert lang == 'fr'

    def test_returns_tuple(self, identifier):
        result = identifier.identify('Hello world')
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_confidence_is_numeric(self, identifier):
        _, conf = identifier.identify('Hello world')
        assert isinstance(conf, (int, float))

    def test_empty_string(self, identifier):
        """Empty input should not raise."""
        result = identifier.identify('')
        assert isinstance(result, tuple)

    def test_identify_batch(self, identifier):
        texts = [
            'यह एक हिंदी वाक्य है।',
            'This is English.',
            'Ceci est en français.',
        ]
        results = identifier.identify_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        langs = [r[0] for r in results]
        assert langs[0] == 'hi'
        assert langs[1] == 'en'


class TestLanguageIdentifierBackends:
    """Supported backends: glotlid, langid, fasttext, lingua (not 'indic')."""

    def test_unknown_backend_raises(self):
        with pytest.raises((ValueError, Exception)):
            LanguageIdentifier(backend='indic')

    def test_langid_backend_identifies_hindi(self):
        li = LanguageIdentifier(backend='langid')
        lang, _ = li.identify('यह एक हिंदी वाक्य है।')
        assert lang == 'hi'

    def test_langid_backend_identifies_english(self):
        li = LanguageIdentifier(backend='langid')
        lang, _ = li.identify('The quick brown fox.')
        assert lang == 'en'

    def test_glotlid_fallback_backend_importable(self):
        from bilingual_embeddings.langid.glotlid_backend import GlotLIDFastText
        assert isinstance(GlotLIDFastText, type)

    def test_glotlid_not_declared_as_pypi_dependency(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        text = pyproject.read_text(encoding="utf-8")
        langid_block = text.split("langid = [", 1)[1].split("]", 1)[0]
        assert "glotlid" not in langid_block.lower()


class TestIndicLangDetector:
    """Tests for IndicLangDetector (rule-based Devanagari detector in langid module)."""

    def test_import(self):
        try:
            from bilingual_embeddings.langid.cleaners import IndicLangDetector
            assert IndicLangDetector is not None
        except ImportError:
            pytest.skip("IndicLangDetector not found in langid.cleaners in this build")

    def test_basic_identify(self):
        try:
            from bilingual_embeddings.langid.cleaners import IndicLangDetector
            det = IndicLangDetector()
            result = det.identify('यह एक हिंदी वाक्य है।')
            assert isinstance(result, tuple)
        except (ImportError, AttributeError):
            pytest.skip("IndicLangDetector not available in this build")
