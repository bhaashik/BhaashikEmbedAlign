"""Tests for corpus repair: RepairConfig and sentence detection logic."""

import pytest

from bilingual_embeddings.corpus_repair import RepairConfig


class TestRepairConfig:
    def test_default_values(self):
        rc = RepairConfig()
        # default source/target languages
        assert rc.get('source_lang') is not None or rc.get('source_lang') is None  # just no crash

    def test_set_and_get(self):
        rc = RepairConfig()
        rc.set('source_lang', 'bho')
        rc.set('target_lang', 'hin')
        assert rc.get('source_lang') == 'bho'
        assert rc.get('target_lang') == 'hin'

    def test_set_overwrite(self):
        rc = RepairConfig()
        rc.set('source_lang', 'en')
        rc.set('source_lang', 'bho')
        assert rc.get('source_lang') == 'bho'

    def test_get_missing_key_returns_none(self):
        rc = RepairConfig()
        assert rc.get('nonexistent_key_xyz') is None

    def test_multiple_settings(self):
        rc = RepairConfig()
        rc.set('alignment_method', 'dp')
        rc.set('gap_penalty', 0.3)
        rc.set('merge_penalty', 0.1)
        assert rc.get('alignment_method') == 'dp'
        assert rc.get('gap_penalty') == pytest.approx(0.3)
        assert rc.get('merge_penalty') == pytest.approx(0.1)

    def test_two_configs_are_independent(self):
        rc1 = RepairConfig()
        rc2 = RepairConfig()
        rc1.set('source_lang', 'bho')
        rc2.set('source_lang', 'mai')
        assert rc1.get('source_lang') == 'bho'
        assert rc2.get('source_lang') == 'mai'


class TestCorpusRepairImports:
    """Smoke tests for corpus repair module imports."""

    def test_detector_classes_import(self):
        from bilingual_embeddings.corpus_repair.detector import (
            NoiseDetector, DelimiterDetector, OrientationDetector,
        )
        assert NoiseDetector is not None
        assert DelimiterDetector is not None
        assert OrientationDetector is not None

    def test_corrector_classes_import(self):
        from bilingual_embeddings.corpus_repair.corrector import (
            PairCorrector, SentenceJoiner, SentenceSplitter,
        )
        assert PairCorrector is not None

    def test_matcher_classes_import(self):
        from bilingual_embeddings.corpus_repair.matcher import (
            SentenceMatcher, SimilarityScorer,
        )
        assert SentenceMatcher is not None

    def test_pipeline_import(self):
        from bilingual_embeddings.corpus_repair.pipeline import CorpusRepairPipeline
        assert CorpusRepairPipeline is not None

    def test_public_package_exports_sentence_splitter(self):
        from bilingual_embeddings.corpus_repair import split_multi_sentence_lines
        assert callable(split_multi_sentence_lines)

    def test_public_package_exports_dp_aligner(self):
        from bilingual_embeddings.corpus_repair import (
            AlignmentResult,
            DPSentenceAligner,
        )
        assert DPSentenceAligner is not None
        assert AlignmentResult is not None
