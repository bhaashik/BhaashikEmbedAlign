"""Language identification using multiple backends."""

from typing import List, Tuple, Optional, Dict, Any
from enum import Enum
import logging


class LangIDBackend(Enum):
    """Supported language identification backends."""
    GLOTLID = "glotlid"
    LANGID = "langid"
    FASTTEXT = "fasttext"
    LINGUA = "lingua"


class LanguageIdentifier:
    """
    Multi-backend language identification.

    Supports GlotLID, langid, FastText, and lingua-language-detector.
    """

    def __init__(self,
                 backend: str = 'glotlid',
                 model_path: Optional[str] = None,
                 threshold: float = 0.5):
        """
        Initialize language identifier.

        Args:
            backend: Backend to use (glotlid, langid, fasttext, lingua)
            model_path: Path to model (for GlotLID or FastText)
            threshold: Confidence threshold for predictions
        """
        self.backend = backend.lower()
        self.model_path = model_path
        self.threshold = threshold
        self.model = None
        self.logger = logging.getLogger(__name__)

        self._load_model()

    def _load_model(self) -> None:
        """Load the language identification model."""

        if self.backend == 'glotlid':
            self._load_glotlid()
        elif self.backend == 'langid':
            self._load_langid()
        elif self.backend == 'fasttext':
            self._load_fasttext()
        elif self.backend == 'lingua':
            self._load_lingua()
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _load_glotlid(self) -> None:
        """Load GlotLID model."""
        try:
            from glotlid import GlotLID

            if self.model_path:
                self.model = GlotLID(model_path=self.model_path)
            else:
                # Use default model
                self.model = GlotLID()

            self.logger.info("GlotLID model loaded successfully")

        except ImportError:
            raise ImportError(
                "GlotLID not installed. Install with: "
                "pip install glotlid"
            )

    def _load_langid(self) -> None:
        """Load langid model."""
        try:
            import langid

            self.model = langid
            # Set identifier
            self.identifier = langid.classify

            self.logger.info("langid loaded successfully")

        except ImportError:
            raise ImportError(
                "langid not installed. Install with: "
                "pip install langid"
            )

    def _load_fasttext(self) -> None:
        """Load FastText language identification model."""
        try:
            import fasttext

            if self.model_path:
                self.model = fasttext.load_model(self.model_path)
            else:
                import os
                base_dir = os.path.expanduser(os.environ.get('BASE_DIR', '~/nlp_resources'))
                model_path = os.path.join(base_dir, 'models', 'fasttext', 'lid.176.bin')

                if not os.path.exists(model_path):
                    self.logger.warning(
                        f"FastText model not found at {model_path}. "
                        "Run `python setup_project.py --models` or set --model-path explicitly."
                    )
                    raise FileNotFoundError(f"Model not found: {model_path}")

                self.model = fasttext.load_model(model_path)

            self.logger.info("FastText model loaded successfully")

        except ImportError:
            raise ImportError(
                "fasttext not installed. Install with: "
                "pip install fasttext"
            )

    def _load_lingua(self) -> None:
        """Load Lingua language detector."""
        try:
            from lingua import LanguageDetectorBuilder

            # Build detector with all languages
            self.model = LanguageDetectorBuilder.from_all_languages().build()

            self.logger.info("Lingua detector loaded successfully")

        except ImportError:
            raise ImportError(
                "lingua-language-detector not installed. Install with: "
                "pip install lingua-language-detector"
            )

    def identify(self, text: str) -> Tuple[str, float]:
        """
        Identify language of text.

        Args:
            text: Input text

        Returns:
            Tuple of (language_code, confidence)
        """
        if not text or not text.strip():
            return ('unk', 0.0)

        if self.backend == 'glotlid':
            return self._identify_glotlid(text)
        elif self.backend == 'langid':
            return self._identify_langid(text)
        elif self.backend == 'fasttext':
            return self._identify_fasttext(text)
        elif self.backend == 'lingua':
            return self._identify_lingua(text)

    def _identify_glotlid(self, text: str) -> Tuple[str, float]:
        """Identify using GlotLID."""
        result = self.model.predict(text)

        # GlotLID returns dict with 'label' and 'score'
        if isinstance(result, dict):
            lang = result.get('label', 'unk')
            score = result.get('score', 0.0)
        else:
            # Handle different return formats
            lang = str(result[0]) if isinstance(result, (list, tuple)) else str(result)
            score = float(result[1]) if isinstance(result, (list, tuple)) and len(result) > 1 else 0.0

        return (lang, score)

    def _identify_langid(self, text: str) -> Tuple[str, float]:
        """Identify using langid."""
        lang, score = self.identifier(text)
        return (lang, float(score))

    def _identify_fasttext(self, text: str) -> Tuple[str, float]:
        """Identify using FastText."""
        # FastText expects text with newline
        predictions = self.model.predict(text.replace('\n', ' '), k=1)

        # predictions is (labels, scores)
        lang = predictions[0][0].replace('__label__', '')
        score = float(predictions[1][0])

        return (lang, score)

    def _identify_lingua(self, text: str) -> Tuple[str, float]:
        """Identify using Lingua."""
        result = self.model.detect_language_of(text)

        if result:
            lang = result.iso_code_639_1.name.lower()
            # Lingua doesn't provide confidence scores easily
            # Use confidence value if available, otherwise default
            confidence_values = self.model.compute_language_confidence_values(text)
            score = max([cv.value for cv in confidence_values]) if confidence_values else 0.9
        else:
            lang = 'unk'
            score = 0.0

        return (lang, score)

    def identify_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        """
        Identify languages for batch of texts.

        Args:
            texts: List of input texts

        Returns:
            List of (language_code, confidence) tuples
        """
        return [self.identify(text) for text in texts]

    def filter_by_language(self,
                           texts: List[str],
                           target_lang: str,
                           min_confidence: Optional[float] = None) -> List[Tuple[str, str, float]]:
        """
        Filter texts by target language.

        Args:
            texts: List of texts
            target_lang: Target language code
            min_confidence: Minimum confidence threshold (uses self.threshold if None)

        Returns:
            List of (text, language, confidence) for matching texts
        """
        threshold = min_confidence if min_confidence is not None else self.threshold
        results = []

        for text in texts:
            lang, conf = self.identify(text)

            if lang == target_lang and conf >= threshold:
                results.append((text, lang, conf))

        return results

    def detect_language_mix(self,
                            texts: List[str],
                            expected_langs: List[str]) -> Dict[str, List[str]]:
        """
        Detect and separate mixed-language texts.

        Args:
            texts: List of texts
            expected_langs: List of expected language codes

        Returns:
            Dictionary mapping language codes to lists of texts
        """
        results = {lang: [] for lang in expected_langs}
        results['other'] = []

        for text in texts:
            lang, conf = self.identify(text)

            if conf >= self.threshold:
                if lang in expected_langs:
                    results[lang].append(text)
                else:
                    results['other'].append(text)
            else:
                results['other'].append(text)

        return results

    def get_language_stats(self, texts: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Get statistics about languages in corpus.

        Args:
            texts: List of texts

        Returns:
            Dictionary with language statistics
        """
        lang_counts = {}
        lang_confidences = {}

        for text in texts:
            lang, conf = self.identify(text)

            if lang not in lang_counts:
                lang_counts[lang] = 0
                lang_confidences[lang] = []

            lang_counts[lang] += 1
            lang_confidences[lang].append(conf)

        # Compute statistics
        stats = {}
        for lang in lang_counts:
            stats[lang] = {
                'count': lang_counts[lang],
                'percentage': (lang_counts[lang] / len(texts)) * 100,
                'avg_confidence': sum(lang_confidences[lang]) / len(lang_confidences[lang]),
                'min_confidence': min(lang_confidences[lang]),
                'max_confidence': max(lang_confidences[lang])
            }

        return stats

    def __call__(self, text: str) -> Tuple[str, float]:
        """Allow instance to be called directly."""
        return self.identify(text)
