"""Bilingual sentence scoring using aligned FastText embeddings.

Uses the project's own bilingual embedding framework (FastText + Procrustes
mapping) to score sentence pairs in a true bilingual vector space, rather
than relying on generic multilingual models like LaBSE.
"""

from typing import Dict, List, Optional, Tuple
from pathlib import Path
import logging
import numpy as np


logger = logging.getLogger(__name__)


class BilingualSentenceScorer:
    """Score sentence pairs using bilingual word embeddings.

    Loads FastText word vectors for two languages, learns a Procrustes
    mapping from source to target space, then scores sentences by
    averaging (mapped) word vectors and computing cosine similarity.
    """

    def __init__(
        self,
        src_lang: str,
        tgt_lang: str,
        src_emb_path: Optional[str] = None,
        tgt_emb_path: Optional[str] = None,
        mapping_method: str = 'orthogonal',
        device: str = 'cpu',
    ):
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        self.src_emb_path = src_emb_path
        self.tgt_emb_path = tgt_emb_path
        self.mapping_method = mapping_method
        self.device = device

        self.src_model = None
        self.tgt_model = None
        self.mapper = None
        self._dim = 300

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_embeddings(self) -> None:
        """Load FastText word vectors for both languages."""
        try:
            import fasttext
        except ImportError:
            raise ImportError(
                "fasttext required for bilingual scoring. "
                "Install with: pip install fasttext"
            )

        if not self.src_emb_path or not Path(self.src_emb_path).exists():
            raise FileNotFoundError(
                f"Source embedding not found: {self.src_emb_path}. "
                "Download with --download-embeddings or provide --src-emb."
            )
        if not self.tgt_emb_path or not Path(self.tgt_emb_path).exists():
            raise FileNotFoundError(
                f"Target embedding not found: {self.tgt_emb_path}. "
                "Download with --download-embeddings or provide --tgt-emb."
            )

        logger.info("Loading source embeddings from %s ...", self.src_emb_path)
        self.src_model = fasttext.load_model(str(self.src_emb_path))

        logger.info("Loading target embeddings from %s ...", self.tgt_emb_path)
        self.tgt_model = fasttext.load_model(str(self.tgt_emb_path))

        self._dim = self.src_model.get_dimension()
        logger.info(
            "Loaded embeddings: src_dim=%d, tgt_dim=%d",
            self._dim, self.tgt_model.get_dimension(),
        )

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------

    def train_mapping(
        self,
        parallel_pairs: List[Tuple[str, str]],
        n_refinement_iters: int = 5,
    ) -> None:
        """Learn a Procrustes mapping from source to target space.

        Args:
            parallel_pairs: List of (source_sentence, target_sentence) seed
                pairs.  Each sentence is tokenised by whitespace; the first
                word of each pair is used as a dictionary entry.  For best
                results, provide single-word pairs (a seed dictionary).
            n_refinement_iters: Number of Procrustes refinement iterations.
        """
        if self.src_model is None or self.tgt_model is None:
            raise RuntimeError("Call load_embeddings() first.")

        # Build word-level seed pairs from parallel sentences
        src_vecs, tgt_vecs = self._extract_seed_vectors(parallel_pairs)

        if len(src_vecs) < 10:
            logger.warning(
                "Only %d seed pairs extracted -- mapping quality may be poor.",
                len(src_vecs),
            )

        from bilingual_embeddings.alignment.mapping import OrthogonalMapper

        self.mapper = OrthogonalMapper(config={})

        # Iterative Procrustes refinement
        for i in range(n_refinement_iters):
            self.mapper.learn_mapping(
                np.array(src_vecs), np.array(tgt_vecs)
            )

            if i < n_refinement_iters - 1:
                # Re-extract seeds using CSLS in the new space
                src_vecs, tgt_vecs = self._refine_seeds(
                    parallel_pairs, top_k=min(len(parallel_pairs), 5000)
                )

        logger.info(
            "Trained %s mapping with %d seed pairs (%d refinement iters).",
            self.mapping_method, len(src_vecs), n_refinement_iters,
        )

    def _extract_seed_vectors(
        self, parallel_pairs: List[Tuple[str, str]]
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Extract aligned word vectors from parallel sentence pairs."""
        src_vecs: List[np.ndarray] = []
        tgt_vecs: List[np.ndarray] = []
        seen: set = set()

        for src_sent, tgt_sent in parallel_pairs:
            src_words = src_sent.strip().split()
            tgt_words = tgt_sent.strip().split()
            if not src_words or not tgt_words:
                continue

            # Use all aligned word positions (up to the shorter side)
            for sw, tw in zip(src_words, tgt_words):
                key = (sw.lower(), tw.lower())
                if key in seen:
                    continue
                seen.add(key)
                src_vecs.append(self.src_model.get_word_vector(sw))
                tgt_vecs.append(self.tgt_model.get_word_vector(tw))

        return src_vecs, tgt_vecs

    def _refine_seeds(
        self,
        parallel_pairs: List[Tuple[str, str]],
        top_k: int = 5000,
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Re-extract seeds by mapping source words and finding CSLS
        nearest neighbours in target space."""
        src_vecs: List[np.ndarray] = []
        tgt_vecs: List[np.ndarray] = []

        for src_sent, tgt_sent in parallel_pairs[:top_k]:
            src_words = src_sent.strip().split()
            tgt_words = tgt_sent.strip().split()
            if not src_words or not tgt_words:
                continue

            # Average word vectors and map
            src_avg = self._sentence_vector(src_words, lang='src')
            tgt_avg = self._sentence_vector(tgt_words, lang='tgt')

            if src_avg is not None and tgt_avg is not None:
                mapped = self.mapper.map(src_avg)
                src_vecs.append(mapped)
                tgt_vecs.append(tgt_avg)

        return src_vecs, tgt_vecs

    # ------------------------------------------------------------------
    # Encoding
    # ------------------------------------------------------------------

    def encode_sentences(
        self, sentences: List[str], lang: str
    ) -> np.ndarray:
        """Encode sentences as averaged word vectors.

        Args:
            sentences: List of raw text sentences.
            lang: ``'src'`` or ``'tgt'``.

        Returns:
            Array of shape ``(len(sentences), dim)``.
        """
        vectors = []
        for sent in sentences:
            words = sent.strip().split()
            vec = self._sentence_vector(words, lang)
            if vec is None:
                vec = np.zeros(self._dim)
            vectors.append(vec)
        return np.array(vectors)

    def _sentence_vector(
        self, words: List[str], lang: str
    ) -> Optional[np.ndarray]:
        """Average word vectors for one sentence, optionally mapping."""
        if not words:
            return None

        model = self.src_model if lang == 'src' else self.tgt_model
        if model is None:
            return None

        vecs = [model.get_word_vector(w) for w in words]
        avg = np.mean(vecs, axis=0)

        # Map source into target space
        if lang == 'src' and self.mapper is not None:
            avg = self.mapper.map(avg)

        return avg

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def compute_similarity(self, src_sent: str, tgt_sent: str) -> float:
        """Cosine similarity between one source and one target sentence."""
        src_vec = self.encode_sentences([src_sent], lang='src')[0]
        tgt_vec = self.encode_sentences([tgt_sent], lang='tgt')[0]
        return float(self._cosine(src_vec, tgt_vec))

    def compute_similarity_matrix(
        self, src_sents: List[str], tgt_sents: List[str]
    ) -> np.ndarray:
        """Compute full cosine similarity matrix ``(M x N)``."""
        src_embs = self.encode_sentences(src_sents, lang='src')
        tgt_embs = self.encode_sentences(tgt_sents, lang='tgt')

        # Normalise
        src_norms = np.linalg.norm(src_embs, axis=1, keepdims=True)
        tgt_norms = np.linalg.norm(tgt_embs, axis=1, keepdims=True)
        src_norms = np.where(src_norms == 0, 1, src_norms)
        tgt_norms = np.where(tgt_norms == 0, 1, tgt_norms)

        src_normed = src_embs / src_norms
        tgt_normed = tgt_embs / tgt_norms

        return src_normed @ tgt_normed.T

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_mapping(self, path: str) -> None:
        """Save the trained Procrustes mapping to disk."""
        if self.mapper is None:
            raise RuntimeError("No mapping to save -- call train_mapping() first.")
        # OrthogonalMapper.save writes an .npz file
        self.mapper.save(path)
        logger.info("Saved bilingual mapping to %s", path)

    def load_mapping(self, path: str) -> None:
        """Load a previously trained Procrustes mapping."""
        from bilingual_embeddings.alignment.mapping import OrthogonalMapper

        self.mapper = OrthogonalMapper(config={})
        self.mapper.load(path)
        logger.info("Loaded bilingual mapping from %s", path)
