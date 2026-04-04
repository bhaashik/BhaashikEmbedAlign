"""Sentence matching using similarity measures and embeddings."""

from typing import List, Tuple, Optional, Dict, Any, Callable
import numpy as np
import logging
from pathlib import Path


class SimilarityScorer:
    """
    Compute sentence similarity using various methods.

    Supports multiple backends: LaBSE, LASER, sentence-transformers, etc.
    """

    def __init__(self,
                 model_type: str = 'labse',
                 model_name: Optional[str] = None,
                 device: str = 'cpu',
                 bilingual_scorer=None):
        """
        Initialize similarity scorer.

        Args:
            model_type: Type of model (labse, laser, sentence-transformers,
                fasttext, bilingual)
            model_name: Specific model name
            device: Device to use (cpu, cuda)
            bilingual_scorer: Pre-configured ``BilingualSentenceScorer``
                instance (used when *model_type* is ``'bilingual'``).
        """
        self.model_type = model_type.lower()
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self.bilingual_scorer = bilingual_scorer
        self.logger = logging.getLogger(__name__)

        self._load_model()

    def _load_model(self) -> None:
        """Load similarity model."""

        if self.model_type == 'labse':
            self._load_labse()

        elif self.model_type == 'laser':
            self._load_laser()

        elif self.model_type == 'sentence-transformers':
            self._load_sentence_transformers()

        elif self.model_type == 'fasttext':
            self._load_fasttext()

        elif self.model_type == 'bilingual':
            self._load_bilingual()

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _load_labse(self) -> None:
        """Load LaBSE model."""
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            model_name = self.model_name or 'sentence-transformers/LaBSE'

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()

            self.logger.info(f"Loaded LaBSE model: {model_name}")

        except ImportError:
            raise ImportError("transformers and torch required. Install with: pip install transformers torch")

    def _load_laser(self) -> None:
        """Load LASER model."""
        try:
            from laserembeddings import Laser

            self.model = Laser()
            self.logger.info("Loaded LASER model")

        except ImportError:
            raise ImportError("laserembeddings required. Install with: pip install laserembeddings")

    def _load_sentence_transformers(self) -> None:
        """Load sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer

            model_name = self.model_name or 'paraphrase-multilingual-MiniLM-L12-v2'
            self.model = SentenceTransformer(model_name, device=self.device)

            self.logger.info(f"Loaded sentence-transformers model: {model_name}")

        except ImportError:
            raise ImportError("sentence-transformers required. Install with: pip install sentence-transformers")

    def _load_fasttext(self) -> None:
        """Load FastText model."""
        try:
            import fasttext
        except ImportError:
            raise ImportError("fasttext required. Install with: pip install fasttext")

        model_name = self.model_name or 'lid.176.bin'
        model_path = Path(model_name)
        if not model_path.exists():
            raise FileNotFoundError(f"FastText model not found at {model_path}. "
                                    "Provide a valid model_name path.")

        self.model = fasttext.load_model(str(model_path))
        self.logger.info(f"Loaded FastText model from {model_path}")

    def _load_bilingual(self) -> None:
        """Load bilingual scorer (pre-configured BilingualSentenceScorer)."""
        if self.bilingual_scorer is None:
            raise ValueError(
                "bilingual model_type requires a BilingualSentenceScorer "
                "instance passed via bilingual_scorer parameter."
            )
        self.model = self.bilingual_scorer
        self.logger.info("Loaded bilingual sentence scorer")

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts to embeddings.

        Args:
            texts: List of texts

        Returns:
            Array of embeddings (n_texts x embedding_dim)
        """
        if self.model_type == 'labse':
            return self._encode_labse(texts)

        elif self.model_type == 'laser':
            return self._encode_laser(texts)

        elif self.model_type == 'sentence-transformers':
            return self._encode_sentence_transformers(texts)

        elif self.model_type == 'fasttext':
            return self._encode_fasttext(texts)

        elif self.model_type == 'bilingual':
            return self._encode_bilingual(texts)

    def _encode_labse(self, texts: List[str]) -> np.ndarray:
        """Encode with LaBSE."""
        import torch

        embeddings = []

        with torch.no_grad():
            for text in texts:
                inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                outputs = self.model(**inputs)
                # Mean pooling
                embedding = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                embeddings.append(embedding[0])

        return np.array(embeddings)

    def _encode_laser(self, texts: List[str]) -> np.ndarray:
        """Encode with LASER."""
        # LASER requires language specification
        # For simplicity, trying with default
        return np.array([self.model.embed_sentences([text], lang='en')[0] for text in texts])

    def _encode_sentence_transformers(self, texts: List[str]) -> np.ndarray:
        """Encode with sentence-transformers."""
        return self.model.encode(texts, convert_to_numpy=True)

    def _encode_fasttext(self, texts: List[str]) -> np.ndarray:
        """Encode with FastText sentence vectors (average of word vectors)."""
        return np.array([self.model.get_sentence_vector(text) for text in texts])

    def _encode_bilingual(self, texts: List[str]) -> np.ndarray:
        """Encode with BilingualSentenceScorer (source language assumed)."""
        return self.bilingual_scorer.encode_sentences(texts, lang='src')

    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute similarity between two texts.

        Args:
            text1: First text
            text2: Second text

        Returns:
            Similarity score (cosine similarity)
        """
        emb1 = self.encode([text1])[0]
        emb2 = self.encode([text2])[0]

        # Cosine similarity
        similarity = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

        return float(similarity)

    def compute_similarity_matrix(self,
                                   texts1: List[str],
                                   texts2: List[str]) -> np.ndarray:
        """
        Compute similarity matrix between two lists of texts.

        Args:
            texts1: First list of texts (source)
            texts2: Second list of texts (target)

        Returns:
            Similarity matrix (len(texts1) x len(texts2))
        """
        # Bilingual scorer encodes src/tgt separately in different spaces
        if self.model_type == 'bilingual' and self.bilingual_scorer is not None:
            return self.bilingual_scorer.compute_similarity_matrix(texts1, texts2)

        emb1 = self.encode(texts1)
        emb2 = self.encode(texts2)

        # Normalize embeddings
        emb1_norm = emb1 / np.linalg.norm(emb1, axis=1, keepdims=True)
        emb2_norm = emb2 / np.linalg.norm(emb2, axis=1, keepdims=True)

        # Compute cosine similarity matrix
        similarity_matrix = emb1_norm @ emb2_norm.T

        return similarity_matrix


class SentenceMatcher:
    """Match sentences using similarity measures."""

    def __init__(self,
                 scorer: Optional[SimilarityScorer] = None,
                 similarity_threshold: float = 0.5,
                 length_ratio_threshold: float = 3.0):
        """
        Initialize sentence matcher.

        Args:
            scorer: Similarity scorer instance
            similarity_threshold: Minimum similarity for match
            length_ratio_threshold: Maximum length ratio for candidates
        """
        self.scorer = scorer or SimilarityScorer()
        self.similarity_threshold = similarity_threshold
        self.length_ratio_threshold = length_ratio_threshold
        self.logger = logging.getLogger(__name__)

    def match_pairs(self,
                    source_sentences: List[str],
                    target_sentences: List[str]) -> List[Tuple[int, int, float]]:
        """
        Match source and target sentences.

        Args:
            source_sentences: List of source sentences
            target_sentences: List of target sentences

        Returns:
            List of (source_idx, target_idx, similarity) tuples
        """
        # Compute similarity matrix
        similarity_matrix = self.scorer.compute_similarity_matrix(
            source_sentences,
            target_sentences
        )

        matches = []
        used_target = set()

        # Greedy matching: for each source, find best target
        for src_idx in range(len(source_sentences)):
            best_tgt_idx = -1
            best_similarity = self.similarity_threshold

            for tgt_idx in range(len(target_sentences)):
                if tgt_idx in used_target:
                    continue

                # Check length ratio
                src_len = len(source_sentences[src_idx])
                tgt_len = len(target_sentences[tgt_idx])
                ratio = max(src_len, tgt_len) / max(min(src_len, tgt_len), 1)

                if ratio > self.length_ratio_threshold:
                    continue

                similarity = similarity_matrix[src_idx, tgt_idx]

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_tgt_idx = tgt_idx

            if best_tgt_idx >= 0:
                matches.append((src_idx, best_tgt_idx, best_similarity))
                used_target.add(best_tgt_idx)

        return matches

    def find_best_match(self,
                        query_sentence: str,
                        candidate_sentences: List[str]) -> Tuple[int, float]:
        """
        Find best match for query sentence.

        Args:
            query_sentence: Query sentence
            candidate_sentences: List of candidate sentences

        Returns:
            Tuple of (best_index, similarity_score)
        """
        if not candidate_sentences:
            return (-1, 0.0)

        similarities = []

        for candidate in candidate_sentences:
            sim = self.scorer.compute_similarity(query_sentence, candidate)
            similarities.append(sim)

        best_idx = int(np.argmax(similarities))
        best_score = similarities[best_idx]

        if best_score >= self.similarity_threshold:
            return (best_idx, best_score)
        else:
            return (-1, 0.0)

    def realign_pairs(self,
                      pairs: List[Tuple[str, str]],
                      window_size: int = 5) -> List[Tuple[str, str]]:
        """
        Realign pairs using similarity matching with sliding window.

        Args:
            pairs: List of possibly misaligned pairs
            window_size: Window size for candidate search

        Returns:
            List of realigned pairs
        """
        source_sentences = [src for src, _ in pairs]
        target_sentences = [tgt for _, tgt in pairs]

        realigned = []

        for i, src in enumerate(source_sentences):
            # Define search window
            start = max(0, i - window_size)
            end = min(len(target_sentences), i + window_size + 1)

            candidates = target_sentences[start:end]

            if candidates:
                best_local_idx, similarity = self.find_best_match(src, candidates)

                if best_local_idx >= 0:
                    best_global_idx = start + best_local_idx
                    realigned.append((src, target_sentences[best_global_idx]))
                else:
                    # No good match found, keep original if within bounds
                    if i < len(target_sentences):
                        realigned.append((src, target_sentences[i]))

        return realigned

    def detect_missing_pairs(self,
                             source_sentences: List[str],
                             target_sentences: List[str]) -> Dict[str, List[int]]:
        """
        Detect sentences without good matches.

        Args:
            source_sentences: Source sentences
            target_sentences: Target sentences

        Returns:
            Dictionary with 'missing_source' and 'missing_target' indices
        """
        matches = self.match_pairs(source_sentences, target_sentences)

        matched_source = {m[0] for m in matches}
        matched_target = {m[1] for m in matches}

        missing = {
            'missing_source': [i for i in range(len(source_sentences)) if i not in matched_source],
            'missing_target': [i for i in range(len(target_sentences)) if i not in matched_target]
        }

        return missing
