"""
Word Sense Disambiguation for Bilingual Embeddings

Implements word sense disambiguation using WordNet and machine learning classifiers
to improve cross-lingual alignment quality.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

try:
    import nltk
    from nltk.corpus import wordnet as wn
    from nltk.corpus import stopwords
    from nltk import pos_tag, word_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import Pipeline
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class WordSenseDisambiguator:
    """
    Word sense disambiguation for improving bilingual alignment.

    Uses WordNet synsets and machine learning to disambiguate word senses,
    which can help in creating more accurate bilingual dictionaries.
    """

    def __init__(
        self,
        vectorizer_params: Optional[Dict] = None,
        download_resources: bool = True
    ):
        """
        Initialize the WSD system.

        Args:
            vectorizer_params: Parameters for TF-IDF vectorizer
            download_resources: Whether to download NLTK resources
        """
        if not NLTK_AVAILABLE:
            raise ImportError("NLTK is required for WSD. Install with: pip install nltk")

        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for WSD. Install with: pip install scikit-learn")

        if download_resources:
            self._download_nltk_resources()

        if vectorizer_params is None:
            vectorizer_params = {
                'stop_words': 'english',
                'ngram_range': (1, 2),
                'max_features': 10000
            }

        self.vectorizer_params = vectorizer_params
        self.classifiers = {}  # word -> (classifier, synsets)

    def _download_nltk_resources(self):
        """Download required NLTK resources."""
        resources = ['wordnet', 'omw-1.4', 'punkt', 'averaged_perceptron_tagger', 'stopwords']
        for resource in resources:
            try:
                nltk.download(resource, quiet=True)
            except Exception as e:
                print(f"Warning: Could not download {resource}: {e}")

    @staticmethod
    def get_wordnet_pos(treebank_tag: str) -> Optional[str]:
        """
        Convert Penn Treebank POS tag to WordNet POS tag.

        Args:
            treebank_tag: Penn Treebank POS tag

        Returns:
            WordNet POS tag or None
        """
        if treebank_tag.startswith('J'):
            return wn.ADJ
        elif treebank_tag.startswith('V'):
            return wn.VERB
        elif treebank_tag.startswith('N'):
            return wn.NOUN
        elif treebank_tag.startswith('R'):
            return wn.ADV
        else:
            return None

    def generate_training_examples(
        self,
        word: str,
        pos_tag: str
    ) -> List[Tuple[str, str]]:
        """
        Generate training examples from WordNet for a word.

        Args:
            word: Target word
            pos_tag: POS tag (Penn Treebank format)

        Returns:
            List of (example_sentence, sense_id) tuples
        """
        pos = self.get_wordnet_pos(pos_tag)
        if not pos:
            return []

        examples = []
        synsets = wn.synsets(word, pos=pos)

        for syn in synsets:
            sense_id = syn.name()
            for ex in syn.examples():
                examples.append((ex, sense_id))

            # Also use the definition as an example
            examples.append((syn.definition(), sense_id))

        return examples

    def train_classifier(
        self,
        word: str,
        pos_tag: str,
        min_examples: int = 5
    ) -> Optional[Tuple[Pipeline, List]]:
        """
        Train a WSD classifier for a specific word.

        Args:
            word: Target word
            pos_tag: POS tag
            min_examples: Minimum number of examples needed

        Returns:
            Tuple of (classifier, synsets) or None if insufficient data
        """
        data = self.generate_training_examples(word, pos_tag)

        if len(data) < min_examples:
            return None

        texts, labels = zip(*data)

        # Create and train classifier
        clf = Pipeline([
            ('tfidf', TfidfVectorizer(**self.vectorizer_params)),
            ('nb', MultinomialNB())
        ])

        clf.fit(texts, labels)

        # Get synsets
        pos = self.get_wordnet_pos(pos_tag)
        synsets = wn.synsets(word, pos=pos)

        # Cache the classifier
        self.classifiers[word] = (clf, synsets)

        return clf, synsets

    def disambiguate(
        self,
        word: str,
        context: str,
        pos_tag: Optional[str] = None,
        return_all: bool = False
    ) -> Optional[Dict]:
        """
        Disambiguate a word in context.

        Args:
            word: Word to disambiguate
            context: Context sentence
            pos_tag: POS tag (if None, will auto-detect)
            return_all: Whether to return all senses with probabilities

        Returns:
            Dictionary with sense information
        """
        # Auto-detect POS if not provided
        if pos_tag is None:
            tokens = word_tokenize(context)
            tagged = pos_tag(tokens)
            word_tags = [tag for w, tag in tagged if w.lower() == word.lower()]
            if not word_tags:
                return None
            pos_tag = word_tags[0]

        # Get or train classifier
        if word not in self.classifiers:
            result = self.train_classifier(word, pos_tag)
            if result is None:
                return None
        else:
            clf, synsets = self.classifiers[word]

        clf, synsets = self.classifiers[word]

        # Predict
        probs = clf.predict_proba([context])[0]
        results = list(zip(clf.classes_, probs))
        results.sort(key=lambda x: -x[1])

        # Format output
        output = {
            'word': word,
            'context': context,
            'best_sense': results[0][0],
            'best_probability': float(results[0][1])
        }

        if return_all:
            all_senses = []
            for sense_id, prob in results:
                syn = next((s for s in synsets if s.name() == sense_id), None)
                all_senses.append({
                    'sense_id': sense_id,
                    'definition': syn.definition() if syn else 'Unknown',
                    'probability': float(prob)
                })
            output['all_senses'] = all_senses

        return output

    def disambiguate_batch(
        self,
        contexts: List[Tuple[str, str]],
        pos_tag: Optional[str] = None
    ) -> List[Optional[Dict]]:
        """
        Disambiguate a batch of (word, context) pairs.

        Args:
            contexts: List of (word, context) tuples
            pos_tag: POS tag to use for all words

        Returns:
            List of disambiguation results
        """
        results = []
        for word, context in contexts:
            result = self.disambiguate(word, context, pos_tag=pos_tag)
            results.append(result)
        return results

    def get_sense_embeddings(
        self,
        word: str,
        embeddings: np.ndarray,
        vocab: Dict[str, int],
        contexts: List[str],
        pos_tag: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Get separate embeddings for different senses of a word.

        Args:
            word: Target word
            embeddings: Full embeddings matrix
            vocab: Vocabulary mapping
            contexts: List of contexts where the word appears
            pos_tag: POS tag

        Returns:
            Dictionary mapping sense IDs to averaged embeddings
        """
        if word not in vocab:
            return {}

        word_idx = vocab[word]
        base_embedding = embeddings[word_idx]

        # Disambiguate all contexts
        sense_to_contexts = defaultdict(list)
        for context in contexts:
            result = self.disambiguate(word, context, pos_tag=pos_tag)
            if result:
                sense_to_contexts[result['best_sense']].append(context)

        # For now, return the base embedding for each sense
        # In a more sophisticated version, we could use contextual embeddings
        sense_embeddings = {}
        for sense_id in sense_to_contexts:
            sense_embeddings[sense_id] = base_embedding.copy()

        return sense_embeddings

    def improve_dictionary(
        self,
        src_word: str,
        tgt_candidates: List[str],
        src_contexts: List[str],
        tgt_contexts: List[List[str]],
        src_embeddings: np.ndarray,
        tgt_embeddings: np.ndarray,
        src_vocab: Dict[str, int],
        tgt_vocab: Dict[str, int]
    ) -> List[Tuple[str, float]]:
        """
        Improve dictionary translation by considering word senses.

        Args:
            src_word: Source word
            tgt_candidates: Candidate translations
            src_contexts: Contexts for source word
            tgt_contexts: Contexts for each target candidate
            src_embeddings: Source embeddings
            tgt_embeddings: Target embeddings
            src_vocab: Source vocabulary
            tgt_vocab: Target vocabulary

        Returns:
            Ranked list of (candidate, score) tuples
        """
        # Get sense-specific embeddings for source
        src_sense_embs = self.get_sense_embeddings(
            src_word, src_embeddings, src_vocab, src_contexts
        )

        # Get sense-specific embeddings for each candidate
        candidates_scores = []
        for i, tgt_word in enumerate(tgt_candidates):
            tgt_sense_embs = self.get_sense_embeddings(
                tgt_word, tgt_embeddings, tgt_vocab, tgt_contexts[i]
            )

            # Compute similarity between sense embeddings
            # Simple approach: average similarity across senses
            similarities = []
            for src_sense_emb in src_sense_embs.values():
                for tgt_sense_emb in tgt_sense_embs.values():
                    sim = np.dot(src_sense_emb, tgt_sense_emb) / (
                        np.linalg.norm(src_sense_emb) * np.linalg.norm(tgt_sense_emb) + 1e-8
                    )
                    similarities.append(sim)

            avg_sim = np.mean(similarities) if similarities else 0.0
            candidates_scores.append((tgt_word, float(avg_sim)))

        # Sort by score
        candidates_scores.sort(key=lambda x: -x[1])
        return candidates_scores
