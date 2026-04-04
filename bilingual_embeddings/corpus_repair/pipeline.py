"""Unified pipeline for corpus repair and normalization."""

from typing import List, Tuple, Dict, Any, Optional, Callable
from pathlib import Path
import logging
import json

from bilingual_embeddings.corpus_repair.detector import (
    OrientationDetector,
    DelimiterDetector,
    NoiseDetector
)
from bilingual_embeddings.corpus_repair.matcher import (
    SentenceMatcher,
    SimilarityScorer
)
from bilingual_embeddings.corpus_repair.corrector import (
    PairCorrector,
    SentenceSplitter,
    SentenceJoiner
)
from bilingual_embeddings.corpus_repair.sentence_aligner import (
    DPSentenceAligner,
    AlignmentResult,
    split_multi_sentence_lines,
)


class RepairConfig:
    """Configuration for corpus repair pipeline."""

    def __init__(self):
        """Initialize with default configuration."""
        self.config = {
            # Language settings
            'source_lang': 'en',
            'target_lang': 'hi',

            # File naming
            'source_suffix': None,  # Will be set from source_lang if not provided
            'target_suffix': None,  # Will be set from target_lang if not provided

            # Delimiter detection and normalization
            'detect_delimiter': True,
            'target_delimiter': '\t',

            # Orientation detection
            'detect_orientation': True,
            'fix_orientation': True,
            'fix_per_line_orientation': True,  # Check and fix swapped pairs line-by-line

            # Noise detection and removal
            'remove_noise': True,
            'min_length': 3,
            'max_length': 1000,
            'max_length_ratio': 3.0,
            'remove_duplicates': True,

            # Similarity matching
            'use_similarity_matching': True,
            'similarity_model': 'labse',  # labse, laser, sentence-transformers
            'similarity_threshold': 0.5,
            'similarity_model_device': 'cpu',

            # Split/join correction
            'fix_splits': True,
            'fix_joins': True,

            # Missing translation detection
            'detect_missing': True,
            'remove_missing': True,

            # Realignment
            'realign_pairs': True,
            'realignment_window': 5,

            # Language identification (optional, injected)
            'lang_identifier': None,

            # DP sentence alignment
            'alignment_method': 'line',   # 'line' (legacy) or 'dp' (new DP aligner)
            'gap_penalty': 0.3,
            'merge_penalty': 0.1,
            'split_penalty': 0.1,
            'sentence_splitting': True,   # split multi-sentence lines before DP

            # Bilingual embedding scorer
            'bilingual_emb_src': None,    # path to source FastText .bin
            'bilingual_emb_tgt': None,    # path to target FastText .bin
            'bilingual_mapping_path': None,  # path to save/load Procrustes mapping
            'download_embeddings': False,

            # Output settings
            'output_format': 'standard',  # standard (separate files) or combined (tsv)
            'min_confidence': 0.7,
        }

    def load(self, config_dict: Dict[str, Any]) -> None:
        """Load configuration from dictionary."""
        self.config.update(config_dict)

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value."""
        return self.config.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Set configuration value."""
        self.config[key] = value


class CorpusRepairPipeline:
    """
    Unified pipeline for repairing mixed-up parallel corpora.

    Handles:
    - Orientation detection and fixing (source-target vs target-source)
    - Delimiter detection and normalization
    - Noise removal
    - Missing translation detection
    - Split/joined sentence correction
    - Similarity-based realignment
    - Standardized output format
    """

    def __init__(self,
                 config: Optional[RepairConfig] = None,
                 lang_identifier: Optional[Callable] = None):
        """
        Initialize repair pipeline.

        Args:
            config: RepairConfig instance
            lang_identifier: Optional language identification function
        """
        self.config = config or RepairConfig()

        # Inject language identifier
        if lang_identifier:
            self.config.set('lang_identifier', lang_identifier)

        self.logger = logging.getLogger(__name__)

        # Initialize components
        self._init_components()

        # Statistics
        self.stats = {}

    def _init_components(self) -> None:
        """Initialize pipeline components."""

        # Detectors
        self.orientation_detector = OrientationDetector(
            source_lang=self.config.get('source_lang'),
            target_lang=self.config.get('target_lang'),
            lang_identifier=self.config.get('lang_identifier')
        )

        self.delimiter_detector = DelimiterDetector()

        self.noise_detector = NoiseDetector(
            min_length=self.config.get('min_length'),
            max_length=self.config.get('max_length'),
            max_length_ratio=self.config.get('max_length_ratio')
        )

        # Matcher (initialized on demand due to model loading)
        self.matcher = None
        self.scorer = None

        # DP sentence aligner (initialized on demand)
        self.dp_aligner = None
        self.bilingual_scorer = None

        # Corrector
        self.corrector = PairCorrector(
            lang_identifier=self.config.get('lang_identifier'),
            source_lang=self.config.get('source_lang'),
            target_lang=self.config.get('target_lang')
        )

    def _init_matcher(self) -> None:
        """Initialize similarity matcher (lazy loading)."""
        if not self.config.get('use_similarity_matching'):
            return

        try:
            self.scorer = SimilarityScorer(
                model_type=self.config.get('similarity_model', 'labse'),
                device=self.config.get('similarity_model_device', 'cpu')
            )

            self.matcher = SentenceMatcher(
                scorer=self.scorer,
                similarity_threshold=self.config.get('similarity_threshold'),
                length_ratio_threshold=self.config.get('max_length_ratio')
            )

            self.corrector.matcher = self.matcher

            self.logger.info(f"Initialized similarity matcher with {self.config.get('similarity_model')}")

        except Exception as e:
            self.logger.warning(f"Could not initialize similarity matcher: {e}")
            self.matcher = None

    def _init_dp_aligner(self) -> None:
        """Initialize the DP sentence aligner with a bilingual or fallback scorer."""
        if self.dp_aligner is not None:
            return

        scorer = self._get_or_create_scorer()
        if scorer is None:
            self.logger.warning(
                "Cannot initialise DP aligner -- no scorer available. "
                "Falling back to line-by-line alignment."
            )
            return

        self.dp_aligner = DPSentenceAligner(
            scorer=scorer,
            gap_penalty=self.config.get('gap_penalty', 0.3),
            merge_penalty=self.config.get('merge_penalty', 0.1),
            split_penalty=self.config.get('split_penalty', 0.1),
        )
        self.logger.info("Initialised DP sentence aligner.")

    def _get_or_create_scorer(self):
        """Return a scorer suitable for DP alignment.

        Prefers the bilingual scorer when FastText vectors are available;
        falls back to the generic ``SimilarityScorer``.
        """
        # Try bilingual scorer first
        try:
            scorer = self._try_bilingual_scorer()
            if scorer is not None:
                return scorer
        except Exception as e:
            self.logger.warning("Bilingual scorer unavailable: %s", e)

        # Fallback: use existing similarity scorer
        if self.scorer is not None:
            return self.scorer

        if self.config.get('use_similarity_matching'):
            self._init_matcher()
            return self.scorer

        return None

    def _try_bilingual_scorer(self):
        """Attempt to build a ``BilingualSentenceScorer``."""
        from bilingual_embeddings.corpus_repair.bilingual_scorer import (
            BilingualSentenceScorer,
        )
        from bilingual_embeddings.corpus_repair.download import (
            ensure_fasttext_vectors,
        )

        src_lang = self.config.get('source_lang')
        tgt_lang = self.config.get('target_lang')
        download = self.config.get('download_embeddings', False)

        src_path = ensure_fasttext_vectors(
            src_lang,
            emb_path=self.config.get('bilingual_emb_src'),
            download=download,
        )
        tgt_path = ensure_fasttext_vectors(
            tgt_lang,
            emb_path=self.config.get('bilingual_emb_tgt'),
            download=download,
        )

        if not src_path or not tgt_path:
            return None

        scorer = BilingualSentenceScorer(
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            src_emb_path=src_path,
            tgt_emb_path=tgt_path,
        )
        scorer.load_embeddings()

        # Load or train mapping
        mapping_path = self.config.get('bilingual_mapping_path')
        if mapping_path and Path(mapping_path).exists():
            scorer.load_mapping(mapping_path)
        else:
            self.logger.info(
                "No pre-trained mapping found -- will train on-the-fly "
                "from parallel data during alignment."
            )
            # Mapping will be trained lazily when pairs are available

        self.bilingual_scorer = scorer
        return scorer

    def load_pairs(self, file_path: str) -> List[Tuple[str, str]]:
        """
        Load pairs from file.

        Args:
            file_path: Path to corpus file

        Returns:
            List of (text1, text2) pairs
        """
        # Detect delimiter
        if self.config.get('detect_delimiter'):
            delimiter_info = self.delimiter_detector.detect_delimiter(file_path)
            self.logger.info(f"Detected delimiter: {delimiter_info['type']} "
                           f"(confidence: {delimiter_info['confidence']:.2f})")
        else:
            delimiter_info = {'type': 'tab', 'pattern': '\t'}

        pairs = []

        with open(file_path, 'r', encoding='utf-8') as f:
            if delimiter_info['type'] == 'blank_line':
                current_pair = []

                for line in f:
                    line = line.strip()

                    if line:
                        current_pair.append(line)

                    if len(current_pair) == 2:
                        pairs.append(tuple(current_pair))
                        current_pair = []

            elif delimiter_info['pattern']:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split(delimiter_info['pattern'])
                        if len(parts) >= 2:
                            pairs.append((parts[0].strip(), parts[1].strip()))

        self.logger.info(f"Loaded {len(pairs)} pairs from {file_path}")
        return pairs

    def repair(self, pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """
        Repair corpus pairs.

        Args:
            pairs: List of potentially problematic pairs

        Returns:
            List of repaired pairs
        """
        self.stats = {'initial_pairs': len(pairs)}

        # Step 1: Detect and fix orientation
        if self.config.get('detect_orientation'):
            orientation = self.orientation_detector.detect_orientation(pairs)
            self.stats['orientation'] = orientation
            self.logger.info(f"Detected orientation: {orientation}")

            if self.config.get('fix_orientation'):
                pairs = self.corrector.fix_orientation(pairs, orientation)
                self.logger.info("Fixed orientation")

        # Step 1b: Per-line orientation fix (for mixed-up files even if global orientation seems normal)
        if self.config.get('fix_per_line_orientation') and self.config.get('lang_identifier'):
            self.logger.info("Checking per-line orientation...")
            pairs_before = len(pairs)
            # Force 'mixed' mode to check each pair individually
            pairs = self.corrector.fix_orientation(
                pairs,
                'mixed',
                source_lang=self.config.get('source_lang'),
                target_lang=self.config.get('target_lang')
            )
            self.stats['per_line_orientation_fixed'] = True
            self.logger.info(f"Per-line orientation check complete")

        # Step 2: DP sentence alignment (replaces simple zip + greedy matching)
        if self.config.get('alignment_method') == 'dp':
            pairs = self._run_dp_alignment(pairs)

        # Step 3: Detect noise
        if self.config.get('remove_noise'):
            noise_indices = self.noise_detector.detect_noise(pairs)

            total_noise = sum(len(indices) for indices in noise_indices.values())
            self.stats['noise_detected'] = total_noise
            self.logger.info(f"Detected {total_noise} noisy pairs")

            for noise_type, indices in noise_indices.items():
                if indices:
                    self.logger.info(f"  {noise_type}: {len(indices)}")

            pairs = self.corrector.remove_noise(pairs, noise_indices)
            self.stats['after_noise_removal'] = len(pairs)

        # Step 4: Detect missing translations
        if self.config.get('detect_missing') and self.config.get('lang_identifier'):
            missing_indices = self.noise_detector.detect_missing_translations(
                pairs,
                self.config.get('lang_identifier')
            )

            self.stats['missing_translations'] = len(missing_indices)
            self.logger.info(f"Detected {len(missing_indices)} pairs with missing translations")

            if self.config.get('remove_missing'):
                pairs = self.corrector.fix_missing_translations(pairs, missing_indices)
                self.stats['after_missing_removal'] = len(pairs)

        # Step 5: Fix splits and joins
        if self.config.get('fix_splits') or self.config.get('fix_joins'):
            source_texts = [src for src, _ in pairs]
            target_texts = [tgt for _, tgt in pairs]

            split_indices = self.noise_detector.detect_split_sentences(source_texts)
            joined_indices = self.noise_detector.detect_joined_sentences(source_texts)

            self.stats['split_sentences'] = len(split_indices)
            self.stats['joined_sentences'] = len(joined_indices)

            if split_indices or joined_indices:
                self.logger.info(f"Detected {len(split_indices)} split and "
                               f"{len(joined_indices)} joined sentences")

                # Initialize matcher if needed for realignment
                if self.matcher is None and self.config.get('use_similarity_matching'):
                    self._init_matcher()

                pairs = self.corrector.fix_splits_and_joins(
                    pairs,
                    split_indices,
                    joined_indices
                )

                self.stats['after_split_join_fix'] = len(pairs)

        # Step 6: Realign using similarity matching (skipped if DP was used)
        if (self.config.get('realign_pairs')
                and self.config.get('use_similarity_matching')
                and self.config.get('alignment_method') != 'dp'):
            if self.matcher is None:
                self._init_matcher()

            if self.matcher:
                self.logger.info("Realigning pairs using similarity matching...")

                source_sents = [src for src, _ in pairs]
                target_sents = [tgt for _, tgt in pairs]

                pairs = self.corrector.realign_with_matcher(source_sents, target_sents)

                self.stats['after_realignment'] = len(pairs)
                self.logger.info(f"Realigned to {len(pairs)} pairs")

        self.stats['final_pairs'] = len(pairs)

        return pairs

    def _run_dp_alignment(
        self, pairs: List[Tuple[str, str]]
    ) -> List[Tuple[str, str]]:
        """Run DP sentence alignment on the current pairs.

        Includes optional sentence splitting and block-reversal detection.
        """
        self.logger.info("Running DP sentence alignment ...")
        self._init_dp_aligner()

        if self.dp_aligner is None:
            self.logger.warning(
                "DP aligner not available -- keeping original pairs."
            )
            return pairs

        src_sents = [src for src, _ in pairs]
        tgt_sents = [tgt for _, tgt in pairs]

        # Optional: sentence splitting
        if self.config.get('sentence_splitting'):
            src_sents = split_multi_sentence_lines(src_sents)
            tgt_sents = split_multi_sentence_lines(tgt_sents)
            self.logger.info(
                "After sentence splitting: %d src, %d tgt sentences.",
                len(src_sents), len(tgt_sents),
            )
            self.stats['src_after_splitting'] = len(src_sents)
            self.stats['tgt_after_splitting'] = len(tgt_sents)

        # Train bilingual mapping on-the-fly if needed
        if (self.bilingual_scorer is not None
                and self.bilingual_scorer.mapper is None
                and pairs):
            self.logger.info(
                "Training bilingual mapping on %d parallel pairs ...",
                len(pairs),
            )
            self.bilingual_scorer.train_mapping(pairs)

            # Persist mapping for reuse
            mapping_path = self.config.get('bilingual_mapping_path')
            if mapping_path:
                self.bilingual_scorer.save_mapping(mapping_path)

        # Run DP alignment
        result: AlignmentResult = self.dp_aligner.align(src_sents, tgt_sents)

        self.stats['dp_aligned_pairs'] = result.n_aligned
        self.stats['dp_unmatched_source'] = len(result.unmatched_source)
        self.stats['dp_unmatched_target'] = len(result.unmatched_target)
        self.stats['dp_reversed_blocks'] = result.reversed_blocks

        if result.confidence_scores:
            self.stats['dp_avg_confidence'] = round(
                sum(result.confidence_scores) / len(result.confidence_scores), 4
            )

        self.logger.info(
            "DP alignment: %d pairs (avg confidence %.3f), "
            "%d unmatched src, %d unmatched tgt, %d reversed blocks.",
            result.n_aligned,
            self.stats.get('dp_avg_confidence', 0),
            len(result.unmatched_source),
            len(result.unmatched_target),
            result.reversed_blocks,
        )

        return result.pairs

    def repair_file(self,
                    input_path: str,
                    output_source: str,
                    output_target: str) -> None:
        """
        Repair corpus from file and save to standard format.

        Args:
            input_path: Input file path
            output_source: Output source file path
            output_target: Output target file path
        """
        # Load pairs
        pairs = self.load_pairs(input_path)

        # Repair
        repaired_pairs = self.repair(pairs)

        # Save in standard format
        self.save_standard_format(repaired_pairs, output_source, output_target)

        # Log statistics
        self._log_stats()

    def save_standard_format(self,
                             pairs: List[Tuple[str, str]],
                             source_path: str,
                             target_path: str) -> None:
        """
        Save pairs in standard SMT format.

        Args:
            pairs: List of (source, target) pairs
            source_path: Output source file path
            target_path: Output target file path
        """
        # Ensure output directories exist
        Path(source_path).parent.mkdir(parents=True, exist_ok=True)
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)

        # Write source file
        with open(source_path, 'w', encoding='utf-8') as f:
            for src, _ in pairs:
                f.write(src + '\n')

        # Write target file
        with open(target_path, 'w', encoding='utf-8') as f:
            for _, tgt in pairs:
                f.write(tgt + '\n')

        self.logger.info(f"Saved {len(pairs)} pairs to:")
        self.logger.info(f"  Source: {source_path}")
        self.logger.info(f"  Target: {target_path}")

    def _log_stats(self) -> None:
        """Log pipeline statistics."""
        self.logger.info("=" * 60)
        self.logger.info("Corpus Repair Statistics")
        self.logger.info("=" * 60)

        for key, value in self.stats.items():
            self.logger.info(f"{key:30s}: {value}")

        if 'initial_pairs' in self.stats and 'final_pairs' in self.stats:
            retention = (self.stats['final_pairs'] / self.stats['initial_pairs']) * 100
            self.logger.info(f"{'Retention rate':30s}: {retention:.1f}%")

        self.logger.info("=" * 60)

    def save_stats(self, output_path: str) -> None:
        """Save statistics to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.stats, f, indent=2)

    def get_filename_with_lang_code(self,
                                     base_name: str,
                                     lang_code: str,
                                     script: Optional[str] = None) -> str:
        """
        Generate filename with language code.

        Args:
            base_name: Base filename
            lang_code: Language code (2-3 letters)
            script: Optional script name (e.g., 'Deva' for Devanagari)

        Returns:
            Filename with language code

        Example:
            >>> get_filename_with_lang_code('corpus', 'hi', 'Deva')
            'corpus.hi-Deva.txt'
        """
        base = Path(base_name).stem
        ext = Path(base_name).suffix or '.txt'

        if script:
            lang_suffix = f"{lang_code}-{script}"
        else:
            lang_suffix = lang_code

        return f"{base}.{lang_suffix}{ext}"
