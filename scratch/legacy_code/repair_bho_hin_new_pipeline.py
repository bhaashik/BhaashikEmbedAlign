"""
Repair Bhojpuri-Hindi Parallel Corpus with Custom Bilingual Embeddings

Uses the project's own bilingual embedding framework (FastText + Procrustes
mapping) trained on FLORES+ parallel data + previously repaired Part-1 corpus
as the primary scoring method for DP sentence alignment.

Reusable for any low-resource language pair by swapping marker dictionaries
and FLORES language codes.

Usage:
    python repair_bho_hin_new_pipeline.py
    python repair_bho_hin_new_pipeline.py --skip-training   # reuse saved models
    python repair_bho_hin_new_pipeline.py --parts 2         # only Part-2
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import argparse
import json
import logging
import re
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project root (all paths relative to this)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# WX transliteration helpers (copied from repair_all_corpora_with_langid.py)
# ---------------------------------------------------------------------------
try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    HAS_TRANSLITERATION = True
except ImportError:
    logger.warning("indic-transliteration not available. WX conversion disabled.")
    HAS_TRANSLITERATION = False


def is_devanagari(text: str) -> bool:
    return any('\u0900' <= c <= '\u097F' for c in text)


def convert_wx_to_devanagari(text: str, lang_code: str) -> str:
    if not HAS_TRANSLITERATION:
        return text
    if is_devanagari(text):
        return text
    if not any('a' <= c.lower() <= 'z' for c in text):
        return text
    try:
        return transliterate(text, sanscript.WX, sanscript.DEVANAGARI)
    except Exception:
        return text


def normalize_text(text: str) -> str:
    return ' '.join(text.strip().split())


# ===================================================================
# 1. BinaryLangDetector -- reusable for any pair
# ===================================================================

class BinaryLangDetector:
    """Binary language detector that discriminates only between two languages.

    Unlike IndicLangDetector (which scores across 4 Indic languages), this
    only considers the two target languages, giving sharper discrimination.

    Args:
        lang1_code: ISO code for language 1 (e.g. 'bho').
        lang1_markers: List of distinctive marker strings for language 1.
        lang2_code: ISO code for language 2 (e.g. 'hin').
        lang2_markers: List of distinctive marker strings for language 2.
    """

    def __init__(
        self,
        lang1_code: str,
        lang1_markers: List[str],
        lang2_code: str,
        lang2_markers: List[str],
    ):
        self.lang1_code = lang1_code
        self.lang2_code = lang2_code
        self.lang1_markers = set(lang1_markers)
        self.lang2_markers = set(lang2_markers)

    def __call__(self, text: str) -> Tuple[str, float]:
        return self.identify(text)

    def identify(self, text: str) -> Tuple[str, float]:
        if not text:
            return ('unknown', 0.0)

        count1 = sum(1 for m in self.lang1_markers if m in text)
        count2 = sum(1 for m in self.lang2_markers if m in text)
        total = count1 + count2

        if total == 0:
            return ('unknown', 0.0)

        if count1 >= count2:
            return (self.lang1_code, count1 / total)
        else:
            return (self.lang2_code, count2 / total)


# Pre-defined marker sets (from IndicLangDetector)
BHOJPURI_MARKERS = [
    'बा', 'बाड़े', 'बाड़ी', 'बानी', 'रहल', 'भइल',
    'गइल', 'करत', 'जात', 'आवत', 'जाला', 'आइल',
    'हमनी', 'रउआ', 'ऊ', 'इ', 'केहू', 'कुछ',
    'खातिर', 'लेखा',
]

HINDI_MARKERS = [
    'है', 'हैं', 'था', 'थे', 'थी', 'थीं', 'हुआ', 'हुई', 'हुए',
    'गया', 'गई', 'गए', 'रहा', 'रही', 'रहे',
    'किया', 'किए', 'लिया', 'लिए', 'दिया', 'दिए',
    'होता', 'होती', 'होते', 'जाता', 'जाती', 'जाते',
    'करता', 'करती', 'करते', 'देता', 'देती', 'देते',
    'सकता', 'सकती', 'सकते', 'चाहिए', 'पड़ता',
    'में', 'का', 'की', 'के', 'से', 'को', 'पर', 'और',
    'यह', 'वह', 'इस', 'उस', 'जो', 'जिस',
    'नहीं', 'अगर', 'लेकिन', 'क्योंकि',
]


def make_bho_hin_detector() -> BinaryLangDetector:
    """Create a BinaryLangDetector for Bhojpuri vs Hindi."""
    return BinaryLangDetector('bho', BHOJPURI_MARKERS, 'hin', HINDI_MARKERS)


# ===================================================================
# 2. CustomBilingualScorer
# ===================================================================

class CustomBilingualScorer:
    """Sentence-pair scorer using the project's FastTextEmbedding + OrthogonalMapper.

    Provides the ``compute_similarity_matrix(src_sents, tgt_sents)``
    interface required by ``DPSentenceAligner``.
    """

    def __init__(
        self,
        src_emb,       # FastTextEmbedding (trained)
        tgt_emb,       # FastTextEmbedding (trained)
        mapper,        # OrthogonalMapper (trained)
        dimension: int = 300,
    ):
        self.src_emb = src_emb
        self.tgt_emb = tgt_emb
        self.mapper = mapper
        self.dim = dimension

    def _sentence_vector(self, sentence: str, lang: str) -> np.ndarray:
        """Average word vectors for a sentence."""
        words = sentence.strip().split()
        if not words:
            return np.zeros(self.dim)

        emb = self.src_emb if lang == 'src' else self.tgt_emb
        vecs = []
        for w in words:
            v = emb.get_vector(w)
            if v is not None:
                vecs.append(v)
        if not vecs:
            return np.zeros(self.dim)

        avg = np.mean(vecs, axis=0)
        if lang == 'src':
            avg = self.mapper.map(avg)
        return avg

    def compute_similarity_matrix(
        self, src_sents: List[str], tgt_sents: List[str]
    ) -> np.ndarray:
        """Compute full cosine-similarity matrix (M x N)."""
        src_vecs = np.array([self._sentence_vector(s, 'src') for s in src_sents])
        tgt_vecs = np.array([self._sentence_vector(s, 'tgt') for s in tgt_sents])

        # Normalise
        src_norms = np.linalg.norm(src_vecs, axis=1, keepdims=True)
        tgt_norms = np.linalg.norm(tgt_vecs, axis=1, keepdims=True)
        src_norms = np.where(src_norms == 0, 1, src_norms)
        tgt_norms = np.where(tgt_norms == 0, 1, tgt_norms)

        return (src_vecs / src_norms) @ (tgt_vecs / tgt_norms).T


# ===================================================================
# 3. FLORES+ download
# ===================================================================

def download_flores_parallel(
    src_lang: str = 'bho_Deva',
    tgt_lang: str = 'hin_Deva',
    cache_dir: Optional[str] = None,
) -> List[Tuple[str, str]]:
    """Download parallel sentences from FLORES+ via HuggingFace datasets.

    Returns list of (source, target) sentence pairs.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "The 'datasets' library is required to download FLORES+. "
            "Install with: pip install datasets"
        )

    logger.info("Downloading FLORES+ data for %s -- %s ...", src_lang, tgt_lang)

    ds = load_dataset(
        'openlanguagedata/flores_plus',
        split='dev+devtest',
        cache_dir=cache_dir,
    )

    pairs = []
    for row in ds:
        src_text = row.get(src_lang, '')
        tgt_text = row.get(tgt_lang, '')
        if src_text and tgt_text:
            pairs.append((src_text.strip(), tgt_text.strip()))

    logger.info("Downloaded %d FLORES+ parallel pairs.", len(pairs))
    return pairs


# ===================================================================
# 4. Train bilingual embeddings
# ===================================================================

def load_repaired_part1(part1_output_dir: Path) -> List[Tuple[str, str]]:
    """Load the previously repaired Part-1 corpus as parallel pairs."""
    bho_file = part1_output_dir / 'corpus.bho'
    hin_file = part1_output_dir / 'corpus.hin'

    if not bho_file.exists() or not hin_file.exists():
        logger.warning("Part-1 repaired corpus not found at %s", part1_output_dir)
        return []

    with open(bho_file, 'r', encoding='utf-8') as fb, \
         open(hin_file, 'r', encoding='utf-8') as fh:
        bho_lines = [l.strip() for l in fb]
        hin_lines = [l.strip() for l in fh]

    pairs = [
        (b, h) for b, h in zip(bho_lines, hin_lines)
        if b and h
    ]
    logger.info("Loaded %d pairs from Part-1 repaired corpus.", len(pairs))
    return pairs


def train_bilingual_embeddings(
    parallel_pairs: List[Tuple[str, str]],
    model_dir: Path,
    skip_if_exists: bool = False,
) -> Tuple:
    """Train FastText embeddings on each side + Procrustes mapping.

    Returns:
        (src_emb, tgt_emb, mapper) -- trained objects ready for scoring.
    """
    from bilingual_embeddings.models.fasttext import FastTextEmbedding
    from bilingual_embeddings.alignment.mapping import OrthogonalMapper

    model_dir.mkdir(parents=True, exist_ok=True)
    src_model_path = model_dir / 'fasttext_bho.model'
    tgt_model_path = model_dir / 'fasttext_hin.model'
    mapping_path = model_dir / 'procrustes_bho_hin.npz'

    # Check for existing models
    if (skip_if_exists
            and src_model_path.exists()
            and tgt_model_path.exists()
            and mapping_path.exists()):
        logger.info("Loading existing bilingual models from %s", model_dir)
        emb_config = {'embedding': {'dimension': 300, 'min_count': 1,
                                    'window': 5, 'min_n': 3, 'max_n': 6}}
        src_emb = FastTextEmbedding(emb_config)
        src_emb.load(str(src_model_path))
        tgt_emb = FastTextEmbedding(emb_config)
        tgt_emb.load(str(tgt_model_path))
        mapper = OrthogonalMapper(config={})
        mapper.load(str(mapping_path))
        return src_emb, tgt_emb, mapper

    logger.info("Training bilingual embeddings on %d parallel pairs ...",
                len(parallel_pairs))

    # Tokenise
    src_corpus = [s.strip().split() for s, _ in parallel_pairs if s.strip()]
    tgt_corpus = [t.strip().split() for _, t in parallel_pairs if t.strip()]

    emb_config = {
        'embedding': {
            'dimension': 300,
            'min_count': 1,   # low-resource: keep all words
            'window': 5,
            'min_n': 3,
            'max_n': 6,
        }
    }

    # Train source (Bhojpuri) FastText
    logger.info("Training Bhojpuri FastText (%d sentences) ...", len(src_corpus))
    t0 = time.time()
    src_emb = FastTextEmbedding(emb_config)
    src_emb.train(src_corpus)
    logger.info("  ... done in %.1fs (vocab=%d)", time.time() - t0,
                len(src_emb.vocab))

    # Train target (Hindi) FastText
    logger.info("Training Hindi FastText (%d sentences) ...", len(tgt_corpus))
    t0 = time.time()
    tgt_emb = FastTextEmbedding(emb_config)
    tgt_emb.train(tgt_corpus)
    logger.info("  ... done in %.1fs (vocab=%d)", time.time() - t0,
                len(tgt_emb.vocab))

    # Extract aligned word vectors from parallel pairs (seed dictionary)
    logger.info("Extracting seed dictionary from parallel pairs ...")
    src_vecs, tgt_vecs = [], []
    seen = set()
    for src_sent, tgt_sent in parallel_pairs:
        src_words = src_sent.strip().split()
        tgt_words = tgt_sent.strip().split()
        for sw, tw in zip(src_words, tgt_words):
            key = (sw.lower(), tw.lower())
            if key in seen:
                continue
            seen.add(key)
            sv = src_emb.get_vector(sw)
            tv = tgt_emb.get_vector(tw)
            if sv is not None and tv is not None:
                src_vecs.append(sv)
                tgt_vecs.append(tv)

    logger.info("Seed dictionary: %d word pairs.", len(src_vecs))

    # Learn Procrustes mapping
    mapper = OrthogonalMapper(config={})
    src_mat = np.array(src_vecs)
    tgt_mat = np.array(tgt_vecs)
    mapper.learn_mapping(src_mat, tgt_mat)
    logger.info("Learned Procrustes mapping (src→tgt).")

    # Save
    src_emb.save(str(src_model_path))
    tgt_emb.save(str(tgt_model_path))
    mapper.save(str(mapping_path))
    logger.info("Saved models to %s", model_dir)

    return src_emb, tgt_emb, mapper


# ===================================================================
# 5. File-pairing and reading helpers
# ===================================================================

def find_file_pairs(
    src_dir: Path,
    tgt_dir: Path,
    src_suffixes: List[str],
    tgt_suffixes: List[str],
) -> List[Tuple[Path, Path]]:
    """Discover matching source/target file pairs by base ID.

    Tries to match files like ``100_bh.txt`` with ``100_hi.txt`` by
    extracting the numeric/base ID and trying all suffix combinations.
    """
    id_re = re.compile(r'^(\d+)')

    # Index target files by base ID
    tgt_index: Dict[str, Path] = {}
    for f in sorted(tgt_dir.glob('*.txt')):
        m = id_re.match(f.stem)
        if m:
            tgt_index[m.group(1)] = f

    pairs = []
    for src_file in sorted(src_dir.glob('*.txt')):
        m = id_re.match(src_file.stem)
        if not m:
            continue
        base_id = m.group(1)

        # Try direct ID match first
        if base_id in tgt_index:
            pairs.append((src_file, tgt_index[base_id]))
            continue

        # Try suffix replacement
        found = False
        for ss in src_suffixes:
            for ts in tgt_suffixes:
                candidate = tgt_dir / src_file.name.replace(ss, ts)
                if candidate.exists():
                    pairs.append((src_file, candidate))
                    found = True
                    break
            if found:
                break

    logger.info("Found %d file pairs in %s <-> %s", len(pairs), src_dir, tgt_dir)
    return pairs


def read_file_pairs(
    file_pairs: List[Tuple[Path, Path]],
    src_lang_code: str,
    tgt_lang_code: str,
) -> List[Tuple[str, str]]:
    """Read parallel file pairs, WX-convert, and return sentence pairs."""
    all_pairs = []
    min_length = 5

    for src_file, tgt_file in file_pairs:
        with open(src_file, 'r', encoding='utf-8') as f:
            src_lines = [l.strip() for l in f if l.strip()]
        with open(tgt_file, 'r', encoding='utf-8') as f:
            tgt_lines = [l.strip() for l in f if l.strip()]

        if len(src_lines) != len(tgt_lines):
            logger.warning("Line mismatch: %s (%d) vs %s (%d)",
                           src_file.name, len(src_lines),
                           tgt_file.name, len(tgt_lines))

        for src, tgt in zip(src_lines, tgt_lines):
            src = normalize_text(src)
            tgt = normalize_text(tgt)
            if not src or not tgt:
                continue
            if len(src) < min_length or len(tgt) < min_length:
                continue
            src = convert_wx_to_devanagari(src, src_lang_code)
            tgt = convert_wx_to_devanagari(tgt, tgt_lang_code)
            all_pairs.append((src, tgt))

        logger.info("  %s + %s : %d lines",
                     src_file.name, tgt_file.name,
                     min(len(src_lines), len(tgt_lines)))

    logger.info("Read %d total pairs from %d file pairs.",
                len(all_pairs), len(file_pairs))
    return all_pairs


# ===================================================================
# 6. Per-part repair
# ===================================================================

def repair_corpus_part(
    part_name: str,
    input_dir: Path,
    output_dir: Path,
    scorer: CustomBilingualScorer,
    lang_detector: BinaryLangDetector,
    src_lang: str = 'bho',
    tgt_lang: str = 'hin',
    existing_pairs: Optional[set] = None,
    existing_src: Optional[set] = None,
    existing_tgt: Optional[set] = None,
) -> Dict:
    """Repair one part of the corpus using bilingual-embedding DP alignment.

    Args:
        part_name: Label for logging (e.g. 'PART-1').
        input_dir: Directory containing Bhojpuri_Files/ and Hindi_Files/.
        output_dir: Where to write repaired outputs.
        scorer: Trained CustomBilingualScorer for DP alignment.
        lang_detector: BinaryLangDetector for per-line swap detection.
        src_lang: Source language code.
        tgt_lang: Target language code.
        existing_pairs: Set of (src_norm, tgt_norm) for cross-part dedup.
        existing_src: Set of normalised source sentences for dedup.
        existing_tgt: Set of normalised target sentences for dedup.

    Returns:
        Dict with statistics.
    """
    from bilingual_embeddings.corpus_repair.pipeline import (
        CorpusRepairPipeline, RepairConfig,
    )
    from bilingual_embeddings.corpus_repair.sentence_aligner import (
        DPSentenceAligner,
    )

    print(f"\n{'='*70}")
    print(f"  Repairing {part_name} with bilingual embeddings")
    print(f"{'='*70}")

    src_dir = input_dir / 'Bhojpuri_Files'
    tgt_dir = input_dir / 'Hindi_Files'

    if not src_dir.exists() or not tgt_dir.exists():
        logger.error("Input dirs not found: %s / %s", src_dir, tgt_dir)
        return {}

    # Discover and read file pairs
    file_pairs = find_file_pairs(
        src_dir, tgt_dir,
        src_suffixes=['_bh', '_bho', '_bho.wx'],
        tgt_suffixes=['_hi', '_hin', '_hin.wx'],
    )
    raw_pairs = read_file_pairs(file_pairs, src_lang, tgt_lang)

    if not raw_pairs:
        logger.error("No pairs read for %s", part_name)
        return {}

    print(f"  Raw pairs read: {len(raw_pairs)}")

    # Configure repair pipeline
    config = RepairConfig()
    config.set('source_lang', src_lang)
    config.set('target_lang', tgt_lang)
    config.set('alignment_method', 'dp')
    config.set('fix_per_line_orientation', True)
    config.set('remove_noise', True)
    config.set('detect_missing', True)
    config.set('fix_splits', True)
    config.set('fix_joins', True)
    config.set('sentence_splitting', True)
    config.set('use_similarity_matching', False)  # we supply our own scorer
    config.set('detect_orientation', True)
    config.set('fix_orientation', True)
    config.set('remove_duplicates', True)
    config.set('gap_penalty', 0.3)
    config.set('merge_penalty', 0.1)
    config.set('split_penalty', 0.1)

    # Build pipeline with lang identifier
    pipeline = CorpusRepairPipeline(
        config=config,
        lang_identifier=lang_detector,
    )

    # Inject our custom DP aligner with the bilingual scorer
    pipeline.dp_aligner = DPSentenceAligner(
        scorer=scorer,
        gap_penalty=config.get('gap_penalty'),
        merge_penalty=config.get('merge_penalty'),
        split_penalty=config.get('split_penalty'),
    )
    pipeline.bilingual_scorer = scorer

    # Run repair
    logger.info("Running CorpusRepairPipeline.repair() on %d pairs ...",
                len(raw_pairs))
    repaired = pipeline.repair(raw_pairs)

    print(f"  After pipeline repair: {len(repaired)} pairs")

    # Corpus-level deduplication (within this part)
    seen = set()
    deduped = []
    for src, tgt in repaired:
        key = (normalize_text(src), normalize_text(tgt))
        if key not in seen:
            seen.add(key)
            deduped.append((src, tgt))

    internal_dups = len(repaired) - len(deduped)
    print(f"  Internal duplicates removed: {internal_dups}")

    # Cross-part deduplication
    cross_dups = 0
    if existing_pairs or existing_src or existing_tgt:
        final = []
        for src, tgt in deduped:
            sn = normalize_text(src)
            tn = normalize_text(tgt)
            if existing_pairs and (sn, tn) in existing_pairs:
                cross_dups += 1
                continue
            if existing_src and sn in existing_src:
                cross_dups += 1
                continue
            if existing_tgt and tn in existing_tgt:
                cross_dups += 1
                continue
            final.append((src, tgt))
        deduped = final
        print(f"  Cross-part duplicates removed: {cross_dups}")

    final_pairs = deduped
    print(f"  Final pairs: {len(final_pairs)}")

    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)

    bho_out = output_dir / f'corpus-bilingual.{src_lang}'
    hin_out = output_dir / f'corpus-bilingual.{tgt_lang}'
    tsv_out = output_dir / f'corpus-bilingual.{src_lang}-{tgt_lang}.tsv'
    stats_out = output_dir / f'repair_statistics_bilingual.json'

    with open(bho_out, 'w', encoding='utf-8') as fb, \
         open(hin_out, 'w', encoding='utf-8') as fh, \
         open(tsv_out, 'w', encoding='utf-8') as ft:
        for src, tgt in final_pairs:
            fb.write(src + '\n')
            fh.write(tgt + '\n')
            ft.write(f'{src}\t{tgt}\n')

    # Also write to output/repaired/
    repaired_dir = PROJECT_ROOT / 'output' / 'repaired' / f'{src_lang}-{tgt_lang}' / part_name
    repaired_dir.mkdir(parents=True, exist_ok=True)
    with open(repaired_dir / f'{src_lang}-{tgt_lang}.{src_lang}.txt',
              'w', encoding='utf-8') as f:
        for src, _ in final_pairs:
            f.write(src + '\n')
    with open(repaired_dir / f'{src_lang}-{tgt_lang}.{tgt_lang}.txt',
              'w', encoding='utf-8') as f:
        for _, tgt in final_pairs:
            f.write(tgt + '\n')

    # Statistics
    stats = {
        'part': part_name,
        'raw_pairs': len(raw_pairs),
        'after_repair': len(repaired),
        'internal_dups_removed': internal_dups,
        'cross_part_dups_removed': cross_dups,
        'final_pairs': len(final_pairs),
        'retention_pct': round(100 * len(final_pairs) / len(raw_pairs), 1)
                         if raw_pairs else 0,
        'pipeline_stats': pipeline.stats,
    }

    with open(stats_out, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, default=str)

    print(f"  Saved to {output_dir}")
    print(f"  Saved to {repaired_dir}")

    # Spot check
    if final_pairs:
        print(f"\n  Sample pair:")
        print(f"    {src_lang.upper()}: {final_pairs[0][0][:80]}")
        print(f"    {tgt_lang.upper()}: {final_pairs[0][1][:80]}")

    return stats


# ===================================================================
# 7. Verification
# ===================================================================

def verify_outputs(output_dir: Path, src_lang: str, tgt_lang: str) -> bool:
    """Check that output files exist and have matching line counts."""
    src_file = output_dir / f'corpus-bilingual.{src_lang}'
    tgt_file = output_dir / f'corpus-bilingual.{tgt_lang}'

    if not src_file.exists() or not tgt_file.exists():
        print(f"  FAIL: Missing output files in {output_dir}")
        return False

    with open(src_file, 'r', encoding='utf-8') as f:
        src_count = sum(1 for _ in f)
    with open(tgt_file, 'r', encoding='utf-8') as f:
        tgt_count = sum(1 for _ in f)

    if src_count != tgt_count:
        print(f"  FAIL: Line count mismatch: {src_lang}={src_count}, "
              f"{tgt_lang}={tgt_count}")
        return False

    print(f"  OK: {src_count} pairs in {output_dir.name}")
    return True


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Repair Bhojpuri-Hindi corpus with custom bilingual embeddings'
    )
    parser.add_argument('--skip-training', action='store_true',
                        help='Reuse previously trained models')
    parser.add_argument('--parts', type=int, nargs='+', default=[1, 2],
                        help='Which parts to repair (default: 1 2)')
    args = parser.parse_args()

    print("=" * 70)
    print("Bhojpuri-Hindi Corpus Repair with Custom Bilingual Embeddings")
    print("=" * 70)

    # Paths
    input_base = PROJECT_ROOT / 'input' / 'PV-BMM-Plain-Text' / 'plain-text' / 'bho-hin'
    output_base = PROJECT_ROOT / 'output' / 'PV-BMM-Plain-Text' / 'plain-text' / 'bho-hin'
    model_dir = PROJECT_ROOT / 'output' / 'models' / 'bho-hin'

    part1_input = input_base / 'Hi-Bh_Parallel-Corpus_PART-1'
    part2_input = input_base / 'Hi-Bh_Parallel-Corpus_PART-2'
    part1_output = output_base / 'Hi-Bh_Parallel-Corpus_PART-1'
    part2_output = output_base / 'Hi-Bh_Parallel-Corpus_PART-2'

    # ---------------------------------------------------------------
    # Step 1: Gather training data (FLORES+ + repaired Part-1)
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("Step 1: Gathering training data for bilingual embeddings")
    print(f"{'='*70}")

    training_pairs = []

    # Download FLORES+ Bhojpuri-Hindi
    try:
        flores_pairs = download_flores_parallel('bho_Deva', 'hin_Deva')
        training_pairs.extend(flores_pairs)
        print(f"  FLORES+ pairs: {len(flores_pairs)}")
    except Exception as e:
        logger.warning("Could not download FLORES+ data: %s", e)
        print(f"  FLORES+ download failed: {e}")

    # Load repaired Part-1
    part1_pairs = load_repaired_part1(part1_output)
    training_pairs.extend(part1_pairs)
    print(f"  Part-1 repaired pairs: {len(part1_pairs)}")
    print(f"  Total training pairs: {len(training_pairs)}")

    if len(training_pairs) < 100:
        print("ERROR: Not enough training data. Need at least 100 parallel pairs.")
        sys.exit(1)

    # ---------------------------------------------------------------
    # Step 2: Train bilingual embeddings
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("Step 2: Training bilingual embeddings")
    print(f"{'='*70}")

    t0 = time.time()
    src_emb, tgt_emb, mapper = train_bilingual_embeddings(
        training_pairs, model_dir, skip_if_exists=args.skip_training
    )
    print(f"  Training time: {time.time() - t0:.1f}s")

    # Build scorer
    scorer = CustomBilingualScorer(src_emb, tgt_emb, mapper)

    # Build language detector
    detector = make_bho_hin_detector()

    # ---------------------------------------------------------------
    # Step 3: Repair Part-1
    # ---------------------------------------------------------------
    all_stats = {}

    if 1 in args.parts:
        print(f"\n{'='*70}")
        print("Step 3: Repairing PART-1")
        print(f"{'='*70}")

        stats1 = repair_corpus_part(
            part_name='PART-1',
            input_dir=part1_input,
            output_dir=part1_output,
            scorer=scorer,
            lang_detector=detector,
        )
        all_stats['PART-1'] = stats1

    # ---------------------------------------------------------------
    # Step 4: Repair Part-2 (with cross-dedup against Part-1 output)
    # ---------------------------------------------------------------
    if 2 in args.parts:
        print(f"\n{'='*70}")
        print("Step 4: Repairing PART-2 (with cross-part deduplication)")
        print(f"{'='*70}")

        # Load Part-1 bilingual output for dedup
        p1_src = part1_output / f'corpus-bilingual.bho'
        p1_tgt = part1_output / f'corpus-bilingual.hin'
        existing_pairs = set()
        existing_src = set()
        existing_tgt = set()

        if p1_src.exists() and p1_tgt.exists():
            with open(p1_src, 'r', encoding='utf-8') as fs, \
                 open(p1_tgt, 'r', encoding='utf-8') as ft:
                for sl, tl in zip(fs, ft):
                    sn = normalize_text(sl)
                    tn = normalize_text(tl)
                    existing_pairs.add((sn, tn))
                    existing_src.add(sn)
                    existing_tgt.add(tn)
            print(f"  Part-1 pairs for dedup: {len(existing_pairs)}")
        else:
            # Fall back to original Part-1 output
            p1_src_orig = part1_output / 'corpus.bho'
            p1_tgt_orig = part1_output / 'corpus.hin'
            if p1_src_orig.exists() and p1_tgt_orig.exists():
                with open(p1_src_orig, 'r', encoding='utf-8') as fs, \
                     open(p1_tgt_orig, 'r', encoding='utf-8') as ft:
                    for sl, tl in zip(fs, ft):
                        sn = normalize_text(sl)
                        tn = normalize_text(tl)
                        existing_pairs.add((sn, tn))
                        existing_src.add(sn)
                        existing_tgt.add(tn)
                print(f"  Part-1 pairs for dedup (from langid output): "
                      f"{len(existing_pairs)}")

        stats2 = repair_corpus_part(
            part_name='PART-2',
            input_dir=part2_input,
            output_dir=part2_output,
            scorer=scorer,
            lang_detector=detector,
            existing_pairs=existing_pairs,
            existing_src=existing_src,
            existing_tgt=existing_tgt,
        )
        all_stats['PART-2'] = stats2

    # ---------------------------------------------------------------
    # Step 5: Verification
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("Step 5: Verification")
    print(f"{'='*70}")

    all_ok = True
    if 1 in args.parts:
        all_ok &= verify_outputs(part1_output, 'bho', 'hin')
    if 2 in args.parts:
        all_ok &= verify_outputs(part2_output, 'bho', 'hin')

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    for part, stats in all_stats.items():
        if stats:
            print(f"\n  {part}:")
            print(f"    Raw pairs:     {stats.get('raw_pairs', '?')}")
            print(f"    After repair:  {stats.get('after_repair', '?')}")
            print(f"    Final pairs:   {stats.get('final_pairs', '?')}")
            print(f"    Retention:     {stats.get('retention_pct', '?')}%")

    total = sum(s.get('final_pairs', 0) for s in all_stats.values() if s)
    print(f"\n  Total sentence pairs: {total}")
    print(f"  Models saved to: {model_dir}")

    if all_ok:
        print(f"\n  All verifications passed.")
    else:
        print(f"\n  WARNING: Some verifications failed!")

    print("=" * 70)


if __name__ == '__main__':
    main()
