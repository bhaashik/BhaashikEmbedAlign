"""
Repair Bhojpuri-Hindi Parallel Corpus PART-2 with Deduplication

This script repairs Part-2 of the Hindi-Bhojpuri corpus and removes any
sentences that already exist in the repaired Part-1 corpus.
"""

from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import IndicLangDetector from the main repair script
class IndicLangDetector:
    """
    Rule-based language detector for closely related Indic languages.
    """

    MAITHILI_MARKERS = [
        'अछि', 'छैक', 'छथि', 'छथिन', 'छलाह', 'छल', 'गेल', 'जायत',
        'होयत', 'रहल', 'भेल', 'देलक', 'लेलक', 'कएलक', 'केलक',
        'बाला', 'सभ', 'सँ', 'कऽ', 'मे', 'केँ', 'लेल',
        'नहि', 'आ', 'ओ', 'ई', 'जे', 'तऽ', 'जखन',
        'छथिन्ह', 'छलीह', 'छलहुँ', 'अछिन्ह', 'छियैक',
        'बजलाह', 'कहलखिन्ह', 'देलखिन्ह', 'गेलाह',
    ]

    HINDI_MARKERS = [
        'है', 'हैं', 'था', 'थे', 'थी', 'थीं', 'हुआ', 'हुई', 'हुए',
        'गया', 'गई', 'गए', 'रहा', 'रही', 'रहे',
        'किया', 'की', 'किए', 'लिया', 'लिए', 'दिया', 'दिए',
        'होता', 'होती', 'होते', 'जाता', 'जाती', 'जाते',
        'करता', 'करती', 'करते', 'देता', 'देती', 'देते',
        'सकता', 'सकती', 'सकते', 'चाहिए', 'पड़ता',
        'में', 'का', 'की', 'के', 'से', 'को', 'पर', 'और',
        'यह', 'वह', 'इस', 'उस', 'जो', 'जिस',
        'नहीं', 'अगर', 'लेकिन', 'क्योंकि',
    ]

    MAGAHI_MARKERS = [
        'हई', 'हय', 'हउ', 'हथ', 'हलई', 'गेलई', 'रहलई',
        'करलक', 'बोललक', 'देखलक', 'अइलक', 'गइलक',
        'बाटे', 'खातिर', 'लगी', 'ले', 'में',
        'हमरा', 'तोहरा', 'ओकरा', 'ई', 'उ',
    ]

    BHOJPURI_MARKERS = [
        'बा', 'बाड़े', 'बाड़ी', 'बानी', 'रहल', 'भइल',
        'गइल', 'करत', 'जात', 'आवत', 'जाला', 'आइल',
        'हमनी', 'रउआ', 'ऊ', 'इ', 'केहू', 'कुछ',
        'खातिर', 'लेखा', 'से', 'के', 'में',
    ]

    def __init__(self):
        self.maithili_set = set(self.MAITHILI_MARKERS)
        self.hindi_set = set(self.HINDI_MARKERS)
        self.magahi_set = set(self.MAGAHI_MARKERS)
        self.bhojpuri_set = set(self.BHOJPURI_MARKERS)

    def identify(self, text):
        if not text:
            return ('unknown', 0.0)

        maithili_count = sum(1 for marker in self.maithili_set if marker in text)
        hindi_count = sum(1 for marker in self.hindi_set if marker in text)
        magahi_count = sum(1 for marker in self.magahi_set if marker in text)
        bhojpuri_count = sum(1 for marker in self.bhojpuri_set if marker in text)

        total = maithili_count + hindi_count + magahi_count + bhojpuri_count

        if total == 0:
            return ('unknown', 0.0)

        scores = {
            'mai': maithili_count,
            'hi': hindi_count,
            'mag': magahi_count,
            'bho': bhojpuri_count,
        }

        best_lang = max(scores, key=scores.get)
        confidence = scores[best_lang] / total if total > 0 else 0.0

        return (best_lang, confidence)


# Import transliteration
try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    HAS_TRANSLITERATION = True
except ImportError:
    logger.warning("indic-transliteration not available. WX conversion disabled.")
    HAS_TRANSLITERATION = False


def is_devanagari(text):
    """Check if text contains Devanagari script."""
    return any('\u0900' <= c <= '\u097F' for c in text)


def convert_wx_to_devanagari(text, lang_code):
    """Convert WX notation to Devanagari."""
    if not HAS_TRANSLITERATION:
        return text

    if is_devanagari(text):
        return text

    has_latin = any('a' <= c.lower() <= 'z' for c in text)
    if not has_latin:
        return text

    try:
        return transliterate(text, sanscript.WX, sanscript.DEVANAGARI)
    except:
        return text


def normalize_text(text):
    """Normalize text for comparison (lowercase, strip, collapse whitespace)."""
    return ' '.join(text.strip().split())


def _lang_matches(detected_lang, expected_lang):
    """Check if detected language matches expected language."""
    if not detected_lang or not expected_lang:
        return False

    detected_lang = detected_lang.lower()
    expected_lang = expected_lang.lower()

    if detected_lang == expected_lang:
        return True

    if detected_lang.startswith(expected_lang) or expected_lang.startswith(detected_lang):
        return True

    lang_aliases = {
        'hi': ['hin', 'hindi', 'hind'],
        'hin': ['hi', 'hindi', 'hind'],
        'mai': ['mait', 'maithili'],
        'mag': ['magahi', 'magadhi'],
        'bho': ['bhojpuri', 'bhoj'],
    }

    expected_aliases = lang_aliases.get(expected_lang, [])
    if detected_lang in expected_aliases or expected_lang in expected_aliases:
        return True

    return False


def load_part1_sentences(part1_output_dir):
    """Load sentences from Part-1 repaired corpus for deduplication."""
    part1_bho = part1_output_dir / "corpus.bho"
    part1_hin = part1_output_dir / "corpus.hin"

    existing_bho = set()
    existing_hin = set()
    existing_pairs = set()

    if part1_bho.exists():
        with open(part1_bho, 'r', encoding='utf-8') as f:
            for line in f:
                existing_bho.add(normalize_text(line))

    if part1_hin.exists():
        with open(part1_hin, 'r', encoding='utf-8') as f:
            for line in f:
                existing_hin.add(normalize_text(line))

    # Also load pairs for exact pair matching
    if part1_bho.exists() and part1_hin.exists():
        with open(part1_bho, 'r', encoding='utf-8') as f_bho, \
             open(part1_hin, 'r', encoding='utf-8') as f_hin:
            for bho_line, hin_line in zip(f_bho, f_hin):
                pair = (normalize_text(bho_line), normalize_text(hin_line))
                existing_pairs.add(pair)

    print(f"Loaded {len(existing_bho)} Bhojpuri sentences from Part-1")
    print(f"Loaded {len(existing_hin)} Hindi sentences from Part-1")
    print(f"Loaded {len(existing_pairs)} pairs from Part-1")

    return existing_bho, existing_hin, existing_pairs


def repair_part2():
    """Repair Part-2 of the Bhojpuri-Hindi corpus with deduplication."""

    print("="*70)
    print("Repairing Bhojpuri-Hindi PART-2 with Deduplication")
    print("="*70)

    # Paths
    base_dir = Path("/mnt/d/Dropbox/backup-and-keep/D-Drive-HP-x360-14-cd/projects/Bhaashik/BilingualEmbeddings")

    part1_output = base_dir / "output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-1"
    part2_input = base_dir / "input/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-2"
    part2_output = base_dir / "output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-2"

    source_input_dir = part2_input / "Bhojpuri_Files"
    target_input_dir = part2_input / "Hindi_Files"

    print(f"\nPart-1 output: {part1_output}")
    print(f"Part-2 input: {part2_input}")
    print(f"Part-2 output: {part2_output}")

    # Check directories
    if not source_input_dir.exists():
        print(f"ERROR: Source directory not found: {source_input_dir}")
        return None
    if not target_input_dir.exists():
        print(f"ERROR: Target directory not found: {target_input_dir}")
        return None

    part2_output.mkdir(parents=True, exist_ok=True)

    # Load Part-1 data for deduplication
    print("\n" + "-"*70)
    print("Loading Part-1 data for deduplication...")
    print("-"*70)
    existing_bho, existing_hin, existing_pairs = load_part1_sentences(part1_output)

    # Initialize language detector
    lang_detector = IndicLangDetector()

    # Find source files
    source_files = sorted(source_input_dir.glob("*.txt"))
    print(f"\nFound {len(source_files)} Bhojpuri files in Part-2")

    # Collect sentence pairs
    all_pairs = []
    file_stats = []
    duplicate_files = []

    print("\n" + "-"*70)
    print("Reading parallel files...")
    print("-"*70)

    for source_file in source_files:
        base_name = source_file.stem

        # Find matching Hindi file
        target_candidates = [
            target_input_dir / f"{base_name.replace('_bh', '_hi')}.txt",
            target_input_dir / f"{base_name.replace('_bho', '_hin')}.txt",
            target_input_dir / f"{base_name.split('_')[0]}_hi.txt",
        ]

        target_file = None
        for candidate in target_candidates:
            if candidate.exists():
                target_file = candidate
                break

        if not target_file:
            print(f"  Warning: No Hindi file for {source_file.name}")
            continue

        # Read both files
        try:
            with open(source_file, 'r', encoding='utf-8') as f:
                source_lines = [line.strip() for line in f if line.strip()]

            with open(target_file, 'r', encoding='utf-8') as f:
                target_lines = [line.strip() for line in f if line.strip()]

            if len(source_lines) != len(target_lines):
                print(f"  Warning: Mismatch: {source_file.name} ({len(source_lines)}) vs {target_file.name} ({len(target_lines)})")

            # Pair sentences
            file_pairs = []
            for src, tgt in zip(source_lines, target_lines):
                if src and tgt:
                    file_pairs.append((src, tgt))

            all_pairs.extend(file_pairs)
            file_stats.append({
                'source': source_file.name,
                'target': target_file.name,
                'pairs': len(file_pairs)
            })

            print(f"  {source_file.name} + {target_file.name}: {len(file_pairs)} pairs")

        except Exception as e:
            print(f"  ERROR: {source_file.name}: {e}")

    print(f"\nTotal pairs collected from Part-2: {len(all_pairs)}")

    if len(all_pairs) == 0:
        print("ERROR: No pairs collected")
        return None

    # Clean corpus with WX conversion
    print("\n" + "-"*70)
    print("Cleaning and converting corpus...")
    print("-"*70)

    cleaned_pairs = []
    stats = {
        'empty': 0,
        'too_short': 0,
        'wx_converted': 0,
        'kept': 0
    }

    MIN_LENGTH = 5

    for src, tgt in all_pairs:
        src = ' '.join(src.split())
        tgt = ' '.join(tgt.split())

        if not src or not tgt:
            stats['empty'] += 1
            continue

        if len(src) < MIN_LENGTH or len(tgt) < MIN_LENGTH:
            stats['too_short'] += 1
            continue

        # Convert WX notation
        src_orig, tgt_orig = src, tgt
        src = convert_wx_to_devanagari(src, 'bho')
        tgt = convert_wx_to_devanagari(tgt, 'hin')
        if src != src_orig or tgt != tgt_orig:
            stats['wx_converted'] += 1

        cleaned_pairs.append((src, tgt))
        stats['kept'] += 1

    print(f"  Empty: {stats['empty']}")
    print(f"  Too short: {stats['too_short']}")
    print(f"  WX converted: {stats['wx_converted']}")
    print(f"  Kept: {stats['kept']}")

    # Fix swapped pairs using language identification
    print("\n" + "-"*70)
    print("Fixing swapped pairs using language identification...")
    print("-"*70)

    fixed_pairs = []
    swapped_count = 0

    for i, (src, tgt) in enumerate(cleaned_pairs):
        try:
            src_lang, src_conf = lang_detector.identify(src)
            tgt_lang, tgt_conf = lang_detector.identify(tgt)

            # Expected: src should be Bhojpuri (bho), tgt should be Hindi (hi)
            src_is_target = _lang_matches(src_lang, 'hin')  # src wrongly has Hindi?
            tgt_is_source = _lang_matches(tgt_lang, 'bho')  # tgt wrongly has Bhojpuri?

            if src_is_target and tgt_is_source and src_conf > 0.5 and tgt_conf > 0.5:
                fixed_pairs.append((tgt, src))  # Swap them
                swapped_count += 1
            else:
                fixed_pairs.append((src, tgt))

        except Exception as e:
            fixed_pairs.append((src, tgt))

    print(f"  Swapped: {swapped_count} pairs")

    # Deduplication against Part-1
    print("\n" + "-"*70)
    print("Removing duplicates from Part-1...")
    print("-"*70)

    deduplicated_pairs = []
    dup_stats = {
        'exact_pair_match': 0,
        'bho_sentence_match': 0,
        'hin_sentence_match': 0,
        'kept': 0
    }

    for src, tgt in fixed_pairs:
        src_norm = normalize_text(src)
        tgt_norm = normalize_text(tgt)

        # Check for exact pair match
        if (src_norm, tgt_norm) in existing_pairs:
            dup_stats['exact_pair_match'] += 1
            continue

        # Check for source sentence match (Bhojpuri)
        if src_norm in existing_bho:
            dup_stats['bho_sentence_match'] += 1
            continue

        # Check for target sentence match (Hindi)
        if tgt_norm in existing_hin:
            dup_stats['hin_sentence_match'] += 1
            continue

        # Not a duplicate, keep it
        deduplicated_pairs.append((src, tgt))
        dup_stats['kept'] += 1

    print(f"  Exact pair matches (removed): {dup_stats['exact_pair_match']}")
    print(f"  Bhojpuri sentence matches (removed): {dup_stats['bho_sentence_match']}")
    print(f"  Hindi sentence matches (removed): {dup_stats['hin_sentence_match']}")
    print(f"  Unique pairs kept: {dup_stats['kept']}")

    total_removed = dup_stats['exact_pair_match'] + dup_stats['bho_sentence_match'] + dup_stats['hin_sentence_match']
    print(f"\n  Total duplicates removed: {total_removed}")

    final_pairs = deduplicated_pairs

    # Verify Devanagari
    print("\n" + "-"*70)
    print("Verifying Devanagari script...")
    print("-"*70)

    verified_pairs = []
    lang_stats = {'correct': 0, 'partial': 0}

    for src, tgt in final_pairs:
        has_dev_src = is_devanagari(src)
        has_dev_tgt = is_devanagari(tgt)

        if has_dev_src and has_dev_tgt:
            lang_stats['correct'] += 1
        else:
            lang_stats['partial'] += 1

        verified_pairs.append((src, tgt))

    print(f"  Correct (Devanagari both): {lang_stats['correct']}")
    print(f"  Partial: {lang_stats['partial']}")

    final_pairs = verified_pairs

    # Statistics summary
    print("\n" + "="*70)
    print("Final Statistics")
    print("="*70)
    print(f"  Original from Part-2: {len(all_pairs)}")
    print(f"  After cleaning: {len(cleaned_pairs)}")
    print(f"  After swap fix: {len(fixed_pairs)} (swapped: {swapped_count})")
    print(f"  After deduplication: {len(final_pairs)}")
    print(f"  Duplicates removed: {total_removed}")
    if len(all_pairs) > 0:
        print(f"  Retention: {len(final_pairs)/len(all_pairs)*100:.1f}%")

    # Save output
    print("\n" + "="*70)
    print("Saving Repaired Corpus (Part-2)")
    print("="*70)

    source_output = part2_output / "corpus.bho"
    target_output = part2_output / "corpus.hin"
    combined_output = part2_output / "corpus.bho-hin.tsv"
    stats_output = part2_output / "repair_statistics_part2.txt"

    print(f"\nWriting to:")
    print(f"  Bhojpuri: {source_output}")
    print(f"  Hindi: {target_output}")

    with open(source_output, 'w', encoding='utf-8') as src_f, \
         open(target_output, 'w', encoding='utf-8') as tgt_f:
        for src, tgt in final_pairs:
            src_f.write(src + '\n')
            tgt_f.write(tgt + '\n')

    print(f"  Saved {len(final_pairs)} sentence pairs")

    # TSV
    print(f"\nSaving TSV: {combined_output}")
    with open(combined_output, 'w', encoding='utf-8') as f:
        for src, tgt in final_pairs:
            f.write(f"{src}\t{tgt}\n")
    print("  Saved TSV")

    # Statistics file
    print(f"\nSaving statistics: {stats_output}")
    with open(stats_output, 'w', encoding='utf-8') as f:
        f.write("BHO-HIN Corpus Repair Statistics (PART-2 with Deduplication)\n")
        f.write("="*70 + "\n\n")
        f.write(f"Input: {part2_input}\n")
        f.write(f"Output: {part2_output}\n")
        f.write(f"Deduplicated against: {part1_output}\n\n")
        f.write("Files processed:\n")
        for stat in file_stats:
            f.write(f"  {stat['source']} + {stat['target']}: {stat['pairs']} pairs\n")
        f.write(f"\nTotal collected: {len(all_pairs)}\n")
        f.write(f"After cleaning: {len(cleaned_pairs)}\n")
        f.write(f"Swapped pairs fixed: {swapped_count}\n")
        f.write(f"\nDeduplication:\n")
        f.write(f"  Part-1 Bhojpuri sentences: {len(existing_bho)}\n")
        f.write(f"  Part-1 Hindi sentences: {len(existing_hin)}\n")
        f.write(f"  Exact pair matches removed: {dup_stats['exact_pair_match']}\n")
        f.write(f"  Bhojpuri sentence matches removed: {dup_stats['bho_sentence_match']}\n")
        f.write(f"  Hindi sentence matches removed: {dup_stats['hin_sentence_match']}\n")
        f.write(f"  Total duplicates removed: {total_removed}\n")
        f.write(f"\nFinal: {len(final_pairs)} unique pairs\n")
        if len(all_pairs) > 0:
            f.write(f"Retention: {len(final_pairs)/len(all_pairs)*100:.1f}%\n")
    print("  Statistics saved")

    # Sample
    if len(final_pairs) > 0:
        print(f"\nSample (first pair):")
        print(f"  BHO: {final_pairs[0][0][:80]}...")
        print(f"  HIN: {final_pairs[0][1][:80]}...")

    return {
        'total': len(final_pairs),
        'swapped': swapped_count,
        'duplicates_removed': total_removed,
        'files': [source_output, target_output, combined_output, stats_output]
    }


if __name__ == '__main__':
    result = repair_part2()

    if result:
        print("\n" + "="*70)
        print("REPAIR COMPLETE")
        print("="*70)
        print(f"  Unique sentence pairs: {result['total']}")
        print(f"  Swapped pairs fixed: {result['swapped']}")
        print(f"  Duplicates removed: {result['duplicates_removed']}")
        print("="*70)
    else:
        print("\nRepair FAILED")
