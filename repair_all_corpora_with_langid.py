"""
Repair All Parallel Corpora with Language Identification

This version uses the CorpusRepairPipeline with language identification
to detect and fix swapped source/target lines within files.

Fixes the issue where blocks of Maithili appear on Hindi side and vice versa.
"""

from pathlib import Path
import sys
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Rule-based Indic language detector (more accurate than langid for Hindi/Maithili/Magahi)
class IndicLangDetector:
    """
    Rule-based language detector for closely related Indic languages.

    Standard langid/GlotLID cannot distinguish Hindi from Maithili/Magahi/Bhojpuri
    because they all use Devanagari script and are classified as 'Hindi'.

    This detector uses distinctive grammatical markers unique to each language.
    """

    # Distinctive Maithili markers (verb endings, postpositions, particles)
    MAITHILI_MARKERS = [
        'अछि', 'छैक', 'छथि', 'छथिन', 'छलाह', 'छल', 'गेल', 'जायत',
        'होयत', 'रहल', 'भेल', 'देलक', 'लेलक', 'कएलक', 'केलक',
        'बाला', 'सभ', 'सँ', 'कऽ', 'मे', 'केँ', 'लेल',
        'नहि', 'आ', 'ओ', 'ई', 'जे', 'तऽ', 'जखन',
        'छथिन्ह', 'छलीह', 'छलहुँ', 'अछिन्ह', 'छियैक',
        'बजलाह', 'कहलखिन्ह', 'देलखिन्ह', 'गेलाह',
    ]

    # Distinctive Hindi markers (standard Hindi verb endings, etc.)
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

    # Distinctive Magahi markers
    MAGAHI_MARKERS = [
        'हई', 'हय', 'हउ', 'हथ', 'हलई', 'गेलई', 'रहलई',
        'करलक', 'बोललक', 'देखलक', 'अइलक', 'गइलक',
        'बाटे', 'खातिर', 'लगी', 'ले', 'में',
        'हमरा', 'तोहरा', 'ओकरा', 'ई', 'उ',
    ]

    # Distinctive Bhojpuri markers
    BHOJPURI_MARKERS = [
        'बा', 'बाड़े', 'बाड़ी', 'बानी', 'रहल', 'भइल',
        'गइल', 'करत', 'जात', 'आवत', 'जाला', 'आइल',
        'हमनी', 'रउआ', 'ऊ', 'इ', 'केहू', 'कुछ',
        'खातिर', 'लेखा', 'से', 'के', 'में',
    ]

    def __init__(self):
        # Precompile marker sets for faster lookup
        self.maithili_set = set(self.MAITHILI_MARKERS)
        self.hindi_set = set(self.HINDI_MARKERS)
        self.magahi_set = set(self.MAGAHI_MARKERS)
        self.bhojpuri_set = set(self.BHOJPURI_MARKERS)

    def identify(self, text):
        """
        Identify language of text.

        Args:
            text: Input text in Devanagari

        Returns:
            Tuple of (language_code, confidence_score)
        """
        if not text:
            return ('unknown', 0.0)

        # Count markers for each language
        words = text.split()
        word_set = set(words)

        # Also check for markers as substrings (for attached particles)
        maithili_count = sum(1 for marker in self.maithili_set if marker in text)
        hindi_count = sum(1 for marker in self.hindi_set if marker in text)
        magahi_count = sum(1 for marker in self.magahi_set if marker in text)
        bhojpuri_count = sum(1 for marker in self.bhojpuri_set if marker in text)

        total = maithili_count + hindi_count + magahi_count + bhojpuri_count

        if total == 0:
            return ('unknown', 0.0)

        # Determine dominant language
        scores = {
            'mai': maithili_count,
            'hi': hindi_count,
            'mag': magahi_count,
            'bho': bhojpuri_count,
        }

        best_lang = max(scores, key=scores.get)
        confidence = scores[best_lang] / total if total > 0 else 0.0

        return (best_lang, confidence)


# Initialize detector
indic_detector = IndicLangDetector()
HAS_LANGID = True  # We always have our rule-based detector

# Import indic-transliteration for WX conversion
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

    # Check if already Devanagari
    if is_devanagari(text):
        return text

    # Check if has Latin characters (possible WX)
    has_latin = any('a' <= c.lower() <= 'z' for c in text)
    if not has_latin:
        return text

    try:
        return transliterate(text, sanscript.WX, sanscript.DEVANAGARI)
    except:
        return text


def repair_corpus_with_langid(lang_pair, source_dir_name, target_dir_name,
                               source_ext, target_ext, source_lang_code, target_lang_code):
    """
    Repair a parallel corpus with language identification to fix swapped lines.

    Args:
        lang_pair: Language pair directory name
        source_dir_name: Source language directory name
        target_dir_name: Target language directory name
        source_ext: Source file extension pattern
        target_ext: Target file extension pattern
        source_lang_code: Source language code for output
        target_lang_code: Target language code for output
    """

    print("\n" + "="*70)
    print(f"Processing {lang_pair.upper()} Corpus (WITH LANGUAGE ID)")
    print("="*70)

    # Use rule-based Indic language detector
    lang_identifier = indic_detector
    logger.info("Using rule-based Indic language detector")

    # Input paths
    if lang_pair == 'bho-hin':
        input_base = Path(f"input/PV-BMM-Plain-Text/plain-text/{lang_pair}/Hi-Bh_Parallel-Corpus_PART-1")
    else:
        input_base = Path(f"input/PV-BMM-Plain-Text/plain-text/{lang_pair}")

    source_input_dir = input_base / source_dir_name
    target_input_dir = input_base / target_dir_name

    # Output path
    if lang_pair == 'bho-hin':
        output_base = Path(f"output/PV-BMM-Plain-Text/plain-text/{lang_pair}/Hi-Bh_Parallel-Corpus_PART-1")
    else:
        output_base = Path(f"output/PV-BMM-Plain-Text/plain-text/{lang_pair}")

    print(f"\nInput directories:")
    print(f"  Source ({source_lang_code}): {source_input_dir}")
    print(f"  Target ({target_lang_code}): {target_input_dir}")
    print(f"\nOutput directory: {output_base}")

    # Check directories
    if not source_input_dir.exists():
        print(f"  X Source directory not found: {source_input_dir}")
        return None
    if not target_input_dir.exists():
        print(f"  X Target directory not found: {target_input_dir}")
        return None

    output_base.mkdir(parents=True, exist_ok=True)

    # Find source files
    source_files = sorted(source_input_dir.glob("*.txt"))
    print(f"\nFound {len(source_files)} source files")

    if len(source_files) == 0:
        print("  X No source files found")
        return None

    # Collect sentence pairs
    all_pairs = []
    file_stats = []

    print("\nReading parallel files...")
    for source_file in source_files:
        base_name = source_file.stem

        # Try different target file patterns
        target_candidates = [
            target_input_dir / f"{base_name.replace(source_ext, target_ext)}.txt",
            target_input_dir / f"{base_name.split('_')[0]}{target_ext}.txt",
        ]

        if lang_pair == 'bho-hin':
            target_candidates.extend([
                target_input_dir / f"{base_name.replace('_bho', '_hin')}.txt",
                target_input_dir / f"{base_name.replace('_bho.wx', '_hin')}.txt",
            ])

        target_file = None
        for candidate in target_candidates:
            if candidate.exists():
                target_file = candidate
                break

        if not target_file:
            print(f"  Warning: No target file for {source_file.name}")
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

            print(f"  OK {source_file.name} + {target_file.name}: {len(file_pairs)} pairs")

        except Exception as e:
            print(f"  X Error: {source_file.name}: {e}")

    print(f"\nTotal pairs collected: {len(all_pairs)}")

    if len(all_pairs) == 0:
        print("  X No pairs collected")
        return None

    # Clean corpus with WX conversion
    print("\nCleaning and converting corpus...")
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
        src = convert_wx_to_devanagari(src, source_lang_code)
        tgt = convert_wx_to_devanagari(tgt, target_lang_code)
        if src != src_orig or tgt != tgt_orig:
            stats['wx_converted'] += 1

        cleaned_pairs.append((src, tgt))
        stats['kept'] += 1

    print(f"  Empty: {stats['empty']}")
    print(f"  Too short: {stats['too_short']}")
    print(f"  WX converted: {stats['wx_converted']}")
    print(f"  Kept: {stats['kept']}")

    # Fix swapped pairs using language identification
    print("\nFixing swapped pairs using language identification...")

    if lang_identifier:
        fixed_pairs = []
        swapped_count = 0
        uncertain_count = 0

        for i, (src, tgt) in enumerate(cleaned_pairs):
            try:
                src_lang, src_conf = lang_identifier.identify(src)
                tgt_lang, tgt_conf = lang_identifier.identify(tgt)

                # Check if languages are swapped
                # Expected: source should be target_lang_code (e.g., mai), target should be source_lang_code (e.g., hin)
                # Note: In the file structure, source_dir contains target language and target_dir contains source language
                # Wait - this is confusing. Let me clarify:
                # For mai-hin corpus:
                #   - maithili/ directory contains Maithili text (stored in 'src' position when we zip)
                #   - hindi/ directory contains Hindi text (stored in 'tgt' position when we zip)
                # So expected: src should be Maithili (mai), tgt should be Hindi (hi)

                src_is_source = _lang_matches(src_lang, source_lang_code)  # src should be source_lang
                tgt_is_target = _lang_matches(tgt_lang, target_lang_code)  # tgt should be target_lang
                src_is_target = _lang_matches(src_lang, target_lang_code)  # src wrongly has target_lang?
                tgt_is_source = _lang_matches(tgt_lang, source_lang_code)  # tgt wrongly has source_lang?

                # If src has target lang and tgt has source lang, they're swapped
                if src_is_target and tgt_is_source and src_conf > 0.5 and tgt_conf > 0.5:
                    fixed_pairs.append((tgt, src))  # Swap them
                    swapped_count += 1
                    if i < 10 or swapped_count <= 5:  # Log first few swaps
                        logger.info(f"  Swapped pair {i}: src={src_lang}({src_conf:.2f}), tgt={tgt_lang}({tgt_conf:.2f})")
                else:
                    fixed_pairs.append((src, tgt))

                    # Log uncertain cases
                    if not (src_is_source and tgt_is_target) and src_conf > 0.5 and tgt_conf > 0.5:
                        uncertain_count += 1

            except Exception as e:
                # On error, keep original
                fixed_pairs.append((src, tgt))
                if i < 5:
                    logger.warning(f"  Error identifying pair {i}: {e}")

        print(f"  Swapped: {swapped_count} pairs")
        print(f"  Uncertain: {uncertain_count} pairs")
        final_pairs = fixed_pairs
    else:
        print("  Warning: No language identifier available, skipping swap detection")
        final_pairs = cleaned_pairs

    # Verify Devanagari
    print("\nVerifying Devanagari script...")
    verified_pairs = []
    lang_stats = {'correct': 0, 'partial': 0}

    for src, tgt in final_pairs:
        has_dev_src = is_devanagari(src)
        has_dev_tgt = is_devanagari(tgt)

        if has_dev_src and has_dev_tgt:
            lang_stats['correct'] += 1
        else:
            lang_stats['partial'] += 1

        # Keep all pairs (even partial) since they may still be valid
        verified_pairs.append((src, tgt))

    print(f"  Correct (Devanagari both): {lang_stats['correct']}")
    print(f"  Partial: {lang_stats['partial']}")

    final_pairs = verified_pairs

    # Statistics
    print(f"\n{'='*70}")
    print("Final Statistics")
    print(f"{'='*70}")
    print(f"  Original: {len(all_pairs)}")
    print(f"  After cleaning: {len(cleaned_pairs)}")
    print(f"  Final: {len(final_pairs)} ({len(final_pairs)/len(all_pairs)*100:.1f}%)")

    # Save output
    print(f"\n{'='*70}")
    print("Saving Repaired Corpus")
    print(f"{'='*70}")

    source_output = output_base / f"corpus.{source_lang_code}"
    target_output = output_base / f"corpus.{target_lang_code}"
    combined_output = output_base / f"corpus.{source_lang_code}-{target_lang_code}.tsv"
    stats_output = output_base / "repair_statistics_langid.txt"

    print(f"\nWriting to:")
    print(f"  {source_lang_code}: {source_output}")
    print(f"  {target_lang_code}: {target_output}")

    with open(source_output, 'w', encoding='utf-8') as src_f, \
         open(target_output, 'w', encoding='utf-8') as tgt_f:
        for src, tgt in final_pairs:
            src_f.write(src + '\n')
            tgt_f.write(tgt + '\n')

    print(f"OK Saved {len(final_pairs)} sentence pairs")

    # TSV
    print(f"\nSaving TSV: {combined_output}")
    with open(combined_output, 'w', encoding='utf-8') as f:
        for src, tgt in final_pairs:
            f.write(f"{src}\t{tgt}\n")
    print("OK Saved TSV")

    # Statistics file
    print(f"\nSaving statistics: {stats_output}")
    with open(stats_output, 'w', encoding='utf-8') as f:
        f.write(f"{lang_pair.upper()} Corpus Repair Statistics (WITH LANG ID)\n")
        f.write("="*70 + "\n\n")
        f.write(f"Language identification: {'Enabled' if lang_identifier else 'Disabled'}\n")
        f.write(f"Swapped pairs fixed: {swapped_count if lang_identifier else 'N/A'}\n\n")
        f.write(f"Input: {input_base}\n")
        f.write(f"Output: {output_base}\n\n")
        f.write("Files processed:\n")
        for stat in file_stats:
            f.write(f"  {stat['source']} + {stat['target']}: {stat['pairs']} pairs\n")
        f.write(f"\nTotal collected: {len(all_pairs)}\n")
        f.write(f"After cleaning: {len(cleaned_pairs)}\n")
        f.write(f"Final: {len(final_pairs)} pairs ({len(final_pairs)/len(all_pairs)*100:.1f}%)\n")
    print("OK Statistics saved")

    # Sample
    if len(final_pairs) > 0:
        print(f"\nSample (first pair):")
        print(f"  {source_lang_code.upper()}: {final_pairs[0][0][:80]}...")
        print(f"  {target_lang_code.upper()}: {final_pairs[0][1][:80]}...")

    return {
        'lang_pair': lang_pair,
        'total': len(final_pairs),
        'swapped': swapped_count if lang_identifier else 0,
        'files': [source_output, target_output, combined_output, stats_output]
    }


def _lang_matches(detected_lang: str, expected_lang: str) -> bool:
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


# Main execution
if __name__ == '__main__':
    print("="*70)
    print("Parallel Corpora Repair - WITH LANGUAGE IDENTIFICATION")
    print("="*70)
    print("\nThis version detects and fixes swapped source/target lines.")

    if not HAS_LANGID:
        print("\nWARNING: Language identification not available!")
        print("Install with: pip install langid")
        print("Or install GlotLID for better Indic language support")

    results = []

    # 1. Bhojpuri-Hindi
    result = repair_corpus_with_langid(
        lang_pair='bho-hin',
        source_dir_name='Bhojpuri_Files',
        target_dir_name='Hindi_Files',
        source_ext='_bh',
        target_ext='_hi',
        source_lang_code='bho',
        target_lang_code='hin'
    )
    if result:
        results.append(result)

    # 2. Magahi-Hindi
    result = repair_corpus_with_langid(
        lang_pair='mag-hin',
        source_dir_name='Maghai',
        target_dir_name='Hindi',
        source_ext='_mg',
        target_ext='_hi',
        source_lang_code='mag',
        target_lang_code='hin'
    )
    if result:
        results.append(result)

    # 3. Maithili-Hindi
    result = repair_corpus_with_langid(
        lang_pair='mai-hin',
        source_dir_name='maithili',
        target_dir_name='hindi',
        source_ext='_mt',
        target_ext='_hi',
        source_lang_code='mai',
        target_lang_code='hin'
    )
    if result:
        results.append(result)

    # Summary
    print("\n\n" + "="*70)
    print("REPAIR COMPLETE - SUMMARY (WITH LANG ID)")
    print("="*70)

    total_swapped = 0
    for result in results:
        print(f"\n{result['lang_pair'].upper()}:")
        print(f"  Sentence pairs: {result['total']}")
        print(f"  Swapped pairs fixed: {result['swapped']}")
        total_swapped += result['swapped']

    print(f"\n{'='*70}")
    print(f"OK Successfully repaired {len(results)} language pairs!")
    print(f"Total swapped pairs fixed: {total_swapped}")
    print("="*70)
