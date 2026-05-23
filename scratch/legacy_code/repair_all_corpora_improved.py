"""
Improved Parallel Corpora Repair (Bhojpuri-Hindi, Magahi-Hindi, Maithili-Hindi)

Improvements:
1. Converts WX notation to Devanagari using indic-transliteration
2. Removes restrictive "too long" filter
3. Better handling of mixed scripts
"""

from pathlib import Path
import sys
import re

# Import indic-transliteration for WX conversion
try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    HAS_TRANSLITERATION = True
except ImportError:
    print("Warning: indic-transliteration not available. WX conversion disabled.")
    HAS_TRANSLITERATION = False


def is_devanagari(text):
    """Check if text contains Devanagari script."""
    return any('\u0900' <= c <= '\u097F' for c in text)


def is_wx_notation(text):
    """
    Check if text appears to be in WX notation.
    WX uses ASCII characters with markers like _ and capital letters.
    """
    # Common WX patterns:
    # - Words ending with _ (visarga marker)
    # - Capital letters in middle of words (special sounds)
    # - Numbers like 2, 3 for special marks
    wx_patterns = [
        r'[a-zA-Z]+_',  # Words with underscore
        r'[a-z][A-Z]',  # Mixed case in words
        r'[०-९][२३]',  # Devanagari digits followed by 2 or 3
    ]

    # Check if text has Latin characters (possible WX)
    has_latin = any('a' <= c.lower() <= 'z' for c in text)

    # Check WX-specific patterns
    has_wx_patterns = any(re.search(pattern, text) for pattern in wx_patterns)

    return has_latin or has_wx_patterns


def convert_wx_to_devanagari(text, lang_code):
    """
    Convert WX notation to Devanagari.

    Args:
        text: Input text (may be WX notation or mixed)
        lang_code: Language code (for context)

    Returns:
        Text in Devanagari script
    """
    if not HAS_TRANSLITERATION:
        return text

    # If already mostly Devanagari, return as-is
    if is_devanagari(text) and not is_wx_notation(text):
        return text

    try:
        # Try to transliterate from WX to Devanagari
        converted = transliterate(text, sanscript.WX, sanscript.DEVANAGARI)
        return converted
    except Exception as e:
        # If conversion fails, try to clean and return original
        return text


def repair_corpus(lang_pair, source_dir_name, target_dir_name, source_ext, target_ext,
                  source_lang_code, target_lang_code):
    """
    Repair a parallel corpus with improved handling of WX notation and length.

    Args:
        lang_pair: Language pair directory name (e.g., 'bho-hin', 'mag-hin', 'mai-hin')
        source_dir_name: Source language directory name
        target_dir_name: Target language directory name
        source_ext: Source file extension pattern (e.g., '_bh', '_mg', '_mt')
        target_ext: Target file extension pattern (e.g., '_hi', '_hin')
        source_lang_code: Source language code for output (e.g., 'bho', 'mag', 'mai')
        target_lang_code: Target language code for output (e.g., 'hin')
    """

    print("\n" + "="*70)
    print(f"Processing {lang_pair.upper()} Corpus (IMPROVED)")
    print("="*70)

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

    # Check if directories exist
    if not source_input_dir.exists():
        print(f"  ✗ Source directory not found: {source_input_dir}")
        return None
    if not target_input_dir.exists():
        print(f"  ✗ Target directory not found: {target_input_dir}")
        return None

    # Create output directory
    output_base.mkdir(parents=True, exist_ok=True)

    # Find source files
    source_files = sorted(source_input_dir.glob("*.txt"))
    print(f"\nFound {len(source_files)} source files")

    if len(source_files) == 0:
        print(f"  ✗ No source files found")
        return None

    # Collect sentence pairs
    all_pairs = []
    file_stats = []

    print("\nReading parallel files...")
    for source_file in source_files:
        # Determine corresponding target file
        base_name = source_file.stem

        # Try different target file patterns
        target_candidates = [
            target_input_dir / f"{base_name.replace(source_ext, target_ext)}.txt",
            target_input_dir / f"{base_name.split('_')[0]}{target_ext}.txt",
        ]

        # For Bhojpuri, try additional patterns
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
            print(f"  ⚠ No target file for {source_file.name}")
            continue

        # Read both files
        try:
            with open(source_file, 'r', encoding='utf-8') as f:
                source_lines = [line.strip() for line in f if line.strip()]

            with open(target_file, 'r', encoding='utf-8') as f:
                target_lines = [line.strip() for line in f if line.strip()]

            # Check line count
            if len(source_lines) != len(target_lines):
                print(f"  ⚠ Mismatch: {source_file.name} ({len(source_lines)}) vs {target_file.name} ({len(target_lines)})")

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

            print(f"  ✓ {source_file.name} + {target_file.name}: {len(file_pairs)} pairs")

        except Exception as e:
            print(f"  ✗ Error: {source_file.name}: {e}")

    print(f"\nTotal pairs collected: {len(all_pairs)}")

    if len(all_pairs) == 0:
        print("  ✗ No pairs collected")
        return None

    # Clean and convert corpus
    print("\nCleaning and converting corpus...")
    cleaned_pairs = []
    stats = {
        'empty_source': 0,
        'empty_target': 0,
        'too_short': 0,
        'wx_converted_source': 0,
        'wx_converted_target': 0,
        'kept': 0
    }

    MIN_LENGTH = 5  # Keep minimum length check
    # Removed MAX_LENGTH - keep all aligned pairs regardless of length!

    for src, tgt in all_pairs:
        # Clean whitespace
        src = ' '.join(src.split())
        tgt = ' '.join(tgt.split())

        # Check for empty
        if not src:
            stats['empty_source'] += 1
            continue
        if not tgt:
            stats['empty_target'] += 1
            continue

        # Check minimum length
        if len(src) < MIN_LENGTH or len(tgt) < MIN_LENGTH:
            stats['too_short'] += 1
            continue

        # Convert WX notation to Devanagari if needed
        if is_wx_notation(src):
            src_converted = convert_wx_to_devanagari(src, source_lang_code)
            if src_converted != src:
                stats['wx_converted_source'] += 1
                src = src_converted

        if is_wx_notation(tgt):
            tgt_converted = convert_wx_to_devanagari(tgt, target_lang_code)
            if tgt_converted != tgt:
                stats['wx_converted_target'] += 1
                tgt = tgt_converted

        cleaned_pairs.append((src, tgt))
        stats['kept'] += 1

    print(f"  Empty source: {stats['empty_source']}")
    print(f"  Empty target: {stats['empty_target']}")
    print(f"  Too short: {stats['too_short']}")
    print(f"  WX converted (source): {stats['wx_converted_source']}")
    print(f"  WX converted (target): {stats['wx_converted_target']}")
    print(f"  Kept: {stats['kept']}")

    # Language verification (Devanagari check) - now just for statistics
    print("\nVerifying Devanagari script...")
    verified_pairs = []
    lang_stats = {
        'correct': 0,
        'partial_source': 0,
        'partial_target': 0,
        'kept_anyway': 0
    }

    for src, tgt in cleaned_pairs:
        has_devanagari_src = is_devanagari(src)
        has_devanagari_tgt = is_devanagari(tgt)

        if has_devanagari_src and has_devanagari_tgt:
            verified_pairs.append((src, tgt))
            lang_stats['correct'] += 1
        else:
            # Keep the pair anyway - might be useful even with some non-Devanagari
            verified_pairs.append((src, tgt))
            lang_stats['kept_anyway'] += 1
            if not has_devanagari_src:
                lang_stats['partial_source'] += 1
            if not has_devanagari_tgt:
                lang_stats['partial_target'] += 1

    print(f"  Correct (Devanagari): {lang_stats['correct']}")
    print(f"  Partial source: {lang_stats['partial_source']}")
    print(f"  Partial target: {lang_stats['partial_target']}")
    print(f"  Kept anyway: {lang_stats['kept_anyway']}")

    final_pairs = verified_pairs

    # Statistics
    print(f"\n{'='*70}")
    print("Final Statistics")
    print(f"{'='*70}")
    print(f"  Original: {len(all_pairs)}")
    print(f"  After cleaning: {len(cleaned_pairs)}")
    print(f"  After verification: {len(final_pairs)}")
    print(f"  Removed: {len(all_pairs) - len(final_pairs)}")
    print(f"  Kept: {len(final_pairs)} ({len(final_pairs)/len(all_pairs)*100:.1f}%)")

    # Save output
    print(f"\n{'='*70}")
    print("Saving Repaired Corpus")
    print(f"{'='*70}")

    source_output = output_base / f"corpus.{source_lang_code}"
    target_output = output_base / f"corpus.{target_lang_code}"
    combined_output = output_base / f"corpus.{source_lang_code}-{target_lang_code}.tsv"
    stats_output = output_base / "repair_statistics_improved.txt"

    print(f"\nWriting to:")
    print(f"  {source_lang_code}: {source_output}")
    print(f"  {target_lang_code}: {target_output}")

    with open(source_output, 'w', encoding='utf-8') as src_f, \
         open(target_output, 'w', encoding='utf-8') as tgt_f:
        for src, tgt in final_pairs:
            src_f.write(src + '\n')
            tgt_f.write(tgt + '\n')

    print(f"✓ Saved {len(final_pairs)} sentence pairs")

    # TSV
    print(f"\nSaving TSV: {combined_output}")
    with open(combined_output, 'w', encoding='utf-8') as f:
        for src, tgt in final_pairs:
            f.write(f"{src}\t{tgt}\n")
    print(f"✓ Saved TSV")

    # Statistics file
    print(f"\nSaving statistics: {stats_output}")
    with open(stats_output, 'w', encoding='utf-8') as f:
        f.write(f"{lang_pair.upper()} Corpus Repair Statistics (IMPROVED)\n")
        f.write("="*70 + "\n\n")
        f.write(f"Input: {input_base}\n")
        f.write(f"Output: {output_base}\n\n")
        f.write("Improvements:\n")
        f.write("  - WX notation converted to Devanagari\n")
        f.write("  - Removed 'too long' filter\n")
        f.write("  - Keep all aligned pairs regardless of length\n\n")
        f.write("Files processed:\n")
        for stat in file_stats:
            f.write(f"  {stat['source']} + {stat['target']}: {stat['pairs']} pairs\n")
        f.write(f"\nTotal collected: {len(all_pairs)}\n\n")
        f.write("Cleaning:\n")
        for key, value in stats.items():
            f.write(f"  {key}: {value}\n")
        f.write("\nLanguage verification:\n")
        for key, value in lang_stats.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\nFinal: {len(final_pairs)} pairs ({len(final_pairs)/len(all_pairs)*100:.1f}%)\n")
    print(f"✓ Statistics saved")

    # Sample
    if len(final_pairs) > 0:
        print(f"\nSample (first pair):")
        print(f"  {source_lang_code.upper()}: {final_pairs[0][0][:80]}...")
        print(f"  {target_lang_code.upper()}: {final_pairs[0][1][:80]}...")

    return {
        'lang_pair': lang_pair,
        'total': len(final_pairs),
        'files': [source_output, target_output, combined_output, stats_output]
    }


# Main execution
print("="*70)
print("Parallel Corpora Repair - All Languages (IMPROVED)")
print("="*70)
print("\nImprovements:")
print("  ✓ WX notation conversion to Devanagari")
print("  ✓ Removed 'too long' filter")
print("  ✓ Keep all properly aligned pairs")

results = []

# 1. Bhojpuri-Hindi
result = repair_corpus(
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
result = repair_corpus(
    lang_pair='mag-hin',
    source_dir_name='Maghai',  # Note: typo in original directory name
    target_dir_name='Hindi',
    source_ext='_mg',
    target_ext='_hi',
    source_lang_code='mag',
    target_lang_code='hin'
)
if result:
    results.append(result)

# 3. Maithili-Hindi
result = repair_corpus(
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

# Final summary
print("\n\n" + "="*70)
print("REPAIR COMPLETE - SUMMARY (IMPROVED)")
print("="*70)

for result in results:
    print(f"\n{result['lang_pair'].upper()}:")
    print(f"  Sentence pairs: {result['total']}")
    print(f"  Output files:")
    for file in result['files']:
        print(f"    - {file}")

print("\n" + "="*70)
print(f"✓ Successfully repaired {len(results)} language pairs!")
print("="*70)
