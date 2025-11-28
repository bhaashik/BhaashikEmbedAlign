"""
Repair All Parallel Corpora (Bhojpuri-Hindi, Magahi-Hindi, Maithili-Hindi)
"""

from pathlib import Path
import sys

def repair_corpus(lang_pair, source_dir_name, target_dir_name, source_ext, target_ext, source_lang_code, target_lang_code):
    """
    Repair a parallel corpus.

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
    print(f"Processing {lang_pair.upper()} Corpus")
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

    # Clean corpus
    print("\nCleaning corpus...")
    cleaned_pairs = []
    stats = {
        'empty_source': 0,
        'empty_target': 0,
        'too_short': 0,
        'too_long': 0,
        'kept': 0
    }

    MIN_LENGTH = 5
    MAX_LENGTH = 1000

    for src, tgt in all_pairs:
        src = ' '.join(src.split())
        tgt = ' '.join(tgt.split())

        if not src:
            stats['empty_source'] += 1
            continue
        if not tgt:
            stats['empty_target'] += 1
            continue
        if len(src) < MIN_LENGTH or len(tgt) < MIN_LENGTH:
            stats['too_short'] += 1
            continue
        if len(src) > MAX_LENGTH or len(tgt) > MAX_LENGTH:
            stats['too_long'] += 1
            continue

        cleaned_pairs.append((src, tgt))
        stats['kept'] += 1

    print(f"  Empty source: {stats['empty_source']}")
    print(f"  Empty target: {stats['empty_target']}")
    print(f"  Too short: {stats['too_short']}")
    print(f"  Too long: {stats['too_long']}")
    print(f"  Kept: {stats['kept']}")

    # Language verification (Devanagari check)
    print("\nVerifying Devanagari script...")
    verified_pairs = []
    lang_stats = {
        'correct': 0,
        'incorrect_source': 0,
        'incorrect_target': 0
    }

    for src, tgt in cleaned_pairs:
        has_devanagari_src = any('\u0900' <= c <= '\u097F' for c in src)
        has_devanagari_tgt = any('\u0900' <= c <= '\u097F' for c in tgt)

        if has_devanagari_src and has_devanagari_tgt:
            verified_pairs.append((src, tgt))
            lang_stats['correct'] += 1
        else:
            if not has_devanagari_src:
                lang_stats['incorrect_source'] += 1
            if not has_devanagari_tgt:
                lang_stats['incorrect_target'] += 1

    print(f"  Correct (Devanagari): {lang_stats['correct']}")
    print(f"  Incorrect source: {lang_stats['incorrect_source']}")
    print(f"  Incorrect target: {lang_stats['incorrect_target']}")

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
    stats_output = output_base / "repair_statistics.txt"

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
        f.write(f"{lang_pair.upper()} Corpus Repair Statistics\n")
        f.write("="*70 + "\n\n")
        f.write(f"Input: {input_base}\n")
        f.write(f"Output: {output_base}\n\n")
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
print("Parallel Corpora Repair - All Languages")
print("="*70)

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
print("REPAIR COMPLETE - SUMMARY")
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
