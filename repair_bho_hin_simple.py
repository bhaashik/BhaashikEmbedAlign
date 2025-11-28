"""
Simple Bhojpuri-Hindi Corpus Repair Script
Standalone - no dependencies on framework modules
"""

from pathlib import Path

# Input and output directories
input_base = Path("input/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-1")
output_base = Path("output/PV-BMM-Plain-Text/plain-text/bho-hin/Hi-Bh_Parallel-Corpus_PART-1")

bho_input_dir = input_base / "Bhojpuri_Files"
hin_input_dir = input_base / "Hindi_Files"

print("="*70)
print("Bhojpuri-Hindi Parallel Corpus Repair")
print("="*70)
print(f"\nInput directories:")
print(f"  Bhojpuri: {bho_input_dir}")
print(f"  Hindi: {hin_input_dir}")

# Create output directory
output_base.mkdir(parents=True, exist_ok=True)
print(f"\nOutput directory: {output_base}")

# Find all Bhojpuri files
bho_files = sorted(bho_input_dir.glob("*.txt"))
print(f"\nFound {len(bho_files)} Bhojpuri files")

# Collect all sentence pairs
all_pairs = []
file_stats = []

print("\nReading parallel files...")
for bho_file in bho_files:
    # Determine corresponding Hindi file
    base_name = bho_file.stem

    # Try different Hindi file patterns
    hindi_candidates = [
        hin_input_dir / f"{base_name.replace('_bh', '_hi')}.txt",
        hin_input_dir / f"{base_name.replace('_bho', '_hin')}.txt",
        hin_input_dir / f"{base_name.replace('_bho.wx', '_hin')}.txt",
        hin_input_dir / f"{base_name.split('_')[0]}_hi.txt",
        hin_input_dir / f"{base_name.split('_')[0]}_hin.txt",
    ]

    hin_file = None
    for candidate in hindi_candidates:
        if candidate.exists():
            hin_file = candidate
            break

    if not hin_file:
        print(f"  ⚠ No Hindi file found for {bho_file.name}")
        continue

    # Read both files
    try:
        with open(bho_file, 'r', encoding='utf-8') as f:
            bho_lines = [line.strip() for line in f if line.strip()]

        with open(hin_file, 'r', encoding='utf-8') as f:
            hin_lines = [line.strip() for line in f if line.strip()]

        # Check if counts match
        if len(bho_lines) != len(hin_lines):
            print(f"  ⚠ Line mismatch: {bho_file.name} ({len(bho_lines)}) vs {hin_file.name} ({len(hin_lines)})")

        # Pair up sentences
        file_pairs = []
        for bho_sent, hin_sent in zip(bho_lines, hin_lines):
            if bho_sent and hin_sent:
                file_pairs.append((bho_sent, hin_sent))

        all_pairs.extend(file_pairs)
        file_stats.append({
            'bho_file': bho_file.name,
            'hin_file': hin_file.name,
            'pairs': len(file_pairs)
        })

        print(f"  ✓ {bho_file.name} + {hin_file.name}: {len(file_pairs)} pairs")

    except Exception as e:
        print(f"  ✗ Error reading {bho_file.name}: {e}")

print(f"\nTotal sentence pairs collected: {len(all_pairs)}")

# Cleaning
print("\n" + "="*70)
print("Cleaning Corpus")
print("="*70)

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

for bho, hin in all_pairs:
    # Clean whitespace
    bho = ' '.join(bho.split())
    hin = ' '.join(hin.split())

    # Check for issues
    if not bho:
        stats['empty_source'] += 1
        continue
    if not hin:
        stats['empty_target'] += 1
        continue
    if len(bho) < MIN_LENGTH or len(hin) < MIN_LENGTH:
        stats['too_short'] += 1
        continue
    if len(bho) > MAX_LENGTH or len(hin) > MAX_LENGTH:
        stats['too_long'] += 1
        continue

    cleaned_pairs.append((bho, hin))
    stats['kept'] += 1

print(f"\nCleaning statistics:")
print(f"  Empty source: {stats['empty_source']}")
print(f"  Empty target: {stats['empty_target']}")
print(f"  Too short (<{MIN_LENGTH} chars): {stats['too_short']}")
print(f"  Too long (>{MAX_LENGTH} chars): {stats['too_long']}")
print(f"  Kept: {stats['kept']}")

# Language verification
print("\nVerifying languages (Devanagari script)...")
verified_pairs = []
lang_stats = {
    'correct': 0,
    'incorrect_bho': 0,
    'incorrect_hin': 0
}

for bho, hin in cleaned_pairs:
    # Check for Devanagari script
    has_devanagari_bho = any('\u0900' <= c <= '\u097F' for c in bho)
    has_devanagari_hin = any('\u0900' <= c <= '\u097F' for c in hin)

    if has_devanagari_bho and has_devanagari_hin:
        verified_pairs.append((bho, hin))
        lang_stats['correct'] += 1
    else:
        if not has_devanagari_bho:
            lang_stats['incorrect_bho'] += 1
        if not has_devanagari_hin:
            lang_stats['incorrect_hin'] += 1

print(f"  Correct (both Devanagari): {lang_stats['correct']}")
print(f"  Incorrect Bhojpuri: {lang_stats['incorrect_bho']}")
print(f"  Incorrect Hindi: {lang_stats['incorrect_hin']}")

final_pairs = verified_pairs

# Final statistics
print(f"\n" + "="*70)
print(f"Final Statistics")
print(f"="*70)
print(f"  Original pairs: {len(all_pairs)}")
print(f"  After cleaning: {len(cleaned_pairs)}")
print(f"  After verification: {len(final_pairs)}")
print(f"  Removed: {len(all_pairs) - len(final_pairs)}")
print(f"  Kept: {len(final_pairs)} ({len(final_pairs)/len(all_pairs)*100:.1f}%)")

# Save to output
print(f"\n" + "="*70)
print("Saving Repaired Corpus")
print(f"="*70)

# Standard SMT format
bho_output = output_base / "corpus.bho"
hin_output = output_base / "corpus.hin"

print(f"\nWriting to:")
print(f"  Bhojpuri: {bho_output}")
print(f"  Hindi: {hin_output}")

with open(bho_output, 'w', encoding='utf-8') as bho_f, \
     open(hin_output, 'w', encoding='utf-8') as hin_f:
    for bho, hin in final_pairs:
        bho_f.write(bho + '\n')
        hin_f.write(hin + '\n')

print(f"✓ Saved {len(final_pairs)} sentence pairs")

# TSV format
combined_output = output_base / "corpus.bho-hin.tsv"
print(f"\nSaving combined TSV: {combined_output}")
with open(combined_output, 'w', encoding='utf-8') as f:
    for bho, hin in final_pairs:
        f.write(f"{bho}\t{hin}\n")
print(f"✓ Saved TSV file")

# Statistics file
stats_output = output_base / "repair_statistics.txt"
print(f"\nSaving statistics: {stats_output}")
with open(stats_output, 'w', encoding='utf-8') as f:
    f.write("Bhojpuri-Hindi Corpus Repair Statistics\n")
    f.write("="*70 + "\n\n")
    f.write(f"Input: {input_base}\n")
    f.write(f"Output: {output_base}\n\n")
    f.write(f"Files processed:\n")
    for stat in file_stats:
        f.write(f"  {stat['bho_file']} + {stat['hin_file']}: {stat['pairs']} pairs\n")
    f.write(f"\nTotal collected: {len(all_pairs)}\n\n")
    f.write("Cleaning:\n")
    for key, value in stats.items():
        f.write(f"  {key}: {value}\n")
    f.write(f"\nLanguage verification:\n")
    for key, value in lang_stats.items():
        f.write(f"  {key}: {value}\n")
    f.write(f"\nFinal: {len(final_pairs)} pairs ({len(final_pairs)/len(all_pairs)*100:.1f}%)\n")
print(f"✓ Statistics saved")

# Sample output
print(f"\n" + "="*70)
print("Sample Output (first 3 pairs)")
print(f"="*70)
for i, (bho, hin) in enumerate(final_pairs[:3], 1):
    print(f"\nPair {i}:")
    print(f"  BHO: {bho[:80]}..." if len(bho) > 80 else f"  BHO: {bho}")
    print(f"  HIN: {hin[:80]}..." if len(hin) > 80 else f"  HIN: {hin}")

print(f"\n" + "="*70)
print("✓ Corpus Repair Complete!")
print(f"="*70)
print(f"\nOutput files:")
print(f"  - {bho_output} ({len(final_pairs)} lines)")
print(f"  - {hin_output} ({len(final_pairs)} lines)")
print(f"  - {combined_output}")
print(f"  - {stats_output}")
print()
