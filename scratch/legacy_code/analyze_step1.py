import re
from pathlib import Path

base = Path('output/repair-eval-data/tf-idf-aryan-repaired-step-1')
for sub in ['bho-hin/Hi-Bh_Parallel-Corpus_PART-1/Bhojpuri_Files',
            'bho-hin/Hi-Bh_Parallel-Corpus_PART-1/Hindi_Files',
            'bho-hin/Hi-Bh_Parallel-Corpus_PART-2/Bhojpuri_Files',
            'bho-hin/Hi-Bh_Parallel-Corpus_PART-2/Hindi_Files',
            'mag-hin/Maghai', 'mag-hin/Hindi',
            'mai-hin/maithili', 'mai-hin/hindi']:
    d = base / sub
    if not d.exists():
        print(f'{sub}: NOT FOUND'); continue
    files = [f for f in d.iterdir() if f.suffix == '.txt' and '.wx.' not in f.name]
    nums = sorted([int(re.match(r'(\d+)', f.name).group(1)) for f in files if re.match(r'(\d+)', f.name)])
    total = sum(len(open(str(f), encoding='utf-8').readlines()) for f in files)
    label = sub.split('/')[-1]
    print(f'{label:25s}: {len(files):3d} files, #{min(nums)}-{max(nums)}, total_lines={total}')
