# Word Alignment Guide

> **Project scope** — This [EmbedAlign](../README.md#project-scope) workflow predicts links within existing sentence pairs.
> To correct them manually, export explicit-NULL A3 and open it in the [PyAlign reviewer](https://github.com/bhaashik/BhaashikPyAlign/blob/refactor/reconcile-pyalign/docs/REVIEW.md).
> Preserve token boundaries during exchange because links refer to positions.

`biembed-word-align` aligns words between source and target sentences using
[awesome-align](https://github.com/neulab/awesome-align) (fine-tuned mBERT,
checkpoint `aneuraz/awesome-align-with-co`).  It outputs Pharaoh format,
tab-separated triples, or GIZA++ A3.final files, and optionally applies
**NULL-alignment reduction** as a post-processing step.

---

## Contents

1. [Installation](#1-installation)
2. [Quick examples](#2-quick-examples)
3. [Output formats](#3-output-formats)
4. [NULL-alignment reduction](#4-null-alignment-reduction)
5. [A3.final format reference](#5-a3final-format-reference)
6. [Post-processing an existing A3.final](#6-post-processing-an-existing-a3final)
7. [Strategy comparison](#7-strategy-comparison)
8. [Performance notes](#8-performance-notes)
9. [Full option reference](#9-full-option-reference)

---

## 1. Installation

```bash
pip install -e ".[word-align]"   # installs transformers, torch, accelerate
```

The HuggingFace checkpoint (`aneuraz/awesome-align-with-co`, ~680 MB) is
downloaded automatically on first use and cached under `$HF_HOME`.

A3.final I/O additionally requires **BhaashikPyAlign** to be accessible at
`../BhaashikPyAlign/` (sibling of this repo):

```bash
pip install sortedcontainers   # BhaashikPyAlign's only extra dependency
# BhaashikPyAlign itself is loaded via path injection (Python ≥3.12 required
# to pip-install it; path injection works with Python 3.10)
```

---

## 2. Quick examples

```bash
# Pharaoh output to stdout — one "i-j" pair string per sentence pair
biembed-word-align --src bho.txt --tgt hin.txt

# GPU (strongly recommended for >1000 sentence pairs)
biembed-word-align --src bho.txt --tgt hin.txt --device cuda

# Write to a file
biembed-word-align --src bho.txt --tgt hin.txt --output alignments.txt

# TSV: src TAB tgt TAB pharaoh — useful for downstream inspection
biembed-word-align --src bho.txt --tgt hin.txt --format tsv --output alignments.tsv

# A3.final (GIZA++/mgiza++ format)
biembed-word-align --src bho.txt --tgt hin.txt \
    --format a3 --output alignments.A3.final

# A3.final with NULL-alignment reduction (see §4)
biembed-word-align --src bho.txt --tgt hin.txt \
    --format a3 --reduce-nulls --output alignments.A3.final
```

Input files must be **pre-tokenised** (one sentence per line, whitespace-split
tokens).

---

## 3. Output formats

### Pharaoh (default)

One line per sentence pair; each token is referenced by its 0-based position.

```
0-0 1-1 2-2
0-0 1-2 2-1 3-3
```

`src_idx-tgt_idx` means source word `src_idx` aligns to target word `tgt_idx`.

### TSV

Three tab-separated columns: source sentence, target sentence, Pharaoh string.

```
गइल	चला गया	0-0
गइल	चले गए हैं	0-0
```

Useful for manual inspection and downstream processing.

### A3.final (GIZA++ format)

Three-line blocks — one per sentence pair:

```
# Sentence pair (1) source length 2 target length 4 alignment score : 0.000000
चले गए हैं वह
NULL ({ 3 4 }) गइल ({ 1 2 })
```

- **Line 1**: header with 1-based sentence index, source length, target length,
  score.
- **Line 2**: target-language words (Hindi), 1-based positions 1..T.
- **Line 3**: `NULL` with the 1-based target positions it absorbs (unaligned
  targets), then each source word followed by its aligned target positions.

Requires BhaashikPyAlign.  See §5 for a full format walkthrough.

---

## 4. NULL-alignment reduction

### The problem

GIZA++, mgiza++, and cross-attention aligners (including awesome-align) often
align multi-word target expressions to a single source word but leave the
auxiliary or function words **NULL-aligned** (unaligned).  This is especially
common in Bhojpuri→Hindi alignments where one Bhojpuri verb maps to a Hindi
verbal complex:

```
Source (Bhojpuri):  गइल
Target (Hindi):     चले  गए  हैं  वह

Typical output:  गइल → चले गए   (positions 1 and 2)
                 हैं, वह → NULL   (auxiliaries left unaligned)
```

NULL-alignment reduction recovers these using adjacency heuristics: if a
NULL-aligned target word has an aligned neighbour nearby, inherit that
alignment.

### Enabling reduction

```bash
# --reduce-nulls uses the 'adjacent' strategy by default
biembed-word-align --src bho.txt --tgt hin.txt \
    --format a3 --reduce-nulls --output alignments.A3.final

# Choose a different strategy
biembed-word-align --src bho.txt --tgt hin.txt \
    --format a3 --reduce-nulls --null-reduce-strategy span \
    --null-reduce-window 3 --output alignments.A3.final
```

`--reduce-nulls` works with all three output formats, not just A3.final.

### Cascading fill

The recovery proceeds **left-to-right**: once a NULL-aligned word is recovered,
its inferred alignment is immediately available for the next word.  This
correctly fills entire runs of consecutive auxiliaries:

```
Before:  चले(1)→गइल  गए(2)→गइल  हैं(3)→NULL  वह(4)→NULL
Step 1:  हैं(3) gets left neighbour गए(2)→गइल  → हैं(3)→गइल
Step 2:  वह(4) gets left neighbour हैं(3)→गइल  → वह(4)→गइल  (cascade!)
After:   चले गए हैं वह  →  गइल  (all four target words aligned)
```

---

## 5. A3.final format reference

### Annotated example

```
# Sentence pair (1) source length 2 target length 4 alignment score : -2.5
चले गए हैं वह
NULL ({ 3 4 }) गइल ({ 1 2 }) गया ({ })
```

| Part | Meaning |
|------|---------|
| `source length 2` | 2 source (Bhojpuri) words |
| `target length 4` | 4 target (Hindi) words |
| Line 2 | Target words, 1-based: चले=1, गए=2, हैं=3, वह=4 |
| `NULL ({ 3 4 })` | Target positions 3 and 4 (हैं, वह) are NULL-aligned |
| `गइल ({ 1 2 })` | Source word "गइल" aligns to targets 1 and 2 (चले, गए) |
| `गया ({ })` | Source word "गया" has no aligned target words |

### Coordinate conventions (BhaashikPyAlign)

BhaashikPyAlign's internal indices are **swapped** relative to the on-disk
format (this is an internal detail; the file format is standard GIZA++):

| Concept | GIZA++ on disk | BhaashikPyAlign internal |
|---------|---------------|--------------------------|
| Line 2 words (Hindi) | "target language" | "source" (0-indexed) |
| Line 3 words (NULL + Bhojpuri) | "source language" | "target" (1-indexed; 1=NULL) |
| `src_sentence_length` in header | Bhojpuri count | Bhojpuri count (same) |
| `tgt_sentence_length` in header | Hindi count | Hindi count (same) |

The `biembed-word-align` bridge functions handle this conversion
transparently; you only ever work with Pharaoh pairs `(bho_0, hin_0)`.

---

## 6. Post-processing an existing A3.final

If you already have an A3.final file from mgiza++ or another aligner you can
apply NULL-alignment reduction **without re-running the aligner**:

```bash
biembed-word-align \
    --a3-input mgiza.A3.final \
    --reduce-nulls \
    --null-reduce-strategy span \
    --null-reduce-window 3 \
    --output reduced.A3.final
```

- `--a3-input` skips AwesomeAligner; only BhaashikPyAlign is needed.
- `--output` is **required** in this mode (no stdout for binary A3.final).
- `--reduce-nulls` must be set; otherwise the file is simply copied.
- `--format` is ignored (output is always A3.final when `--a3-input` is used).

---

## 7. Strategy comparison

Three NULL-reduction strategies are available via `--null-reduce-strategy`:

### `adjacent` (default)

Assign the NULL-aligned word to the same source as its **immediate** left or
right neighbour (left takes priority).  Fast and conservative.

```
... aligned(j-1) → src_A   NULL(j)   aligned(j+1) → src_B
Result: NULL(j) → src_A   (left takes priority)
```

Best for tight verbal complexes where auxiliaries always adjoin the main verb.

### `window`

Expand the search up to `--null-reduce-window` positions (default 2) in each
direction.  Prefers the closest aligned neighbour.

```
... aligned(j-2) → src_A   NULL(j-1)   NULL(j)   aligned(j+2) → src_B
Step 1 NULL(j-1): distance-2 left = src_A → NULL(j-1) → src_A
Step 2 NULL(j):   distance-1 left = src_A (cascade!) → NULL(j) → src_A
```

Better when multiple consecutive unaligned words separate anchors.

### `span`

Like `window`, but first checks whether **both** the nearest left and right
neighbours within the window map to the **same** source word (strong span
signal).  Falls back to the nearest aligned neighbour if no matching span is
found.

```
aligned(j-1) → src_A   NULL(j)   aligned(j+1) → src_A
Span match: left == right == src_A → NULL(j) → src_A  (high confidence)

aligned(j-1) → src_A   NULL(j)   aligned(j+1) → src_B
No span match → fallback: nearest = src_A (left wins)
```

Best for phrases where the span signal reliably identifies the governing source
word.  Use with `--null-reduce-window 3` for wider context.

### Choosing a strategy

| Scenario | Recommended |
|----------|-------------|
| Short verbal complexes (2–3 tokens), tight corpora | `adjacent` |
| Longer auxiliaries chains (3–5 tokens) | `window --null-reduce-window 3` |
| Nominal or prepositional phrases with clear span | `span --null-reduce-window 2` |
| Bhojpuri→Hindi NLLB data (general) | `span --null-reduce-window 3` |

---

## 8. Performance notes

| Setup | Throughput |
|-------|-----------|
| CPU, batch 32 | ~20–60 pairs/s |
| Titan V (GPU, batch 32) | ~300–600 pairs/s |
| GTX 1070 (GPU, batch 8) | ~80–150 pairs/s |
| Colab T4 (GPU, batch 16) | ~150–300 pairs/s |

- For CPU runs on >10 k pairs, split into chunks and run in parallel.
- Reduce `--batch-size` if you see OOM errors (`8` for GTX 1070, `16` for T4).
- NULL-alignment reduction adds <1 % overhead regardless of strategy.

**Pascal (GTX 1070) note**: never use `bfloat16`; PyTorch falls back silently
but produces wrong results.  The default `float16` is correct.

---

## 9. Full option reference

```
biembed-word-align [--src FILE] [--tgt FILE] [--a3-input FILE]
                   [--output FILE] [--format {pharaoh,tsv,a3}]
                   [--model MODEL] [--device DEVICE]
                   [--method {inter,argmax}] [--layer N] [--threshold FLOAT]
                   [--batch-size N]
                   [--reduce-nulls] [--null-reduce-strategy STRATEGY]
                   [--null-reduce-window N]
                   [--verbose]
```

### Input / Output

| Option | Default | Description |
|--------|---------|-------------|
| `--src FILE` / `-s` | — | Source-language file, one pre-tokenised sentence per line. |
| `--tgt FILE` / `-t` | — | Target-language file, one pre-tokenised sentence per line. |
| `--a3-input FILE` | — | Existing A3.final file. Skip aligner; apply `--reduce-nulls` only. Requires BhaashikPyAlign. |
| `--output FILE` / `-o` | stdout | Output file. Required when `--a3-input` is used. |
| `--format` / `-f` | `pharaoh` | `pharaoh` · `tsv` · `a3` (A3.final requires BhaashikPyAlign). |

### Model

| Option | Default | Description |
|--------|---------|-------------|
| `--model MODEL` | `aneuraz/awesome-align-with-co` | HuggingFace model ID or local path. |
| `--device DEVICE` / `-d` | `cpu` | PyTorch device: `cpu`, `cuda`, `cuda:0`, etc. |
| `--method` | `inter` | `inter`: intersection of fwd+bwd argmax (higher precision). `argmax`: forward only (every source word aligned). |
| `--layer N` | `8` | Transformer layer (0-indexed) for attention extraction. |
| `--threshold FLOAT` | `0.001` | Minimum normalised attention weight to include a link. |

### Performance

| Option | Default | Description |
|--------|---------|-------------|
| `--batch-size N` | `32` | Sentence pairs per batch. Reduce to `8`–`16` on low-VRAM GPUs. |

### NULL-alignment reduction

| Option | Default | Description |
|--------|---------|-------------|
| `--reduce-nulls` | off | Enable NULL-alignment recovery after extraction. |
| `--null-reduce-strategy` | `adjacent` | `adjacent` · `window` · `span`. See §7. |
| `--null-reduce-window N` | `2` | Neighbourhood radius for `window`/`span` strategies. |
