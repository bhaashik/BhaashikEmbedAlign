# Low-Resource Indic Alignment

This document describes the v5 BilingualEmbeddings workflow for Hindi-bridged
low-resource Indic word alignment.

The preferred invocation style for new work is Python script/module CLIs and
notebooks. Installed executables such as `biembed-*` remain supported aliases,
but the examples below use `python scripts/...` and `python -m
bilingual_embeddings...` so they run consistently from editable checkouts,
Conda environments, Colab, and Kaggle.

## Language Codes

Use ISO 639-3 codes internally:

- `awa`: Awadhi
- `bho`: Bhojpuri
- `bra`: Braj
- `mag`: Magahi
- `mai`: Maithili
- `mwr`: Marwari
- `npi`: Nepali
- `hin`: Hindi bridge language

Aliases such as `hi`, `ne`, and `nep` are accepted at CLI/config boundaries
and canonicalized before metadata or reports are written.

## External Data Layout

Keep corpora, models, and generated checkpoints outside the repository:

```text
$BHAASHIK_LOWRES_DATA_ROOT/
  corpora/
    nllb/{pair}/
    monolingual/{lang}/
  dictionaries/{pair}/
  alignments/gold/{pair}/
  models/biembed/{pair}/
  reports/biembed/{pair}/
```

`NLPLowResLangDataCollection` should remain the owner of shared downloaded
data. This project should only write project-specific artifacts under its
configured output directory.

## Minimal Pipeline

Interactive notebooks are available under `notebooks/indic_lowres_alignment/`.
Each stage and use case has three variants:

- `desktop_gpu.ipynb`: local CUDA workstation.
- `colab_gpu.ipynb`: Google Colab or similar hosted GPU services.
- `kaggle_gpu.ipynb`: Kaggle notebooks using `/kaggle/working` for session-local artifacts.

Every notebook includes a lightweight `log_metric` helper. The default backend writes JSONL
records under the run report directory; set `BHAASHIK_TRACKING_BACKEND=mlflow` or
`BHAASHIK_TRACKING_BACKEND=wandb` to use those optional backends. The
`usecases/executable_smoke_demo` notebooks create tiny synthetic corpora and Pharaoh
alignment files so the normalization, evaluation, output-writing, and metric-tracking path
can be exercised before external corpora are attached.

Normalize text:

```bash
python -m bilingual_embeddings.indic_normalize_cli --language bho --input bho.raw.txt --output bho.norm.txt
python -m bilingual_embeddings.indic_normalize_cli --language hin --input hin.raw.txt --output hin.norm.txt
```

Build a seed lexicon:

```bash
python -m bilingual_embeddings.lexicon_cli extract \
  --source bho.norm.txt --target hin.norm.txt \
  --source-lang bho --target-lang hin \
  --output bho-hin.seed.tsv

python -m bilingual_embeddings.lexicon_cli score \
  --input bho-hin.seed.tsv \
  --output bho-hin.scored.tsv \
  --edit-weight 0.3
```

Select tokenizer candidates:

```bash
python -m bilingual_embeddings.tokenizer_cli select \
  --language bho \
  --corpus bho.norm.txt \
  --existing-vocab base_vocab.txt \
  --lexicon bho-hin.scored.tsv \
  --output bho.added_tokens.jsonl
```

Fine-tune alignment with lexical supervision:

```bash
python scripts/train_bilingual_transformer.py \
  --corpus-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho" \
  --corpus-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin" \
  --use-parallel-for-training \
  --pair bho-hin \
  --phase align \
  --alignment-lexicon "$BHAASHIK_LOWRES_DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --alignment-lexical-loss-weight 0.1 \
  --align-save-steps 1000 \
  --resume-from-checkpoint latest \
  --device cuda
```

Evaluate alignments:

```bash
python -m bilingual_embeddings.evaluate_cli --task alignment \
  --predicted pred.align \
  --sure gold.sure.align \
  --possible gold.possible.align \
  --output reports/bho-hin.alignment.json
```

Evaluate lexicons and tokenizer coverage:

```bash
python -m bilingual_embeddings.evaluate_cli --task lexicon \
  --predicted-lexicon bho-hin.mined.tsv \
  --gold-lexicon bho-hin.gold.tsv \
  --output reports/bho-hin.lexicon.json

python -m bilingual_embeddings.evaluate_cli --task tokenization \
  --tokenizer google/muril-base-cased \
  --text bho.norm.txt \
  --output reports/bho.tokenization.json
```

## Alternative: Bilingual Model Initialization + Joint Training

v5.2 introduces two new CLI tools as alternatives or complements to the Song et al. (2020)
cascade (`DAPT → NMT → alignment layer`). They can be used independently or combined: merge
two pretrained models into a bilingual initialization, then train jointly on all three
objectives in a single pass.

**Recommended base model for Indic pairs:** `ai4bharat/IndicBERTv2-MLM-Sam-TLM` — pretrained
with TLM across 24 Indic languages, making it a strong starting point for any Hindi-bridged
low-resource pair. A complete configuration example is in
`configs/indic_lowres_alignment.indicbert.yaml`.

### Option 1: biembed-merge-models — Dual-model bilingual initialization

Merge two pretrained HuggingFace models into a single bilingual initialization before any
training. The output is a standard HF masked-LM checkpoint that can be passed directly to
`biembed-joint-train` or to the existing `train_bilingual_transformer.py` cascade as a
`--base-model`.

Available merge strategies:

- `src_base` (default): keep the source model's architecture and embeddings; extend the
  vocabulary with tokens unique to the target model.
- `average`: average weights of identically-named parameters; requires both models to share
  the same architecture.
- `tgt_extend`: keep the target model's architecture and embeddings; extend with source tokens.

```bash
# Merge IndicBERTv2 (strong Indic model) with MuRIL (strong Hindi model)
biembed-merge-models \
    --src-model ai4bharat/IndicBERTv2-MLM-Sam-TLM \
    --tgt-model google/muril-base-cased \
    --output models/merged/bho-hin \
    --strategy src_base \
    --src-language Bhojpuri --tgt-language Hindi

# Then use the merged model as initialization for training
biembed-joint-train \
    --model models/merged/bho-hin \
    --parallel-src $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho \
    --parallel-tgt $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin \
    --src-lang bho --tgt-lang hin \
    --output models/joint/bho-hin
```

Key options for `biembed-merge-models`:

| Option | Description |
|--------|-------------|
| `--src-model` / `--tgt-model` | HuggingFace model IDs or local paths |
| `--output` | Output directory (standard HF checkpoint) |
| `--strategy` | `src_base` (default), `average` (same architecture only), `tgt_extend` |
| `--max-vocab-size` | Cap the merged vocabulary size |
| `--device` | `cpu` (default) or `cuda` |

### Option 2: biembed-joint-train — Joint bilingual training

Trains a single encoder jointly on three data streams simultaneously: source-side MLM,
target-side MLM, and cross-lingual alignment. Unlike the Song et al. cascade, there are no
sequential phases and no NMT decoder. Loss weights for each objective are configurable, making
it straightforward to emphasize alignment quality over language modelling or vice versa. This
approach is particularly effective for high-quality bilingual representations when sufficient
parallel data is available.

Two alignment loss modes are supported:

- `tlm` (default): Translation Language Modelling masking — masks tokens in the parallel pair
  and predicts them using both sides as context.
- `contrastive`: NT-Xent loss on the `[CLS]` representations of parallel sentence pairs;
  controlled by `--temperature`.

When a Pharaoh word alignment file is provided via `--pharaoh-file`, an additional word-level
supervision signal is added to the alignment loss, weighted by `--word-align-weight`.

```bash
# Joint training from IndicBERTv2 on bho-hin
biembed-joint-train \
    --model ai4bharat/IndicBERTv2-MLM-Sam-TLM \
    --src-corpus $BHAASHIK_LOWRES_DATA_ROOT/corpora/monolingual/bho/train.txt \
    --tgt-corpus $BHAASHIK_LOWRES_DATA_ROOT/corpora/monolingual/hin/train.txt \
    --parallel-src $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho \
    --parallel-tgt $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin \
    --pharaoh-file $BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.pharaoh \
    --src-lang bho --tgt-lang hin \
    --alignment-loss contrastive \
    --word-align-weight 0.1 \
    --output models/joint/bho-hin
```

Key options for `biembed-joint-train`:

| Option | Description |
|--------|-------------|
| `--model` | HF model ID or local path; accepts `biembed-merge-models` output |
| `--src-corpus` / `--tgt-corpus` | Monolingual data for MLM objectives |
| `--parallel-src` / `--parallel-tgt` | Parallel data (required when `--alignment-weight > 0`) |
| `--pharaoh-file` | Pharaoh word alignment file for word-level supervision |
| `--alignment-loss` | `tlm` (default) or `contrastive` (NT-Xent on CLS) |
| `--src-mlm-weight` / `--tgt-mlm-weight` / `--alignment-weight` | Per-objective loss weights (defaults: 0.33 / 0.33 / 0.34) |
| `--word-align-weight` | Weight for Pharaoh word-level supervision (default: 0.1) |
| `--temperature` | Contrastive loss temperature (default: 0.07) |

See `configs/joint_bilingual_alignment.example.yaml` for a full config reference.

## Strong Pipeline

The strong setup adds bilingual anchors, embedding transplant, lexical loss
during MLM/TLM, and optional teacher distillation:

```bash
python -m bilingual_embeddings.anchors_cli train-fasttext \
  --corpus bho.norm.txt \
  --output bho.vec \
  --dim 100

python -m bilingual_embeddings.anchors_cli map \
  --source-vectors bho.vec \
  --target-vectors hin.vec \
  --lexicon bho-hin.seed.tsv \
  --source-lang bho --target-lang hin \
  --output bho-hin.mapping.npz

python -m bilingual_embeddings.anchors_cli mine \
  --source-vectors bho.vec \
  --target-vectors hin.vec \
  --mapping bho-hin.mapping.npz \
  --output bho-hin.mined.tsv

python -m bilingual_embeddings.anchors_cli export-loss-data \
  --anchors bho-hin.mined.tsv \
  --output bho-hin.anchors.jsonl

python -m bilingual_embeddings.tokenizer_cli transplant \
  --candidates bho.added_tokens.jsonl \
  --vectors base_vectors.txt \
  --lexicon bho-hin.seed.tsv \
  --output bho.transplant.npz \
  --metadata bho.transplant.json
```

Pretraining supports:

- `mlm`
- `tlm`
- `mlm_tlm`
- `mlm_tlm_lexical`

Optional teacher distillation is enabled through `PretrainConfig` fields:

- `teacher_model_name`
- `distillation_weight`
- `distillation_layers`
- `distillation_loss`
- `teacher_device`

The end-to-end training script accepts these fields directly or through YAML/JSON:

```bash
python scripts/train_bilingual_transformer.py \
  --config configs/indic_lowres_alignment.strong.yaml \
  --phase all \
  --tokenizer-mode extend \
  --pretrain-objective mlm_tlm_lexical \
  --teacher-model bert-base-multilingual-cased \
  --distillation-weight 0.05 \
  --alignment-supervision-path "$BHAASHIK_LOWRES_DATA_ROOT/dictionaries/mai-hin/seed.tsv" \
  --ablation-name tokenizer-anchors-distillation \
  --resume-from-checkpoint latest \
  --device cuda
```

Use `python -m bilingual_embeddings.evaluate_cli --task ablation-report --metrics baseline.json strong.json --output report.md`
to create a compact Markdown comparison from JSON metric files.

## Checkpointing And Resume

The long-running stages are resumable:

- DAPT/pretraining saves Hugging Face checkpoints under `{output_root}/{pair}/pretrain/checkpoint-*`.
- NMT fine-tuning saves Hugging Face checkpoints under `{output_root}/{pair}/nmt/checkpoint-*`.
- Alignment training saves project checkpoints under `{output_root}/{pair}/aligned/checkpoint-step*` and `checkpoint-epoch*`.

Use `--resume-from-checkpoint latest` to resume each phase from its latest checkpoint.
When running a single phase, you may pass an explicit checkpoint directory instead:

```bash
python scripts/train_bilingual_transformer.py \
  --corpus-src "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.bho" \
  --corpus-tgt "$BHAASHIK_LOWRES_DATA_ROOT/corpora/nllb/bho-hin/train.hin" \
  --use-parallel-for-training \
  --pair bho-hin \
  --phase align \
  --resume-from-checkpoint "$BHAASHIK_LOWRES_DATA_ROOT/models/biembed/bho-hin/aligned/checkpoint-step4000" \
  --device cuda
```

Checkpoint frequency is controlled by `--pretrain-save-steps`, `--nmt-save-steps`,
`--align-save-steps`, and `--align-save-every-n-epochs`. Set
`--save-total-limit 0` to keep all Hugging Face checkpoints for pretraining and NMT.

## Optional Dependencies

Core imports stay lightweight. Install transformer-heavy functionality only
when needed:

```bash
pip install -e ".[indic-align]"
```

GlotLID is intentionally not listed as a PyPI dependency. Use the upstream
repository and Hugging Face model artifacts outside this repository.

`BhaashiPyAlign` is a sibling project and should remain an optional dependency
or external tool, not vendored into this repository.

## Validation

Default deterministic tests:

```bash
pytest -q
```

Optional heavy tests should use markers:

```bash
pytest -m requires_transformers
pytest -m requires_gpu
pytest -m requires_glotlid
pytest -m requires_bhaashipyalign
```
