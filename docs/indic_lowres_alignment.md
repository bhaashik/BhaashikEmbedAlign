# Low-Resource Indic Alignment

This document describes the v4 BilingualEmbeddings workflow for Hindi-bridged
low-resource Indic word alignment.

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
biembed indic-normalize --language bho --input bho.raw.txt --output bho.norm.txt
biembed indic-normalize --language hin --input hin.raw.txt --output hin.norm.txt
```

Build a seed lexicon:

```bash
biembed lexicon extract \
  --src bho.norm.txt --tgt hin.norm.txt \
  --src-lang bho --tgt-lang hin \
  --output bho-hin.seed.tsv
```

Select tokenizer candidates:

```bash
biembed tokenizer select \
  --language bho \
  --corpus bho.norm.txt \
  --existing-vocab base_vocab.txt \
  --lexicon bho-hin.seed.tsv \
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
biembed-evaluate --task alignment \
  --predicted pred.align \
  --sure gold.sure.align \
  --possible gold.possible.align \
  --output reports/bho-hin.alignment.json
```

## Strong Pipeline

The strong setup adds bilingual anchors, embedding transplant, lexical loss
during MLM/TLM, and optional teacher distillation:

```bash
biembed anchors map \
  --source-vectors bho.vec \
  --target-vectors hin.vec \
  --lexicon bho-hin.seed.tsv \
  --output bho-hin.mapping.npz

biembed anchors mine \
  --source-vectors bho.vec \
  --target-vectors hin.vec \
  --mapping bho-hin.mapping.npz \
  --src-lang bho --tgt-lang hin \
  --output bho-hin.mined.tsv

biembed tokenizer transplant \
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
