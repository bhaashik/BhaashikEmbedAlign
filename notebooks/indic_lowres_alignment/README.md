# Indic Low-Resource Alignment Notebooks

These notebooks cover the v5 low-resource Indic alignment workflow. Each stage and use case has three variants:

- `desktop_gpu.ipynb`: for a local CUDA workstation, assuming the project is already checked out and the `BilingualEmbeddings` Conda environment is active.
- `colab_gpu.ipynb`: for Google Colab or a similar hosted GPU notebook service, including clone and editable-install setup cells.
- `kaggle_gpu.ipynb`: for Kaggle notebooks, using `/kaggle/working` for session-local artifacts.

Large corpora, dictionaries, checkpoints, and reports should stay outside the repository. Desktop notebooks default to `BHAASHIK_LOWRES_DATA_ROOT` or `/data/nlp_resources`; Colab notebooks use `/content/bhaashik_lowres`; Kaggle notebooks use `/kaggle/working/bhaashik_lowres`.

Notebook command cells prefer Python script/module CLIs, for example
`python scripts/train_bilingual_transformer.py` and
`python -m bilingual_embeddings.lexicon_cli`. Installed executables such as
`biembed-lexicon` remain supported aliases, but script/module invocation is more
reliable in editable checkouts and hosted notebook sessions.

Each notebook includes lightweight experiment tracking. By default metrics are appended to JSONL under the run report directory. Set `BHAASHIK_TRACKING_BACKEND=mlflow` or `BHAASHIK_TRACKING_BACKEND=wandb` to use those optional backends after initializing them in the notebook session.

Long-running stage notebooks include checkpoint controls. Pretraining and NMT use Hugging Face `checkpoint-*` directories; alignment uses `checkpoint-step*` and `checkpoint-epoch*` directories with optimizer, scheduler, scaler, and loop state. Use `--resume-from-checkpoint latest` to continue interrupted runs.

## Stages

- `stages/01_setup`: environment validation, package import checks, CUDA checks, and external data layout creation.
- `stages/02_normalization_lexicon`: Indic text normalization and seed bilingual lexicon extraction.
- `stages/03_tokenizer_anchors`: tokenizer adaptation planning and bilingual anchor mapping.
- `stages/04_pretrain_distillation`: low-resource MLM/TLM pretraining with lexical and teacher-distillation options.
- `stages/05_alignment_evaluation`: lexical-supervised alignment fine-tuning and alignment evaluation.

## Use Cases

- `usecases/minimal_bho_hin`: compact Bhojpuri-Hindi pipeline for smoke tests and small experiments.
- `usecases/strong_mai_hin`: stronger Maithili-Hindi run with tokenizer adaptation, distillation, and lexical supervision.
- `usecases/evaluate_existing_alignments`: evaluation-only workflow for existing predicted alignment files.
- `usecases/executable_smoke_demo`: deterministic synthetic-data workflow that writes sample corpora, alignments, metrics, and tracking records without external data.

## Regeneration

Run this from the repository root:

```bash
python notebooks/indic_lowres_alignment/_generate_notebooks.py
```

The generated notebooks are validated by:

```bash
pytest -q tests/test_indic_alignment_notebooks.py tests/test_notebook_generator.py
```
