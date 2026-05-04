"""Generate v5 low-resource Indic alignment notebooks.

Run from the repository root:
    python notebooks/indic_lowres_alignment/_generate_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).parent

SETTINGS = ("desktop_gpu", "colab_gpu", "kaggle_gpu")

STAGES = (
    "01_setup",
    "02_normalization_lexicon",
    "03_tokenizer_anchors",
    "04_pretrain_distillation",
    "05_alignment_evaluation",
)

USECASES = (
    "minimal_bho_hin",
    "strong_mai_hin",
    "evaluate_existing_alignments",
    "executable_smoke_demo",
)

ENVIRONMENT = {
    "desktop_gpu": {
        "title": "Desktop GPU",
        "device": "cuda",
        "install": "# Run once in the existing Conda env:\n# conda activate BilingualEmbeddings\n# pip install -e \".[indic-align]\"",
        "root": 'Path(os.environ.get("BHAASHIK_LOWRES_DATA_ROOT", "/data/nlp_resources"))',
        "batch": 8,
        "notes": "Designed for a local CUDA workstation. Keep corpora and checkpoints outside git.",
    },
    "colab_gpu": {
        "title": "Google Colab GPU",
        "device": "cuda",
        "install": "!git clone https://github.com/bhaashik/BilingualEmbeddings.git\n%cd BilingualEmbeddings\n!pip install -e \".[indic-align]\"",
        "root": 'Path("/content/bhaashik_lowres")',
        "batch": 4,
        "notes": "Designed for Colab or similar hosted notebooks. Mount Drive if you need persistence.",
    },
    "kaggle_gpu": {
        "title": "Kaggle GPU",
        "device": "cuda",
        "install": "!git clone https://github.com/bhaashik/BilingualEmbeddings.git /kaggle/working/BilingualEmbeddings\n%cd /kaggle/working/BilingualEmbeddings\n!pip install -e \".[indic-align]\"",
        "root": 'Path("/kaggle/working/bhaashik_lowres")',
        "batch": 4,
        "notes": "Designed for Kaggle notebooks. Attach datasets for persistence; `/kaggle/working` is session-local.",
    },
}

_counter = [0]


def _uid(prefix: str) -> str:
    _counter[0] += 1
    return f"{prefix}-{_counter[0]:04d}"


def md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": _uid("md"),
        "metadata": {},
        "source": source.strip("\n").splitlines(keepends=True),
    }


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _uid("cd"),
        "metadata": {},
        "outputs": [],
        "source": source.strip("\n").splitlines(keepends=True),
    }


def notebook(cells: list[dict], setting: str) -> dict:
    metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    if setting == "colab_gpu":
        metadata["accelerator"] = "GPU"
        metadata["colab"] = {"gpuType": "T4", "provenance": []}
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def save(cells: list[dict], setting: str, path: Path) -> None:
    _counter[0] = 0
    payload = notebook(cells, setting)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


def common_intro(title: str, setting: str) -> list[dict]:
    env = ENVIRONMENT[setting]
    return [
        md(
            f"""# {title} ({env['title']})

This notebook is part of the BilingualEmbeddings v5 low-resource Indic alignment workflow.

Environment notes:

- Device target: `{env['device']}`
- Batch hint: `{env['batch']}`
- {env['notes']}

Long-running training cells write checkpoints under `DATA_ROOT/models/biembed/{{PAIR}}`.
Use `--resume-from-checkpoint latest` to continue interrupted runs.
"""
        ),
        code(env["install"]),
        code(
            f"""
from pathlib import Path
import os

DATA_ROOT = {env['root']}
PAIR = "bho-hin"
SRC_LANG = "bho"
TGT_LANG = "hin"
DEVICE = "{env['device']}"
BATCH_SIZE = {env['batch']}

DATA_ROOT.mkdir(parents=True, exist_ok=True)
RUN_DIR = DATA_ROOT / "reports" / "biembed" / PAIR
RUN_DIR.mkdir(parents=True, exist_ok=True)
print("DATA_ROOT:", DATA_ROOT)
"""
        ),
        code(
            """
import json
import time

TRACKING_BACKEND = os.environ.get("BHAASHIK_TRACKING_BACKEND", "jsonl")
RUN_NAME = os.environ.get("BHAASHIK_RUN_NAME", f"{PAIR}-{int(time.time())}")
METRICS_LOG = RUN_DIR / f"{RUN_NAME}.metrics.jsonl"

def log_metric(name, value, step=None, **extra):
    record = {
        "run": RUN_NAME,
        "pair": PAIR,
        "metric": name,
        "value": value,
        "step": step,
        **extra,
    }
    if TRACKING_BACKEND == "jsonl":
        with METRICS_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\\n")
    elif TRACKING_BACKEND == "mlflow":
        import mlflow
        mlflow.log_metric(name, value, step=step)
    elif TRACKING_BACKEND == "wandb":
        import wandb
        wandb.log({name: value, **extra}, step=step)
    else:
        raise ValueError(f"Unsupported tracking backend: {TRACKING_BACKEND}")
    return record

print("tracking:", TRACKING_BACKEND, "run:", RUN_NAME)
"""
        ),
    ]


def make_smoke_data_cell() -> dict:
    return code(
        """
smoke_root = DATA_ROOT / "smoke" / PAIR
smoke_root.mkdir(parents=True, exist_ok=True)

samples = [
    ("हमनी स्कूल जात बानी", "हम स्कूल जाते हैं"),
    ("रउआ किताब पढ़ीं", "आप किताब पढ़िए"),
    ("गांव में पानी बा", "गांव में पानी है"),
]

src_smoke = smoke_root / "train.bho"
tgt_smoke = smoke_root / "train.hin"
src_smoke.write_text("\\n".join(src for src, _ in samples) + "\\n", encoding="utf-8")
tgt_smoke.write_text("\\n".join(tgt for _, tgt in samples) + "\\n", encoding="utf-8")

pred_smoke = smoke_root / "pred.align"
sure_smoke = smoke_root / "sure.align"
possible_smoke = smoke_root / "possible.align"
alignment_lines = ["0-0 1-1 2-2 3-3", "0-0 1-1 2-2", "0-0 1-1 2-2 3-3"]
for path in [pred_smoke, sure_smoke, possible_smoke]:
    path.write_text("\\n".join(alignment_lines) + "\\n", encoding="utf-8")

print("smoke data:", smoke_root)
"""
    )


def make_setup(setting: str) -> list[dict]:
    return common_intro("01 Setup And Environment Check", setting) + [
        code(
            """
import bilingual_embeddings
from bilingual_embeddings.indic import canonical_code, get_profile

print("BilingualEmbeddings:", bilingual_embeddings.__version__)
print("Source:", canonical_code(SRC_LANG), get_profile(SRC_LANG).name)
print("Target:", canonical_code(TGT_LANG), get_profile(TGT_LANG).name)
"""
        ),
        code(
            """
try:
    import torch
    print("torch:", torch.__version__)
    print("cuda:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except ImportError:
    print("torch is not installed; install the indic-align extra for model training.")
"""
        ),
        md(
            """## Expected External Layout

Do not store large corpora or checkpoints in this repository. Use `BHAASHIK_LOWRES_DATA_ROOT`
or the local `DATA_ROOT` set above.
"""
        ),
        code(
            """
for rel in [
    "corpora/nllb/bho-hin",
    "corpora/monolingual/bho",
    "corpora/monolingual/hin",
    "dictionaries/bho-hin",
    "alignments/gold/bho-hin",
    "models/biembed/bho-hin",
    "reports/biembed/bho-hin",
]:
    path = DATA_ROOT / rel
    path.mkdir(parents=True, exist_ok=True)
    print(path)
"""
        ),
        md(
            """## Execution Smoke Data

The next cell creates tiny synthetic files under `DATA_ROOT/smoke`. These files are not a
replacement for real corpora, but they let the notebook path produce deterministic outputs
before external data is attached.
"""
        ),
        make_smoke_data_cell(),
    ]


def make_normalization_lexicon(setting: str) -> list[dict]:
    return common_intro("02 Normalization And Seed Lexicon", setting) + [
        code(
            """
from bilingual_embeddings.indic.normalization import normalize_file
from bilingual_embeddings.lexicon.extract import extract_lexicon_from_parallel
from bilingual_embeddings.lexicon.io import write_lexicon

src_raw = DATA_ROOT / "corpora/nllb/bho-hin/train.bho"
tgt_raw = DATA_ROOT / "corpora/nllb/bho-hin/train.hin"
src_norm = DATA_ROOT / "corpora/nllb/bho-hin/train.norm.bho"
tgt_norm = DATA_ROOT / "corpora/nllb/bho-hin/train.norm.hin"

if src_raw.exists() and tgt_raw.exists():
    normalize_file(src_raw, src_norm, language=SRC_LANG)
    normalize_file(tgt_raw, tgt_norm, language=TGT_LANG)
    print("normalized:", src_norm, tgt_norm)
else:
    print("Place parallel files at:", src_raw, "and", tgt_raw)
"""
        ),
        code(
            """
lexicon_path = DATA_ROOT / "dictionaries/bho-hin/seed.tsv"
if src_norm.exists() and tgt_norm.exists():
    entries = extract_lexicon_from_parallel(
        src_norm,
        tgt_norm,
        src_lang=SRC_LANG,
        tgt_lang=TGT_LANG,
        min_count=1,
        top_k=5000,
    )
    write_lexicon(entries, lexicon_path)
    print("entries:", len(entries), "->", lexicon_path)
else:
    print("Normalization outputs not found; skipping lexicon extraction.")
"""
        ),
        code(
            """
!python -m bilingual_embeddings.lexicon_cli stats --input "$DATA_ROOT/dictionaries/bho-hin/seed.tsv"
!python -m bilingual_embeddings.lexicon_cli score \
  --input "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --output "$DATA_ROOT/dictionaries/bho-hin/scored.tsv" \
  --edit-weight 0.3
"""
        ),
    ]


def make_tokenizer_anchors(setting: str) -> list[dict]:
    return common_intro("03 Tokenizer Adaptation And Bilingual Anchors", setting) + [
        code(
            """
from bilingual_embeddings.vocab.token_selection import select_token_candidates

existing_vocab = DATA_ROOT / "models/base_vocab.txt"
token_plan = DATA_ROOT / "models/biembed/bho-hin/bho.added_tokens.jsonl"
corpus = DATA_ROOT / "corpora/nllb/bho-hin/train.norm.bho"
lexicon = DATA_ROOT / "dictionaries/bho-hin/seed.tsv"

if corpus.exists() and existing_vocab.exists():
    candidates = select_token_candidates(
        language=SRC_LANG,
        corpus_paths=[corpus],
        existing_vocab_path=existing_vocab,
        lexicon_paths=[lexicon] if lexicon.exists() else [],
        max_tokens=2000,
    )
    token_plan.parent.mkdir(parents=True, exist_ok=True)
    token_plan.write_text(
        "".join(candidate.to_json() + "\\n" for candidate in candidates),
        encoding="utf-8",
    )
    print("token candidates:", len(candidates), "->", token_plan)
else:
    print("Need normalized corpus and base vocab:", corpus, existing_vocab)
"""
        ),
        code(
            """
!python -m bilingual_embeddings.anchors_cli train-fasttext \
  --corpus "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.bho" \
  --output "$DATA_ROOT/models/biembed/bho-hin/anchors/bho.vec" \
  --dim 100
!python -m bilingual_embeddings.anchors_cli train-fasttext \
  --corpus "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.hin" \
  --output "$DATA_ROOT/models/biembed/bho-hin/anchors/hin.vec" \
  --dim 100
"""
        ),
        code(
            """
!python -m bilingual_embeddings.anchors_cli map \
  --source-vectors "$DATA_ROOT/models/biembed/bho-hin/anchors/bho.vec" \
  --target-vectors "$DATA_ROOT/models/biembed/bho-hin/anchors/hin.vec" \
  --lexicon "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --output "$DATA_ROOT/models/biembed/bho-hin/anchors/mapping.npz"
"""
        ),
        code(
            """
!python -m bilingual_embeddings.anchors_cli export-loss-data \
  --anchors "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --output "$DATA_ROOT/models/biembed/bho-hin/anchors/loss_data.jsonl"
"""
        ),
        code(
            """
!python -m bilingual_embeddings.tokenizer_cli transplant \
  --candidates "$DATA_ROOT/models/biembed/bho-hin/bho.added_tokens.jsonl" \
  --vectors "$DATA_ROOT/models/biembed/bho-hin/base_vectors.txt" \
  --lexicon "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --output "$DATA_ROOT/models/biembed/bho-hin/tokenizer/transplant.npz" \
  --metadata "$DATA_ROOT/models/biembed/bho-hin/tokenizer/transplant.json"
"""
        ),
    ]


def make_pretrain_distillation(setting: str) -> list[dict]:
    return common_intro("04 MLM/TLM Pretraining And Teacher Distillation", setting) + [
        code(
            """
from bilingual_embeddings.pretrain import PretrainConfig, BilingualMLMTrainer

cfg = PretrainConfig(
    model_name="google/muril-base-cased",
    output_dir=str(DATA_ROOT / "models/biembed/bho-hin/pretrain"),
    src_corpus=str(DATA_ROOT / "corpora/monolingual/bho/train.txt"),
    tgt_corpus=str(DATA_ROOT / "corpora/monolingual/hin/train.txt"),
    corpus_src=str(DATA_ROOT / "corpora/nllb/bho-hin/train.norm.bho"),
    corpus_tgt=str(DATA_ROOT / "corpora/nllb/bho-hin/train.norm.hin"),
    objective="mlm_tlm_lexical",
    lexicon_path=str(DATA_ROOT / "dictionaries/bho-hin/seed.tsv"),
    lexical_loss_weight=0.1,
    teacher_model_name="bert-base-multilingual-cased",
    distillation_weight=0.05,
    distillation_layers=[-1],
    distillation_loss="hidden_mse",
    per_device_train_batch_size=BATCH_SIZE,
    num_train_epochs=1,
    save_steps=1000,
    save_total_limit=2,
    resume_from_checkpoint=True,
    fp16=(DEVICE == "cuda"),
)
cfg.validate()
print(cfg)
"""
        ),
        code(
            """
# Uncomment for an actual run after the corpus/model artifacts exist.
# trainer = BilingualMLMTrainer(cfg, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
# trainer.train(max_train_samples=1000)
"""
        ),
    ]


def make_alignment_evaluation(setting: str) -> list[dict]:
    return common_intro("05 Alignment Fine-Tuning And Evaluation", setting) + [
        code(
            """
!python scripts/train_bilingual_transformer.py \
  --config configs/indic_lowres_alignment.example.yaml \
  --corpus-src "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.bho" \
  --corpus-tgt "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.hin" \
  --use-parallel-for-training \
  --pair bho-hin \
  --phase align \
  --alignment-lexicon "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --alignment-lexical-loss-weight 0.1 \
  --align-batch-size {batch} \
  --pretrain-save-steps 1000 \
  --nmt-save-steps 1000 \
  --align-save-steps 1000 \
  --resume-from-checkpoint latest \
  --max-train-samples 1000 \
  --device {device}
""".format(batch=ENVIRONMENT[setting]["batch"], device=ENVIRONMENT[setting]["device"])
        ),
        code(
            """
!python -m bilingual_embeddings.evaluate_cli --task alignment \
  --predicted "$DATA_ROOT/reports/biembed/bho-hin/pred.align" \
  --sure "$DATA_ROOT/alignments/gold/bho-hin/sure.align" \
  --possible "$DATA_ROOT/alignments/gold/bho-hin/possible.align" \
  --output "$DATA_ROOT/reports/biembed/bho-hin/alignment.metrics.json"
!python -m bilingual_embeddings.evaluate_cli --task lexicon \
  --predicted-lexicon "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --gold-lexicon "$DATA_ROOT/dictionaries/bho-hin/gold.tsv" \
  --output "$DATA_ROOT/reports/biembed/bho-hin/lexicon.metrics.json"
!python -m bilingual_embeddings.evaluate_cli --task tokenization \
  --tokenizer google/muril-base-cased \
  --text "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.bho" \
  --output "$DATA_ROOT/reports/biembed/bho-hin/tokenization.metrics.json"
"""
        ),
        code(
            """
import json
metrics_path = DATA_ROOT / "reports/biembed/bho-hin/alignment.metrics.json"
if metrics_path.exists():
    metrics = json.loads(metrics_path.read_text())
    log_metric("alignment_aer", metrics.get("aer"), step=0, source="alignment_evaluation")
    print(json.dumps(metrics, indent=2))
else:
    print("Run evaluation after producing pred.align and gold alignment files.")
"""
        ),
    ]


def make_minimal_usecase(setting: str) -> list[dict]:
    return common_intro("Use Case: Minimal Bhojpuri-Hindi Alignment", setting) + [
        md("This path uses normalization, seed lexicon extraction, lexical alignment supervision, and AER evaluation."),
        code(
            """
!python -m bilingual_embeddings.indic_normalize_cli --language bho --input "$DATA_ROOT/corpora/nllb/bho-hin/train.bho" --output "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.bho"
!python -m bilingual_embeddings.indic_normalize_cli --language hin --input "$DATA_ROOT/corpora/nllb/bho-hin/train.hin" --output "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.hin"
!python -m bilingual_embeddings.lexicon_cli extract --source "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.bho" --target "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.hin" --source-lang bho --target-lang hin --output "$DATA_ROOT/dictionaries/bho-hin/seed.tsv"
!python -m bilingual_embeddings.lexicon_cli score --input "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" --output "$DATA_ROOT/dictionaries/bho-hin/scored.tsv"
"""
        ),
        code(
            """
!python scripts/train_bilingual_transformer.py --pair bho-hin --phase align \
  --corpus-src "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.bho" \
  --corpus-tgt "$DATA_ROOT/corpora/nllb/bho-hin/train.norm.hin" \
  --use-parallel-for-training --freeze-nmt \
  --alignment-lexicon "$DATA_ROOT/dictionaries/bho-hin/seed.tsv" \
  --alignment-lexical-loss-weight 0.1 \
  --align-batch-size {batch} \
  --align-save-steps 1000 \
  --resume-from-checkpoint latest \
  --device {device}
""".format(batch=ENVIRONMENT[setting]["batch"], device=ENVIRONMENT[setting]["device"])
        ),
    ]


def make_strong_usecase(setting: str) -> list[dict]:
    return common_intro("Use Case: Strong Maithili-Hindi Pipeline", setting) + [
        code(
            """
PAIR = "mai-hin"
SRC_LANG = "mai"
TGT_LANG = "hin"
print(PAIR, SRC_LANG, TGT_LANG)
"""
        ),
        md("The strong use case adds anchors, tokenizer extension, `mlm_tlm_lexical`, and optional mBERT teacher distillation."),
        code(
            """
!python -m bilingual_embeddings.anchors_cli map --source-vectors "$DATA_ROOT/models/biembed/mai-hin/anchors/mai.vec" --target-vectors "$DATA_ROOT/models/biembed/mai-hin/anchors/hin.vec" --lexicon "$DATA_ROOT/dictionaries/mai-hin/seed.tsv" --source-lang mai --target-lang hin --output "$DATA_ROOT/models/biembed/mai-hin/anchors/mapping.npz"
!python -m bilingual_embeddings.anchors_cli mine --source-vectors "$DATA_ROOT/models/biembed/mai-hin/anchors/mai.vec" --target-vectors "$DATA_ROOT/models/biembed/mai-hin/anchors/hin.vec" --mapping "$DATA_ROOT/models/biembed/mai-hin/anchors/mapping.npz" --output "$DATA_ROOT/dictionaries/mai-hin/mined.tsv"
!python -m bilingual_embeddings.anchors_cli export-loss-data --anchors "$DATA_ROOT/dictionaries/mai-hin/mined.tsv" --output "$DATA_ROOT/models/biembed/mai-hin/anchors/loss_data.jsonl"
"""
        ),
        code(
            """
# Use PretrainConfig(objective="mlm_tlm_lexical", teacher_model_name="bert-base-multilingual-cased")
# after tokenizer candidates and transplant metadata have been created.
"""
        ),
    ]


def make_evaluation_usecase(setting: str) -> list[dict]:
    return common_intro("Use Case: Evaluate Existing Alignments", setting) + [
        md("Use this notebook when you already have predicted and gold Pharaoh alignment files."),
        code(
            """
predicted = DATA_ROOT / "reports/biembed/bho-hin/pred.align"
sure = DATA_ROOT / "alignments/gold/bho-hin/sure.align"
possible = DATA_ROOT / "alignments/gold/bho-hin/possible.align"
output = DATA_ROOT / "reports/biembed/bho-hin/alignment.metrics.json"
"""
        ),
        code(
            """
!python -m bilingual_embeddings.evaluate_cli --task alignment --predicted "$predicted" --sure "$sure" --possible "$possible" --output "$output"
!python -m bilingual_embeddings.evaluate_cli --task ablation-report --metrics "$output" --output "$DATA_ROOT/reports/biembed/bho-hin/ablation.md"
"""
        ),
        code(
            """
from bilingual_embeddings.evaluation.alignment import read_pharaoh_alignment_file, alignment_metrics

if predicted.exists() and sure.exists():
    possible_sets = read_pharaoh_alignment_file(possible) if possible.exists() else None
    metrics = alignment_metrics(
        read_pharaoh_alignment_file(predicted),
        read_pharaoh_alignment_file(sure),
        possible_sets,
    )
    log_metric("alignment_aer", metrics.aer, step=0, source="evaluate_existing_alignments")
    print(metrics.to_dict())
else:
    print("Missing predicted or sure alignment file.")
"""
        ),
    ]


def make_executable_smoke_demo(setting: str) -> list[dict]:
    return common_intro("Use Case: Executable Smoke Demo", setting) + [
        md(
            """This notebook creates tiny synthetic corpora and Pharaoh alignment files, then
computes deterministic alignment metrics. It is intended for environment validation, not
model quality measurement.
"""
        ),
        make_smoke_data_cell(),
        code(
            """
from bilingual_embeddings.indic.normalization import normalize_file

src_norm = smoke_root / "train.norm.bho"
tgt_norm = smoke_root / "train.norm.hin"
normalize_file(src_smoke, src_norm, language=SRC_LANG)
normalize_file(tgt_smoke, tgt_norm, language=TGT_LANG)

print(src_norm.read_text(encoding="utf-8"))
print(tgt_norm.read_text(encoding="utf-8"))
"""
        ),
        code(
            """
from bilingual_embeddings.evaluation.alignment import read_pharaoh_alignment_file, alignment_metrics

metrics = alignment_metrics(
    read_pharaoh_alignment_file(pred_smoke),
    read_pharaoh_alignment_file(sure_smoke),
    read_pharaoh_alignment_file(possible_smoke),
)
report_path = smoke_root / "alignment.metrics.json"
report_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
log_metric("smoke_alignment_aer", metrics.aer, step=0, source="executable_smoke_demo")
print(json.dumps(metrics.to_dict(), indent=2))
print("report:", report_path)
"""
        ),
    ]


STAGE_BUILDERS = {
    "01_setup": make_setup,
    "02_normalization_lexicon": make_normalization_lexicon,
    "03_tokenizer_anchors": make_tokenizer_anchors,
    "04_pretrain_distillation": make_pretrain_distillation,
    "05_alignment_evaluation": make_alignment_evaluation,
}

USECASE_BUILDERS = {
    "minimal_bho_hin": make_minimal_usecase,
    "strong_mai_hin": make_strong_usecase,
    "evaluate_existing_alignments": make_evaluation_usecase,
    "executable_smoke_demo": make_executable_smoke_demo,
}


def main() -> None:
    for stage, builder in STAGE_BUILDERS.items():
        for setting in SETTINGS:
            save(builder(setting), setting, BASE / "stages" / stage / f"{setting}.ipynb")
    for usecase, builder in USECASE_BUILDERS.items():
        for setting in SETTINGS:
            save(builder(setting), setting, BASE / "usecases" / usecase / f"{setting}.ipynb")


if __name__ == "__main__":
    main()
