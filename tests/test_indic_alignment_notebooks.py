"""Tests for v5 Indic low-resource alignment notebook generation."""

import importlib.util
import json
from pathlib import Path

import pytest

NOTEBOOK_DIR = Path(__file__).parent.parent / "notebooks" / "indic_lowres_alignment"
GENERATOR_PATH = NOTEBOOK_DIR / "_generate_notebooks.py"
GENERATOR_SPEC = importlib.util.spec_from_file_location(
    "indic_lowres_alignment_generate_notebooks",
    GENERATOR_PATH,
)
assert GENERATOR_SPEC is not None
assert GENERATOR_SPEC.loader is not None
gen = importlib.util.module_from_spec(GENERATOR_SPEC)
GENERATOR_SPEC.loader.exec_module(gen)


def _sources(cells):
    return "".join("".join(cell.get("source", [])) for cell in cells)


def test_settings_cover_desktop_colab_and_kaggle_gpu():
    assert set(gen.SETTINGS) == {"desktop_gpu", "colab_gpu", "kaggle_gpu"}


def test_stage_and_usecase_counts():
    assert len(gen.STAGES) == 5
    assert len(gen.USECASES) == 4


@pytest.mark.parametrize("setting", gen.SETTINGS)
def test_colab_metadata_only_for_colab(setting):
    cells = gen.make_setup(setting)
    notebook = gen.notebook(cells, setting)
    if setting == "colab_gpu":
        assert notebook["metadata"]["accelerator"] == "GPU"
        assert notebook["metadata"]["colab"]["gpuType"] == "T4"
    else:
        assert "accelerator" not in notebook["metadata"]
        assert "colab" not in notebook["metadata"]


@pytest.mark.parametrize("stage", gen.STAGES)
@pytest.mark.parametrize("setting", gen.SETTINGS)
def test_generated_stage_notebooks_exist_and_are_valid(stage, setting):
    path = NOTEBOOK_DIR / "stages" / stage / f"{setting}.ipynb"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert payload["cells"]


@pytest.mark.parametrize("usecase", gen.USECASES)
@pytest.mark.parametrize("setting", gen.SETTINGS)
def test_generated_usecase_notebooks_exist_and_are_valid(usecase, setting):
    path = NOTEBOOK_DIR / "usecases" / usecase / f"{setting}.ipynb"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert payload["cells"]


def test_normalization_stage_contains_lexicon_commands():
    src = _sources(gen.make_normalization_lexicon("desktop_gpu"))
    assert "normalize_file" in src
    assert "extract_lexicon_from_parallel" in src
    assert "python -m bilingual_embeddings.lexicon_cli stats" in src
    assert "python -m bilingual_embeddings.lexicon_cli score" in src


def test_pretrain_stage_contains_distillation_config():
    src = _sources(gen.make_pretrain_distillation("desktop_gpu"))
    assert 'objective="mlm_tlm_lexical"' in src
    assert 'teacher_model_name="bert-base-multilingual-cased"' in src
    assert "distillation_weight=0.05" in src
    assert "resume_from_checkpoint=True" in src
    assert "save_steps=1000" in src


def test_alignment_stage_contains_lexical_supervision_and_evaluation():
    src = _sources(gen.make_alignment_evaluation("colab_gpu"))
    assert "--alignment-lexicon" in src
    assert "--alignment-lexical-loss-weight 0.1" in src
    assert "--resume-from-checkpoint latest" in src
    assert "--align-save-steps 1000" in src
    assert "python -m bilingual_embeddings.evaluate_cli --task alignment" in src
    assert "python -m bilingual_embeddings.evaluate_cli --task lexicon" in src
    assert "python -m bilingual_embeddings.evaluate_cli --task tokenization" in src


def test_tokenizer_anchor_stage_contains_anchor_training_and_export():
    src = _sources(gen.make_tokenizer_anchors("desktop_gpu"))
    assert "python -m bilingual_embeddings.anchors_cli train-fasttext" in src
    assert "python -m bilingual_embeddings.anchors_cli map" in src
    assert "python -m bilingual_embeddings.anchors_cli export-loss-data" in src


def test_colab_notebook_contains_clone_install():
    src = _sources(gen.make_setup("colab_gpu"))
    assert "git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings" in src
    assert 'pip install -e ".[indic-align]"' in src


def test_kaggle_notebook_contains_kaggle_paths():
    src = _sources(gen.make_setup("kaggle_gpu"))
    assert "/kaggle/working/BilingualEmbeddings" in src
    assert "/kaggle/working/bhaashik_lowres" in src


def test_notebooks_include_experiment_tracking_helpers():
    src = _sources(gen.make_setup("desktop_gpu"))
    assert "BHAASHIK_TRACKING_BACKEND" in src
    assert "TRACKING_BACKEND == \"jsonl\"" in src
    assert "TRACKING_BACKEND == \"mlflow\"" in src
    assert "TRACKING_BACKEND == \"wandb\"" in src
    assert "def log_metric" in src


def test_smoke_demo_contains_executable_outputs():
    src = _sources(gen.make_executable_smoke_demo("desktop_gpu"))
    assert "smoke_root" in src
    assert "alignment_metrics" in src
    assert "smoke_alignment_aer" in src
    assert "alignment.metrics.json" in src
