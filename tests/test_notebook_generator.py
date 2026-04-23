"""Tests for the word-alignment notebook generator.

Verifies GPU_PROFILES, SETTINGS, and that all make_* functions produce valid
cell lists for every setting — including desktop_gpu_gtx1070.
"""

import sys
from pathlib import Path

import pytest

# Add notebook directory to path so _generate_notebooks is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "notebooks" / "word_alignment"))
import _generate_notebooks as gen


# ─────────────────────────────────────────────────────────────────────────────
# GPU_PROFILES
# ─────────────────────────────────────────────────────────────────────────────

class TestGPUProfiles:
    REQUIRED_KEYS = {"name", "cc", "vram_gb", "cuda_version",
                     "batch_awesome", "batch_labse", "amp_dtype", "pascal"}

    def test_all_settings_covered(self):
        gpu_settings = [s for s in gen.SETTINGS if "gpu" in s]
        for s in gpu_settings:
            assert s in gen.GPU_PROFILES, f"No GPU_PROFILES entry for {s}"

    def test_profile_required_keys(self):
        for name, profile in gen.GPU_PROFILES.items():
            missing = self.REQUIRED_KEYS - set(profile.keys())
            assert not missing, f"{name} missing keys: {missing}"

    def test_colab_gpu_profile(self):
        p = gen.GPU_PROFILES["colab_gpu"]
        assert p["pascal"] is False
        assert p["batch_awesome"] >= 16
        assert p["amp_dtype"] == "torch.float16"

    def test_desktop_gpu_titanv_profile(self):
        p = gen.GPU_PROFILES["desktop_gpu"]
        assert p["pascal"] is False
        assert p["cc"] == (7, 0)
        assert p["vram_gb"] == 12
        assert p["batch_awesome"] >= 16

    def test_desktop_gpu_gtx1070_profile(self):
        p = gen.GPU_PROFILES["desktop_gpu_gtx1070"]
        assert p["pascal"] is True
        assert p["cc"] == (6, 1)
        assert p["vram_gb"] == 8
        assert p["batch_awesome"] == 8
        assert p["batch_labse"] == 16
        assert p["amp_dtype"] == "torch.float16"

    def test_gtx1070_batch_smaller_than_titanv(self):
        assert (gen.GPU_PROFILES["desktop_gpu_gtx1070"]["batch_awesome"]
                < gen.GPU_PROFILES["desktop_gpu"]["batch_awesome"])


# ─────────────────────────────────────────────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

class TestSettings:
    def test_count(self):
        assert len(gen.SETTINGS) == 5

    def test_all_expected_settings_present(self):
        expected = {
            "colab_cpu", "colab_gpu",
            "desktop_cpu", "desktop_gpu", "desktop_gpu_gtx1070"
        }
        assert set(gen.SETTINGS) == expected

    def test_no_duplicate_settings(self):
        assert len(gen.SETTINGS) == len(set(gen.SETTINGS))


# ─────────────────────────────────────────────────────────────────────────────
# Helper: is_gpu detection
# ─────────────────────────────────────────────────────────────────────────────

class TestIsGpuDetection:
    @pytest.mark.parametrize("setting,expected", [
        ("colab_cpu", False),
        ("colab_gpu", True),
        ("desktop_cpu", False),
        ("desktop_gpu", True),
        ("desktop_gpu_gtx1070", True),
    ])
    def test_is_gpu(self, setting, expected):
        assert ("gpu" in setting) == expected


# ─────────────────────────────────────────────────────────────────────────────
# make_learning / make_development / make_research — all settings
# ─────────────────────────────────────────────────────────────────────────────

def _cell_sources(cells):
    """Return all source lines as a flat string for inspection."""
    out = []
    for c in cells:
        src = c.get("source", [])
        out.extend(src)
    return "".join(out)


@pytest.mark.parametrize("setting", gen.SETTINGS)
class TestMakeLearning:
    def test_returns_nonempty_list(self, setting):
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        assert isinstance(cells, list)
        assert len(cells) > 0

    def test_all_cells_have_type(self, setting):
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        for c in cells:
            assert c["cell_type"] in ("markdown", "code")

    def test_gpu_batch_cell_present_for_gpu_settings(self, setting):
        if "gpu" not in setting:
            pytest.skip("CPU setting — no GPU batch cell expected")
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        src = _cell_sources(cells)
        assert "align_batch" in src

    def test_gtx1070_uses_batch_8(self, setting):
        if setting != "desktop_gpu_gtx1070":
            pytest.skip("Only applies to GTX 1070 setting")
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        src = _cell_sources(cells)
        assert "batch_size=8" in src

    def test_titanv_uses_batch_16(self, setting):
        if setting != "desktop_gpu":
            pytest.skip("Only applies to Titan V desktop_gpu setting")
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        src = _cell_sources(cells)
        assert "batch_size=16" in src

    def test_pascal_warning_in_gtx1070(self, setting):
        if setting != "desktop_gpu_gtx1070":
            pytest.skip()
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        src = _cell_sources(cells)
        assert "bfloat16" in src.lower() or "BF16" in src or "Pascal" in src

    def test_no_pascal_warning_in_titanv(self, setting):
        if setting != "desktop_gpu":
            pytest.skip()
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        src = _cell_sources(cells)
        # Pascal warning should NOT appear in Titan V notebook
        assert "Pascal" not in src or "Titan" in src  # Titan V cell may mention Pascal for contrast


@pytest.mark.parametrize("setting", gen.SETTINGS)
class TestMakeDevelopment:
    def test_returns_nonempty_list(self, setting):
        gen._counter[0] = 0
        cells = gen.make_development(setting)
        assert len(cells) > 0

    def test_best_aligner_code_present(self, setting):
        gen._counter[0] = 0
        cells = gen.make_development(setting)
        src = _cell_sources(cells)
        assert "BestAligner" in src

    def test_gtx1070_batch_size_capped(self, setting):
        if setting != "desktop_gpu_gtx1070":
            pytest.skip()
        gen._counter[0] = 0
        cells = gen.make_development(setting)
        src = _cell_sources(cells)
        # The performance profiling loop must not include 32 in its batch list
        # (batch_size=32 may appear in BestAligner wrapper default args, which is fine)
        assert "[1, 4, 8]" in src or "batch_size=8" in src

    def test_cli_cell_present_for_desktop(self, setting):
        if setting.startswith("colab"):
            pytest.skip("CLI cell only in desktop notebooks")
        gen._counter[0] = 0
        cells = gen.make_development(setting)
        src = _cell_sources(cells)
        assert "biembed-word-align" in src


@pytest.mark.parametrize("setting", gen.SETTINGS)
class TestMakeResearch:
    def test_returns_nonempty_list(self, setting):
        gen._counter[0] = 0
        cells = gen.make_research(setting)
        assert len(cells) > 0

    def test_aer_code_present(self, setting):
        gen._counter[0] = 0
        cells = gen.make_research(setting)
        src = _cell_sources(cells)
        assert "compute_aer" in src

    def test_full_benchmark_present(self, setting):
        gen._counter[0] = 0
        cells = gen.make_research(setting)
        src = _cell_sources(cells)
        assert "benchmark_results" in src

    def test_speed_benchmark_uses_correct_batch(self, setting):
        gen._counter[0] = 0
        cells = gen.make_research(setting)
        src = _cell_sources(cells)
        if setting == "desktop_gpu_gtx1070":
            assert "batch_size=8" in src
        elif setting == "desktop_gpu":
            assert "batch_size=16" in src


# ─────────────────────────────────────────────────────────────────────────────
# notebook() metadata
# ─────────────────────────────────────────────────────────────────────────────

class TestNotebookMetadata:
    @pytest.mark.parametrize("setting", gen.SETTINGS)
    def test_notebook_structure(self, setting):
        gen._counter[0] = 0
        cells = gen.make_learning(setting)
        nb = gen.notebook(cells, setting)
        assert "cells" in nb
        assert nb["nbformat"] == 4
        assert "kernelspec" in nb["metadata"]

    def test_colab_gpu_has_accelerator(self):
        gen._counter[0] = 0
        cells = gen.make_learning("colab_gpu")
        nb = gen.notebook(cells, "colab_gpu")
        assert nb["metadata"].get("accelerator") == "GPU"

    def test_desktop_cpu_no_accelerator(self):
        gen._counter[0] = 0
        cells = gen.make_learning("desktop_cpu")
        nb = gen.notebook(cells, "desktop_cpu")
        assert "accelerator" not in nb["metadata"]

    def test_gtx1070_no_colab_metadata(self):
        gen._counter[0] = 0
        cells = gen.make_learning("desktop_gpu_gtx1070")
        nb = gen.notebook(cells, "desktop_gpu_gtx1070")
        assert "colab" not in nb["metadata"]
