"""Generate all 12 word-alignment notebooks.

Levels  : learning, development, research
Settings: colab_cpu, colab_gpu, desktop_cpu, desktop_gpu

Run once from the repo root:
    python notebooks/word_alignment/_generate_notebooks.py
"""

import json
from pathlib import Path

BASE = Path(__file__).parent

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

_counter = [0]


def _uid(prefix: str) -> str:
    _counter[0] += 1
    return f"{prefix}-{_counter[0]:04d}"


def md(source: str, prefix: str = "md") -> dict:
    return {
        "cell_type": "markdown",
        "id": _uid(prefix),
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def code(source: str, prefix: str = "cd") -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _uid(prefix),
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def notebook(cells: list, setting: str) -> dict:
    is_colab = setting.startswith("colab")
    is_gpu = "gpu" in setting
    meta: dict = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "version": "3.10.0",
        },
    }
    if is_colab:
        colab_meta: dict = {"provenance": []}
        if is_gpu:
            colab_meta["gpuType"] = "T4"
            meta["accelerator"] = "GPU"
        meta["colab"] = colab_meta
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def save(nb: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
    print(f"  wrote {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Shared content blocks
# ─────────────────────────────────────────────────────────────────────────────

PAPERS = """\
## Key References

| Year | Paper | Venue | Links |
|------|-------|-------|-------|
| 1993 | Brown et al. — *The Mathematics of Statistical Machine Translation* (IBM Models 1–5) | Computational Linguistics | [PDF](https://aclanthology.org/J93-2003.pdf) |
| 2003 | Och & Ney — *A Systematic Comparison of Various Statistical Alignment Models* | Computational Linguistics | [PDF](https://aclanthology.org/J03-1002.pdf) |
| 2015 | Bahdanau et al. — *Neural Machine Translation by Jointly Learning to Align and Translate* | ICLR 2015 | [arXiv](https://arxiv.org/abs/1409.0473) |
| 2018 | Conneau et al. — *Word Translation Without Parallel Data* (MUSE/AdversarialAligner) | ICLR 2018 | [arXiv](https://arxiv.org/abs/1710.04087) |
| 2019 | Devlin et al. — *BERT: Pre-training of Deep Bidirectional Transformers* | NAACL 2019 | [arXiv](https://arxiv.org/abs/1810.04805) |
| 2019 | Pires et al. — *How Multilingual is Multilingual BERT?* | ACL 2019 | [arXiv](https://arxiv.org/abs/1906.01502) |
| 2020 | Jalili Sabet et al. — *SimAlign: High Quality Word Alignments Without Parallel Training Data* | EMNLP Findings 2020 | [ACL](https://aclanthology.org/2020.findings-emnlp.147) |
| 2021 | Dou & Neubig — *Word Alignment by Fine-tuning Embeddings on Parallel Corpora* | EACL 2021 | [ACL](https://aclanthology.org/2021.eacl-main.181) |
| 2016 | Östling & Tiedemann — *Efficient Word Alignment with Markov Chain Monte Carlo* (eflomal) | Prague Bull. 2016 | [ACL](https://aclanthology.org/P16-2011) |

## Key Repositories

| Tool | Description | Link |
|------|-------------|------|
| awesome-align | Fine-tuned mBERT word aligner | [GitHub](https://github.com/neulab/awesome-align) |
| aneuraz/awesome-align-with-co | HuggingFace checkpoint (SO+CO fine-tuning) | [HF](https://huggingface.co/aneuraz/awesome-align-with-co) |
| SimAlign | Zero-shot BERT/XLM-R alignment | [GitHub](https://github.com/cisnlp/simalign) |
| MUSE | Adversarial bilingual embedding alignment | [GitHub](https://github.com/facebookresearch/MUSE) |
| eflomal | Efficient Bayesian word alignment | [GitHub](https://github.com/robertostling/eflomal) |
| fast_align | Log-linear alignment model | [GitHub](https://github.com/clab/fast_align) |
| BilingualEmbeddings | This project | [GitHub](https://github.com/bhaashik/BhaashikEmbedAlign) |
"""

# ─────────────────────────────────────────────────────────────────────────────
# GPU hardware profiles
# ─────────────────────────────────────────────────────────────────────────────

GPU_PROFILES = {
    "colab_gpu": {
        "name": "Colab T4 (Turing, CC 7.5)",
        "cc": (7, 5),
        "vram_gb": 15,
        "cuda_version": "12.x",
        "batch_awesome": 16,    # AwesomeAligner safe batch on T4
        "batch_labse": 32,      # LaBSE safe batch on T4
        "amp_dtype": "torch.float16",
        "pascal": False,
        "tensor_cores": True,   # Turing FP16 Tensor Cores
    },
    "desktop_gpu": {
        "name": "Titan V (Volta, CC 7.0)",
        "cc": (7, 0),
        "vram_gb": 12,
        "cuda_version": "12.1",
        "batch_awesome": 16,    # AwesomeAligner safe batch on 12 GB VRAM
        "batch_labse": 32,      # LaBSE safe batch on 12 GB VRAM
        "amp_dtype": "torch.float16",
        "pascal": False,
        "tensor_cores": True,   # Volta FP16 Tensor Cores (1st gen)
        "env_file": "environment.yml",
    },
    "desktop_gpu_gtx1070": {
        "name": "GTX 1070 (Pascal, CC 6.1)",
        "cc": (6, 1),
        "vram_gb": 8,
        "cuda_version": "11.8",
        "batch_awesome": 8,     # AwesomeAligner safe batch on 8 GB VRAM
        "batch_labse": 16,      # LaBSE safe batch on 8 GB VRAM
        "amp_dtype": "torch.float16",
        "pascal": True,         # No BF16, no Tensor Cores
        "tensor_cores": False,
        "env_file": "environment-laptop-gtx1070.yml",
        "config_file": "config-laptop-gtx1070.yaml",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Method-selection infrastructure  (dev + research notebooks)
# ─────────────────────────────────────────────────────────────────────────────

# Complete source for the BestAligner utility class embedded into notebooks.
BEST_ALIGNER_CODE = '''\
"""
BestAligner — probes all available word-alignment methods and selects the
best one, with automatic fallbacks.

Priority (highest to lowest quality):
  1. AwesomeAligner on CUDA        — mBERT fine-tuned, GPU-accelerated
  2. AwesomeAligner on CPU         — same model, slower
  3. SimAlign (simalign package)   — zero-shot XLM-R, no fine-tuning
  4. StatisticalAligner            — co-occurrence, no extra deps,
                                     needs in-domain training data

Available methods from the BilingualEmbeddings project:
  - AwesomeAligner  (alignment/word_aligner.py)
  - StatisticalAligner / NeuralAligner / HybridAligner  (alignment/aligners.py)
  - AdversarialAligner + ProcrustesRefiner + CSLSMatcher
       (alignment/adversarial/) — for *bilingual embedding space* alignment,
       not token-to-token word alignment; included for completeness.
"""

from __future__ import annotations

import importlib
import time
from typing import Any, Dict, List, Optional, Tuple


# ── Probe helpers ──────────────────────────────────────────────────────────


def _has(module: str) -> bool:
    """Return True if a Python module can be imported."""
    try:
        importlib.import_module(module)
        return True
    except ImportError:
        return False


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return "n/a"


# ── Thin wrappers for uniform interface ───────────────────────────────────


class _AwesomeWrapper:
    """Wraps AwesomeAligner with the BestAligner interface."""

    def __init__(self, device: str, method: str = "inter",
                 align_layer: int = 8, threshold: float = 0.001):
        from biembed.alignment.word_aligner import AwesomeAligner
        self._a = AwesomeAligner(
            device=device, method=method,
            align_layer=align_layer, softmax_threshold=threshold,
        )
        self._loaded = False
        self.device = device

    def load(self) -> None:
        self._a.load_model()
        self._loaded = True

    def align(self, src: List[str], tgt: List[str]) -> List[Tuple[int, int]]:
        if not self._loaded:
            self.load()
        return self._a.align(src, tgt)

    def align_batch(self, srcs, tgts, batch_size=32):
        if not self._loaded:
            self.load()
        return self._a.align_batch(srcs, tgts, batch_size=batch_size)


class _SimAlignWrapper:
    """Wraps simalign.SentenceAligner with the BestAligner interface."""

    def __init__(self, model: str = "xlmr", matching_method: str = "inter"):
        self._model_name = model
        self._method = matching_method
        self._a = None

    def load(self) -> None:
        from simalign import SentenceAligner
        self._a = SentenceAligner(model=self._model_name,
                                  token_type="bpe",
                                  matching_methods=self._method)

    def align(self, src: List[str], tgt: List[str]) -> List[Tuple[int, int]]:
        if self._a is None:
            self.load()
        result = self._a.get_word_aligns(src, tgt)
        # simalign returns dict of method→list; grab the chosen method
        method_key = {"inter": "inter", "mwmf": "mwmf", "argmax": "fwdmax"}.get(
            self._method, "inter"
        )
        pairs = result.get(method_key, result.get(list(result.keys())[0], []))
        return pairs

    def align_batch(self, srcs, tgts, batch_size=32):
        return [self.align(s, t) for s, t in zip(srcs, tgts)]


class _StatisticalWrapper:
    """Wraps StatisticalAligner with the BestAligner interface."""

    def __init__(self):
        from biembed.alignment.aligners import StatisticalAligner
        self._a = StatisticalAligner({})
        self._trained = False

    def train(self, src_sents: List[List[str]], tgt_sents: List[List[str]]) -> None:
        self._a.train(src_sents, tgt_sents)
        self._trained = True

    def load(self) -> None:
        pass  # no model file needed; call train() with corpus data

    def align(self, src: List[str], tgt: List[str]) -> List[Tuple[int, int]]:
        if not self._trained:
            raise RuntimeError(
                "StatisticalAligner must be trained on parallel data first.\n"
                "Call best.train(src_sentences, tgt_sentences) before aligning."
            )
        return self._a.align(src, tgt)

    def align_batch(self, srcs, tgts, batch_size=32):
        return [self.align(s, t) for s, t in zip(srcs, tgts)]


# ── BestAligner ────────────────────────────────────────────────────────────


class BestAligner:
    """
    Probe all available alignment methods and select the best one.

    Usage
    -----
    best = BestAligner.select(prefer_gpu=True, verbose=True)
    best.aligner.load()
    pairs = best.aligner.align(src_words, tgt_words)

    Attributes
    ----------
    name    : human-readable method name
    tier    : 1 (best) … 4 (fallback)
    device  : 'cuda', 'cpu', or 'n/a'
    aligner : the loaded wrapper object
    """

    # (tier, name, device, factory_fn)
    _CANDIDATES = [
        (1, "AwesomeAligner [CUDA]",       "cuda",
         lambda: _AwesomeWrapper("cuda")),
        (2, "AwesomeAligner [CPU]",         "cpu",
         lambda: _AwesomeWrapper("cpu")),
        (3, "SimAlign XLM-R [CPU]",         "cpu",
         lambda: _SimAlignWrapper("xlmr", "inter")),
        (3, "SimAlign mBERT [CPU]",         "cpu",
         lambda: _SimAlignWrapper("bert", "inter")),
        (4, "StatisticalAligner [CPU]",     "cpu",
         lambda: _StatisticalWrapper()),
    ]

    def __init__(self, name: str, tier: int, device: str, aligner: Any):
        self.name = name
        self.tier = tier
        self.device = device
        self.aligner = aligner

    @classmethod
    def probe(cls, verbose: bool = True) -> List[Dict]:
        """Return a table of all available methods without loading models."""
        has_torch      = _has("torch")
        has_transformers = _has("transformers")
        has_simalign   = _has("simalign")
        cuda_ok        = _cuda_available()
        gpu_name       = _gpu_name()

        rows = [
            {
                "tier": 1,
                "name": "AwesomeAligner [CUDA]",
                "available": has_torch and has_transformers and cuda_ok,
                "reason": (
                    "READY" if (has_torch and has_transformers and cuda_ok)
                    else ("No CUDA: " + gpu_name if (has_torch and has_transformers)
                          else "Missing: transformers / torch")
                ),
                "quality": "★★★★★ (best)",
                "speed_gpu": "~500 pairs/sec",
                "speed_cpu": "—",
            },
            {
                "tier": 2,
                "name": "AwesomeAligner [CPU]",
                "available": has_torch and has_transformers,
                "reason": "READY" if (has_torch and has_transformers) else "Missing: transformers / torch",
                "quality": "★★★★★ (same model)",
                "speed_gpu": "—",
                "speed_cpu": "~10-30 pairs/sec",
            },
            {
                "tier": 3,
                "name": "SimAlign XLM-R [CPU]",
                "available": has_simalign,
                "reason": "READY" if has_simalign else "pip install simalign",
                "quality": "★★★★ (zero-shot)",
                "speed_gpu": "~200 pairs/sec",
                "speed_cpu": "~20-50 pairs/sec",
            },
            {
                "tier": 3,
                "name": "SimAlign mBERT [CPU]",
                "available": has_simalign,
                "reason": "READY" if has_simalign else "pip install simalign",
                "quality": "★★★☆ (zero-shot)",
                "speed_gpu": "~300 pairs/sec",
                "speed_cpu": "~30-60 pairs/sec",
            },
            {
                "tier": 4,
                "name": "StatisticalAligner",
                "available": True,
                "reason": "READY (always available; needs in-domain training data)",
                "quality": "★★ (co-occurrence)",
                "speed_gpu": "—",
                "speed_cpu": "~10,000 pairs/sec",
            },
        ]

        if verbose:
            print(f"\\n{'Tier':<5} {'Method':<30} {'Available':<12} {'Quality':<22} {'Notes'}")
            print("─" * 100)
            for r in rows:
                tick = "✓" if r["available"] else "✗"
                print(f"{r['tier']:<5} {r['name']:<30} {tick + ' ' + ('YES' if r['available'] else 'NO'):<12} "
                      f"{r['quality']:<22} {r['reason']}")
            print()

        return rows

    @classmethod
    def select(cls, prefer_gpu: bool = True, verbose: bool = True) -> "BestAligner":
        """
        Select and return the best available aligner.

        Parameters
        ----------
        prefer_gpu : bool
            If True, try CUDA first. If False, skip straight to CPU methods.
        verbose : bool
            Print the method table and selection reason.
        """
        rows = cls.probe(verbose=verbose)

        # Filter to available methods, respecting GPU preference
        candidates = []
        for row in rows:
            if not row["available"]:
                continue
            if not prefer_gpu and "CUDA" in row["name"]:
                continue
            candidates.append(row)

        if not candidates:
            raise RuntimeError("No alignment method available.")

        chosen = candidates[0]
        if verbose:
            print(f"Selected: {chosen['name']}  (tier {chosen['tier']})")
            if chosen["tier"] > 1:
                skipped = [r["name"] for r in rows if not r["available"] and r["tier"] < chosen["tier"]]
                if skipped:
                    print(f"  (skipped unavailable: {', '.join(skipped)})")

        # Build wrapper
        name_map = {
            "AwesomeAligner [CUDA]":    lambda: _AwesomeWrapper("cuda"),
            "AwesomeAligner [CPU]":     lambda: _AwesomeWrapper("cpu"),
            "SimAlign XLM-R [CPU]":     lambda: _SimAlignWrapper("xlmr", "inter"),
            "SimAlign mBERT [CPU]":     lambda: _SimAlignWrapper("bert", "inter"),
            "StatisticalAligner":       lambda: _StatisticalWrapper(),
        }
        wrapper = name_map[chosen["name"]]()
        device = "cuda" if "CUDA" in chosen["name"] else "cpu"
        return cls(chosen["name"], chosen["tier"], device, wrapper)
'''


# ─────────────────────────────────────────────────────────────────────────────
# Shared setup / install cells
# ─────────────────────────────────────────────────────────────────────────────

THEORY_INTRO = """\
## 1. What Is Word Alignment?

Word alignment is the task of identifying **which words in a source sentence correspond
to which words in a target (translated) sentence**.

### Example: English → Hindi

```
Source:  The  boy  ate  the  apple  .
         │    │    │         │      │
Target:  लड़के  ने  सेब   खाया   .
```

Alignments are written in **Pharaoh format** — pairs of 0-based indices `src-tgt`:
```
0-0  1-0  2-3  4-2  5-4
```

### Alignment types

| Type | Meaning | Example |
|------|---------|---------|
| One-to-one | One source word ↔ one target word | "apple" ↔ "सेब" |
| One-to-many | One source ↔ several target words | "ate" ↔ "ने खाया" |
| Many-to-one | Several source ↔ one target | "the boy" ↔ "लड़के" |
| Null | Word aligned to nothing | "the" → ∅ |

### Why does it matter?

- **Bilingual dictionary induction** — automated word-level translation pairs
- **Cross-lingual transfer** — projecting annotations across languages
- **Corpus annotation** — Bhaashik-style annotation with cross-lingual evidence
- **WordNet construction** — aligning synsets across language-specific WordNets
- **Statistical/Neural MT** — phrase tables, attention supervision
"""

THEORY_STATISTICAL = """\
## 2. Statistical Alignment: IBM Models

Before neural networks, word alignment was dominated by **IBM Models 1–5** (Brown et al. 1993).
These generative models define the probability of a source sentence `f` being a translation
of target sentence `e` by marginalising over all possible alignments `a`:

```
P(f, a | e) = ε/(l+1)^m  ×  ∏ᵢ t(fᵢ | e_{aᵢ})   [IBM Model 1]
```

### Modern fast alternatives

| Tool | Approach | Speed | Quality |
|------|----------|-------|---------|
| **fast_align** | Log-linear reparametrisation of IBM Model 2 | Very fast | Good |
| **eflomal** | Bayesian HMM, MCMC inference | Fast | Very good |
| **GIZA++** | Full IBM 1→5 pipeline | Slow | State-of-art (statistical) |
| **StatisticalAligner** | Co-occurrence (in this project) | Instant | Baseline only |

### Limitations

- Require large parallel corpora to estimate reliable translation tables
- Fail on low-resource pairs with sparse data
- Treat words as discrete symbols — no subword, no OOV
"""

THEORY_NEURAL = """\
## 3. From Attention to Alignment

### Soft attention (Bahdanau et al. 2015)

Neural MT introduced **soft attention**: the decoder computes a weighted sum over all
encoder states. The `α_{t,j}` weights resemble word alignments but are optimised for
translation quality — not alignment accuracy.

### BERT + cross-attention → alignment

**mBERT** (Devlin et al. 2019) pre-trained on 104 languages develops internally
consistent cross-lingual representations. When a sentence pair
`[CLS] src [SEP] tgt [SEP]` is fed jointly, intermediate-layer attention weights
encode implicit word-level correspondences.

| Method | Approach | Training needed? | Notes |
|--------|----------|-----------------|-------|
| **SimAlign** | Static mBERT/XLM-R similarities | None | Zero-shot, fast |
| **awesome-align** | Fine-tuned mBERT, SO+CO objectives | Yes (parallel data) | Best quality |
| **AdversarialAligner** | MUSE-style GAN on *embedding spaces* | Yes (mono+parallel) | For cross-lingual mapping |
"""

THEORY_AWESOME_ALIGN = """\
## 4. awesome-align: Architecture and Training

> Dou & Neubig (2021). **Word Alignment by Fine-tuning Embeddings on Parallel Corpora.**
> EACL 2021. [[ACL]](https://aclanthology.org/2021.eacl-main.181)
> [[GitHub]](https://github.com/neulab/awesome-align)

### Input format
```
[CLS]  w₁  w₂  …  wₘ  [SEP]  v₁  v₂  …  vₙ  [SEP]
       ←── source ──→          ←── target ──→
```

### Training objectives

| Objective | Name | Description |
|-----------|------|-------------|
| **SO** | Softmax-optimal | Cross-entropy pushing gold-aligned pairs to be the argmax |
| **CO** | Coverage-optimal | Penalises over/under-aligned words |

The checkpoint `aneuraz/awesome-align-with-co` includes both SO and CO fine-tuning.

### Extraction methods

| Method | Algorithm | Notes |
|--------|-----------|-------|
| `inter` | Intersection of fwd-argmax and bwd-argmax | Higher precision |
| `argmax` | Forward argmax only | Every source word aligned, higher recall |

### This project's implementation

`alignment/word_aligner.py::AwesomeAligner` — inference via HuggingFace `transformers`,
no separate `awesome-align` package required.
"""


def _install_cells(setting: str, extra_pkgs: list = None) -> list:
    """Return setup cells appropriate for the given setting."""
    cells = []
    is_colab = setting.startswith("colab")
    is_gpu = "gpu" in setting
    extra_pkgs = extra_pkgs or []

    if is_gpu:
        _profile = GPU_PROFILES.get(setting, {})
        _gpu_label = _profile.get("name", "GPU")
        if is_colab:
            _gpu_note = "> In Colab: **Runtime → Change runtime type → Hardware accelerator → GPU (T4)**\n"
        elif setting == "desktop_gpu_gtx1070":
            _gpu_note = (
                "> On GTX 1070 laptop: activate `BilingualEmbeddings` conda env from "
                "`environment-laptop-gtx1070.yml`.\n"
            )
        else:
            _gpu_note = "> On desktop: ensure CUDA drivers, `nvidia-smi`, and GPU-build of PyTorch.\n"
        cells.append(md(
            f"## GPU Setup — {_gpu_label}\n\n"
            "> **Required**: Ensure GPU runtime / drivers before continuing.\n"
            + _gpu_note
        ))
        cells.append(code(
            "import subprocess, sys\n"
            "try:\n"
            "    out = subprocess.run(\n"
            "        ['nvidia-smi', '--query-gpu=name,memory.total,driver_version',\n"
            "         '--format=csv,noheader'],\n"
            "        capture_output=True, text=True, check=True\n"
            "    )\n"
            "    print('GPU(s) detected:')\n"
            "    for line in out.stdout.strip().splitlines():\n"
            "        print(' ', line)\n"
            "except (FileNotFoundError, subprocess.CalledProcessError):\n"
            "    print('nvidia-smi not found or no GPU.')\n"
            "    print('Colab: Runtime → Change runtime type → GPU')\n"
            "\n"
            "import torch\n"
            "print(f'PyTorch {torch.__version__}')\n"
            "print(f'CUDA available : {torch.cuda.is_available()}')\n"
            "if torch.cuda.is_available():\n"
            "    print(f'CUDA device    : {torch.cuda.get_device_name(0)}')\n"
            "    print(f'CUDA version   : {torch.version.cuda}')\n"
            "    mem = torch.cuda.get_device_properties(0).total_memory / 1e9\n"
            "    print(f'GPU memory     : {mem:.1f} GB')\n"
        ))

    if setting == "desktop_gpu":
        cells.append(md(
            "### Titan V (Volta, CC 7.0) — Hardware Notes\n\n"
            "> **FP16 (float16) supported** with **1st-gen Tensor Cores** — fast matmul.\n\n"
            "> **BF16 (bfloat16)** — available in software on CUDA 12.x, but no native hardware;\n"
            "> stick to `torch.float16` for best performance on Volta.\n\n"
            "> **12 GB HBM2 VRAM** — larger batches possible: AwesomeAligner ≤ **16**, LaBSE ≤ **32**\n\n"
            "> **Environment:** `environment.yml` (`pytorch-cuda=12.1`)\n"
        ))
        cells.append(code(
            "import torch\n"
            "\n"
            "if torch.cuda.is_available():\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    cc = (props.major, props.minor)\n"
            "    print(f'GPU : {props.name}')\n"
            "    print(f'CC  : {cc[0]}.{cc[1]}')\n"
            "    print(f'VRAM: {props.total_memory / 1e9:.1f} GB')\n"
            "    print(f'CUDA: {torch.version.cuda}')\n"
            "    tc = cc >= (7, 0)\n"
            "    print(f'Tensor Cores: {tc}')\n"
            "\n"
            "# Volta (CC 7.0): use float16; bfloat16 has no hardware support\n"
            "AMP_DTYPE = torch.float16\n"
            "print(f'\\nAMP_DTYPE = torch.float16')\n"
        ))

    if setting == "desktop_gpu_gtx1070":
        cells.append(md(
            "### GTX 1070 (Pascal, CC 6.1) — Hardware Notes\n\n"
            "> **FP16 (float16) is supported** — use `torch.cuda.amp.autocast(dtype=torch.float16)`\n\n"
            "> **BF16 (bfloat16) is NOT supported** — Pascal (CC 6.1 < 8.0) has no BF16 hardware;\n"
            "> do not use `bfloat16` (will silently fall back or produce incorrect results).\n\n"
            "> **No Tensor Cores** — no hardware INT8/FP16 matmul acceleration.\n\n"
            "> **Safe batch sizes:** AwesomeAligner ≤ **8**, LaBSE ≤ **16** (8 GB VRAM)\n\n"
            "> **Environment:** `environment-laptop-gtx1070.yml` — install with `pytorch-cuda=11.8`\n\n"
            "> **Config:** `config-laptop-gtx1070.yaml` — tuned batch sizes and memory settings\n"
        ))
        cells.append(code(
            "import torch, os\n"
            "\n"
            "if torch.cuda.is_available():\n"
            "    props = torch.cuda.get_device_properties(0)\n"
            "    cc = (props.major, props.minor)\n"
            "    print(f'GPU : {props.name}')\n"
            "    print(f'CC  : {cc[0]}.{cc[1]}')\n"
            "    print(f'VRAM: {props.total_memory / 1e9:.1f} GB')\n"
            "    print(f'CUDA: {torch.version.cuda}')\n"
            "    if cc < (7, 0):\n"
            "        print()\n"
            "        print('Pascal GPU (CC < 7.0) — constraints:')\n"
            "        print('  ✓ FP16 (float16) supported')\n"
            "        print('  ✗ BF16 (bfloat16) NOT supported — never use bfloat16 on Pascal')\n"
            "        print('  ✗ No Tensor Cores (no hardware matmul acceleration)')\n"
            "    else:\n"
            "        print('Note: non-Pascal GPU detected. Adjust batch sizes in config.')\n"
            "\n"
            "# AMP dtype for Pascal (CC < 8.0): MUST be float16, not bfloat16\n"
            "AMP_DTYPE = torch.float16\n"
            "print(f'\\nAMP_DTYPE  = torch.float16')\n"
            "print('AMP usage  : with torch.cuda.amp.autocast(dtype=AMP_DTYPE): ...')\n"
            "\n"
            "# Limit memory fragmentation on 8 GB VRAM\n"
            "os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')\n"
            "print('PYTORCH_CUDA_ALLOC_CONF:', os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))\n"
        ))

    if is_colab:
        base_pkgs = [
            "transformers>=4.35.0",
            "torch>=2.1.0",
            "accelerate>=0.24.0",
            "numpy>=1.21.0",
            "matplotlib>=3.4.0",
            "tqdm>=4.60.0",
        ] + extra_pkgs
        pkg_list = "\n".join(f"    '{p}'," for p in base_pkgs)
        cells.append(code(
            "import subprocess, sys\n"
            "\n"
            "packages = [\n"
            + pkg_list + "\n"
            "]\n"
            "\n"
            "for pkg in packages:\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])\n"
            "\n"
            "# BilingualEmbeddings (AwesomeAligner, StatisticalAligner, etc.)\n"
            "subprocess.check_call([\n"
            "    sys.executable, '-m', 'pip', 'install', '-q',\n"
            "    'git+https://github.com/bhaashik/BhaashikEmbedAlign.git@refactor/corpus-alignment'\n"
            "])\n"
            "print('Installation complete.')\n"
        ))
    else:
        extra_str = ""
        if extra_pkgs:
            extra_str = "\n".join(f"#   pip install {p}" for p in extra_pkgs)
            extra_str = "\n# Optional extras:\n" + extra_str + "\n"
        cells.append(code(
            "# ── Desktop/Laptop setup ────────────────────────────────────────────────────\n"
            "# Activate conda environment first:\n"
            "#   conda activate BilingualEmbeddings\n"
            "#\n"
            "# Install word-align extras (transformers + torch):\n"
            "#   pip install -e \".[word-align]\"   # from repo root\n"
            + extra_str
            + "#\n"
            "import os\n"
            "PROJECT_ROOT = '/data/projects/Bhaashik/Bhaashik-Projects-Shortlist/BilingualEmbeddings'\n"
            "os.chdir(PROJECT_ROOT)\n"
            "print('Working directory:', os.getcwd())\n"
        ))

    # Import verification
    cells.append(code(
        "import importlib\n"
        "\n"
        "checks = [\n"
        "    ('torch',                  'torch'),\n"
        "    ('transformers',           'transformers'),\n"
        "    ('numpy',                  'numpy'),\n"
        "    ('matplotlib',             'matplotlib'),\n"
        "    ('biembed',                'biembed'),\n"
        "    ('simalign (optional)',    'simalign'),\n"
        "]\n"
        "\n"
        "print(f\"{'Package':<28} {'Status':<8} Version\")\n"
        "print('-' * 55)\n"
        "for name, mod in checks:\n"
        "    try:\n"
        "        m = importlib.import_module(mod)\n"
        "        v = getattr(m, '__version__', 'n/a')\n"
        "        print(f\"{name:<28} {'OK':<8} {v}\")\n"
        "    except ImportError:\n"
        "        optional = 'optional' in name\n"
        "        tag = 'OPTIONAL' if optional else 'MISSING'\n"
        "        print(f\"{name:<28} {tag}\")\n"
    ))

    # Device
    # AMP_DTYPE: already set by hardware-check cell for desktop_gpu and desktop_gpu_gtx1070;
    # set it here for colab_gpu (T4).  CPU variants: no AMP.
    _amp_line = (
        "# T4 (CC 7.5): float16 is well-supported; bfloat16 also works but not required\n"
        "AMP_DTYPE = torch.float16\n"
        if setting == "colab_gpu" else ""
    )
    _no_gpu_msg = (
        "    print('Colab: Runtime → Change runtime type → GPU')\n"
        if is_colab else
        "    print('Check CUDA drivers and pytorch-cuda installation (see environment*.yml).')\n"
    )
    cells.append(code(
        "import torch\n"
        + ("DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'\n"
           if is_gpu else
           "DEVICE = 'cpu'\n")
        + _amp_line
        + "print(f'Device: {DEVICE}')\n"
        + (
            "if DEVICE == 'cpu':\n"
            "    print('WARNING: No GPU found. Alignment will run on CPU — much slower.')\n"
            + _no_gpu_msg
            if is_gpu else
            "print('CPU mode: use smaller batch sizes for comfort.')\n"
        )
    ))

    return cells


def _aer_code() -> str:
    return '''\
def compute_aer(gold_sure, gold_possible, predicted):
    """
    Alignment Error Rate (AER).

      AER = 1 − (|A∩S| + |A∩P|) / (|A| + |S|)

    Lower is better.  0 = perfect.

    Parameters
    ----------
    gold_sure, gold_possible : sets of (src_idx, tgt_idx) tuples
    predicted                : set of (src_idx, tgt_idx) tuples
    """
    gold_sure = set(gold_sure)
    gold_possible = set(gold_possible)
    predicted = set(predicted)

    if not predicted:
        return 1.0, 0.0, 0.0

    precision = len(predicted & gold_possible) / len(predicted)
    recall    = len(predicted & gold_sure) / len(gold_sure) if gold_sure else 0.0
    denom = len(predicted) + len(gold_sure)
    aer = 1.0 - (len(predicted & gold_sure) + len(predicted & gold_possible)) / denom if denom else 0.0
    return aer, precision, recall
'''


MINI_GOLD = '''\
# Mini gold standard — 5 English–Hindi pairs
# Format: (src_tokens, tgt_tokens, sure_links, possible_links)
GOLD = [
    (
        ["The", "boy", "ate", "the", "apple", "."],
        ["लड़के", "ने", "सेब", "खाया", "."],
        {(0,0),(1,0),(2,3),(4,2),(5,4)},
        {(0,0),(1,0),(2,3),(3,1),(4,2),(5,4)},
    ),
    (
        ["She", "went", "to", "the", "market", "."],
        ["वह", "बाजार", "गई", "."],
        {(0,0),(1,2),(4,1),(5,3)},
        {(0,0),(1,2),(2,0),(4,1),(5,3)},
    ),
    (
        ["He", "read", "the", "newspaper", "carefully", "."],
        ["उसने", "अखबार", "ध्यान", "से", "पढ़ा", "."],
        {(0,0),(1,4),(3,1),(4,2),(4,3),(5,5)},
        {(0,0),(1,4),(2,0),(3,1),(4,2),(4,3),(5,5)},
    ),
    (
        ["The", "sun", "rises", "in", "the", "east", "."],
        ["सूरज", "पूर्व", "में", "उगता", "है", "."],
        {(1,0),(2,3),(5,1),(6,5)},
        {(0,0),(1,0),(2,3),(3,2),(5,1),(6,5)},
    ),
    (
        ["The", "child", "played", "in", "the", "garden", "."],
        ["बच्चा", "बगीचे", "में", "खेला", "."],
        {(1,0),(2,3),(5,1),(6,4)},
        {(0,0),(1,0),(2,3),(3,2),(4,2),(5,1),(6,4)},
    ),
]
'''


def _viz_code() -> str:
    return '''\
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def visualize_alignment(src_words, tgt_words, pairs,
                        title="Word Alignment", figsize=(10, 4)):
    """Grid visualization of word-alignment pairs."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(-0.5, len(tgt_words) - 0.5)
    ax.set_ylim(-0.5, len(src_words) - 0.5)
    for i in range(len(src_words)):
        for j in range(len(tgt_words)):
            ax.add_patch(mpatches.Rectangle(
                (j - 0.45, i - 0.45), 0.9, 0.9,
                linewidth=0.5, edgecolor="lightgray", facecolor="white"
            ))
    for si, ti in pairs:
        ax.add_patch(mpatches.Circle((ti, si), 0.35, color="steelblue", zorder=3))
    ax.set_xticks(range(len(tgt_words)))
    ax.set_xticklabels(tgt_words, rotation=45, ha="right", fontsize=11)
    ax.set_yticks(range(len(src_words)))
    ax.set_yticklabels(src_words, fontsize=11)
    ax.set_xlabel("Target", fontsize=12)
    ax.set_ylabel("Source", fontsize=12)
    ax.set_title(title, fontsize=13)
    plt.tight_layout()
    plt.show()


def side_by_side_alignments(src, tgt, results_dict, figsize=None):
    """Plot multiple alignments side-by-side for comparison."""
    n = len(results_dict)
    figsize = figsize or (6 * n, max(3, len(src)))
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for ax, (name, pairs) in zip(axes, results_dict.items()):
        ax.set_xlim(-0.5, len(tgt) - 0.5)
        ax.set_ylim(-0.5, len(src) - 0.5)
        for i in range(len(src)):
            for j in range(len(tgt)):
                ax.add_patch(mpatches.Rectangle(
                    (j - 0.45, i - 0.45), 0.9, 0.9,
                    linewidth=0.3, edgecolor="#ddd", facecolor="white"
                ))
        for si, ti in pairs:
            ax.add_patch(mpatches.Circle((ti, si), 0.35, color="steelblue", zorder=3))
        ax.set_xticks(range(len(tgt)))
        ax.set_xticklabels(tgt, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(src)))
        ax.set_yticklabels(src, fontsize=9)
        ax.set_title(f"{name}\\n({len(pairs)} links)", fontsize=10)
    plt.suptitle(f"Alignment comparison: {' | '.join(src)} → {' | '.join(tgt)}",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    plt.show()
'''


# ─────────────────────────────────────────────────────────────────────────────
# LEARNING notebooks
# ─────────────────────────────────────────────────────────────────────────────

def make_learning(setting: str) -> list:
    is_gpu = "gpu" in setting
    label = {
        "colab_cpu":           "Colab (CPU)",
        "colab_gpu":           "Colab (T4 GPU)",
        "desktop_cpu":         "Desktop/Laptop (CPU)",
        "desktop_gpu":         "Desktop — Titan V (GPU)",
        "desktop_gpu_gtx1070": "Laptop — GTX 1070 (Pascal GPU)",
    }[setting]

    cells = []

    cells.append(md(
        f"# Neural Word Alignment: A Short Course\n"
        f"### Setting: {label}\n\n"
        "Self-contained short course on **neural word alignment** — theory, implementation,\n"
        "and hands-on practice using the `AwesomeAligner` class from BilingualEmbeddings.\n\n"
        "**Level:** Learning — no prior word-alignment knowledge required.\n\n"
        "---\n\n"
        "### Table of Contents\n\n"
        "1. What is Word Alignment?\n"
        "2. Statistical Alignment: IBM Models\n"
        "3. Neural Alignment: Attention Mechanisms\n"
        "4. awesome-align: Architecture and Training\n"
        "5. Setup & Installation\n"
        "6. Your First Alignment\n"
        "7. Visualizing Alignments\n"
        "8. Pharaoh Format\n"
        "9. Exploring Parameters\n"
        "10. Evaluation: AER, Precision, Recall\n"
        "11. Summary & Further Reading\n"
    ))

    cells.append(md(THEORY_INTRO))
    cells.append(md(THEORY_STATISTICAL))
    cells.append(md(THEORY_NEURAL))
    cells.append(md(THEORY_AWESOME_ALIGN))

    cells.append(md(f"## 5. Setup — {label}"))
    cells.extend(_install_cells(setting))

    cells.append(md(
        "## 6. Your First Word Alignment\n\n"
        "We load `aneuraz/awesome-align-with-co` from HuggingFace.\n"
        "The model (~700 MB) is downloaded and cached automatically on first run.\n"
    ))
    cells.append(code(
        "from biembed.alignment.word_aligner import AwesomeAligner, pairs_to_pharaoh\n"
        "\n"
        "aligner = AwesomeAligner(\n"
        "    model_name='aneuraz/awesome-align-with-co',\n"
        f"    device=DEVICE,\n"
        "    method='inter',\n"
        "    align_layer=8,\n"
        "    softmax_threshold=0.001,\n"
        ")\n"
        "aligner.load_model()\n"
        "print('Model loaded.')\n"
    ))
    cells.append(code(
        "src = ['The', 'boy', 'ate', 'the', 'apple', '.']\n"
        "tgt = ['लड़के', 'ने', 'सेब', 'खाया', '.']\n"
        "\n"
        "pairs = aligner.align(src, tgt)\n"
        "print('Pharaoh:', pairs_to_pharaoh(pairs))\n"
        "print()\n"
        "for si, ti in pairs:\n"
        "    print(f'  {src[si]:<15} ↔  {tgt[ti]}')\n"
    ))

    cells.append(md("## 7. Visualizing Alignments"))
    cells.append(code(_viz_code()))
    cells.append(code(
        "visualize_alignment(src, tgt, pairs, 'English → Hindi (awesome-align)')\n"
    ))
    cells.append(md(
        "### More language pairs\n\n"
        "awesome-align is built on mBERT (104 languages). It generalises beyond its\n"
        "fine-tuning languages (En-De/Fr/Ro/Zh) — including Indic Devanagari scripts.\n"
    ))
    cells.append(code(
        "# English → French\n"
        "src_fr = ['The', 'cat', 'sat', 'on', 'the', 'mat', '.']\n"
        "tgt_fr = ['Le', 'chat', \"s'est\", 'assis', 'sur', 'le', 'tapis', '.']\n"
        "pairs_fr = aligner.align(src_fr, tgt_fr)\n"
        "visualize_alignment(src_fr, tgt_fr, pairs_fr, 'English → French')\n"
        "\n"
        "# Bhojpuri → Hindi\n"
        "src_bho = ['ऊ', 'घरे', 'गइल', 'बा', '।']\n"
        "tgt_hin = ['वह', 'घर', 'गया', 'है', '।']\n"
        "pairs_bho = aligner.align(src_bho, tgt_hin)\n"
        "visualize_alignment(src_bho, tgt_hin, pairs_bho, 'Bhojpuri → Hindi')\n"
    ))

    cells.append(md(
        "## 8. Pharaoh Format\n\n"
        "Standard interchange format for word alignments:\n"
        "```\n0-0 1-2 2-1 3-3\n```\n\n"
        "Each token is `src_idx-tgt_idx` (0-based). Space-separated.\n"
        "Many-to-one: `2-1 2-2` means source word 2 aligns to target words 1 and 2.\n"
    ))
    cells.append(code(
        "from biembed.alignment.word_aligner import pairs_to_pharaoh, pharaoh_to_pairs\n"
        "\n"
        "example = [(0,0),(1,0),(2,3),(4,2),(5,4)]\n"
        "s = pairs_to_pharaoh(example)\n"
        "print('Pairs → Pharaoh:', s)\n"
        "print('Pharaoh → Pairs:', pharaoh_to_pairs(s))\n"
        "\n"
        "# Real alignment\n"
        "for si, ti in aligner.align(src, tgt):\n"
        "    print(f'  {src[si]:<12} ↔  {tgt[ti]}')\n"
    ))

    cells.append(md(
        "## 9. Exploring Parameters\n\n"
        "| Parameter | Default | Effect |\n"
        "|-----------|---------|--------|\n"
        "| `align_layer` | 8 | Which BERT layer's attention to use (0–11) |\n"
        "| `method` | `inter` | `inter` = intersection (precision), `argmax` = fwd-only (recall) |\n"
        "| `softmax_threshold` | 0.001 | Minimum attention weight; lower = more links |\n"
    ))
    cells.append(code(
        "test_src = ['The', 'book', 'is', 'very', 'interesting', '.']\n"
        "test_tgt = ['किताब', 'बहुत', 'दिलचस्प', 'है', '.']\n"
        "\n"
        "for method in ['inter', 'argmax']:\n"
        "    a = AwesomeAligner(device=DEVICE, method=method, align_layer=8)\n"
        "    a.load_model()\n"
        "    p = a.align(test_src, test_tgt)\n"
        "    print(f'method={method:7s}  {len(p):2d} links  {pairs_to_pharaoh(p)}')\n"
    ))
    cells.append(code(
        "for layer in [6, 8, 10]:\n"
        "    a = AwesomeAligner(device=DEVICE, method='inter', align_layer=layer)\n"
        "    a.load_model()\n"
        "    p = a.align(test_src, test_tgt)\n"
        "    print(f'layer={layer}  {len(p):2d} links  {pairs_to_pharaoh(p)}')\n"
    ))

    if is_gpu:
        _profile = GPU_PROFILES[setting]
        _batch = _profile["batch_awesome"]
        cells.append(md(
            "## 9b. Batch Alignment on GPU\n\n"
            f"GPU gives 10–50× speedup on batches ≥ 8. "
            f"Batch size = **{_batch}** for {_profile['name']}.\n"
        ))
        cells.append(code(
            "import time\n"
            "batch_src = [['The', 'boy', 'ate', 'an', 'apple', '.']] * 40\n"
            "batch_tgt = [['लड़के', 'ने', 'एक', 'सेब', 'खाया', '.']] * 40\n"
            "\n"
            "t0 = time.time()\n"
            f"results = aligner.align_batch(batch_src, batch_tgt, batch_size={_batch})\n"
            "elapsed = time.time() - t0\n"
            "print(f'{len(results)} pairs in {elapsed:.2f}s  "
            "({len(results)/elapsed:.0f} pairs/sec)')\n"
        ))

    cells.append(md(
        "## 10. Evaluation: AER, Precision, Recall\n\n"
        "Gold standards annotate alignments as **sure (S)** or **possible (P)** (S ⊆ P).\n\n"
        "$$\\text{AER} = 1 - \\frac{|A \\cap S| + |A \\cap P|}{|A| + |S|}$$\n\n"
        "| Method | En-De AER | En-Fr AER |\n"
        "|--------|-----------|-----------|\n"
        "| GIZA++ | ~0.20 | ~0.08 |\n"
        "| SimAlign (zero-shot) | ~0.18 | ~0.07 |\n"
        "| awesome-align (fine-tuned) | ~0.14 | ~0.04 |\n"
    ))
    cells.append(code(_aer_code()))
    cells.append(code(
        MINI_GOLD + "\n"
        "aers, ps, rs = [], [], []\n"
        "for src_g, tgt_g, sure, possible in GOLD:\n"
        "    pred = set(aligner.align(src_g, tgt_g))\n"
        "    aer, p, r = compute_aer(sure, possible, pred)\n"
        "    aers.append(aer); ps.append(p); rs.append(r)\n"
        "\n"
        "import numpy as np\n"
        "print(f'AER   : {np.mean(aers):.4f} ± {np.std(aers):.4f}')\n"
        "print(f'Prec  : {np.mean(ps):.4f}')\n"
        "print(f'Recall: {np.mean(rs):.4f}')\n"
    ))

    cells.append(md(
        "## 11. Summary\n\n"
        "You have learned:\n\n"
        "1. Word alignment and why it matters\n"
        "2. IBM Models and statistical baselines\n"
        "3. Neural attention → mBERT implicit alignment\n"
        "4. awesome-align SO+CO fine-tuning approach\n"
        "5. `AwesomeAligner` API — single pair, batch, parameters\n"
        "6. Pharaoh format\n"
        "7. AER evaluation metric\n\n"
        "**Next:** see `development/` notebooks for building pipelines, "
        "and `research/` for multi-method comparison.\n"
    ))
    cells.append(md(PAPERS))
    return cells


# ─────────────────────────────────────────────────────────────────────────────
# DEVELOPMENT notebooks  — best method with fallbacks
# ─────────────────────────────────────────────────────────────────────────────

def make_development(setting: str) -> list:
    is_colab = setting.startswith("colab")
    is_gpu   = "gpu" in setting
    label = {
        "colab_cpu":           "Colab (CPU)",
        "colab_gpu":           "Colab (T4 GPU)",
        "desktop_cpu":         "Desktop/Laptop (CPU)",
        "desktop_gpu":         "Desktop — Titan V (GPU)",
        "desktop_gpu_gtx1070": "Laptop — GTX 1070 (Pascal GPU)",
    }[setting]
    extra = ["simalign"]  # probe it everywhere

    cells = []

    cells.append(md(
        f"# Word Aligner Development Guide\n"
        f"### Setting: {label}\n\n"
        "Practical engineering guide for building alignment pipelines using the\n"
        "BilingualEmbeddings project.  This notebook uses **`BestAligner`** — an\n"
        "automatic method selector that probes all available aligners and picks the\n"
        "best one with graceful fallbacks.\n\n"
        "**Priority order:**\n"
        "1. `AwesomeAligner [CUDA]` — mBERT fine-tuned, GPU-accelerated (best quality + speed)\n"
        "2. `AwesomeAligner [CPU]` — same model, slower\n"
        "3. `SimAlign XLM-R` — zero-shot, no fine-tuning (needs `pip install simalign`)\n"
        "4. `StatisticalAligner` — co-occurrence, always available (needs training data)\n\n"
        "**Level:** Development — assumes Python familiarity.\n\n"
        "---\n\n"
        "### Topics\n\n"
        "1. Setup\n"
        "2. Method probe — what's available on this machine?\n"
        "3. Select best aligner\n"
        "4. Single-pair and batch alignment\n"
        "5. File I/O pipeline\n"
        "6. CLI (`biembed-word-align`)\n"
        "7. Config save/load\n"
        "8. Cross-method comparison on a sentence pair\n"
        "9. Error handling & edge cases\n"
        "10. Performance profiling\n"
        + ("11. Integration with BilingualEmbeddings project\n" if not is_colab else "")
    ))

    cells.append(md(f"## 1. Setup — {label}"))
    cells.extend(_install_cells(setting, extra_pkgs=extra))

    # ── BestAligner definition ────────────────────────────────────────────────
    cells.append(md(
        "## 2. BestAligner — Automatic Method Selection\n\n"
        "The cell below defines `BestAligner`, a thin orchestration layer that:\n\n"
        "- Probes which alignment libraries are importable\n"
        "- Checks CUDA availability\n"
        "- Instantiates the highest-priority working method\n"
        "- Exposes a uniform `align()` / `align_batch()` interface\n\n"
        "All downstream cells use `best.aligner` — swap the method by changing\n"
        "`prefer_gpu=False` or by installing / uninstalling a package.\n"
    ))
    cells.append(code(BEST_ALIGNER_CODE))
    cells.append(code(
        "# Probe all methods and pick the best one\n"
        f"best = BestAligner.select(prefer_gpu={'True' if is_gpu else 'False'}, verbose=True)\n"
        "\n"
        "# Load the selected model (may download weights on first run)\n"
        "best.aligner.load()\n"
        "print(f'\\nUsing: {best.name}  (tier {best.tier})')\n"
    ))

    # ── Single pair ───────────────────────────────────────────────────────────
    cells.append(md("## 3. Single-Pair Alignment"))
    cells.append(code(
        "from biembed.alignment.word_aligner import pairs_to_pharaoh, pharaoh_to_pairs\n"
        "\n"
        "src = 'The quick brown fox jumps over the lazy dog .'.split()\n"
        "tgt = 'Le rapide renard brun saute par-dessus le chien paresseux .'.split()\n"
        "\n"
        "links = best.aligner.align(src, tgt)\n"
        "print('Pharaoh:', pairs_to_pharaoh(links))\n"
        "print(f'Links  : {len(links)}')\n"
        "print()\n"
        "for si, ti in links:\n"
        "    print(f'  [{si}] {src[si]:<20}  ↔  [{ti}] {tgt[ti]}')\n"
    ))

    # ── Batch ────────────────────────────────────────────────────────────────
    cells.append(md("## 4. Batch Alignment\n\nProcess many sentence pairs efficiently."))
    cells.append(code(
        "import time\n"
        "\n"
        "src_batch = [\n"
        "    'She went to the market .'.split(),\n"
        "    'The child played in the garden .'.split(),\n"
        "    'He read the newspaper carefully .'.split(),\n"
        "    'The sun rises in the east .'.split(),\n"
        "] * (10 if best.tier <= 2 else 2)  # smaller batch for slow methods\n"
        "\n"
        "tgt_batch = [\n"
        "    'वह बाजार गई .'.split(),\n"
        "    'बच्चा बगीचे में खेला .'.split(),\n"
        "    'उसने अखबार ध्यान से पढ़ा .'.split(),\n"
        "    'सूरज पूर्व में उगता है .'.split(),\n"
        "] * (10 if best.tier <= 2 else 2)\n"
        "\n"
        "t0 = time.time()\n"
        "results = best.aligner.align_batch(src_batch, tgt_batch, batch_size=8)\n"
        "elapsed = time.time() - t0\n"
        "n = len(results)\n"
        "print(f'{n} pairs in {elapsed:.2f}s  ({n/elapsed:.1f} pairs/sec)  [{best.name}]')\n"
        "\n"
        "print('\\nFirst 4 results:')\n"
        "for i, links in enumerate(results[:4]):\n"
        "    print(f'  {i+1}: {pairs_to_pharaoh(links)}')\n"
    ))

    # ── File I/O ──────────────────────────────────────────────────────────────
    cells.append(md(
        "## 5. File I/O: Parallel Corpus → Pharaoh File\n\n"
        "Standard alignment workflow: read parallel files (one sentence per line),\n"
        "align, write Pharaoh output.\n"
    ))
    cells.append(code(
        "from pathlib import Path\n"
        "import tempfile\n"
        "\n"
        "SRC_TEXT = '\\n'.join([\n"
        "    'She went to the market .',\n"
        "    'The child played in the garden .',\n"
        "    'He read the newspaper carefully .',\n"
        "])\n"
        "TGT_TEXT = '\\n'.join([\n"
        "    'वह बाजार गई .',\n"
        "    'बच्चा बगीचे में खेला .',\n"
        "    'उसने अखबार ध्यान से पढ़ा .',\n"
        "])\n"
        "\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    src_f = Path(d) / 'src.txt'\n"
        "    tgt_f = Path(d) / 'tgt.txt'\n"
        "    out_f = Path(d) / 'alignments.pharaoh'\n"
        "\n"
        "    src_f.write_text(SRC_TEXT, encoding='utf-8')\n"
        "    tgt_f.write_text(TGT_TEXT, encoding='utf-8')\n"
        "\n"
        "    src_lines = src_f.read_text().splitlines()\n"
        "    tgt_lines = tgt_f.read_text().splitlines()\n"
        "    assert len(src_lines) == len(tgt_lines), 'Mismatched line counts'\n"
        "\n"
        "    src_tok = [l.split() for l in src_lines]\n"
        "    tgt_tok = [l.split() for l in tgt_lines]\n"
        "\n"
        "    # For StatisticalAligner, train on the corpus first\n"
        "    if best.tier == 4:\n"
        "        best.aligner.train(src_tok, tgt_tok)\n"
        "\n"
        "    links_list = best.aligner.align_batch(src_tok, tgt_tok)\n"
        "\n"
        "    with open(out_f, 'w', encoding='utf-8') as fh:\n"
        "        for links in links_list:\n"
        "            fh.write(pairs_to_pharaoh(links) + '\\n')\n"
        "\n"
        "    print('Output file:')\n"
        "    print(out_f.read_text())\n"
    ))

    # ── CLI ───────────────────────────────────────────────────────────────────
    cells.append(md(
        "## 6. CLI: `biembed-word-align`\n\n"
        "```bash\n"
        "# Pharaoh output to stdout\n"
        "biembed-word-align --src src.txt --tgt tgt.txt\n\n"
        "# GPU, TSV format\n"
        "biembed-word-align --src src.txt --tgt tgt.txt --device cuda --format tsv\n\n"
        "# Custom layer + method\n"
        "biembed-word-align --src src.txt --tgt tgt.txt --layer 10 --method argmax\n"
        "```\n\n"
        "Note: the CLI wraps `AwesomeAligner` directly. For SimAlign or Statistical,\n"
        "use the Python API.\n"
    ))
    if not is_colab:
        cells.append(code(
            "import subprocess, tempfile\n"
            "from pathlib import Path\n"
            "\n"
            "with tempfile.TemporaryDirectory() as d:\n"
            "    src_f = Path(d) / 'src.txt'\n"
            "    tgt_f = Path(d) / 'tgt.txt'\n"
            "    src_f.write_text('She went to the market .\\nThe child played .\\n')\n"
            "    tgt_f.write_text('वह बाजार गई .\\nबच्चा खेला .\\n')\n"
            "    result = subprocess.run(\n"
            f"        ['biembed-word-align', '--src', str(src_f), '--tgt', str(tgt_f), '--device', DEVICE],\n"
            "        capture_output=True, text=True\n"
            "    )\n"
            "    print('stdout:', result.stdout.strip())\n"
            "    if result.returncode != 0:\n"
            "        print('stderr:', result.stderr[:300])\n"
        ))

    # ── Cross-method comparison ───────────────────────────────────────────────
    cells.append(md(
        "## 7. Cross-Method Comparison on One Sentence Pair\n\n"
        "Align the same pair with every available method and visualize side-by-side.\n"
        "This gives an intuition for where methods agree and disagree.\n"
    ))
    cells.append(code(_viz_code()))
    cells.append(code(
        "from biembed.alignment.aligners import StatisticalAligner\n"
        "\n"
        "cmp_src = ['The', 'boy', 'ate', 'the', 'apple', '.']\n"
        "cmp_tgt = ['लड़के', 'ने', 'सेब', 'खाया', '.']\n"
        "\n"
        "method_results = {}\n"
        "\n"
        "# 1. Best selected method (already loaded)\n"
        "method_results[best.name] = best.aligner.align(cmp_src, cmp_tgt)\n"
        "\n"
        "# 2. StatisticalAligner (always available, train on tiny corpus)\n"
        "try:\n"
        "    stat = StatisticalAligner({})\n"
        "    stat.train([cmp_src], [cmp_tgt])  # tiny — just for demo\n"
        "    method_results['StatisticalAligner'] = stat.align(cmp_src, cmp_tgt)\n"
        "except Exception as e:\n"
        "    print(f'StatisticalAligner: {e}')\n"
        "\n"
        "# 3. SimAlign if available\n"
        "try:\n"
        "    sim_w = _SimAlignWrapper('xlmr', 'inter')\n"
        "    sim_w.load()\n"
        "    method_results['SimAlign XLM-R'] = sim_w.align(cmp_src, cmp_tgt)\n"
        "except Exception as e:\n"
        "    print(f'SimAlign: {e}')\n"
        "\n"
        "print('Alignment results:')\n"
        "for name, links in method_results.items():\n"
        "    print(f'  {name:<30}  {pairs_to_pharaoh(links)}')\n"
        "\n"
        "side_by_side_alignments(cmp_src, cmp_tgt, method_results)\n"
    ))

    # ── Config save/load ──────────────────────────────────────────────────────
    cells.append(md("## 8. Config Save / Load (AwesomeAligner)\n\nSaves method config to JSON (not model weights)."))
    cells.append(code(
        "import tempfile, json\n"
        "from pathlib import Path\n"
        "from biembed.alignment.word_aligner import AwesomeAligner\n"
        "\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    cfg = Path(d) / 'aligner'\n"
        "    a = AwesomeAligner(device=DEVICE, method='inter', align_layer=8)\n"
        "    a.save(str(cfg))\n"
        "    print('Saved:', json.loads((cfg.with_suffix('.json')).read_text()))\n"
        "\n"
        "    a2 = AwesomeAligner(device=DEVICE)\n"
        "    a2.load(str(cfg))\n"
        "    print(f'Loaded: method={a2.method}, layer={a2.align_layer}')\n"
    ))

    # ── Error handling ────────────────────────────────────────────────────────
    cells.append(md(
        "## 9. Error Handling and Edge Cases\n\n"
        "| Case | Behaviour |\n"
        "|------|-----------|\n"
        "| Empty source or target | Returns `[]` — no alignments, no error |\n"
        "| Sentence > 509 subwords combined | Silently truncated to fit BERT limit |\n"
        "| OOV word | WordPiece subword decomposition; `[UNK]` if no subwords found |\n"
        "| StatisticalAligner not trained | Raises `RuntimeError` with clear message |\n"
    ))
    cells.append(code(
        "from biembed.alignment.word_aligner import AwesomeAligner\n"
        "a = AwesomeAligner(device=DEVICE); a.load_model()\n"
        "\n"
        "# Empty inputs\n"
        "print('Empty src:', a.align([], ['hello']))\n"
        "print('Empty tgt:', a.align(['hello'], []))\n"
        "\n"
        "# Long sentence (truncation)\n"
        "long_p = a.align(['word'] * 300, ['शब्द'] * 300)\n"
        "print(f'Long (300 words each): {len(long_p)} links (truncated to budget)')\n"
        "\n"
        "# StatisticalAligner before training\n"
        "from biembed.alignment.aligners import StatisticalAligner\n"
        "stat = StatisticalAligner({})\n"
        "try:\n"
        "    stat.align(['hello'], ['नमस्ते'])\n"
        "except AttributeError as e:\n"
        "    print(f'StatisticalAligner untrained: {type(e).__name__}')\n"
    ))

    # ── Performance ───────────────────────────────────────────────────────────
    cells.append(md(
        "## 10. Performance Profiling\n\n"
        "| Factor | Impact |\n"
        "|--------|--------|\n"
        "| GPU vs CPU | 10–50× speedup for AwesomeAligner on batches ≥ 8 |\n"
        "| Batch size | Larger = more GPU-efficient; reduce if OOM |\n"
        "| Sentence length | Longer → more attention computation |\n"
        "| Model loading | One-time cost: ~5s GPU, ~15s CPU |\n"
    ))
    _bs_gpu = (
        "[1, 4, 8]"   if setting == "desktop_gpu_gtx1070" else
        "[1, 8, 16, 32]"  # colab_gpu or desktop_gpu (Titan V)
    )
    cells.append(code(
        "import time\n"
        "\n"
        "test_s = [['The', 'boy', 'ate', 'an', 'apple', '.']] * 32\n"
        "test_t = [['लड़के', 'ने', 'एक', 'सेब', 'खाया', '.']] * 32\n"
        "\n"
        "# For StatisticalAligner, train first\n"
        "if best.tier == 4:\n"
        "    best.aligner.train(test_s[:4], test_t[:4])\n"
        "\n"
        f"for bs in ({_bs_gpu} if best.tier <= 2 else [1, 4]):\n"
        "    t0 = time.time()\n"
        "    _ = best.aligner.align_batch(test_s, test_t, batch_size=bs)\n"
        "    elapsed = time.time() - t0\n"
        "    print(f'batch_size={bs:2d}: {elapsed:.2f}s  ({32/elapsed:.1f} pairs/sec) [{best.name}]')\n"
    ))

    # ── Integration (desktop only) ────────────────────────────────────────────
    if not is_colab:
        cells.append(md(
            "## 11. Integration with BilingualEmbeddings Project\n\n"
            "```\n"
            "Repaired parallel corpus (biembed-repair-corpus output)\n"
            "         │\n"
            "         ▼\n"
            "  Tokenize (whitespace split / indic tokenizer)\n"
            "         │\n"
            "         ▼\n"
            "  BestAligner.select() → align_batch()\n"
            "         │\n"
            "         ▼\n"
            "  Pharaoh file  →  Bhaashik annotation interface\n"
            "```\n"
        ))
        cells.append(code(
            "from pathlib import Path\n"
            "\n"
            "REPAIRED = Path('output/repaired-concat/bho-hin')\n"
            "if REPAIRED.exists():\n"
            "    src_files = sorted(REPAIRED.glob('*.bho.txt'))[:1]\n"
            "    if src_files:\n"
            "        sf = src_files[0]\n"
            "        tf = sf.with_name(sf.name.replace('.bho.', '.hin.'))\n"
            "        if sf.exists() and tf.exists():\n"
            "            src_lines = sf.read_text().splitlines()[:30]\n"
            "            tgt_lines = tf.read_text().splitlines()[:30]\n"
            "            n = min(len(src_lines), len(tgt_lines))\n"
            "            src_tok = [l.split() for l in src_lines[:n] if l.strip()]\n"
            "            tgt_tok = [l.split() for l in tgt_lines[:n] if l.strip()]\n"
            "            if best.tier == 4:\n"
            "                best.aligner.train(src_tok, tgt_tok)\n"
            "            n = min(len(src_tok), len(tgt_tok))\n"
            "            res = best.aligner.align_batch(src_tok[:n], tgt_tok[:n])\n"
            "            print(f'Aligned {n} pairs from {sf.name} using [{best.name}]')\n"
            "            for i, r in enumerate(res[:5]):\n"
            "                print(f'  {i+1}: {pairs_to_pharaoh(r)}')\n"
            "        else:\n"
            "            print('Source or target file not found.')\n"
            "    else:\n"
            "        print('No .bho.txt files found.')\n"
            "else:\n"
            "    print(f'Repaired corpus not found: {REPAIRED}')\n"
            "    print('Run: biembed-repair-corpus -d ./corpora/ -s bho -t hin --merge')\n"
        ))

    return cells


# ─────────────────────────────────────────────────────────────────────────────
# RESEARCH notebooks  — full multi-method experimental suite
# ─────────────────────────────────────────────────────────────────────────────

def make_research(setting: str) -> list:
    is_colab = setting.startswith("colab")
    is_gpu   = "gpu" in setting
    label = {
        "colab_cpu":           "Colab (CPU)",
        "colab_gpu":           "Colab (T4 GPU)",
        "desktop_cpu":         "Desktop/Laptop (CPU)",
        "desktop_gpu":         "Desktop — Titan V (GPU)",
        "desktop_gpu_gtx1070": "Laptop — GTX 1070 (Pascal GPU)",
    }[setting]

    cells = []

    cells.append(md(
        f"# Word Alignment Research Notebook\n"
        f"### Setting: {label}\n\n"
        "Full experimental notebook for studying and evaluating word alignment methods.\n"
        "Uses **`BestAligner`** to select the highest-quality available method, and\n"
        "runs a **complete benchmark** of every method found on this machine.\n\n"
        "**Level:** Research — assumes familiarity with transformers and evaluation metrics.\n\n"
        "---\n\n"
        "### Experiments\n\n"
        "1. Setup\n"
        "2. Method inventory — probe and rank all available aligners\n"
        "3. Select best aligner for primary experiments\n"
        "4. Gold-standard AER evaluation\n"
        "5. **Full benchmark** — all methods, all metrics\n"
        "6. Layer sensitivity (AwesomeAligner)\n"
        "7. Threshold sensitivity + Precision-Recall curve\n"
        "8. Method comparison: `inter` vs `argmax`\n"
        "9. Attention heatmap analysis\n"
        "10. Language pair generalization\n"
        "11. Statistical baseline comparison\n"
        "12. Speed benchmark\n"
        "13. Reproducibility summary table\n"
    ))

    cells.append(md(f"## 1. Setup — {label}"))
    cells.extend(_install_cells(setting, extra_pkgs=["simalign"]))

    cells.append(code(
        "import numpy as np\n"
        "import matplotlib.pyplot as plt\n"
        "import time\n"
        "from collections import defaultdict\n"
        "from biembed.alignment.word_aligner import (\n"
        "    AwesomeAligner, pairs_to_pharaoh, pharaoh_to_pairs\n"
        ")\n"
        "from biembed.alignment.aligners import (\n"
        "    StatisticalAligner, NeuralAligner, HybridAligner\n"
        ")\n"
        "from biembed.alignment import ADVERSARIAL_AVAILABLE, DEDICATED_ALIGNMENT_AVAILABLE\n"
        "print(f'AdversarialAligner available  : {ADVERSARIAL_AVAILABLE}')\n"
        "print(f'AlignmentTrainer available     : {DEDICATED_ALIGNMENT_AVAILABLE}')\n"
    ))

    # ── Method inventory ──────────────────────────────────────────────────────
    cells.append(md(
        "## 2. Method Inventory\n\n"
        "We probe every alignment method in the BilingualEmbeddings project and any\n"
        "additional packages installed in this environment.\n\n"
        "### Methods available in this project\n\n"
        "| Class | File | Task | Deps | Flag |\n"
        "|-------|------|------|------|------|\n"
        "| `AwesomeAligner` | `alignment/word_aligner.py` | Token-to-token word alignment | transformers, torch | — |\n"
        "| `StatisticalAligner` | `alignment/aligners.py` | Token-to-token (co-occurrence) | numpy only | — |\n"
        "| `NeuralAligner` | `alignment/aligners.py` | Falls back to Statistical | numpy only | — |\n"
        "| `HybridAligner` | `alignment/aligners.py` | Wraps Statistical | numpy only | — |\n"
        "| `AlignmentLayer` | `alignment/dedicated_layer.py` | Song et al. (2020) dedicated alignment layer | transformers, torch | `DEDICATED_ALIGNMENT_AVAILABLE` |\n"
        "| `TransformerWordAligner` | `alignment/dedicated_layer.py` | Transformer with alignment head | transformers, torch | `DEDICATED_ALIGNMENT_AVAILABLE` |\n"
        "| `AlignmentTrainer` | `alignment/alignment_trainer.py` | DAPT → NMT → alignment layer pipeline | transformers, torch | `DEDICATED_ALIGNMENT_AVAILABLE` |\n"
        "| `AdversarialAligner` | `alignment/adversarial/` | **Bilingual embedding space** alignment | torch | `ADVERSARIAL_AVAILABLE` |\n"
        "| `ProcrustesRefiner` | `alignment/adversarial/` | Refines adversarial mapping | torch | `ADVERSARIAL_AVAILABLE` |\n"
        "| `CSLSMatcher` | `alignment/adversarial/` | CSLS retrieval in shared space | torch | `ADVERSARIAL_AVAILABLE` |\n"
        "| `OrthogonalMapper` | `alignment/mapping.py` | Procrustes embedding mapping | numpy | — |\n\n"
        "> **Note:** `AdversarialAligner`, `ProcrustesRefiner`, `CSLSMatcher`, `AlignmentLayer`,\n"
        "> `TransformerWordAligner`, and `AlignmentTrainer` operate on **word embedding spaces**\n"
        "> (mapping FastText/Word2Vec vectors across languages, or fine-tuning transformers for alignment).\n"
        "> They are not sentence-level word aligners. The token-to-token word aligners are\n"
        "> `AwesomeAligner` and `StatisticalAligner`.\n"
    ))
    cells.append(code(BEST_ALIGNER_CODE))
    cells.append(code(
        "# Full method probe — prints availability table\n"
        "probe_results = BestAligner.probe(verbose=True)\n"
        "\n"
        "# Embedding-space alignment notes\n"
        "if ADVERSARIAL_AVAILABLE:\n"
        "    print('AdversarialAligner (MUSE) is available for BILINGUAL EMBEDDING SPACE alignment.')\n"
        "    print('  Use: biembed train  or  scripts/train_bilingual_embeddings.py')\n"
        "    print('  It is separate from token-level word alignment covered here.')\n"
        "if DEDICATED_ALIGNMENT_AVAILABLE:\n"
        "    print('AlignmentTrainer (Song et al. 2020) is available.')\n"
        "    print('  Pipeline: DAPT → NMT fine-tuning → dedicated alignment layer training.')\n"
        "    print('  Use: biembed train  (be-train)')\n"
    ))

    # ── Select best ───────────────────────────────────────────────────────────
    cells.append(md("## 3. Select Best Aligner for Primary Experiments"))
    cells.append(code(
        f"best = BestAligner.select(prefer_gpu={'True' if is_gpu else 'False'}, verbose=True)\n"
        "best.aligner.load()\n"
        "print(f'Primary aligner: {{best.name}}')\n"
    ))

    # ── AER evaluation ────────────────────────────────────────────────────────
    cells.append(md(
        "## 4. Gold-Standard AER Evaluation\n\n"
        "We use a 5-pair English–Hindi toy gold standard for fast iteration.\n"
        "For production evaluation, replace with standard benchmarks:\n\n"
        "- Europarl En-De: [awesome-align paper data](https://github.com/neulab/awesome-align#data)\n"
        "- Europarl En-Fr, En-Ro: same repository\n"
        "- Hindi-English: ILCI / CFILT resources\n"
    ))
    cells.append(code(_aer_code()))
    cells.append(code(MINI_GOLD))
    cells.append(code(
        "def evaluate_aligner(aligner_fn, gold, name=''):\n"
        "    \"\"\"Evaluate an aligner on a gold standard. aligner_fn(src, tgt) → pairs.\"\"\"\n"
        "    aers, ps, rs, nlinks, times = [], [], [], [], []\n"
        "    for src, tgt, sure, possible in gold:\n"
        "        t0 = time.perf_counter()\n"
        "        pred = set(aligner_fn(src, tgt))\n"
        "        times.append(time.perf_counter() - t0)\n"
        "        aer, p, r = compute_aer(sure, possible, pred)\n"
        "        aers.append(aer); ps.append(p); rs.append(r); nlinks.append(len(pred))\n"
        "    return {\n"
        "        'name':    name,\n"
        "        'aer':     np.mean(aers),\n"
        "        'p':       np.mean(ps),\n"
        "        'r':       np.mean(rs),\n"
        "        'links':   np.mean(nlinks),\n"
        "        'ms/pair': np.mean(times) * 1000,\n"
        "    }\n"
        "\n"
        "# Evaluate best aligner\n"
        "res = evaluate_aligner(best.aligner.align, GOLD, name=best.name)\n"
        "print(f\"AER={res['aer']:.4f}  P={res['p']:.4f}  R={res['r']:.4f}  \"\n"
        "      f\"Links={res['links']:.1f}  {res['ms/pair']:.1f}ms/pair  [{best.name}]\")\n"
    ))

    # ── Full benchmark ────────────────────────────────────────────────────────
    cells.append(md(
        "## 5. Full Benchmark — All Available Methods\n\n"
        "We run every available method on the gold standard and build a ranked table.\n"
        "Methods are built in priority order; unavailable ones are skipped gracefully.\n"
    ))
    cells.append(code(
        "benchmark_results = []\n"
        "\n"
        "# ── Tier 1 / 2: AwesomeAligner ─────────────────────────────────────────\n"
        "for device in (['cuda', 'cpu'] if best.device == 'cuda' else ['cpu']):\n"
        "    try:\n"
        "        a = _AwesomeWrapper(device)\n"
        "        a.load()\n"
        "        tag = f'AwesomeAligner [{device.upper()}]'\n"
        "        benchmark_results.append(evaluate_aligner(a.align, GOLD, name=tag))\n"
        "        print(f'  ✓ {tag}')\n"
        "    except Exception as e:\n"
        "        print(f'  ✗ AwesomeAligner [{device.upper()}]: {e}')\n"
        "\n"
        "# ── AwesomeAligner: argmax variant ─────────────────────────────────────\n"
        "try:\n"
        "    a_argmax = _AwesomeWrapper(best.device, method='argmax')\n"
        "    a_argmax.load()\n"
        "    benchmark_results.append(\n"
        "        evaluate_aligner(a_argmax.align, GOLD,\n"
        "                         name=f'AwesomeAligner argmax [{best.device.upper()}]')\n"
        "    )\n"
        "    print('  ✓ AwesomeAligner argmax')\n"
        "except Exception as e:\n"
        "    print(f'  ✗ AwesomeAligner argmax: {e}')\n"
        "\n"
        "# ── Tier 3: SimAlign ───────────────────────────────────────────────────\n"
        "for sim_model in ['xlmr', 'bert']:\n"
        "    try:\n"
        "        sw = _SimAlignWrapper(sim_model, 'inter')\n"
        "        sw.load()\n"
        "        benchmark_results.append(\n"
        "            evaluate_aligner(sw.align, GOLD, name=f'SimAlign {sim_model} [inter]')\n"
        "        )\n"
        "        print(f'  ✓ SimAlign {sim_model}')\n"
        "    except Exception as e:\n"
        "        print(f'  ✗ SimAlign {sim_model}: {e}')\n"
        "\n"
        "# ── Tier 4: Statistical methods ────────────────────────────────────────\n"
        "for cls, tag in [\n"
        "    (StatisticalAligner, 'StatisticalAligner'),\n"
        "    (NeuralAligner,      'NeuralAligner (→ Statistical)'),\n"
        "    (HybridAligner,      'HybridAligner (→ Statistical)'),\n"
        "]:\n"
        "    try:\n"
        "        m = cls({})\n"
        "        # Train on gold source/target (tiny; real use needs large corpus)\n"
        "        src_corpus = [g[0] for g in GOLD]\n"
        "        tgt_corpus = [g[1] for g in GOLD]\n"
        "        m.train(src_corpus, tgt_corpus)\n"
        "        benchmark_results.append(evaluate_aligner(m.align, GOLD, name=tag))\n"
        "        print(f'  ✓ {tag}')\n"
        "    except Exception as e:\n"
        "        print(f'  ✗ {tag}: {e}')\n"
        "\n"
        "# ── Print ranked table ──────────────────────────────────────────────────\n"
        "print()\n"
        "print(f\"{'Rank':<5} {'Method':<42} {'AER':>6} {'Prec':>6} {'Recall':>7} "
        "{'Links':>7} {'ms/pair':>8}\")\n"
        "print('─' * 85)\n"
        "for rank, r in enumerate(\n"
        "    sorted(benchmark_results, key=lambda x: x['aer']), start=1\n"
        "):\n"
        "    print(f\"{rank:<5} {r['name']:<42} {r['aer']:>6.4f} {r['p']:>6.4f} \"\n"
        "          f\"{r['r']:>7.4f} {r['links']:>7.1f} {r['ms/pair']:>8.1f}\")\n"
    ))

    # ── Layer sensitivity ─────────────────────────────────────────────────────
    cells.append(md(
        "## 6. Layer Sensitivity Analysis (AwesomeAligner)\n\n"
        "Different transformer layers capture different information.\n"
        "Dou & Neubig found **layer 8** optimal for En-De/Fr/Ro — but\n"
        "optimal layer may differ for other language pairs (e.g., Indic scripts).\n"
    ))
    cells.append(code(
        "layer_aers = {}\n"
        "layers_to_test = list(range(4, 12))\n"
        "\n"
        "for layer in layers_to_test:\n"
        "    try:\n"
        "        a = _AwesomeWrapper(best.device, method='inter', align_layer=layer)\n"
        "        a.load()\n"
        "        res = evaluate_aligner(a.align, GOLD)\n"
        "        layer_aers[layer] = res['aer']\n"
        "        print(f'Layer {layer:2d}: AER={res[\"aer\"]:.4f}')\n"
        "    except Exception as e:\n"
        "        print(f'Layer {layer:2d}: {e}')\n"
        "\n"
        "if layer_aers:\n"
        "    best_layer = min(layer_aers, key=layer_aers.get)\n"
        "    print(f'\\nBest layer: {best_layer} (AER={layer_aers[best_layer]:.4f})')\n"
        "\n"
        "    fig, ax = plt.subplots(figsize=(8, 4))\n"
        "    ax.plot(list(layer_aers.keys()), list(layer_aers.values()),\n"
        "            marker='o', color='steelblue', linewidth=2)\n"
        "    ax.axvline(8, color='red', linestyle='--', alpha=0.7, label='default (layer 8)')\n"
        "    ax.axvline(best_layer, color='green', linestyle='--', alpha=0.7,\n"
        "               label=f'best on this data (layer {best_layer})')\n"
        "    ax.set_xlabel('BERT Layer (0-indexed)', fontsize=12)\n"
        "    ax.set_ylabel('AER (lower = better)', fontsize=12)\n"
        "    ax.set_title('Layer Sensitivity Analysis', fontsize=13)\n"
        "    ax.legend(); ax.grid(True, alpha=0.3)\n"
        "    plt.tight_layout(); plt.show()\n"
    ))

    # ── Threshold + PR curve ──────────────────────────────────────────────────
    cells.append(md(
        "## 7. Threshold Sensitivity + Precision–Recall Curve\n\n"
        "Higher `softmax_threshold` → fewer, more confident links → higher precision, lower recall.\n"
    ))
    cells.append(code(
        "thresholds = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]\n"
        "thr_data = defaultdict(dict)\n"
        "\n"
        "for thr in thresholds:\n"
        "    try:\n"
        "        a = _AwesomeWrapper(best.device, method='inter',\n"
        "                            align_layer=8, threshold=thr)\n"
        "        a.load()\n"
        "        r = evaluate_aligner(a.align, GOLD)\n"
        "        thr_data['aer'][thr] = r['aer']\n"
        "        thr_data['p'][thr]   = r['p']\n"
        "        thr_data['r'][thr]   = r['r']\n"
        "        thr_data['links'][thr] = r['links']\n"
        "        print(f't={thr:.3f}  AER={r[\"aer\"]:.4f}  P={r[\"p\"]:.4f}  \"\n"
        "              f'R={r[\"r\"]:.4f}  links={r[\"links\"]:.1f}')\n"
        "    except Exception as e:\n"
        "        print(f't={thr:.3f}: {e}')\n"
        "\n"
        "if thr_data['p']:\n"
        "    p_vals = list(thr_data['p'].values())\n"
        "    r_vals = list(thr_data['r'].values())\n"
        "    a_vals = list(thr_data['aer'].values())\n"
        "\n"
        "    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))\n"
        "\n"
        "    # AER vs threshold\n"
        "    ax1.plot(thresholds[:len(a_vals)], a_vals, marker='o', color='crimson', linewidth=2)\n"
        "    ax1.set_xlabel('softmax_threshold', fontsize=12)\n"
        "    ax1.set_ylabel('AER', fontsize=12)\n"
        "    ax1.set_title('AER vs Threshold', fontsize=12)\n"
        "    ax1.grid(True, alpha=0.3)\n"
        "\n"
        "    # PR curve\n"
        "    ax2.plot(r_vals, p_vals, marker='o', color='steelblue', linewidth=2)\n"
        "    for t, r, p in zip(thresholds[:len(r_vals)], r_vals, p_vals):\n"
        "        ax2.annotate(f't={t}', (r, p), textcoords='offset points',\n"
        "                     xytext=(5, 2), fontsize=8)\n"
        "    ax2.set_xlabel('Recall', fontsize=12)\n"
        "    ax2.set_ylabel('Precision', fontsize=12)\n"
        "    ax2.set_title('Precision–Recall Curve', fontsize=12)\n"
        "    ax2.grid(True, alpha=0.3)\n"
        "\n"
        "    plt.suptitle('Threshold Sensitivity (AwesomeAligner, inter, layer 8)', fontsize=13)\n"
        "    plt.tight_layout(); plt.show()\n"
    ))

    # ── inter vs argmax ───────────────────────────────────────────────────────
    cells.append(md(
        "## 8. Extraction Method: `inter` vs `argmax`\n\n"
        "- **`inter`**: intersection of forward and backward argmax → higher precision\n"
        "- **`argmax`**: forward argmax only → every source word aligned → higher recall\n"
    ))
    cells.append(code(
        "method_data = {}\n"
        "for method in ['inter', 'argmax']:\n"
        "    try:\n"
        "        a = _AwesomeWrapper(best.device, method=method, align_layer=8)\n"
        "        a.load()\n"
        "        r = evaluate_aligner(a.align, GOLD)\n"
        "        method_data[method] = r\n"
        "        print(f\"{method:8s}: AER={r['aer']:.4f}  P={r['p']:.4f}  \"\n"
        "              f\"R={r['r']:.4f}  Links={r['links']:.1f}\")\n"
        "    except Exception as e:\n"
        "        print(f'{method}: {e}')\n"
        "\n"
        "if len(method_data) == 2:\n"
        "    # Visual comparison\n"
        "    src_ex = ['The', 'boy', 'ate', 'the', 'apple', '.']\n"
        "    tgt_ex = ['लड़के', 'ने', 'सेब', 'खाया', '.']\n"
        "    cmp = {}\n"
        "    for m, wrapper in [('inter', _AwesomeWrapper(best.device, method='inter')),\n"
        "                       ('argmax', _AwesomeWrapper(best.device, method='argmax'))]:\n"
        "        wrapper.load()\n"
        "        cmp[m] = wrapper.align(src_ex, tgt_ex)\n"
        "    # Import viz helper\n"
        "    exec(open.__doc__ and '' or '')\n"  # placeholder — viz defined earlier in cell
        "    print('inter :', pairs_to_pharaoh(cmp['inter']))\n"
        "    print('argmax:', pairs_to_pharaoh(cmp['argmax']))\n"
    ))
    # Separate viz cell so the imports are available
    cells.append(code(
        _viz_code() + "\n"
        "src_ex = ['The', 'boy', 'ate', 'the', 'apple', '.']\n"
        "tgt_ex = ['लड़के', 'ने', 'सेब', 'खाया', '.']\n"
        "cmp_results = {}\n"
        "for m in ['inter', 'argmax']:\n"
        "    try:\n"
        "        aw = _AwesomeWrapper(best.device, method=m)\n"
        "        aw.load()\n"
        "        cmp_results[f'Awesome [{m}]'] = aw.align(src_ex, tgt_ex)\n"
        "    except Exception:\n"
        "        pass\n"
        "if cmp_results:\n"
        "    side_by_side_alignments(src_ex, tgt_ex, cmp_results)\n"
    ))

    # ── Attention heatmap ─────────────────────────────────────────────────────
    cells.append(md(
        "## 9. Attention Heatmap Analysis\n\n"
        "Visualize raw word-level attention matrices layer-by-layer to understand\n"
        "where the model attends before the argmax extraction step.\n"
    ))
    cells.append(code(
        "import torch\n"
        "from transformers import AutoModel, AutoTokenizer\n"
        "\n"
        "\n"
        "def get_word_attention(model, tok, src_words, tgt_words, layer=8, device='cpu'):\n"
        "    \"\"\"Extract and aggregate word-level attention at a given layer.\"\"\"\n"
        "    unk = tok.unk_token or '[UNK]'\n"
        "    src_subs  = [tok.tokenize(w) or [unk] for w in src_words]\n"
        "    tgt_subs  = [tok.tokenize(w) or [unk] for w in tgt_words]\n"
        "    src_flat  = [s for ss in src_subs for s in ss]\n"
        "    tgt_flat  = [s for ss in tgt_subs for s in ss]\n"
        "    src_wid   = [i for i, ss in enumerate(src_subs) for _ in ss]\n"
        "    tgt_wid   = [i for i, ss in enumerate(tgt_subs) for _ in ss]\n"
        "    cls_id, sep_id = tok.cls_token_id, tok.sep_token_id\n"
        "    ids = [cls_id] + tok.convert_tokens_to_ids(src_flat) \\\n"
        "          + [sep_id] + tok.convert_tokens_to_ids(tgt_flat) + [sep_id]\n"
        "    ids_t = torch.tensor([ids], device=device)\n"
        "    with torch.no_grad():\n"
        "        out = model(ids_t, output_attentions=True)\n"
        "    attn  = out.attentions[layer].squeeze(0).mean(0).cpu().numpy()\n"
        "    ns, nt = len(src_flat), len(tgt_flat)\n"
        "    so, to = 1, 1 + ns + 1\n"
        "    attn_f = attn[so:so+ns, to:to+nt]\n"
        "    nw_s, nw_t = len(src_words), len(tgt_words)\n"
        "    W = np.zeros((nw_s, nw_t))\n"
        "    for si, sw in enumerate(src_wid[:ns]):\n"
        "        for ti, tw in enumerate(tgt_wid[:nt]):\n"
        "            if sw < nw_s and tw < nw_t:\n"
        "                W[sw, tw] += attn_f[si, ti]\n"
        "    return W\n"
        "\n"
        "\n"
        "if best.tier <= 2:  # AwesomeAligner loaded\n"
        "    _model = best.aligner._a._model\n"
        "    _tok   = best.aligner._a._tokenizer\n"
        "    _dev   = best.aligner._a._device\n"
        "    src_h  = ['The', 'boy', 'ate', 'the', 'apple', '.']\n"
        "    tgt_h  = ['लड़के', 'ने', 'सेब', 'खाया', '.']\n"
        "\n"
        "    # Single layer heatmap\n"
        "    W8 = get_word_attention(_model, _tok, src_h, tgt_h, layer=8, device=str(_dev))\n"
        "    fig, ax = plt.subplots(figsize=(7, 5))\n"
        "    im = ax.imshow(W8, cmap='YlOrRd', aspect='auto')\n"
        "    ax.set_xticks(range(len(tgt_h))); ax.set_xticklabels(tgt_h, rotation=45, ha='right')\n"
        "    ax.set_yticks(range(len(src_h))); ax.set_yticklabels(src_h)\n"
        "    plt.colorbar(im, label='Aggregated attention')\n"
        "    ax.set_title('Word-level Attention Heatmap (layer 8, avg heads)', fontsize=12)\n"
        "    plt.tight_layout(); plt.show()\n"
        "\n"
        "    # Layer-by-layer comparison (2×3 grid)\n"
        "    fig, axes = plt.subplots(2, 3, figsize=(15, 9))\n"
        "    for ax, layer in zip(axes.flat, [2, 4, 6, 8, 10, 11]):\n"
        "        W = get_word_attention(_model, _tok, src_h, tgt_h,\n"
        "                               layer=layer, device=str(_dev))\n"
        "        im2 = ax.imshow(W, cmap='Blues', aspect='auto')\n"
        "        ax.set_title(f'Layer {layer}', fontsize=11)\n"
        "        ax.set_xticks(range(len(tgt_h))); ax.set_xticklabels(tgt_h, rotation=45, fontsize=8)\n"
        "        ax.set_yticks(range(len(src_h))); ax.set_yticklabels(src_h, fontsize=8)\n"
        "    plt.suptitle('Attention across BERT layers (En→Hi)', fontsize=13)\n"
        "    plt.tight_layout(); plt.show()\n"
        "else:\n"
        "    print('Attention heatmap requires AwesomeAligner (tier 1 or 2).')\n"
        "    print(f'Current best: {best.name} (tier {best.tier}) — no mBERT internals.')\n"
    ))

    # ── Language pair experiment ───────────────────────────────────────────────
    cells.append(md(
        "## 10. Language Pair Generalization\n\n"
        "mBERT was pre-trained on 104 languages. awesome-align was fine-tuned on\n"
        "En-De/Fr/Ro/Zh. We test how well it generalizes to other pairs — particularly\n"
        "closely related Devanagari languages (Bho, Mag, Mai ↔ Hin) where the\n"
        "shared subword vocabulary is an advantage.\n"
    ))
    cells.append(code(
        "LANG_PAIRS = {\n"
        "    'En–Hi  (cross-family)': [\n"
        "        (['The', 'boy', 'ate', 'the', 'apple', '.'],\n"
        "         ['लड़के', 'ने', 'सेब', 'खाया', '.'],\n"
        "         {(0,0),(1,0),(2,3),(4,2),(5,4)},\n"
        "         {(0,0),(1,0),(2,3),(3,1),(4,2),(5,4)}),\n"
        "    ],\n"
        "    'En–Fr  (fine-tune domain)': [\n"
        "        (['The', 'cat', 'sat', 'on', 'the', 'mat', '.'],\n"
        "         ['Le', 'chat', \"s'est\", 'assis', 'sur', 'le', 'tapis', '.'],\n"
        "         {(0,0),(1,1),(2,3),(3,4),(6,6)},\n"
        "         {(0,0),(0,5),(1,1),(2,3),(3,4),(6,6)}),\n"
        "    ],\n"
        "    'En–De  (fine-tune domain)': [\n"
        "        (['The', 'house', 'is', 'beautiful', '.'],\n"
        "         ['Das', 'Haus', 'ist', 'schön', '.'],\n"
        "         {(0,0),(1,1),(2,2),(3,3),(4,4)},\n"
        "         {(0,0),(1,1),(2,2),(3,3),(4,4)}),\n"
        "    ],\n"
        "    'Bho–Hin (closely related)': [\n"
        "        (['ऊ', 'घरे', 'गइल', 'बा', '।'],\n"
        "         ['वह', 'घर', 'गया', 'है', '।'],\n"
        "         {(0,0),(1,1),(2,2),(3,3),(4,4)},\n"
        "         {(0,0),(1,1),(2,2),(3,3),(4,4)}),\n"
        "    ],\n"
        "    'Mai–Hin (closely related)': [\n"
        "        (['ओ', 'घर', 'गेलाह', 'अछि', '।'],\n"
        "         ['वे', 'घर', 'गए', 'हैं', '।'],\n"
        "         {(0,0),(1,1),(2,2),(3,3),(4,4)},\n"
        "         {(0,0),(1,1),(2,2),(3,3),(4,4)}),\n"
        "    ],\n"
        "}\n"
        "\n"
        "print(f\"{'Language Pair':<28} {'AER':>6} {'Prec':>6} {'Recall':>7} {'Links':>7}\")\n"
        "print('─' * 60)\n"
        "for lp, pairs_list in LANG_PAIRS.items():\n"
        "    aers, ps, rs, nl = [], [], [], []\n"
        "    for src, tgt, sure, poss in pairs_list:\n"
        "        pred = set(best.aligner.align(src, tgt))\n"
        "        aer, p, r = compute_aer(sure, poss, pred)\n"
        "        aers.append(aer); ps.append(p); rs.append(r); nl.append(len(pred))\n"
        "    print(f\"{lp:<28} {np.mean(aers):>6.4f} {np.mean(ps):>6.4f} \"\n"
        "          f\"{np.mean(rs):>7.4f} {np.mean(nl):>7.1f}\")\n"
    ))

    # ── Statistical baseline ──────────────────────────────────────────────────
    cells.append(md(
        "## 11. Statistical Baseline Comparison\n\n"
        "We compare all in-project statistical variants against the neural methods.\n"
        "All are trained on the tiny gold-standard corpus (5 pairs) — in real use\n"
        "you would train on 100k+ sentence pairs.\n\n"
        "For external tools (fast_align, eflomal):\n"
        "```bash\n"
        "# fast_align\n"
        "paste src.txt tgt.txt | sed 's/\\t/ ||| /' > combined.txt\n"
        "fast_align -i combined.txt -d -o -v > fwd.txt\n"
        "fast_align -i combined.txt -d -o -v -r > bwd.txt\n"
        "atools -i fwd.txt -j bwd.txt -c grow-diag-final-and > final.txt\n\n"
        "# eflomal (pip install eflomal)\n"
        "import eflomal; m = eflomal.Aligner()\n"
        "m.align(src_sentences, tgt_sentences, n_iterations=5)\n"
        "```\n"
    ))
    cells.append(code(
        "stat_results = []\n"
        "train_src = [g[0] for g in GOLD]\n"
        "train_tgt = [g[1] for g in GOLD]\n"
        "\n"
        "for cls, name in [\n"
        "    (StatisticalAligner, 'StatisticalAligner'),\n"
        "    (NeuralAligner,      'NeuralAligner (fallback)'),\n"
        "    (HybridAligner,      'HybridAligner (fallback)'),\n"
        "]:\n"
        "    m = cls({})\n"
        "    m.train(train_src, train_tgt)\n"
        "    r = evaluate_aligner(m.align, GOLD, name=name)\n"
        "    stat_results.append(r)\n"
        "\n"
        "print(f\"{'Method':<35} {'AER':>6} {'Prec':>6} {'Recall':>7} {'ms/pair':>9}\")\n"
        "print('─' * 65)\n"
        "for r in stat_results:\n"
        "    print(f\"{r['name']:<35} {r['aer']:>6.4f} {r['p']:>6.4f} \"\n"
        "          f\"{r['r']:>7.4f} {r['ms/pair']:>9.3f}\")\n"
        "\n"
        "print()\n"
        "print('Note: trained on 5 pairs — statistical methods need 100k+ pairs for')\n"
        "print('meaningful results. Neural methods need no in-domain training.')\n"
    ))

    # ── Speed benchmark ───────────────────────────────────────────────────────
    _bench_batch = GPU_PROFILES[setting]["batch_awesome"] if is_gpu else 8
    cells.append(md(
        "## 12. Speed Benchmark\n\n"
        f"Throughput (pairs/sec) for all available methods on batches of 32 pairs "
        f"(batch_size={_bench_batch} for AwesomeAligner).\n"
    ))
    cells.append(code(
        "speed_batch_src = [['The', 'boy', 'ate', 'an', 'apple', '.']] * 32\n"
        "speed_batch_tgt = [['लड़के', 'ने', 'एक', 'सेब', 'खाया', '.']] * 32\n"
        "\n"
        "speed_results = []\n"
        "\n"
        "# Neural methods\n"
        "for device in (['cuda', 'cpu'] if best.device == 'cuda' else ['cpu']):\n"
        "    for method in ['inter', 'argmax']:\n"
        "        try:\n"
        "            a = _AwesomeWrapper(device, method=method)\n"
        "            a.load()\n"
        "            t0 = time.time()\n"
        f"            _ = a.align_batch(speed_batch_src, speed_batch_tgt, batch_size={_bench_batch})\n"
        "            elapsed = time.time() - t0\n"
        "            speed_results.append({\n"
        "                'name': f'Awesome [{device.upper()}, {method}]',\n"
        "                'pairs/sec': 32 / elapsed\n"
        "            })\n"
        "        except Exception as e:\n"
        "            print(f'Speed: Awesome [{device}, {method}]: {e}')\n"
        "\n"
        "# SimAlign\n"
        "for sim_m in ['xlmr', 'bert']:\n"
        "    try:\n"
        "        sw = _SimAlignWrapper(sim_m, 'inter'); sw.load()\n"
        "        t0 = time.time()\n"
        "        _ = [sw.align(s, t) for s, t in zip(speed_batch_src[:8], speed_batch_tgt[:8])]\n"
        "        elapsed = time.time() - t0\n"
        "        speed_results.append({'name': f'SimAlign {sim_m}', 'pairs/sec': 8 / elapsed})\n"
        "    except Exception as e:\n"
        "        print(f'Speed: SimAlign {sim_m}: {e}')\n"
        "\n"
        "# Statistical\n"
        "stat_m = StatisticalAligner({})\n"
        "stat_m.train(speed_batch_src[:4], speed_batch_tgt[:4])\n"
        "t0 = time.time()\n"
        "_ = [stat_m.align(s, t) for s, t in zip(speed_batch_src, speed_batch_tgt)]\n"
        "elapsed = time.time() - t0\n"
        "speed_results.append({'name': 'StatisticalAligner', 'pairs/sec': 32 / elapsed})\n"
        "\n"
        "print(f\"{'Method':<40} {'pairs/sec':>12}\")\n"
        "print('─' * 55)\n"
        "for r in sorted(speed_results, key=lambda x: -x['pairs/sec']):\n"
        "    print(f\"{r['name']:<40} {r['pairs/sec']:>12.1f}\")\n"
    ))

    # ── Summary table ─────────────────────────────────────────────────────────
    cells.append(md("## 13. Reproducibility Summary Table"))
    cells.append(code(
        "all_results = benchmark_results + stat_results\n"
        "\n"
        "print('=' * 90)\n"
        "print('SUMMARY: All word-alignment methods benchmarked on 5-pair En-Hi gold standard')\n"
        "print('=' * 90)\n"
        "print(f\"{'Rank':<5} {'Method':<42} {'AER':>6} {'Prec':>6} {'Recall':>7} \"\n"
        "      f\"{'Links':>7} {'ms/pair':>9}\")\n"
        "print('─' * 85)\n"
        "for rank, r in enumerate(\n"
        "    sorted(all_results, key=lambda x: x['aer']), start=1\n"
        "):\n"
        "    marker = ' ◄' if r['name'] == best.name else ''\n"
        "    print(f\"{rank:<5} {r['name']:<42} {r['aer']:>6.4f} {r['p']:>6.4f} \"\n"
        "          f\"{r['r']:>7.4f} {r['links']:>7.1f} {r['ms/pair']:>9.1f}{marker}\")\n"
        "print()\n"
        "print(f'Best available on this machine: {best.name}  (marked ◄)')\n"
        "print('Note: AER on 5-pair toy set; production En-De AER ~0.14 for AwesomeAligner.')\n"
    ))

    cells.append(md(PAPERS))
    return cells


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

SETTINGS = ["colab_cpu", "colab_gpu", "desktop_cpu", "desktop_gpu", "desktop_gpu_gtx1070"]
LEVELS = {
    "learning":    make_learning,
    "development": make_development,
    "research":    make_research,
}

if __name__ == "__main__":
    for level, make_fn in LEVELS.items():
        for setting in SETTINGS:
            _counter[0] = 0
            cells = make_fn(setting)
            nb = notebook(cells, setting)
            out = BASE / level / f"{setting}.ipynb"
            save(nb, out)

    print("\nAll notebooks written:")
    for p in sorted(BASE.rglob("*.ipynb")):
        if not p.name.startswith("_"):
            kb = p.stat().st_size // 1024
            print(f"  {p.relative_to(BASE)}  ({kb} KB)")
