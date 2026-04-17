#!/usr/bin/env python3
"""
BilingualEmbeddings Project Setup Script

This script automates the setup process for the BilingualEmbeddings project,
including downloading models, data, and configuring the environment.

Usage:
    python setup_project.py --help
    python setup_project.py --all
    python setup_project.py --models --data --nltk

Features:
- Download pre-trained language ID models (FastText, GlotLID)
- Download NLTK data
- Download spaCy models
- Create necessary directories
- Verify installation
- Download sample datasets
"""

import argparse
import os
import re
import sys
import urllib.request
import zipfile
import tarfile
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import subprocess
import shutil


def resolve_base_dir() -> Path:
    """Resolve the shared external-artifact base directory."""
    return Path(os.environ.get("BASE_DIR", "~/nlp_resources")).expanduser()


def resolve_lowres_data_root() -> Path:
    """Resolve the canonical downloader-owned data root."""
    return Path(
        os.environ.get("BHAASHIK_LOWRES_DATA_ROOT", os.environ.get("BASE_DIR", "~/nlp_resources"))
    ).expanduser()


class ProjectSetup:
    """Main setup class for BilingualEmbeddings project."""

    def __init__(self, config_path: Optional[str] = None):
        """Initialize setup with optional config file."""
        self.project_root = Path(__file__).parent
        self.config_path = config_path or self.project_root / "config.example.yaml"
        self.base_dir = resolve_base_dir()
        self.lowres_data_root = resolve_lowres_data_root()
        self.models_dir = self.base_dir / "models" / "bilingual_embeddings"
        self.data_dir = self.project_root / "data"
        self.cache_dir = self.base_dir / "cache" / "bilingual_embeddings"

        # Create directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def print_status(self, message: str, status: str = "INFO"):
        """Print colored status message."""
        colors = {
            "INFO": "\033[94m",  # Blue
            "SUCCESS": "\033[92m",  # Green
            "WARNING": "\033[93m",  # Yellow
            "ERROR": "\033[91m",  # Red
            "RESET": "\033[0m"
        }
        color = colors.get(status, colors["INFO"])
        print(f"{color}[{status}]{colors['RESET']} {message}")

    def download_file(self, url: str, dest_path: Path, desc: str = ""):
        """Download file with progress bar."""
        try:
            from tqdm import tqdm
            import requests

            self.print_status(f"Downloading {desc or dest_path.name}...")
            response = requests.get(url, stream=True)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            block_size = 8192

            with open(dest_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, desc=desc) as pbar:
                    for chunk in response.iter_content(chunk_size=block_size):
                        f.write(chunk)
                        pbar.update(len(chunk))

            self.print_status(f"Downloaded {dest_path.name}", "SUCCESS")
            return True

        except ImportError:
            # Fallback without progress bar
            self.print_status(f"Downloading {desc or dest_path.name} (no progress bar)...")
            urllib.request.urlretrieve(url, dest_path)
            self.print_status(f"Downloaded {dest_path.name}", "SUCCESS")
            return True

        except Exception as e:
            self.print_status(f"Failed to download {dest_path.name}: {e}", "ERROR")
            return False

    def setup_fasttext_model(self):
        """Download FastText language identification model."""
        self.print_status("Setting up FastText language ID model...")

        fasttext_dir = self.base_dir / "models" / "fasttext"
        fasttext_dir.mkdir(exist_ok=True)
        model_path = fasttext_dir / "lid.176.bin"

        if model_path.exists():
            self.print_status("FastText model already exists", "SUCCESS")
            return True

        # FastText lid.176.bin model
        url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
        return self.download_file(url, model_path, "FastText LID model")

    def setup_glotlid_model(self):
        """Setup GlotLID model (auto-downloaded on first use)."""
        self.print_status("GlotLID models will be downloaded automatically on first use", "INFO")
        glotlid_cache = self.base_dir / "cache" / "glotlid"
        glotlid_cache.mkdir(parents=True, exist_ok=True)
        self.print_status(f"GlotLID cache directory: {glotlid_cache}", "SUCCESS")
        return True

    def setup_nltk_data(self):
        """Download required NLTK data."""
        self.print_status("Setting up NLTK data...")

        try:
            import nltk

            # Download required NLTK data
            packages = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']

            for package in packages:
                try:
                    nltk.data.find(f'tokenizers/{package}')
                    self.print_status(f"NLTK {package} already downloaded", "SUCCESS")
                except LookupError:
                    self.print_status(f"Downloading NLTK {package}...")
                    nltk.download(package, quiet=True)
                    self.print_status(f"Downloaded NLTK {package}", "SUCCESS")

            return True

        except ImportError:
            self.print_status("NLTK not installed. Skipping NLTK data setup.", "WARNING")
            return False

    def setup_spacy_models(self, languages: Optional[List[str]] = None):
        """Download spaCy models."""
        self.print_status("Setting up spaCy models...")

        if languages is None:
            languages = ['en_core_web_sm', 'xx_ent_wiki_sm']  # English and multilingual

        try:
            import spacy

            for model in languages:
                try:
                    spacy.load(model)
                    self.print_status(f"spaCy model {model} already installed", "SUCCESS")
                except OSError:
                    self.print_status(f"Downloading spaCy model {model}...")
                    subprocess.run([sys.executable, "-m", "spacy", "download", model],
                                   check=True)
                    self.print_status(f"Downloaded spaCy model {model}", "SUCCESS")

            return True

        except ImportError:
            self.print_status("spaCy not installed. Skipping spaCy model setup.", "WARNING")
            return False

    def setup_directories(self):
        """Create necessary project directories."""
        self.print_status("Creating project directories...")

        directories = [
            self.data_dir / "parallel",
            self.data_dir / "monolingual",
            self.data_dir / "comparable",
            self.data_dir / "dictionaries",
            self.project_root / "output",
            self.project_root / "models" / "embeddings",
            self.project_root / "models" / "langid",
            self.project_root / "logs",
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            self.print_status(f"Created {directory}", "SUCCESS")

        return True

    def download_sample_data(self):
        """Download sample datasets for testing."""
        self.print_status("Setting up sample data...")

        # Create sample parallel corpus
        sample_parallel = self.data_dir / "sample_parallel.tsv"
        if not sample_parallel.exists():
            sample_data = [
                "Hello world\tनमस्ते दुनिया",
                "Good morning\tसुप्रभात",
                "How are you\tआप कैसे हैं",
                "Thank you\tधन्यवाद",
                "Welcome\tस्वागत है"
            ]
            sample_parallel.write_text("\n".join(sample_data))
            self.print_status("Created sample parallel corpus", "SUCCESS")

        # Create sample config
        sample_config = self.project_root / "config.yaml"
        if not sample_config.exists() and self.config_path.exists():
            shutil.copy(self.config_path, sample_config)
            self.print_status("Created config.yaml from example", "SUCCESS")

        return True

    def verify_installation(self):
        """Verify that all required packages are installed."""
        self.print_status("Verifying installation...")

        required_packages = {
            'numpy': 'NumPy',
            'scipy': 'SciPy',
            'gensim': 'Gensim',
            'sklearn': 'scikit-learn',
            'matplotlib': 'Matplotlib',
            'yaml': 'PyYAML',
            'langid': 'langid',
        }

        optional_packages = {
            'transformers': 'Transformers',
            'torch': 'PyTorch',
            'nltk': 'NLTK',
            'glotlid': 'GlotLID',
            'sentence_transformers': 'sentence-transformers',
            'jpype': 'JPype',
            'django': 'Django',
        }

        all_good = True

        # Check required packages
        self.print_status("\nRequired packages:")
        for package, name in required_packages.items():
            try:
                __import__(package)
                self.print_status(f"  ✓ {name}", "SUCCESS")
            except ImportError:
                self.print_status(f"  ✗ {name} - NOT INSTALLED", "ERROR")
                all_good = False

        # Check optional packages
        self.print_status("\nOptional packages:")
        for package, name in optional_packages.items():
            try:
                __import__(package)
                self.print_status(f"  ✓ {name}", "SUCCESS")
            except ImportError:
                self.print_status(f"  - {name} - not installed (optional)", "INFO")

        # Check bilingual_embeddings package
        self.print_status("\nProject package:")
        try:
            import bilingual_embeddings
            self.print_status(f"  ✓ bilingual_embeddings (version {bilingual_embeddings.__version__ if hasattr(bilingual_embeddings, '__version__') else 'dev'})", "SUCCESS")
        except ImportError:
            self.print_status("  ✗ bilingual_embeddings - NOT INSTALLED", "ERROR")
            self.print_status("    Run: pip install -e .", "INFO")
            all_good = False

        return all_good

    # ------------------------------------------------------------------ #
    # Skip-reason categorisation                                           #
    # ------------------------------------------------------------------ #

    # Maps (pattern to match in skip reason) → (label, fix command or None)
    _SKIP_CATEGORIES: List[Tuple[str, str, Optional[str]]] = [
        # pattern (lowercase)          label                   fix command
        ("requires_gpu",               "GPU hardware",         None),
        ("gpu test",                   "GPU hardware",         None),
        ("requires_model",             "model download",       "python setup_project.py --models"),
        ("model not",                  "model download",       "python setup_project.py --models"),
        ("fasttext model",             "model download",       "python setup_project.py --models"),
        ("transformers",               "transformers/PyTorch", 'pip install -e ".[transformers]"'),
        ("pytorch >= 2",               "transformers/PyTorch", 'pip install -e ".[transformers]"'),
        ("pytorch",                    "transformers/PyTorch", 'pip install -e ".[transformers]"'),
        ("torch",                      "transformers/PyTorch", 'pip install -e ".[transformers]"'),
        ("glotlid",                    "GlotLID (langid)",     'pip install -e ".[langid]"'),
        ("lingua",                     "Lingua (langid)",      'pip install -e ".[langid]"'),
        ("sentence_transformers",      "sentence-transformers",'pip install -e ".[corpus-repair]"'),
        ("sentence-transformers",      "sentence-transformers",'pip install -e ".[corpus-repair]"'),
        ("labse",                      "LaBSE/sentence-transf",'pip install -e ".[corpus-repair]"'),
        ("slow",                       "slow test",            "pytest -m slow  # run explicitly"),
    ]

    def _categorise_skips(self, stdout: str) -> Dict[str, List[str]]:
        """Return {category_label: [fix_command_or_None]} from -rs pytest output."""
        # -rs with -q produces lines like:
        #   SKIPPED [N] tests/foo.py:42: reason text here
        # -rs with -v produces lines like:
        #   SKIPPED tests/foo.py::test_bar - reason text here
        reasons = re.findall(
            r"SKIPPED\s+(?:\[\d+\]\s+\S+:\d+:|\S+\s+-)\s+(.+)", stdout
        )

        cats: Dict[str, Optional[str]] = {}   # label → fix (first match wins per label)
        parametric = 0

        for reason in reasons:
            rl = reason.lower()
            matched = False
            for pattern, label, fix in self._SKIP_CATEGORIES:
                if pattern in rl:
                    cats[label] = fix
                    matched = True
                    break
            if not matched:
                parametric += 1

        if parametric:
            cats[f"{parametric} parametric/intentional skip(s)"] = None

        return cats

    def run_tests(self, mode: str = "smoke") -> bool:
        """Run tests to verify the installation.

        Parameters
        ----------
        mode : 'smoke' (default) or 'full'
            smoke — excludes tests marked slow, requires_model, requires_gpu.
                    Completes quickly on a bare install with no model downloads.
            full  — runs the entire suite; skips are expected for missing
                    optional libraries or unavailable hardware.
        """
        if mode == "smoke":
            self.print_status(
                "Running smoke tests (skipping slow / requires_model / requires_gpu)...", "INFO"
            )
            marker_flags = ["-m", "not slow and not requires_model and not requires_gpu"]
        else:
            self.print_status(
                "Running full test suite (skips expected for missing optionals)...", "INFO"
            )
            marker_flags = []

        cmd = [
            sys.executable, "-m", "pytest", "tests/",
            "--no-cov",        # skip coverage instrumentation (faster)
            "--tb=short",      # concise tracebacks
            "-rs",             # show skip reasons in summary
            "-q",              # quiet progress bar
        ] + marker_flags

        try:
            result = subprocess.run(
                cmd, cwd=self.project_root, capture_output=True, text=True
            )
        except FileNotFoundError:
            self.print_status(
                "pytest not found — install dev dependencies with:  "
                'pip install -e ".[dev]"',
                "ERROR",
            )
            return False

        # Stream captured output so the user sees it
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)

        # --- categorised skip/failure summary ---
        passed = failed = skipped = 0
        m = re.search(
            r"(\d+) failed.*?(\d+) passed.*?(\d+) skipped|"
            r"(\d+) passed.*?(\d+) skipped|"
            r"(\d+) passed",
            result.stdout,
        )
        if m:
            g = m.groups()
            if g[0] is not None:   # failed / passed / skipped
                failed, passed, skipped = int(g[0]), int(g[1]), int(g[2])
            elif g[3] is not None: # passed / skipped
                passed, skipped = int(g[3]), int(g[4])
            else:
                passed = int(g[5])

        print()
        if failed == 0:
            self.print_status(
                f"Tests OK — {passed} passed, {skipped} skipped, {failed} failed.", "SUCCESS"
            )
        else:
            self.print_status(
                f"Tests FAILED — {passed} passed, {skipped} skipped, {failed} FAILED.", "ERROR"
            )
            self.print_status(
                "Check the tracebacks above for details.", "ERROR"
            )

        if skipped:
            cats = self._categorise_skips(result.stdout)
            if cats:
                print()
                self.print_status("Skip summary (run the suggested commands to reduce skips):", "INFO")
                for label, fix in cats.items():
                    if fix:
                        print(f"  {label:35s}  →  {fix}")
                    else:
                        print(f"  {label}")

        return result.returncode == 0

    def print_summary(self):
        """Print setup summary and next steps."""
        print("\n" + "=" * 70)
        self.print_status("Setup Summary", "SUCCESS")
        print("=" * 70)

        print("\nProject directories:")
        print(f"  • Project root: {self.project_root}")
        print(f"  • Shared base directory: {self.base_dir}")
        print(f"  • Canonical lowres-data root: {self.lowres_data_root}")
        print(f"  • Data directory: {self.data_dir}")
        print(f"  • External models directory: {self.models_dir}")
        print(f"  • External cache directory: {self.cache_dir}")
        print(f"  • Project output models: {self.project_root / 'models'}")

        print("\nNext steps:")
        print("  1. Activate your conda environment:")
        print("     conda activate BilingualEmbeddings")
        print("\n  2. Run an example:")
        print("     python examples/basic_usage.py")
        print("\n  3. Train embeddings with your data:")
        print("     python -m bilingual_embeddings.core.pipeline --config config.yaml")
        print("\n  4. Read the documentation:")
        print("     • README.md - Main documentation")
        print("     • QUICKSTART.md - Quick start guide")
        print("     • CLAUDE.md - Development guide")

        print("\n" + "=" * 70)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Setup BilingualEmbeddings project with all required components",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Setup everything (includes smoke tests at the end)
  python setup_project.py --all

  # Setup specific components
  python setup_project.py --models --nltk --data

  # Just verify installation
  python setup_project.py --verify

  # Run smoke tests only (fast, no model downloads or GPU needed)
  python setup_project.py --test

  # Run full test suite (expects skips for missing optional libraries)
  python setup_project.py --test-full
        """
    )

    parser.add_argument('--all', action='store_true',
                        help='Setup all components')
    parser.add_argument('--models', action='store_true',
                        help='Download language ID models (FastText, GlotLID)')
    parser.add_argument('--nltk', action='store_true',
                        help='Download NLTK data')
    parser.add_argument('--spacy', action='store_true',
                        help='Download spaCy models')
    parser.add_argument('--spacy-models', nargs='+',
                        help='Specific spaCy models to download (e.g., en_core_web_sm)')
    parser.add_argument('--data', action='store_true',
                        help='Setup sample data and directories')
    parser.add_argument('--verify', action='store_true',
                        help='Verify installation')
    parser.add_argument('--test', action='store_true',
                        help='Run smoke tests (fast; no model downloads or GPU required)')
    parser.add_argument('--test-full', action='store_true',
                        help='Run full test suite (expects some skips for missing optionals)')
    parser.add_argument('--config', type=str,
                        help='Path to config file (default: config.example.yaml)')

    args = parser.parse_args()

    # If no arguments, show help
    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(0)

    # Initialize setup
    setup = ProjectSetup(config_path=args.config)

    setup.print_status("BilingualEmbeddings Project Setup", "INFO")
    print("=" * 70)

    # Run requested setup steps
    success = True

    if args.all or args.data:
        success &= setup.setup_directories()
        success &= setup.download_sample_data()

    if args.all or args.models:
        success &= setup.setup_fasttext_model()
        success &= setup.setup_glotlid_model()

    if args.all or args.nltk:
        success &= setup.setup_nltk_data()

    if args.all or args.spacy:
        success &= setup.setup_spacy_models(args.spacy_models)

    if args.all or args.verify:
        success &= setup.verify_installation()

    # --all always runs the smoke suite; --test also runs smoke; --test-full runs everything
    if args.all or args.test:
        success &= setup.run_tests(mode="smoke")
    elif args.test_full:
        success &= setup.run_tests(mode="full")

    # Print summary
    setup.print_summary()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
