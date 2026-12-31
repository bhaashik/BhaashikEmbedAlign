# Contributing to BilingualEmbeddings

Thank you for your interest in contributing!

## Development Setup

```bash
git clone --branch refactor/corpus-alignment --single-branch https://github.com/bhaashik/BhaashikEmbedAlign.git BilingualEmbeddings
cd BilingualEmbeddings

# Option A: Conda (recommended — matches the project's pinned Python 3.10)
conda env create -f environment.yml
conda activate BilingualEmbeddings

# Option B: pip + venv
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -e ".[dev]"
```

The conda environment installs the package in editable mode automatically. With pip, `.[dev]` installs pytest, black, flake8, mypy, and coverage alongside the core package.

## Running Tests

```bash
# Full suite (fast, no GPU or model-download tests)
pytest

# Skip slow/GPU/model tests for a quick check
pytest -m "not slow and not requires_model and not requires_gpu"

# With coverage
pytest --cov=bilingual_embeddings --cov-report=html

# Specific file
pytest tests/test_config.py -v
```

Active test markers: `slow`, `requires_model`, `requires_gpu`, `integration`, `unit`.

## Code Style

Line length is 100 characters (configured in `pyproject.toml`).

```bash
black biembed/ bilingual_embeddings/   # format
flake8 biembed/ bilingual_embeddings/  # lint
mypy biembed/ bilingual_embeddings/    # type check
```

## Adding New Code

- New code goes in `bilingual_embeddings/`; all four import aliases (`biembed`, `bhaashik.embeddings`, `bilingual_embeddings`, `bi_embed`) pick it up automatically via `__path__` redirect.
- Use `biembed` as the import alias in examples and docstrings.
- Add entry points to `pyproject.toml [project.scripts]` for any new CLI module.
- The `prog=` in `_build_parser()` of each CLI module must match the installed `biembed-*` name.
- All new modules should be exported from the relevant `__init__.py`.

## Pull Request Process

1. Fork and create a feature branch: `git checkout -b feature/your-feature`
2. Add code in `bilingual_embeddings/`
3. Add tests in `tests/`
4. Ensure `pytest` passes with no new failures
5. Format with `black`
6. Open a pull request

## Reporting Issues

Include: Python version, package version (`python -c "import biembed; print(biembed.__version__)"`), minimal reproducible example, and full stack trace.

## Questions

Open an issue at https://github.com/bhaashik/BhaashikEmbedAlign/issues.
