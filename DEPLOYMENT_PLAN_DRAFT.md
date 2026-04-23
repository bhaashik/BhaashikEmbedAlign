# Advanced Internal Python Package Management Workflow (Ubuntu 24.04)

## Purpose

This document provides a **comprehensive, production-grade workflow** for managing multiple
interdependent Python projects under active development, with:

- Internal versioning discipline
- Cross-project dependency validation
- Multi-system distribution
- Clean migration path to PyPI

---

## 1. Architecture Overview

### Recommended Hybrid Model

| Stage | Tool |
|-------|------|
| Active development | Editable installs |
| Local integration | Wheelhouse |
| Multi-system distribution | GitHub Releases |
| Scalable dependency resolution | devpi |

---

## 2. Project Structure Standard

Each project:

```
project-name/
├── pyproject.toml
├── README.md
├── src/
│   └── package_name/
├── tests/
└── .github/workflows/
```

---

## 3. `pyproject.toml` (Production-ready template)

```toml
[build-system]
requires = ["setuptools>=69", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "nlp-core"
version = "0.1.0"
description = "Core NLP utilities"
readme = "README.md"
requires-python = ">=3.11"
dependencies = []

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]
```

---

## 4. Editable Install Workflow

Used when co-developing:

```bash
pip install -e .
```

**Pros:** Instant updates on code changes  
**Cons:** Not reproducible across machines

---

## 5. Wheelhouse Workflow

### Create repository

```bash
mkdir -p ~/package-repo/wheelhouse
```

### Build and publish

```bash
python -m build
cp dist/*.whl ~/package-repo/wheelhouse/
```

### Install

```bash
pip install --find-links ~/package-repo/wheelhouse package==version
```

---

## 6. devpi Full Setup

### Install

```bash
python3 -m venv ~/venvs/devpi
source ~/venvs/devpi/bin/activate
pip install devpi-server devpi-client
```

### Initialize

```bash
mkdir -p ~/devpi-data
devpi-server --init --serverdir ~/devpi-data
```

### Run

```bash
devpi-server --serverdir ~/devpi-data --host 0.0.0.0 --port 3141
```

### Configure

```bash
devpi use http://localhost:3141
devpi user -c user password=pass
devpi login user --password=pass
devpi index -c dev bases=root/pypi
devpi use user/dev
```

### Upload

```bash
python -m build
devpi upload
```

### Install from devpi

```bash
pip install --index-url http://localhost:3141/user/dev/+simple/ package==version
```

---

## 7. GitHub Releases Workflow

### Manual release

```bash
git tag v0.1.0
git push origin v0.1.0
python -m build
```

Then upload `dist/*` artifacts to the GitHub release page.

### Install from release URL

```bash
pip install "package @ https://github.com/org/repo/releases/download/v0.1.0/package-0.1.0.whl"
```

---

## 8. GitHub Actions CI/CD

`.github/workflows/release.yml`

```yaml
name: Release

on:
  push:
    tags:
      - "v*"

jobs:
  build:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - run: |
          pip install build pytest
          pytest
          python -m build

      - uses: softprops/action-gh-release@v2
        with:
          files: dist/*
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
```

---

## 9. Two-Project Example

**Project A:** `nlp-core` at `version = "0.1.0"`

**Project B:** `parser-app` with:

```toml
dependencies = [
  "nlp-core==0.1.0"
]
```

### Install test

```bash
pip install --find-links ~/package-repo/wheelhouse nlp-core==0.1.0
pip install parser-app
```

---

## 10. Clean Environment Testing

```bash
python -m venv test-env
source test-env/bin/activate
pip install --find-links wheelhouse nlp-core==0.1.0 parser-app==0.1.0
pytest
```

---

## 11. Compatibility Tracking

`COMPATIBILITY_MATRIX.md`

| Core  | Parser | Status |
|-------|--------|--------|
| 0.1.0 | 0.1.0  | OK     |
| 0.1.1 | 0.1.0  | FAIL   |

---

## 12. Packaging Issues Log

Track:

- Missing dependencies
- Incorrect imports
- Wheel vs editable mismatch
- Version conflicts

---

## 13. Common Pitfalls

- Works in editable, fails in wheel
- Missing package data
- Wrong dependency bounds
- Implicit local imports
- OS-specific paths

---

## 14. PyPI Migration Path

1. Build artifacts
2. Upload to TestPyPI
3. Install from TestPyPI
4. Validate dependencies
5. Release to PyPI

---

## 15. Best Practices

- Always test from built wheel
- Never rely only on editable installs
- Keep strict versioning
- Document all failures
- Use clean environments

---

## 16. Final Recommendation

Use all four layers:

| Layer | Purpose |
|-------|---------|
| Editable install | Active development |
| Wheelhouse | Local integration testing |
| GitHub Releases | Multi-system distribution |
| devpi | Scalable dependency resolution |
