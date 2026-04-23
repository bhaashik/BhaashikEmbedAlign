# Create a more detailed Markdown document

content = """# Advanced Internal Python Package Management Workflow (Ubuntu 24.04)

## Purpose

This document provides a **comprehensive, production-grade workflow** for managing multiple interdependent Python projects under active development, with:

- Internal versioning discipline
- Cross-project dependency validation
- Multi-system distribution
- Clean migration path to PyPI

---

# 1. Architecture Overview

## Recommended Hybrid Model

| Stage | Tool |
|------|------|
| Active development | Editable installs |
| Local integration | Wheelhouse |
| Multi-system distribution | GitHub Releases |
| Scalable dependency resolution | devpi |

---

# 2. Project Structure Standard

Each project:


project-name/
├── pyproject.toml
├── README.md
├── src/
│ └── package_name/
├── tests/
└── .github/workflows/


---

# 3. pyproject.toml (Production-ready template)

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
4. Editable Install Workflow

Used when co-developing:

pip install -e .

Pros:

Instant updates
Cons:
Not reproducible
5. Wheelhouse Workflow
Create repository
mkdir -p ~/package-repo/wheelhouse
Build and publish
python -m build
cp dist/*.whl ~/package-repo/wheelhouse/
Install
pip install --find-links ~/package-repo/wheelhouse package==version
6. devpi Full Setup
Install
python3 -m venv ~/venvs/devpi
source ~/venvs/devpi/bin/activate
pip install devpi-server devpi-client
Initialize
mkdir -p ~/devpi-data
devpi-server --init --serverdir ~/devpi-data
Run
devpi-server --serverdir ~/devpi-data --host 0.0.0.0 --port 3141
Configure
devpi use http://localhost:3141
devpi user -c user password=pass
devpi login user --password=pass
devpi index -c dev bases=root/pypi
devpi use user/dev
Upload
python -m build
devpi upload
Install
pip install --index-url http://localhost:3141/user/dev/+simple package==version
7. GitHub Releases Workflow
Manual
git tag v0.1.0
git push origin v0.1.0
python -m build

Upload artifacts to release page.

Install from URL
pip install "package @ https://github.com/org/repo/releases/download/v0.1.0/package-0.1.0.whl"
8. GitHub Actions CI/CD
.github/workflows/release.yml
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
9. Two-Project Example
Project A: nlp-core
version = "0.1.0"
Project B: parser-app
dependencies = [
  "nlp-core==0.1.0"
]
Install test
pip install --find-links ~/package-repo/wheelhouse nlp-core==0.1.0
pip install parser-app
10. Clean Environment Testing
python -m venv test-env
source test-env/bin/activate
pip install --find-links wheelhouse nlp-core==0.1.0 parser-app==0.1.0
pytest
11. Compatibility Tracking
COMPATIBILITY_MATRIX.md
Core	Parser	Status
0.1.0	0.1.0	OK
0.1.1	0.1.0	FAIL
12. Packaging Issues Log

Track:

missing dependencies
incorrect imports
wheel vs editable mismatch
version conflicts
13. Common Pitfalls
Works in editable, fails in wheel
Missing package data
Wrong dependency bounds
Implicit local imports
OS-specific paths
14. PyPI Migration Path
Build artifacts
Upload to TestPyPI
Install from TestPyPI
Validate dependencies
Release to PyPI
15. Best Practices
Always test from built wheel
Never rely only on editable installs
Keep strict versioning
Document all failures
Use clean environments
16. Final Recommendation

Use all four layers:

Editable → Development
Wheelhouse → Local testing
GitHub Releases → Distribution
devpi → Scaling
