# Contributing to BilingualEmbeddings

Thank you for your interest in contributing to BilingualEmbeddings!

## Development Setup

1. Clone the repository:
```bash
git clone https://github.com/bhaashik/BilingualEmbeddings.git
cd BilingualEmbeddings
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install development dependencies:
```bash
pip install -r requirements-dev.txt
pip install -e .
```

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=bilingual_embeddings

# Run specific test file
pytest tests/test_config.py
```

## Code Style

We use Black for code formatting and Flake8 for linting:

```bash
# Format code
black bilingual_embeddings/

# Check linting
flake8 bilingual_embeddings/

# Type checking
mypy bilingual_embeddings/
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Format your code with Black
7. Commit your changes: `git commit -m "Add feature X"`
8. Push to your fork: `git push origin feature/your-feature-name`
9. Open a Pull Request

## Adding New Features

When adding new features:

1. Update relevant documentation
2. Add tests
3. Update examples if applicable
4. Follow existing code structure and patterns

## Reporting Issues

When reporting issues, please include:

- Python version
- Package versions
- Minimal reproducible example
- Error messages and stack traces
- Expected vs actual behavior

## Questions?

Feel free to open an issue for questions or discussions.
