# Contributing to BilingualEmbeddings

Thank you for your interest in contributing to BilingualEmbeddings! This document provides guidelines for contributing to the project.

## Development Setup

1. Fork and clone the repository:
```bash
git clone https://github.com/your-username/BilingualEmbeddings.git
cd BilingualEmbeddings
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install development dependencies:
```bash
pip install -r requirements.txt
pip install -e .
```

4. Run tests to ensure everything works:
```bash
python -m unittest discover tests
```

## How to Contribute

### Reporting Bugs

If you find a bug, please open an issue with:
- A clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Your environment (OS, Python version, etc.)
- Relevant code snippets or error messages

### Suggesting Features

Feature suggestions are welcome! Please open an issue describing:
- The proposed feature
- Use cases and benefits
- Implementation ideas (if any)

### Pull Requests

1. **Create a branch** for your changes:
```bash
git checkout -b feature/your-feature-name
```

2. **Make your changes** following the coding standards below

3. **Add tests** for new functionality

4. **Update documentation** if needed

5. **Run tests** to ensure nothing breaks:
```bash
python -m unittest discover tests
```

6. **Commit your changes** with clear messages:
```bash
git commit -m "Add feature: description"
```

7. **Push to your fork** and create a pull request

## Coding Standards

### Python Style

- Follow PEP 8 style guide
- Use meaningful variable and function names
- Add docstrings to all classes and functions
- Keep functions focused and modular

### Documentation

- Update README.md if adding major features
- Add docstrings in Google style:

```python
def function_name(param1, param2):
    """
    Brief description.
    
    Longer description if needed.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
        
    Raises:
        ErrorType: Description of when error is raised
    """
    pass
```

### Testing

- Write unit tests for new functionality
- Aim for high test coverage
- Tests should be independent and reproducible
- Use descriptive test names

Example:
```python
def test_train_embeddings_from_parallel_corpus(self):
    """Test that embeddings can be trained from parallel corpus."""
    # Setup
    embedding = BilingualEmbedding("en", "es")
    sentences = [("hello", "hola"), ("world", "mundo")]
    
    # Execute
    embedding.train_from_parallel_corpus(sentences, epochs=5)
    
    # Assert
    self.assertIsNotNone(embedding.source_embeddings)
    self.assertGreater(len(embedding.source_embeddings), 0)
```

### Commit Messages

- Use present tense ("Add feature" not "Added feature")
- Start with a verb ("Fix bug", "Add test", "Update docs")
- Keep first line under 72 characters
- Add detailed description if needed

Good examples:
```
Add support for FastText embeddings
Fix alignment bug with empty sentences
Update documentation for WordNet creation
```

## Project Structure

```
BilingualEmbeddings/
├── src/bilingual_embeddings/  # Main package code
├── tests/                     # Unit tests
├── examples/                  # Usage examples
├── docs/                      # Documentation
├── data/                      # Sample data
└── setup.py                   # Package configuration
```

## Adding New Features

When adding new features:

1. **Plan the API** - Design clean, intuitive interfaces
2. **Implement incrementally** - Start with core functionality
3. **Add tests** - Test as you go
4. **Document** - Add docstrings and update guides
5. **Add examples** - Show how to use the feature

## Code Review Process

1. Maintainers review pull requests
2. Feedback may be provided for improvements
3. Once approved, changes are merged
4. Contributors are credited in release notes

## Questions?

Feel free to open an issue for any questions about contributing!

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.
