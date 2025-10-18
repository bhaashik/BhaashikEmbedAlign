# Contributing Guide

Thank you for your interest in contributing to BilingualEmbeddings! This document provides guidelines for contributing to the project.

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers and help them get started
- Focus on constructive feedback
- Report unacceptable behavior to project maintainers

## Getting Started

### Setting Up Development Environment

1. **Fork and Clone the Repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/BilingualEmbeddings.git
   cd BilingualEmbeddings
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Run Tests to Verify Setup**
   ```bash
   pytest
   ```

## Development Workflow

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Changes

- Write clean, readable code
- Follow existing code style
- Add docstrings to all functions and classes
- Include type hints

### 3. Add Tests

- Write unit tests for new functionality
- Ensure existing tests still pass
- Aim for high test coverage

### 4. Update Documentation

- Update relevant documentation files
- Add docstrings with examples
- Update CHANGELOG.md

### 5. Run Quality Checks

```bash
# Format code
black bilingual_embeddings/

# Check style
flake8 bilingual_embeddings/

# Type checking
mypy bilingual_embeddings/

# Run tests
pytest --cov=bilingual_embeddings
```

### 6. Commit Changes

```bash
git add .
git commit -m "feat: add new feature" 
# or
git commit -m "fix: resolve bug"
```

Use conventional commit messages:
- `feat:` for new features
- `fix:` for bug fixes
- `docs:` for documentation
- `test:` for tests
- `refactor:` for refactoring
- `style:` for formatting
- `chore:` for maintenance

### 7. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a pull request on GitHub.

## Code Style Guidelines

### Python Style

- Follow PEP 8
- Use Black for formatting (line length: 88)
- Use meaningful variable names
- Keep functions focused and small

### Example

```python
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class MyClass:
    """
    Brief description of the class.
    
    Detailed description if needed, explaining purpose,
    use cases, and important notes.
    
    Attributes:
        attr1 (type): Description of attr1
        attr2 (type): Description of attr2
    """
    
    def __init__(self, param1: str, param2: int = 10):
        """
        Initialize MyClass.
        
        Args:
            param1: Description of param1
            param2: Description of param2 (default: 10)
        """
        self.attr1 = param1
        self.attr2 = param2
        logger.info(f"Initialized MyClass with {param1}")
    
    def my_method(self, input_data: List[str]) -> Optional[str]:
        """
        Brief description of what the method does.
        
        Args:
            input_data: Description of input_data
        
        Returns:
            Description of return value
        
        Raises:
            ValueError: When input is invalid
        """
        if not input_data:
            raise ValueError("Input data cannot be empty")
        
        # Implementation
        result = process_data(input_data)
        return result
```

### Documentation Style

- Use Google-style docstrings
- Include type hints in function signatures
- Provide examples in docstrings when helpful
- Keep documentation up to date with code

## Testing Guidelines

### Writing Tests

```python
import pytest
from bilingual_embeddings import BilingualEmbedding


class TestBilingualEmbedding:
    """Test suite for BilingualEmbedding class."""
    
    def test_initialization(self):
        """Test proper initialization of BilingualEmbedding."""
        embedding = BilingualEmbedding('en', 'hi', embedding_dim=100)
        assert embedding.source_lang == 'en'
        assert embedding.target_lang == 'hi'
        assert embedding.embedding_dim == 100
    
    def test_invalid_dimension(self):
        """Test that invalid dimensions raise errors."""
        with pytest.raises(ValueError):
            embedding = BilingualEmbedding('en', 'hi', embedding_dim=-10)
```

### Test Coverage

- Aim for >80% code coverage
- Test edge cases and error conditions
- Test both success and failure paths

## Pull Request Guidelines

### Before Submitting

- [ ] Tests pass locally
- [ ] Code is formatted with Black
- [ ] No linting errors
- [ ] Documentation is updated
- [ ] CHANGELOG.md is updated

### PR Description

Include:
- What changes were made
- Why the changes were necessary
- How to test the changes
- Any breaking changes
- Related issue numbers

### Review Process

- Maintainers will review your PR
- Address any feedback promptly
- Once approved, your PR will be merged

## Types of Contributions

### Bug Reports

- Use the bug report template
- Include minimal reproducible example
- Specify your environment (OS, Python version, etc.)

### Feature Requests

- Use the feature request template
- Explain the use case clearly
- Discuss the proposed API

### Documentation

- Fix typos and improve clarity
- Add examples
- Improve API documentation

### Code Contributions

- New features
- Bug fixes
- Performance improvements
- Refactoring

## Project Structure

```
BilingualEmbeddings/
├── bilingual_embeddings/    # Main package code
├── tests/                   # Test files
├── docs/                    # Documentation
├── examples/                # Example scripts
├── setup.py                 # Package setup
└── requirements.txt         # Dependencies
```

## Resources

- [PEP 8 Style Guide](https://www.python.org/dev/peps/pep-0008/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [Pytest Documentation](https://docs.pytest.org/)
- [Type Hints (PEP 484)](https://www.python.org/dev/peps/pep-0484/)

## Questions?

- Open an issue for questions
- Check existing documentation
- Ask in pull request comments

## License

By contributing, you agree that your contributions will be licensed under the same license as the project (Apache License 2.0).

Thank you for contributing! 🎉
