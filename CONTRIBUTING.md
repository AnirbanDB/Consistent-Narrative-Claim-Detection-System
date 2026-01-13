# Contributing Guidelines

Thank you for your interest in contributing to the Character Backstory Verification System. This document provides guidelines for contributing to the project.

## Development Setup

### 1. Fork and Clone

```bash
git clone https://github.com/yourusername/KDSH.git
cd KDSH
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

### 3. Install Development Dependencies

```bash
pip install -r requirements.txt
pip install -e .  # Install in editable mode
```

### 4. Install Pre-commit Hooks

```bash
pip install pre-commit
pre-commit install
```

## Code Standards

### Python Style Guide

- Follow PEP 8 style guidelines
- Use Black for code formatting (line length: 100)
- Use type hints for function signatures
- Write docstrings for all public functions and classes

### Docstring Format

```python
def function_name(param1: str, param2: int) -> bool:
    """Brief description of function.
    
    Longer description if needed, explaining what the function does,
    any important side effects, and edge cases.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        
    Returns:
        Description of return value
        
    Raises:
        ValueError: When parameter validation fails
        
    Example:
        >>> result = function_name("test", 42)
        >>> print(result)
        True
    """
    pass
```

### Code Organization

- Keep functions focused and single-purpose
- Limit function length to approximately 50 lines
- Use meaningful variable names (avoid single letters except in loops)
- Extract magic numbers to named constants
- Keep classes cohesive with clear responsibilities

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_retrieval.py

# Run specific test
pytest tests/test_retrieval.py::test_bm25_search
```

### Writing Tests

- Place tests in the `tests/` directory
- Mirror the source structure (e.g., `src/retrieval/sparse_retrieval.py` → `tests/test_retrieval.py`)
- Use descriptive test names: `test_<function>_<scenario>_<expected_result>`
- Test edge cases and error conditions
- Use fixtures for common test data

Example test structure:

```python
import pytest
from src.retrieval import BM25Retriever

@pytest.fixture
def sample_chunks():
    return [
        {"text": "Edmond Dantes was a sailor.", "book": "monte_cristo"},
        {"text": "He was imprisoned for 14 years.", "book": "monte_cristo"}
    ]

def test_bm25_search_returns_relevant_chunks(sample_chunks):
    retriever = BM25Retriever(chunks=sample_chunks)
    results = retriever.search("Edmond sailor", top_k=1)
    assert len(results) == 1
    assert "sailor" in results[0]["text"]
```

## Pull Request Process

### Before Submitting

1. Ensure all tests pass: `pytest`
2. Run code formatter: `black src/ tests/`
3. Run linter: `flake8 src/ tests/`
4. Run type checker: `mypy src/`
5. Update documentation if needed
6. Add entry to CHANGELOG.md

### PR Guidelines

- Create a feature branch: `git checkout -b feature/your-feature-name`
- Write clear, concise commit messages
- Keep PRs focused on a single feature or fix
- Include tests for new functionality
- Update README.md if adding new features
- Request review from maintainers

### Commit Message Format

```
<type>(<scope>): <subject>

<body>

<footer>
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, no logic change)
- `refactor`: Code refactoring
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

Example:
```
feat(retrieval): add character name boosting to BM25 retriever

Implement character mention detection and score boosting for BM25
retrieval. Chunks mentioning the target character receive 1.5x
score multiplier, improving precision on character-specific queries.

Closes #42
```

## Project Structure Guidelines

### Adding New Components

When adding new modules:

1. Place in appropriate directory (`src/preprocessing/`, `src/retrieval/`, etc.)
2. Add `__init__.py` imports to expose public API
3. Add corresponding tests in `tests/`
4. Document in README.md if user-facing
5. Update `config/config.yaml` if adding configuration options

### Configuration Changes

- Add new parameters to `config/config.yaml`
- Document parameter purpose and valid values
- Provide sensible defaults
- Update README.md configuration section

## Documentation

### Code Documentation

- Write docstrings for all public functions, classes, and methods
- Include usage examples in docstrings for complex functions
- Document expected input/output formats
- Explain non-obvious implementation decisions

### README Updates

When adding features, update README.md:

- Add to "Key Technical Components" if significant
- Update "Usage" section with examples
- Add to "Configuration" if introducing new parameters
- Update performance metrics if applicable

## Performance Considerations

- Profile code before optimizing
- Use vectorized operations (NumPy/Pandas) where possible
- Implement batch processing for API calls and model inference
- Cache expensive computations
- Document performance implications of configuration changes

## Debugging Guidelines

### Logging

Use the configured logger instead of print statements:

```python
from src.utils.logger import get_logger

logger = get_logger()

logger.debug("Detailed debugging information")
logger.info("General information")
logger.warning("Warning message")
logger.error("Error occurred", exc_info=True)
```

### Debug Tools

- Use `scripts/test_single_query.py` for interactive testing
- Enable DEBUG logging in `config.yaml`
- Use Python debugger: `python -m pdb script.py`
- Use IPython for REPL debugging: `from IPython import embed; embed()`

## Common Tasks

### Adding a New Retrieval Method

1. Create new file in `src/retrieval/`
2. Implement base interface (similar to `BM25Retriever`)
3. Add tests in `tests/test_retrieval.py`
4. Integrate into `HybridRetriever` if combining with existing methods
5. Add configuration parameters to `config.yaml`
6. Document in README.md

### Adding a New NLI Model

1. Update `src/verification/nli_verifier.py`
2. Add model name to `config.yaml`
3. Test with various claim types
4. Benchmark against existing models
5. Document performance trade-offs

### Improving Preprocessing

1. Modify relevant module in `src/preprocessing/`
2. Ensure backward compatibility or update dependent code
3. Regenerate test data if chunk format changes
4. Update preprocessing documentation

## Review Checklist

Before requesting review, ensure:

- [ ] Code follows project style guidelines
- [ ] All tests pass
- [ ] New tests added for new functionality
- [ ] Documentation updated
- [ ] No debugging code left in (print statements, breakpoints)
- [ ] Type hints added to function signatures
- [ ] Docstrings added to public functions
- [ ] Configuration changes documented
- [ ] Performance impact considered
- [ ] Backward compatibility maintained or migration path provided

## Questions or Issues?

- Open an issue for bugs or feature requests
- Use discussions for questions and ideas
- Tag maintainers in PRs for review

## License

By contributing, you agree that your contributions will be licensed under the same license as the project.
