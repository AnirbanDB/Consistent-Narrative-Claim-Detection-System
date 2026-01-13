# Changelog

All notable changes to the Character Backstory Verification System will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Add support for additional embedding models (OpenAI, Cohere)
- Implement caching layer for LLM API calls
- Add batch processing mode for large datasets
- Web interface for interactive testing
- REST API for integration
- Docker containerization
- Performance profiling and optimization

## [1.0.0] - 2025-01-11

### Added
- Initial release of Character Backstory Verification System
- 5-stage RAG pipeline implementation:
  - Semantic chunking with sentence-boundary awareness
  - Hybrid retrieval combining BM25 and dense embeddings
  - Cross-encoder reranking using MS-MARCO
  - NLI-based verification with DeBERTa-v3-base
  - Optional LLM reasoning with Groq integration
- Comprehensive preprocessing pipeline:
  - Text cleaning and normalization
  - Character name extraction using spaCy NER
  - Chunk metadata enrichment
- Flexible configuration system with YAML
- Command-line interface for pipeline execution
- Interactive testing script for single queries
- Performance metrics tracking and evaluation
- Complete test suite for core components
- Comprehensive documentation (README, CONTRIBUTING, ARCHITECTURE)

### Models
- BAAI/bge-large-en-v1.5 for dense embeddings (335M parameters)
- cross-encoder/ms-marco-MiniLM-L-6-v2 for reranking (23M parameters)
- cross-encoder/nli-deberta-v3-base for verification (184M parameters)
- Optional: Llama 3.1 8B via Groq API for reasoning

### Performance
- Training set accuracy: 81.25%
- Training set F1 score: 0.854
- Training set precision: 0.8462
- Training set recall: 0.8627
- Matthews Correlation Coefficient: 0.592
- Balanced accuracy: 0.7934

### Configuration
- 80+ configurable parameters
- Support for multiple retrieval strategies
- Adjustable threshold values for verification
- Model selection and hyperparameter tuning
- Logging level and output path configuration

### Documentation
- Detailed README with setup instructions
- Architecture documentation explaining design decisions
- Contributing guidelines for developers
- Quick start guide for new users
- Troubleshooting section with common issues
- Performance analysis and metrics explanation

### Testing
- Unit tests for preprocessing components
- Integration tests for retrieval pipeline
- End-to-end pipeline validation
- Test utilities and fixtures
- Coverage reporting

### Infrastructure
- Requirements.txt with pinned dependencies
- .gitignore for Python projects
- .env.example for configuration
- Logging configuration
- Project structure with clear separation of concerns

## [0.1.0] - 2025-01-05

### Added
- Initial project structure
- Basic BM25 retrieval implementation
- Simple text preprocessing
- Configuration framework
- Basic testing infrastructure

### Changed
- N/A (initial release)

### Deprecated
- N/A

### Removed
- N/A

### Fixed
- N/A

### Security
- N/A

---

## Version History Notes

### Versioning Scheme
- **Major version** (X.0.0): Significant architectural changes, breaking API changes
- **Minor version** (1.X.0): New features, non-breaking enhancements
- **Patch version** (1.0.X): Bug fixes, documentation updates, minor improvements

### Breaking Changes Policy
Breaking changes will be clearly marked in the changelog and will only be introduced in major version updates. Deprecation warnings will be provided at least one minor version before removal.

### Contribution Notes
When contributing, please:
1. Update this changelog under the `[Unreleased]` section
2. Categorize changes appropriately (Added, Changed, Fixed, etc.)
3. Include issue/PR references where applicable
4. Keep descriptions clear and user-focused

### Categories
- **Added**: New features
- **Changed**: Changes in existing functionality
- **Deprecated**: Soon-to-be removed features
- **Removed**: Removed features
- **Fixed**: Bug fixes
- **Security**: Security improvements
- **Performance**: Performance enhancements
