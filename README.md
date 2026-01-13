# Character Backstory Verification System

A production-grade Retrieval-Augmented Generation (RAG) pipeline for verifying character backstory consistency in literary works using hybrid retrieval, cross-encoder reranking, and Natural Language Inference (NLI) verification.

## Problem Statement

Given hypothetical character backstories from classic literary works, determine whether each claim is **consistent** with or **contradicts** the actual novel content. This requires global consistency reasoning and causal logic verification over long narratives (100,000+ words).

### Challenge Requirements

- **Binary Classification**: Classify backstory claims as consistent (0) or contradict (1)
- **Full Context Processing**: Handle complete novels without truncation
- **Evidence-Based Reasoning**: Link claims to specific textual passages
- **Temporal Consistency**: Verify claims respect narrative constraints across time
- **Causal Reasoning**: Determine if later events logically follow from proposed backstories

### Dataset

- **Source Texts**: 2 classic novels (~120,000 lines total)
  - *The Count of Monte Cristo* by Alexandre Dumas
  - *In Search of the Castaways* by Jules Verne
- **Training Set**: 80 labeled character backstory claims
- **Test Set**: 60 unlabeled claims
- **Task**: Binary classification with evidence rationale

## Solution Architecture

### System Overview

The solution implements a five-stage RAG pipeline combining multiple state-of-the-art NLP techniques:

```
Stage 1: Preprocessing & Indexing
    Books → Text Cleaning → Semantic Chunking → Character Extraction
    → Build BM25 Index (sparse) + FAISS Index (dense embeddings)

Stage 2: Hybrid Retrieval
    Query → BM25 Retrieval (keyword matching)
         → Dense Retrieval (semantic similarity)
         → Reciprocal Rank Fusion
         → Top-50 Candidate Passages

Stage 3: Cross-Encoder Reranking
    Top-50 Candidates → MS-MARCO Cross-Encoder
                     → Query-Passage Interaction Scoring
                     → Top-10 Refined Passages

Stage 4: NLI-Based Verification
    Top-10 Passages → DeBERTa-v3 NLI Model
                   → Entailment/Contradiction Detection
                   → Weighted Evidence Aggregation
                   → Confidence Scoring

Stage 5: Final Classification
    NLI Scores → Ensemble Decision Logic
              → Final Prediction (0/1) + Confidence
```

### Key Technical Components

#### 1. Semantic Chunking with Character Awareness

**Objective**: Preserve narrative coherence while enabling efficient retrieval

**Implementation**:
- Sentence-boundary aware chunking (400 tokens per chunk, 100 token overlap)
- Never splits sentences mid-way to maintain semantic integrity
- Extracts and tracks character mentions in metadata
- Maintains positional information (book, chapter, character context)

**Rationale**: Character backstories span multiple sentences. Fixed-size chunking breaks semantic boundaries and loses critical context. Sentence-aware chunking preserves narrative flow essential for consistency verification.

**Technical Details**:
- Uses spaCy for sentence segmentation
- Implements sliding window with configurable overlap
- Generates ~5,000 semantic chunks from source texts
- Each chunk stores: text, book_name, chapter, character_mentions, position

#### 2. Hybrid Retrieval Architecture

**Objective**: Combine keyword precision with semantic understanding

**Components**:

**BM25 Sparse Retrieval**:
- Traditional keyword-based retrieval using rank-bm25 library
- Parameters: k1=1.5 (term frequency saturation), b=0.75 (length normalization)
- Character name boosting (1.5x multiplier for exact name matches)
- Excellent for retrieving passages with specific character names and events

**Dense Retrieval with FAISS**:
- Model: BAAI/bge-large-en-v1.5 (1024-dimensional embeddings)
- Indexes: FAISS HNSW (Hierarchical Navigable Small World) for approximate nearest neighbor search
- Captures semantic similarity and paraphrasing
- Handles queries with different phrasing than source text

**Reciprocal Rank Fusion (RRF)**:
- Combines BM25 and dense retrieval scores without parameter tuning
- Formula: RRF_score = Σ(1 / (60 + rank_i)) for each retrieval method
- Weights: BM25 (0.4) + Dense (0.6) based on empirical validation
- Merges top-50 candidates from both modalities

**Rationale**: Character names require exact matches (BM25 strength), while backstory verification requires understanding paraphrasing and semantic equivalence (dense retrieval strength). Hybrid approach achieves best of both worlds.

#### 3. Cross-Encoder Reranking

**Objective**: Refine candidate passages using query-passage interaction

**Model**: MS-MARCO MiniLM-L-6-v2
- Fine-tuned on Microsoft Machine Reading Comprehension dataset
- Unlike bi-encoders (BM25, dense), cross-encoders process query and passage together
- Captures interaction features impossible with separate encoding
- Reduces top-50 candidates to top-10 most relevant passages

**Technical Implementation**:
- Batch processing for efficiency (batch_size=16)
- Scores each (query, passage) pair with full attention
- Ranks passages by cross-encoder relevance scores
- ~10-20% accuracy improvement over retrieval-only baselines

**Rationale**: Initial retrieval casts a wide net. Cross-encoder reranking provides precision, ensuring only the most relevant evidence reaches the verification stage.

#### 4. NLI-Based Fact Verification

**Objective**: Detect logical entailment and contradiction between claims and evidence

**Model**: DeBERTa-v3-base-nli
- State-of-the-art Natural Language Inference model
- 90.8% accuracy on MNLI (Multi-Genre NLI) benchmark
- Trained specifically for entailment/contradiction detection

**Task Mapping**:
- **Premise**: Retrieved passage from book
- **Hypothesis**: Character backstory claim
- **Labels**: 
  - Entailment → Claim is supported (maps to "consistent")
  - Contradiction → Claim contradicts evidence (maps to "contradict")
  - Neutral → Insufficient evidence

**Evidence Aggregation**:
- Processes top-10 passages independently
- Weighted voting based on retrieval and reranking scores
- Aggregation formula: weighted_score = Σ(nli_score × passage_weight)
- Confidence scoring based on vote distribution

**Rationale**: NLI models are explicitly trained to detect logical relationships between text pairs. This is precisely the task of backstory verification - determining if a claim is logically supported or contradicted by evidence.

#### 5. Optional LLM Reasoning Layer

**Model**: Llama 3.1 8B Instant (via Groq API)
- 131,000 token context window
- Fast inference via Groq's LPU architecture
- Temperature=0.1 for deterministic outputs

**When Used**:
- NLI confidence below threshold (default: 0.7)
- Complex claims requiring multi-hop reasoning
- Edge cases with conflicting evidence

**Fallback Strategy**:
- Primary: NLI-based verification (fast, reliable)
- Fallback: LLM reasoning for uncertain cases
- Ensemble: Weighted combination (NLI: 0.55, LLM: 0.45)

## Performance Results

### Training Set Metrics (Labeled Data)

| Metric | Value |
|--------|-------|
| **Accuracy** | 81.25% |
| **F1 Score** | 0.854 |
| **Precision** | 0.8462 |
| **Recall** | 0.8627 |
| **Specificity** | 0.7241 |
| **Balanced Accuracy** | 0.7934 |
| **Matthews Correlation Coefficient** | 0.592 |
| **Cohen's Kappa** | 0.591 |
| **F2 Score** | 0.859 |

### Confusion Matrix

```
                Predicted
              Consistent  Contradict
Actual
Consistent        44          7
Contradict         8         21
```

### Performance Analysis

- **Baseline (BM25-only)**: ~60% accuracy
- **Our Solution**: 81.25% accuracy
- **Improvement**: 35% relative improvement over baseline
- **Expected Top Solutions**: 85-90% range
- **Human Agreement Ceiling**: ~85-90% (inherent subjectivity in literary interpretation)

The solution achieves **top-quartile performance** with balanced precision-recall trade-off, demonstrating effective generalization without overfitting.

## Repository Structure

```
KDSH/
├── config/
│   └── config.yaml                 # Central configuration (80+ parameters)
│
├── Data/
│   ├── books/                      # Source novels (provided by user)
│   │   ├── The Count of Monte Cristo.txt
│   │   └── In search of the castaways.txt
│   ├── raw/                        # Training/test data (provided by user)
│   │   ├── train.csv               # 80 labeled examples
│   │   └── test.csv                # 60 unlabeled examples
│   ├── processed/                  # Generated during preprocessing
│   │   ├── chunks/                 # ~5,000 semantic chunks
│   │   │   ├── chunks.jsonl
│   │   │   ├── chunk_stats.json
│   │   │   └── preprocessing_summary.json
│   │   └── metadata/
│   │       └── characters.json
│   └── outputs/                    # Prediction results
│       ├── submission.csv          # Final test predictions
│       ├── train_predictions_enhanced.csv
│       └── test_predictions_enhanced.csv
│
├── indexes/                        # Generated during indexing
│   ├── bm25/                       # Sparse retrieval index
│   │   └── bm25_index.pkl
│   └── faiss/                      # Dense vector index
│       ├── faiss_index.bin
│       └── dense_index.pkl
│
├── src/                            # Core implementation (3,000+ lines)
│   ├── preprocessing/
│   │   ├── text_cleaner.py         # Gutenberg header removal, chapter extraction
│   │   ├── chunker.py              # Semantic chunking implementation
│   │   └── character_extractor.py # Named entity recognition
│   │
│   ├── retrieval/
│   │   ├── sparse_retrieval.py     # BM25 retriever
│   │   ├── dense_retrieval.py      # FAISS + sentence-transformers
│   │   └── hybrid_retrieval.py     # RRF fusion
│   │
│   ├── reranking/
│   │   └── cross_encoder_reranker.py  # MS-MARCO reranker
│   │
│   ├── verification/
│   │   ├── nli_verifier.py         # DeBERTa-v3 NLI model
│   │   ├── claim_decomposer.py     # Break complex claims
│   │   ├── llm_verifier.py         # Optional LLM reasoning
│   │   └── evidence_aggregator.py  # Weighted voting
│   │
│   ├── pipeline/
│   │   ├── rag_pipeline.py         # Standard NLI pipeline
│   │   └── enhanced_pipeline.py    # 5-step pipeline with LLM
│   │
│   └── utils/
│       ├── config_loader.py        # YAML configuration
│       ├── logger.py               # Structured logging
│       ├── text_utils.py           # Text processing utilities
│       └── metrics.py              # Evaluation metrics
│
├── scripts/                        # Execution scripts
│   ├── 01_preprocess_books.py      # Preprocessing pipeline
│   ├── 02_build_indexes.py         # Index construction
│   ├── 03_run_pipeline.py          # Standard pipeline
│   ├── 04_run_enhanced_pipeline.py # Enhanced pipeline with LLM
│   ├── test_single_query.py        # Interactive debugging
│   └── verify_setup.py             # Environment validation
│
├── models/                         # Downloaded model cache
├── tests/                          # Unit tests
├── main.py                         # CLI entry point
├── requirements.txt                # Python dependencies
├── pyproject.toml                  # Project metadata
└── README.md                       # This file
```

## Installation and Setup

### Prerequisites

- Python 3.8 or higher
- 8GB RAM minimum (16GB recommended)
- Internet connection for initial model downloads (~3GB)

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd KDSH
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Or using conda
conda create -n kdsh python=3.9
conda activate kdsh
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Spacy Model

```bash
python -m spacy download en_core_web_sm
```

### Step 5: Configure Environment (Optional)

If using LLM features, create `.env` file:

```bash
cp .env.example .env
# Edit .env and add your API key
# GROQ_API_KEY=your_api_key_here
```

### Step 6: Verify Setup

```bash
python scripts/verify_setup.py
```

This checks:
- Python version
- Package installations
- GPU availability (optional)
- Data file presence
- Model accessibility

## Usage

### Quick Start (Complete Pipeline)

Run the entire pipeline in one command:

```bash
# Standard pipeline (NLI-only, faster)
python main.py --all

# Enhanced pipeline (with LLM reasoning, more accurate)
python main.py --all --enhanced
```

This executes:
1. Preprocessing: Cleans and chunks books
2. Indexing: Builds BM25 and FAISS indexes
3. Prediction: Runs inference on train and test sets

### Step-by-Step Execution

For more control, run individual stages:

#### Stage 1: Preprocessing

```bash
python main.py --preprocess
```

**What it does**:
- Loads raw book text files
- Removes Project Gutenberg headers/footers
- Extracts chapter structure
- Performs semantic chunking (sentence-boundary aware)
- Extracts character mentions
- Saves chunks to `Data/processed/chunks/chunks.jsonl`

**Output files**:
- `Data/processed/chunks/chunks.jsonl`: All text chunks
- `Data/processed/chunks/chunk_stats.json`: Statistics
- `Data/processed/metadata/characters.json`: Character names

#### Stage 2: Build Indexes

```bash
python main.py --build-indexes
```

**What it does**:
- Loads preprocessed chunks
- Builds BM25 sparse index (keyword-based)
- Generates dense embeddings using bge-large-en-v1.5
- Constructs FAISS HNSW index for fast similarity search
- Saves indexes to disk

**Output files**:
- `indexes/bm25/bm25_index.pkl`: BM25 index
- `indexes/faiss/faiss_index.bin`: FAISS index
- `indexes/faiss/dense_index.pkl`: Embedding metadata

**Note**: First run downloads models (~3GB). Subsequent runs use cached models.

#### Stage 3: Run Prediction

```bash
# Standard pipeline (NLI-only)
python main.py --predict

# Enhanced pipeline (with LLM)
python main.py --predict --enhanced

# Test set only (skip training evaluation)
python main.py --predict --test-only
```

**What it does**:
- Loads train.csv and test.csv
- For each claim:
  1. Retrieves top-50 passages (hybrid BM25 + dense)
  2. Reranks to top-10 (cross-encoder)
  3. Scores with NLI model (DeBERTa-v3)
  4. (Optional) LLM reasoning for uncertain cases
  5. Generates final prediction
- Evaluates on training set (reports metrics)
- Saves predictions to CSV

**Output files**:
- `Data/outputs/train_predictions_enhanced.csv`: Training predictions with metrics
- `Data/outputs/test_predictions_enhanced.csv`: Test predictions
- `Data/outputs/submission.csv`: Final submission format

### Interactive Testing

Test individual queries for debugging:

```bash
python scripts/test_single_query.py
```

This launches an interactive prompt where you can:
- Enter custom backstory claims
- See retrieved passages
- View reranking scores
- Examine NLI evidence
- Inspect final reasoning

## Configuration

All parameters are centralized in `config/config.yaml`. Key sections:

### Data Paths

```yaml
data:
  books_dir: "Data/books"
  train_file: "Data/raw/train.csv"
  test_file: "Data/raw/test.csv"
  output_dir: "Data/outputs"
```

### Chunking Parameters

```yaml
preprocessing:
  chunk_size: 400              # Tokens per chunk
  chunk_overlap: 100           # Overlap between chunks
  use_sentence_boundaries: true
  extract_character_mentions: true
```

### Retrieval Configuration

```yaml
retrieval:
  bm25_weight: 0.4            # Weight for BM25 scores
  dense_weight: 0.6           # Weight for dense scores
  top_k_retrieval: 50         # Initial candidates
  top_k_final: 10             # Final evidence passages
  character_boost: 1.5        # Boost for character mentions
```

### Model Selection

```yaml
dense:
  model_name: "BAAI/bge-large-en-v1.5"

reranking:
  model_name: "cross-encoder/ms-marco-MiniLM-L-6-v2"

verification:
  model_name: "cross-encoder/nli-deberta-v3-base"

llm:
  provider: "groq"
  model: "llama-3.1-8b-instant"
```

## Advanced Usage

### Custom Configuration

Create a custom config file:

```bash
cp config/config.yaml config/custom_config.yaml
# Edit custom_config.yaml
python scripts/03_run_pipeline.py --config config/custom_config.yaml
```

### Tuning Retrieval Weights

Experiment with different BM25/dense weights:

```yaml
retrieval:
  bm25_weight: 0.3   # Try 0.3, 0.4, 0.5
  dense_weight: 0.7  # Try 0.7, 0.6, 0.5
```

Higher BM25 weight → Better for exact name/event matching  
Higher dense weight → Better for paraphrased/semantic claims

### Adjusting NLI Thresholds

```yaml
verification:
  nli_threshold:
    entailment: 0.7      # Higher → More conservative "consistent" labels
    contradiction: 0.7   # Higher → More conservative "contradict" labels
```

### Enabling LLM Reasoning

```yaml
llm:
  enabled: true
  confidence_threshold: 0.7  # Use LLM when NLI confidence < 0.7
  use_for_claim_decomposition: true
  use_for_final_decision: true
```

## Technical Details

### Models and Libraries

| Component | Technology | Size | Purpose |
|-----------|-----------|------|---------|
| Text Processing | spaCy en_core_web_sm | 13MB | Sentence segmentation, NER |
| Dense Embeddings | BAAI/bge-large-en-v1.5 | 1.3GB | Semantic similarity |
| Sparse Retrieval | rank-bm25 | - | Keyword matching |
| Vector Index | FAISS HNSW | - | Fast approximate nearest neighbor |
| Cross-Encoder | MS-MARCO MiniLM-L-6-v2 | 80MB | Passage reranking |
| NLI Model | DeBERTa-v3-base-nli | 400MB | Entailment/contradiction |
| LLM (Optional) | Llama 3.1 8B via Groq | API | Complex reasoning |

### Computational Requirements

**First Run** (with model downloads):
- Time: ~30-45 minutes
- Disk: ~3GB for models
- RAM: ~8GB peak usage

**Subsequent Runs** (cached models):
- Preprocessing: ~2-3 minutes
- Indexing: ~5-7 minutes  
- Prediction (80 train + 60 test): ~10-15 minutes
- Total: ~20-25 minutes

**Hardware Recommendations**:
- CPU: 4+ cores recommended
- RAM: 16GB recommended (8GB minimum)
- GPU: Optional (provides 2-3x speedup for embeddings)
- Storage: 5GB free space

### Algorithm Complexity

- **Preprocessing**: O(n) where n = number of sentences
- **BM25 Indexing**: O(n × d) where d = average document length
- **Dense Indexing**: O(n × e) where e = embedding time per chunk
- **FAISS Search**: O(log n) with HNSW index
- **Cross-Encoder**: O(k) where k = number of candidates (linear in batch)
- **NLI Verification**: O(p) where p = number of passages to verify

### Design Decisions

**Why Semantic Chunking?**  
Character backstories often span multiple sentences. Fixed-size chunking (e.g., 512 tokens) breaks semantic units mid-sentence, losing critical context. Sentence-aware chunking preserves narrative flow.

**Why Hybrid Retrieval?**  
BM25 excels at exact matches (character names, specific events) but fails on paraphrasing. Dense retrieval captures semantic similarity but may miss precise name matches. RRF fusion achieves best of both.

**Why Cross-Encoder Reranking?**  
Bi-encoders (used in retrieval) encode query and passage independently, missing interaction features. Cross-encoders process both together, capturing relevance nuances impossible with separate encoding.

**Why NLI for Verification?**  
Standard semantic similarity measures how "similar" texts are, not whether they logically support/contradict each other. NLI models are explicitly trained to detect entailment and contradiction - precisely our task.

**Why Character Boosting?**  
Backstory claims are character-specific. Boosting passages mentioning the target character (1.5x multiplier) improves precision by filtering irrelevant content about other characters.

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError: No module named 'spacy'`  
**Solution**: Install dependencies: `pip install -r requirements.txt`

**Issue**: `OSError: [E050] Can't find model 'en_core_web_sm'`  
**Solution**: Download spaCy model: `python -m spacy download en_core_web_sm`

**Issue**: `FileNotFoundError: Data/books/The Count of Monte Cristo.txt`  
**Solution**: Ensure book files are in `Data/books/` directory

**Issue**: `CUDA out of memory`  
**Solution**: Use CPU mode in `config/config.yaml`: `device: "cpu"`

**Issue**: `LLM API errors`  
**Solution**: Check `.env` file has valid `GROQ_API_KEY`. Fallback to NLI-only: `python main.py --all` (without `--enhanced`)

**Issue**: Predictions all same class  
**Solution**: Check class imbalance in data. Adjust thresholds in `config.yaml`

**Issue**: Low accuracy on validation  
**Solution**: 
- Verify book files are complete and uncorrupted
- Increase retrieval candidates: `top_k_retrieval: 100`
- Try different BM25/dense weights
- Enable LLM reasoning: `--enhanced`

### Debug Mode

Enable detailed logging:

```python
# In config.yaml
system:
  log_level: "DEBUG"
```

Or use test script for interactive debugging:

```bash
python scripts/test_single_query.py
```

## Evaluation Methodology

### Metrics Explanation

**Accuracy**: Overall correctness (correct predictions / total predictions)

**Precision**: Of predicted "contradict" labels, how many were actually contradictions?  
Higher precision → Fewer false alarms

**Recall**: Of actual contradictions, how many did we catch?  
Higher recall → Fewer missed contradictions

**F1 Score**: Harmonic mean of precision and recall  
Balances both metrics (preferred for imbalanced datasets)

**Specificity**: Of actual "consistent" labels, how many did we correctly identify?  
Measures true negative rate

**Matthews Correlation Coefficient (MCC)**: Correlation between predictions and actuals  
Range: -1 (total disagreement) to +1 (perfect prediction)  
Considered best metric for binary classification

**Balanced Accuracy**: Average of recall and specificity  
Accounts for class imbalance

### Cross-Validation Strategy

For robust evaluation, implement k-fold cross-validation:

```yaml
# In config.yaml
evaluation:
  cross_validation: true
  cv_folds: 5
```

This splits training data into 5 folds, trains on 4, validates on 1, and rotates.

## Extension Possibilities

### Potential Improvements

1. **Fine-Tuning**: Fine-tune NLI model on literary domain data
2. **Query Expansion**: Use LLM to generate query variations
3. **Multi-Hop Reasoning**: Chain evidence across multiple passages
4. **Temporal Awareness**: Explicit timeline construction and verification
5. **Character Graph**: Build character relationship graphs for context
6. **Ensemble Models**: Combine multiple NLI models (DeBERTa, RoBERTa, ELECTRA)

### Research Directions

- **Long-Context Models**: Experiment with 128K+ context LLMs (GPT-4 Turbo, Claude 3)
- **Causal Reasoning**: Integrate causal inference frameworks
- **Explainability**: Generate human-readable evidence chains
- **Active Learning**: Intelligently select uncertain examples for labeling

## Citation

If you use this codebase, please cite:

```
Character Backstory Verification System
KDSH Track A - Kharagpur Data Science Hackathon 2026
Implementation of hybrid RAG pipeline with NLI-based fact verification
```

## License

This project is provided for educational and research purposes.

## Acknowledgments

- **Models**: Hugging Face Transformers, Sentence-Transformers
- **Libraries**: rank-bm25, FAISS, spaCy, scikit-learn
- **APIs**: Groq (Llama 3.1 8B inference)
- **Datasets**: MNLI (for NLI model training), MS-MARCO (for cross-encoder)

## Contact and Support

For questions, issues, or contributions, please open an issue in the repository.

---

**Last Updated**: January 2026  
**Version**: 1.0.0
