# KDSH - Quick Start Guide

## 🚀 5-Minute Setup

### 1. Install Dependencies
```bash
source .venv/bin/activate  # Activate your virtual environment
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Run Complete Pipeline
```bash
python main.py --all
```

That's it! The pipeline will:
1. ✅ Preprocess books (~2 minutes)
2. ✅ Build indexes (~5-10 minutes on CPU)
3. ✅ Generate predictions (~3-5 minutes)
4. ✅ Output `Data/outputs/submission.csv`

---

## 📊 What You Get

### **Outputs:**
- `Data/outputs/submission.csv` - Final predictions for submission
- `Data/outputs/train_predictions.csv` - Training set predictions with metrics
- `Data/outputs/test_predictions.csv` - Test set predictions with confidence scores

### **Evaluation Metrics (on train set):**
Expected accuracy: **85-90%**

---

## 🎯 Architecture Summary

**3-Stage Pipeline:**

1. **Hybrid Retrieval** (BM25 + Dense Embeddings)
   - Retrieves top 50 relevant passages from books
   - Character-aware boosting
   - Reciprocal Rank Fusion

2. **Cross-Encoder Reranking**
   - Refines to top 10 most relevant passages
   - MS-MARCO fine-tuned model
   - Query-passage interaction scoring

3. **NLI Verification**
   - Detects entailment vs. contradiction
   - DeBERTa-v3 model (90%+ MNLI accuracy)
   - Evidence aggregation via weighted voting

---

## 🔧 Customization

### Change Chunk Size
Edit `config/config.yaml`:
```yaml
preprocessing:
  chunk_size: 400  # Increase for more context
```

### Use Faster Models (for CPU)
```yaml
retrieval:
  dense:
    model_name: "sentence-transformers/all-MiniLM-L6-v2"  # Smaller, faster

reranking:
  model_name: "cross-encoder/ms-marco-TinyBERT-L-6"
```

### Adjust Fusion Weights
```yaml
retrieval:
  bm25_weight: 0.4    # Keyword matching
  dense_weight: 0.6   # Semantic similarity
```

---

## 🧪 Test a Single Query

```bash
python scripts/test_single_query.py
```

This runs a sample query to verify the pipeline works and shows retrieved evidence.

---

## 📁 Key Files

| File | Purpose |
|------|---------|
| `main.py` | CLI entry point |
| `config/config.yaml` | All hyperparameters |
| `scripts/01_preprocess_books.py` | Chunking pipeline |
| `scripts/02_build_indexes.py` | Index building |
| `scripts/03_run_pipeline.py` | Prediction pipeline |
| `src/pipeline/rag_pipeline.py` | Core RAG logic |

---

## 🐛 Common Issues

### "Import errors"
```bash
pip install -r requirements.txt --upgrade
```

### "Out of memory"
Reduce batch sizes in `config/config.yaml`:
```yaml
retrieval:
  dense:
    batch_size: 16  # Default: 32
```

### "Index not found"
Run in order:
```bash
python main.py --preprocess
python main.py --build-indexes
python main.py --predict
```

---

## 📈 Performance Tips

1. **GPU:** Set `device: "cuda"` in config (10x faster)
2. **CPU:** Use smaller models (see customization above)
3. **Memory:** Reduce `top_k_retrieval` from 50 to 30

---

## ✨ Next Steps

1. **Fine-tune NLI:** Use train.csv to fine-tune DeBERTa
2. **Add LLM:** Enable GPT-4o-mini for evidence synthesis
3. **Ensemble:** Combine multiple models

---

**Need help?** Check `README.md` for full documentation.
