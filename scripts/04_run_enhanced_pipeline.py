"""
Run Enhanced RAG Pipeline with LLM Reasoning.

**5-STEP PIPELINE:**
1. Claim Decomposition → Break into atomic claims
2. Dense Retrieval (top-20) → Semantic search with filters
3. Cross-Encoder Reranking → Reduce to top-5
4. NLI Scoring → Identify contradictions/support
5. LLM Reasoning → Grok makes final decision

Usage:
    python scripts/04_run_enhanced_pipeline.py
    python scripts/04_run_enhanced_pipeline.py --no-llm  # Skip LLM, use NLI only
    python scripts/04_run_enhanced_pipeline.py --test-only  # Only test set
"""

import os
# Fix for macOS/FAISS segmentation fault
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
from pathlib import Path
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.retrieval import BM25Retriever, DenseRetriever
from src.pipeline import EnhancedRAGPipeline
from src.utils import load_config, setup_logger, get_logger
from src.utils.metrics import print_metrics


def main():
    parser = argparse.ArgumentParser(description="Run Enhanced RAG Pipeline with LLM")
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='Disable LLM reasoning (use NLI only)'
    )
    parser.add_argument(
        '--test-only',
        action='store_true',
        help='Only process test set (skip train evaluation)'
    )
    parser.add_argument(
        '--llm-threshold',
        type=float,
        default=0.7,
        help='NLI confidence threshold for LLM fallback (default: 0.7)'
    )
    args = parser.parse_args()
    
    # Load config
    config = load_config("config/config.yaml")
    
    # Setup logger
    setup_logger(
        log_file=config.system.log_file,
        log_level=config.system.log_level
    )
    logger = get_logger()
    
    logger.info("="*60)
    logger.info("ENHANCED RAG PIPELINE WITH LLM REASONING")
    logger.info("="*60)
    
    # Check for Groq API key
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    groq_key = os.getenv("GROQ_API_KEY")
    use_llm = not args.no_llm and groq_key and groq_key != "your_groq_api_key_here"
    
    if use_llm:
        logger.info("✓ Groq API key found - LLM reasoning ENABLED (Llama 3.1 8B)")
    else:
        logger.info("✗ Groq API key not found - Using NLI only")
        if not args.no_llm:
            logger.info("  To enable LLM, add GROQ_API_KEY to .env file")
    
    # Step 1: Load indexes
    logger.info("\nLoading retrieval indexes...")
    
    logger.info("  Loading BM25 index...")
    bm25_retriever = BM25Retriever()
    bm25_retriever.load_index("indexes/bm25")
    logger.info(f"  ✓ BM25: {bm25_retriever.get_index_stats()}")
    
    logger.info("  Loading FAISS index...")
    dense_retriever = DenseRetriever(
        model_name=config.retrieval.dense.model_name,
        device=config.system.device
    )
    dense_retriever.load_index("indexes/faiss")
    logger.info(f"  ✓ FAISS: {dense_retriever.get_index_stats()}")
    
    # Step 2: Initialize enhanced pipeline
    logger.info("\nInitializing Enhanced RAG Pipeline...")
    logger.info(f"  LLM Enabled: {use_llm}")
    logger.info(f"  LLM Threshold: {args.llm_threshold}")
    
    pipeline = EnhancedRAGPipeline(
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        config=config,
        use_llm=use_llm,
        llm_confidence_threshold=args.llm_threshold
    )
    logger.info("✓ Pipeline initialized")
    
    # Step 3: Process train set (for evaluation)
    if not args.test_only:
        logger.info("\n" + "="*60)
        logger.info("Processing TRAIN set")
        logger.info("="*60)
        
        train_df = pd.read_csv(config.data.train_file)
        logger.info(f"Loaded {len(train_df)} train examples")
        
        # Process
        train_results = pipeline.process_batch(
            train_df,
            return_evidence=False,
            show_progress=True
        )
        
        # Save predictions
        output_dir = Path(config.data.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        train_output = output_dir / "train_predictions_enhanced.csv"
        pipeline.save_predictions(train_results, str(train_output))
        
        # Evaluate
        logger.info("\n" + "="*60)
        logger.info("TRAIN Evaluation Results")
        logger.info("="*60)
        
        metrics = pipeline.evaluate(train_results, label_column='label')
        
        print(f"\n{'Metric':<20} {'Value':<10}")
        print("-" * 30)
        for metric, value in metrics.items():
            print(f"{metric:<20} {value:.4f}")
        
        # Method breakdown
        method_counts = train_results['method'].value_counts()
        print(f"\n{'Method Breakdown'}")
        print("-" * 30)
        for method, count in method_counts.items():
            print(f"{method:<20} {count} ({count/len(train_results)*100:.1f}%)")
        
        # Confusion matrix - compute metrics first, then print
        from src.utils.metrics import compute_metrics
        full_metrics = compute_metrics(
            train_results['label'].tolist(),
            train_results['predicted_label'].tolist()
        )
        print_metrics(full_metrics, prefix="TRAIN")
    
    # Step 4: Process test set
    logger.info("\n" + "="*60)
    logger.info("Processing TEST set")
    logger.info("="*60)
    
    test_df = pd.read_csv(config.data.test_file)
    logger.info(f"Loaded {len(test_df)} test examples")
    
    # Process
    test_results = pipeline.process_batch(
        test_df,
        return_evidence=False,
        show_progress=True
    )
    
    # Save predictions
    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    test_output = output_dir / "test_predictions_enhanced.csv"
    pipeline.save_predictions(test_results, str(test_output))
    
    # Save submission file
    submission_output = output_dir / "submission.csv"
    pipeline.save_predictions(test_results, str(submission_output), submission_format=True)
    
    logger.info(f"\n✓ Submission saved to: {submission_output}")
    
    # Method breakdown for test
    method_counts = test_results['method'].value_counts()
    print(f"\n{'Test Method Breakdown'}")
    print("-" * 30)
    for method, count in method_counts.items():
        print(f"{method:<20} {count} ({count/len(test_results)*100:.1f}%)")
    
    logger.info("\n" + "="*60)
    logger.info("Pipeline Complete!")
    logger.info("="*60)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
