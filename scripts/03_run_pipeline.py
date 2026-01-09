"""
Step 3: Run full RAG pipeline on train and test sets.

This script:
1. Loads retrieval indexes
2. Initializes RAG pipeline with all components
3. Processes train and test data
4. Saves predictions
5. Evaluates on train set (if labels available)

Usage:
    python scripts/03_run_pipeline.py [--test-only]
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
from src.pipeline import RAGPipeline
from src.utils import load_config, setup_logger, get_logger
from src.utils.metrics import print_metrics


def main():
    parser = argparse.ArgumentParser(description="Run RAG pipeline")
    parser.add_argument(
        '--test-only',
        action='store_true',
        help='Only process test set (skip train evaluation)'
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
    logger.info("STEP 3: Running RAG Pipeline")
    logger.info("="*60)
    
    # Step 1: Load indexes
    logger.info("Loading BM25 index...")
    bm25_retriever = BM25Retriever()
    bm25_retriever.load_index("indexes/bm25")
    logger.info(f"BM25 index loaded: {bm25_retriever.get_index_stats()}")
    
    logger.info("\nLoading FAISS index...")
    dense_retriever = DenseRetriever(
        model_name=config.retrieval.dense.model_name,
        device=config.system.device
    )
    dense_retriever.load_index("indexes/faiss")
    logger.info(f"FAISS index loaded: {dense_retriever.get_index_stats()}")
    
    # Step 2: Initialize pipeline
    logger.info("\nInitializing RAG pipeline...")
    pipeline = RAGPipeline(
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        config=config
    )
    logger.info("Pipeline initialized")
    
    # Step 3: Process train set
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
        
        train_output = output_dir / "train_predictions.csv"
        pipeline.save_predictions(train_results, str(train_output))
        
        # Evaluate
        logger.info("\nEvaluating on train set...")
        train_metrics = pipeline.evaluate(train_results)
        print_metrics(train_metrics, prefix="TRAIN")
    
    # Step 4: Process test set
    logger.info("\n" + "="*60)
    logger.info("Processing TEST set")
    logger.info("="*60)
    
    test_df = pd.read_csv(config.data.test_file)
    logger.info(f"Loaded {len(test_df)} test examples")
    
    # Process
    test_results = pipeline.process_batch(
        test_df,
        return_evidence=config.experiment.save_evidence,
        show_progress=True
    )
    
    # Save predictions
    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    test_output = output_dir / "test_predictions.csv"
    pipeline.save_predictions(test_results, str(test_output))
    
    # Save submission format (id, label)
    submission_df = test_results[['id', 'prediction']].copy()
    submission_df.columns = ['id', 'label']
    submission_file = output_dir / "submission.csv"
    submission_df.to_csv(submission_file, index=False)
    logger.info(f"\nSubmission file saved to {submission_file}")
    
    logger.info("\n" + "="*60)
    logger.info("Pipeline execution complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
