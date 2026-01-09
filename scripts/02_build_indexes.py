"""
Step 2: Build retrieval indexes (BM25 and FAISS).

This script:
1. Loads preprocessed chunks
2. Builds BM25 sparse index
3. Builds FAISS dense index with sentence-transformers
4. Saves indexes to disk

Usage:
    python scripts/02_build_indexes.py
"""

import os
# Fix for macOS/FAISS segmentation fault
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import SemanticChunker
from src.retrieval import BM25Retriever, DenseRetriever
from src.utils import load_config, setup_logger, get_logger


def main():
    # Load config
    config = load_config("config/config.yaml")
    
    # Setup logger
    setup_logger(
        log_file=config.system.log_file,
        log_level=config.system.log_level
    )
    logger = get_logger()
    
    logger.info("="*60)
    logger.info("STEP 2: Building Retrieval Indexes")
    logger.info("="*60)
    
    # Step 1: Load chunks
    logger.info("Loading preprocessed chunks...")
    chunks_dir = Path(config.data.processed_dir) / "chunks"
    chunks = SemanticChunker.load_chunks(str(chunks_dir))
    
    logger.info(f"Loaded {len(chunks)} chunks")
    
    # Step 2: Build BM25 index
    logger.info("\nBuilding BM25 index...")
    bm25_retriever = BM25Retriever(
        k1=config.retrieval.bm25.k1,
        b=config.retrieval.bm25.b,
        character_boost=config.retrieval.character_boost
    )
    
    bm25_retriever.build_index(chunks)
    
    # Save BM25 index
    bm25_dir = Path("indexes/bm25")
    bm25_retriever.save_index(str(bm25_dir))
    
    logger.info(f"BM25 index saved to {bm25_dir}")
    logger.info(f"Index stats: {bm25_retriever.get_index_stats()}")
    
    # Step 3: Build Dense (FAISS) index
    logger.info("\nBuilding dense FAISS index...")
    logger.info(f"Model: {config.retrieval.dense.model_name}")
    
    dense_retriever = DenseRetriever(
        model_name=config.retrieval.dense.model_name,
        device=config.system.device,
        normalize_embeddings=config.retrieval.dense.normalize_embeddings
    )
    
    dense_retriever.build_index(
        chunks,
        batch_size=config.retrieval.dense.batch_size
    )
    
    # Save FAISS index
    faiss_dir = Path("indexes/faiss")
    dense_retriever.save_index(str(faiss_dir))
    
    logger.info(f"FAISS index saved to {faiss_dir}")
    logger.info(f"Index stats: {dense_retriever.get_index_stats()}")
    
    logger.info("\nIndex building complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
