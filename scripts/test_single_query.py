"""
Quick test script to verify a single backstory claim.

Useful for debugging and understanding the pipeline.

Usage:
    python scripts/test_single_query.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval import BM25Retriever, DenseRetriever
from src.pipeline import RAGPipeline
from src.utils import load_config, setup_logger, get_logger
import json


def main():
    # Load config
    config = load_config("config/config.yaml")
    
    # Setup logger
    setup_logger(log_level="INFO")
    logger = get_logger()
    
    logger.info("Loading indexes...")
    
    # Load BM25
    bm25_retriever = BM25Retriever()
    bm25_retriever.load_index("indexes/bm25")
    
    # Load Dense
    dense_retriever = DenseRetriever(
        model_name=config.retrieval.dense.model_name,
        device=config.system.device
    )
    dense_retriever.load_index("indexes/faiss")
    
    # Initialize pipeline
    logger.info("Initializing pipeline...")
    pipeline = RAGPipeline(
        bm25_retriever=bm25_retriever,
        dense_retriever=dense_retriever,
        config=config
    )
    
    # Test query
    print("\n" + "="*60)
    print("TEST QUERY")
    print("="*60)
    
    book_name = "The Count of Monte Cristo"
    character = "Noirtier"
    content = "During the Revolution he acted as a militant republican, attended major assemblies and helped organise trials of royalists."
    
    print(f"\nBook: {book_name}")
    print(f"Character: {character}")
    print(f"Claim: {content}")
    
    # Process
    result = pipeline.process_single(
        book_name=book_name,
        character=character,
        content=content,
        return_evidence=True
    )
    
    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"\nPrediction: {result['prediction'].upper()}")
    print(f"Confidence: {result['confidence']:.3f}")
    
    if 'retrieval_results' in result:
        print("\nTop Retrieved Passages:")
        for i, passage in enumerate(result['retrieval_results'][:3], 1):
            print(f"\n{i}. [Score: {passage['score']:.3f}] {passage['book']} - {passage['chapter']}")
            print(f"   {passage['text']}")
    
    if 'evidence' in result:
        print(f"\nEvidence passages analyzed: {len(result['evidence'])}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
