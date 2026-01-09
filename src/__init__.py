"""KDSH: Character Backstory Verification System.

Track A: Systems Reasoning with NLP & Generative AI

A production-grade RAG pipeline for verifying character backstory consistency
using hybrid retrieval, cross-encoder reranking, and NLI-based fact verification.
"""

__version__ = "1.0.0"
__author__ = "KDSH Team"

from .preprocessing import BookCleaner, SemanticChunker, CharacterExtractor
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from .reranking import CrossEncoderReranker
from .verification import NLIVerifier, EvidenceAggregator
from .pipeline import RAGPipeline
from .utils import load_config, setup_logger, get_logger

__all__ = [
    # Preprocessing
    'BookCleaner',
    'SemanticChunker',
    'CharacterExtractor',
    
    # Retrieval
    'BM25Retriever',
    'DenseRetriever',
    'HybridRetriever',
    
    # Reranking
    'CrossEncoderReranker',
    
    # Verification
    'NLIVerifier',
    'EvidenceAggregator',
    
    # Pipeline
    'RAGPipeline',
    
    # Utils
    'load_config',
    'setup_logger',
    'get_logger',
]
