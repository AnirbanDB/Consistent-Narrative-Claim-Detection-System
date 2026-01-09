"""Hybrid retrieval combining sparse (BM25) and dense retrieval.

**WHY HYBRID:**
- BM25: Best for exact matches (character names, specific events)
- Dense: Best for semantic similarity (paraphrased backstories)
- Combining both gives best of both worlds

**FUSION STRATEGY:**
- Reciprocal Rank Fusion (RRF): Robust, parameter-free
- Weighted average: Allows tuning BM25 vs dense importance
- Both methods implemented, RRF recommended
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from collections import defaultdict

from ..preprocessing.chunker import ChunkMetadata
from .sparse_retrieval import BM25Retriever
from .dense_retrieval import DenseRetriever


class HybridRetriever:
    """Hybrid retrieval combining BM25 and dense retrieval.
    
    Implements multiple fusion strategies:
    - Reciprocal Rank Fusion (RRF)
    - Weighted score averaging
    """
    
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        bm25_weight: float = 0.4,
        dense_weight: float = 0.6,
        fusion_method: str = "rrf"
    ):
        """Initialize hybrid retriever.
        
        Args:
            bm25_retriever: BM25 retriever instance
            dense_retriever: Dense retriever instance
            bm25_weight: Weight for BM25 scores (used in weighted fusion)
            dense_weight: Weight for dense scores (used in weighted fusion)
            fusion_method: Fusion method ('rrf' or 'weighted')
        """
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.fusion_method = fusion_method
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        character_name: Optional[str] = None,
        retrieve_k: int = 50
    ) -> List[Tuple[ChunkMetadata, float]]:
        """Hybrid search combining BM25 and dense retrieval.
        
        Args:
            query: Search query
            top_k: Number of final results to return
            character_name: Character name to boost (optional)
            retrieve_k: Number of candidates to retrieve from each method
            
        Returns:
            List of (chunk, score) tuples, sorted by score descending
        """
        # Retrieve from both methods
        bm25_results = self.bm25.search(query, top_k=retrieve_k, character_name=character_name)
        dense_results = self.dense.search(query, top_k=retrieve_k, character_name=character_name)
        
        # Fuse results
        if self.fusion_method == "rrf":
            fused_results = self._reciprocal_rank_fusion(bm25_results, dense_results)
        elif self.fusion_method == "weighted":
            fused_results = self._weighted_fusion(bm25_results, dense_results)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
        
        # Sort by score and return top-k
        fused_results.sort(key=lambda x: x[1], reverse=True)
        return fused_results[:top_k]
    
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Tuple[ChunkMetadata, float]],
        dense_results: List[Tuple[ChunkMetadata, float]],
        k: int = 60
    ) -> List[Tuple[ChunkMetadata, float]]:
        """Reciprocal Rank Fusion.
        
        RRF score = sum(1 / (k + rank_i)) for all rankings
        
        Args:
            bm25_results: Results from BM25
            dense_results: Results from dense retrieval
            k: RRF constant (typically 60)
            
        Returns:
            Fused results with RRF scores
        """
        # Build chunk ID -> (chunk, RRF score) mapping
        chunk_scores = defaultdict(float)
        chunk_objects = {}
        
        # Add BM25 results
        for rank, (chunk, score) in enumerate(bm25_results):
            rrf_score = 1.0 / (k + rank + 1)  # rank is 0-indexed
            chunk_scores[chunk.chunk_id] += rrf_score
            chunk_objects[chunk.chunk_id] = chunk
        
        # Add dense results
        for rank, (chunk, score) in enumerate(dense_results):
            rrf_score = 1.0 / (k + rank + 1)
            chunk_scores[chunk.chunk_id] += rrf_score
            chunk_objects[chunk.chunk_id] = chunk
        
        # Convert to list
        fused_results = [
            (chunk_objects[chunk_id], score)
            for chunk_id, score in chunk_scores.items()
        ]
        
        return fused_results
    
    def _weighted_fusion(
        self,
        bm25_results: List[Tuple[ChunkMetadata, float]],
        dense_results: List[Tuple[ChunkMetadata, float]]
    ) -> List[Tuple[ChunkMetadata, float]]:
        """Weighted score fusion.
        
        Normalizes scores from each method and combines with weights.
        
        Args:
            bm25_results: Results from BM25
            dense_results: Results from dense retrieval
            
        Returns:
            Fused results with weighted scores
        """
        # Normalize BM25 scores
        bm25_scores_only = [score for _, score in bm25_results]
        if bm25_scores_only:
            max_bm25 = max(bm25_scores_only)
            min_bm25 = min(bm25_scores_only)
            if max_bm25 > min_bm25:
                bm25_normalized = {
                    chunk.chunk_id: (score - min_bm25) / (max_bm25 - min_bm25)
                    for chunk, score in bm25_results
                }
            else:
                bm25_normalized = {chunk.chunk_id: 1.0 for chunk, _ in bm25_results}
        else:
            bm25_normalized = {}
        
        # Normalize dense scores
        dense_scores_only = [score for _, score in dense_results]
        if dense_scores_only:
            max_dense = max(dense_scores_only)
            min_dense = min(dense_scores_only)
            if max_dense > min_dense:
                dense_normalized = {
                    chunk.chunk_id: (score - min_dense) / (max_dense - min_dense)
                    for chunk, score in dense_results
                }
            else:
                dense_normalized = {chunk.chunk_id: 1.0 for chunk, _ in dense_results}
        else:
            dense_normalized = {}
        
        # Combine scores
        chunk_scores = defaultdict(float)
        chunk_objects = {}
        
        # Add BM25 scores
        for chunk, score in bm25_results:
            norm_score = bm25_normalized.get(chunk.chunk_id, 0.0)
            chunk_scores[chunk.chunk_id] += self.bm25_weight * norm_score
            chunk_objects[chunk.chunk_id] = chunk
        
        # Add dense scores
        for chunk, score in dense_results:
            norm_score = dense_normalized.get(chunk.chunk_id, 0.0)
            chunk_scores[chunk.chunk_id] += self.dense_weight * norm_score
            chunk_objects[chunk.chunk_id] = chunk
        
        # Convert to list
        fused_results = [
            (chunk_objects[chunk_id], score)
            for chunk_id, score in chunk_scores.items()
        ]
        
        return fused_results
    
    def batch_search(
        self,
        queries: List[str],
        top_k: int = 10,
        character_names: Optional[List[str]] = None,
        retrieve_k: int = 50
    ) -> List[List[Tuple[ChunkMetadata, float]]]:
        """Batch hybrid search.
        
        Args:
            queries: List of search queries
            top_k: Number of results per query
            character_names: List of character names to boost
            retrieve_k: Number of candidates to retrieve from each method
            
        Returns:
            List of result lists
        """
        if character_names is None:
            character_names = [None] * len(queries)
        
        results = []
        for query, char_name in zip(queries, character_names):
            results.append(
                self.search(query, top_k, char_name, retrieve_k)
            )
        
        return results
