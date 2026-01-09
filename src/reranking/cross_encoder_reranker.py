"""Cross-encoder reranking for precise relevance scoring.

**WHY CROSS-ENCODER:**
- More accurate than bi-encoders for ranking
- Considers query-document interaction (not just similarity)
- Fine-tuned on MS MARCO passage ranking (optimized for our task)

**WHEN TO USE:**
- After initial retrieval to refine top candidates
- Computationally expensive, only use on top-K (e.g., 50) candidates
- Much more accurate than BM25 or dense retrieval alone

**MODEL CHOICE:**
- ms-marco-MiniLM-L-6-v2: Fast, good quality
- Alternative: BAAI/bge-reranker-base (higher quality, slower)
"""

from typing import List, Tuple, Optional
from sentence_transformers import CrossEncoder
import numpy as np

from ..preprocessing.chunker import ChunkMetadata


class CrossEncoderReranker:
    """Rerank retrieved passages using cross-encoder.
    
    Uses a cross-encoder model to score query-passage pairs more accurately
    than bi-encoder (BM25 or dense retrieval) approaches.
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str = "cpu",
        batch_size: int = 16
    ):
        """Initialize cross-encoder reranker.
        
        Args:
            model_name: Name of cross-encoder model
            device: Device to use ('cpu', 'cuda', or 'auto')
            batch_size: Batch size for scoring
        """
        self.model_name = model_name
        self.batch_size = batch_size
        
        # Determine device
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        
        # Load model
        self.model = CrossEncoder(model_name, device=device)
    
    def rerank(
        self,
        query: str,
        chunks: List[ChunkMetadata],
        top_k: Optional[int] = None
    ) -> List[Tuple[ChunkMetadata, float]]:
        """Rerank chunks using cross-encoder.
        
        Args:
            query: Search query
            chunks: List of chunks to rerank (can be list of ChunkMetadata or tuples)
            top_k: Number of top results to return (None = all)
            
        Returns:
            List of (chunk, score) tuples, sorted by score descending
        """
        # Handle both List[ChunkMetadata] and List[Tuple[ChunkMetadata, float]]
        if isinstance(chunks[0], tuple):
            chunk_objects = [chunk for chunk, _ in chunks]
        else:
            chunk_objects = chunks
        
        # Prepare query-passage pairs
        pairs = [[query, chunk.text] for chunk in chunk_objects]
        
        # Score with cross-encoder
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )
        
        # Combine chunks with scores
        results = [
            (chunk, float(score))
            for chunk, score in zip(chunk_objects, scores)
        ]
        
        # Sort by score descending
        results.sort(key=lambda x: x[1], reverse=True)
        
        if top_k is not None:
            results = results[:top_k]
        
        return results
    
    def batch_rerank(
        self,
        queries: List[str],
        chunks_list: List[List[ChunkMetadata]],
        top_k: Optional[int] = None
    ) -> List[List[Tuple[ChunkMetadata, float]]]:
        """Rerank multiple query-chunks pairs.
        
        Args:
            queries: List of queries
            chunks_list: List of chunk lists (one per query)
            top_k: Number of top results per query
            
        Returns:
            List of reranked results
        """
        results = []
        for query, chunks in zip(queries, chunks_list):
            results.append(self.rerank(query, chunks, top_k))
        
        return results
    
    def score_pairs(
        self,
        query_passage_pairs: List[Tuple[str, str]]
    ) -> np.ndarray:
        """Score query-passage pairs.
        
        Args:
            query_passage_pairs: List of (query, passage) tuples
            
        Returns:
            Array of scores
        """
        scores = self.model.predict(
            query_passage_pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )
        
        return scores
