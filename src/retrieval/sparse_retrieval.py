"""BM25 sparse retrieval.

**WHY BM25:**
- Excellent for exact keyword matching (character names, events)
- Fast and efficient (no GPU needed)
- Interpretable scores
- Works well for factual queries

**IMPLEMENTATION:**
- Uses rank_bm25 library (fast, pure Python)
- Optimized parameters (k1=1.5, b=0.75) from MS MARCO
- Character name boosting for targeted retrieval
"""

from typing import List, Dict, Tuple, Optional
from rank_bm25 import BM25Okapi
import pickle
from pathlib import Path
import numpy as np

from ..preprocessing.chunker import ChunkMetadata
from ..utils.text_utils import tokenize


class BM25Retriever:
    """BM25-based sparse retrieval.
    
    Uses BM25 algorithm for efficient keyword-based retrieval.
    Supports character name boosting and saving/loading indexes.
    """
    
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        character_boost: float = 1.5
    ):
        """Initialize BM25 retriever.
        
        Args:
            k1: BM25 k1 parameter (term frequency saturation)
            b: BM25 b parameter (length normalization)
            character_boost: Boost factor for character mentions
        """
        self.k1 = k1
        self.b = b
        self.character_boost = character_boost
        self.bm25 = None
        self.chunks = []
        self.tokenized_corpus = []
    
    def build_index(self, chunks: List[ChunkMetadata]) -> None:
        """Build BM25 index from chunks.
        
        Args:
            chunks: List of chunk metadata
        """
        self.chunks = chunks
        
        # Tokenize all chunks
        self.tokenized_corpus = [
            tokenize(chunk.text, lowercase=True)
            for chunk in chunks
        ]
        
        # Build BM25 index
        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.k1,
            b=self.b
        )
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        character_name: Optional[str] = None
    ) -> List[Tuple[ChunkMetadata, float]]:
        """Search for relevant chunks.
        
        Args:
            query: Search query
            top_k: Number of results to return
            character_name: Character name to boost (optional)
            
        Returns:
            List of (chunk, score) tuples, sorted by score descending
        """
        if self.bm25 is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Tokenize query
        query_tokens = tokenize(query, lowercase=True)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Apply character boost if specified
        if character_name:
            char_lower = character_name.lower()
            for i, chunk in enumerate(self.chunks):
                # Check if character is mentioned in chunk
                if char_lower in chunk.text.lower():
                    scores[i] *= self.character_boost
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Return chunks with scores
        results = [
            (self.chunks[i], float(scores[i]))
            for i in top_indices
        ]
        
        return results
    
    def batch_search(
        self,
        queries: List[str],
        top_k: int = 10,
        character_names: Optional[List[str]] = None
    ) -> List[List[Tuple[ChunkMetadata, float]]]:
        """Search for multiple queries.
        
        Args:
            queries: List of search queries
            top_k: Number of results per query
            character_names: List of character names to boost (one per query)
            
        Returns:
            List of result lists
        """
        if character_names is None:
            character_names = [None] * len(queries)
        
        results = []
        for query, char_name in zip(queries, character_names):
            results.append(self.search(query, top_k, char_name))
        
        return results
    
    def save_index(self, output_dir: str) -> None:
        """Save BM25 index to disk.
        
        Args:
            output_dir: Directory to save index
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save BM25 index
        with open(output_path / "bm25_index.pkl", 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'tokenized_corpus': self.tokenized_corpus,
                'chunks': self.chunks,
                'k1': self.k1,
                'b': self.b,
                'character_boost': self.character_boost
            }, f)
    
    def load_index(self, index_dir: str) -> None:
        """Load BM25 index from disk.
        
        Args:
            index_dir: Directory containing index
        """
        index_path = Path(index_dir) / "bm25_index.pkl"
        
        with open(index_path, 'rb') as f:
            data = pickle.load(f)
        
        self.bm25 = data['bm25']
        self.tokenized_corpus = data['tokenized_corpus']
        self.chunks = data['chunks']
        self.k1 = data['k1']
        self.b = data['b']
        self.character_boost = data['character_boost']
    
    def get_index_stats(self) -> Dict[str, any]:
        """Get statistics about the index.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'num_chunks': len(self.chunks),
            'avg_doc_length': np.mean([len(doc) for doc in self.tokenized_corpus]),
            'k1': self.k1,
            'b': self.b,
            'character_boost': self.character_boost
        }
