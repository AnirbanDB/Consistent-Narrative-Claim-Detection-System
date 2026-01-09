"""Dense (semantic) retrieval using sentence transformers.

**WHY DENSE RETRIEVAL:**
- Captures semantic similarity beyond exact keywords
- Handles paraphrasing and synonyms
- Better for complex backstory verification (same meaning, different words)

**MODEL CHOICE:**
- all-mpnet-base-v2: Best quality/speed tradeoff (768 dims)
- Alternative: all-MiniLM-L6-v2 (faster, 384 dims)
- Alternative: BAAI/bge-large-en-v1.5 (higher quality, 1024 dims)

**FAISS INDEX:**
- HNSW (Hierarchical Navigable Small World) for fast ANN search
- Works well for <1M vectors (our use case: ~5K chunks)
"""

from typing import List, Tuple, Optional
import numpy as np
import faiss
import pickle
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from ..preprocessing.chunker import ChunkMetadata


class DenseRetriever:
    """Dense retrieval using sentence transformers and FAISS.
    
    Encodes text into dense vectors and uses FAISS for efficient
    approximate nearest neighbor search.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        device: str = "cpu",
        normalize_embeddings: bool = True
    ):
        """Initialize dense retriever.
        
        Args:
            model_name: Name of sentence-transformer model
            device: Device to use ('cpu', 'cuda', or 'auto')
            normalize_embeddings: Normalize embeddings to unit length
        """
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        
        # Determine device
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        
        # Load model
        self.model = SentenceTransformer(model_name, device=device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # Index and chunks
        self.index = None
        self.chunks = []
        self.embeddings = None
    
    def encode_texts(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True
    ) -> np.ndarray:
        """Encode texts into embeddings.
        
        Args:
            texts: List of texts to encode
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            
        Returns:
            Array of embeddings (num_texts, embedding_dim)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings
        )
        
        return embeddings
    
    def build_index(
        self,
        chunks: List[ChunkMetadata],
        batch_size: int = 32
    ) -> None:
        """Build FAISS index from chunks.
        
        Args:
            chunks: List of chunk metadata
            batch_size: Batch size for encoding
        """
        self.chunks = chunks
        
        # Extract texts
        texts = [chunk.text for chunk in chunks]
        
        # Encode texts
        print(f"Encoding {len(texts)} chunks with {self.model_name}...")
        self.embeddings = self.encode_texts(texts, batch_size=batch_size)
        
        # Build FAISS index
        print("Building FAISS index...")
        if self.normalize_embeddings:
            # Use inner product (equivalent to cosine similarity for normalized vectors)
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
            self.index.metric_type = faiss.METRIC_INNER_PRODUCT
        else:
            # Use L2 distance
            self.index = faiss.IndexHNSWFlat(self.embedding_dim, 32)
            self.index.metric_type = faiss.METRIC_L2
        
        # Add vectors to index
        self.index.add(self.embeddings.astype(np.float32))
        
        print(f"Index built with {self.index.ntotal} vectors")
    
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
        if self.index is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Encode query
        query_embedding = self.encode_texts([query], show_progress=False)[0]
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Search
        # Retrieve more candidates if character boost is enabled
        search_k = top_k * 3 if character_name else top_k
        scores, indices = self.index.search(query_embedding, search_k)
        
        # Get results
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx == -1:  # FAISS returns -1 for missing results
                continue
            
            chunk = self.chunks[idx]
            
            # Apply character boost if specified
            if character_name:
                char_lower = character_name.lower()
                if char_lower in chunk.text.lower():
                    score *= 1.5  # Boost factor
            
            results.append((chunk, float(score)))
        
        # Sort by score (descending)
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:top_k]
    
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
        """Save FAISS index and embeddings to disk.
        
        Args:
            output_dir: Directory to save index
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(output_path / "faiss_index.bin"))
        
        # Save embeddings and metadata
        with open(output_path / "dense_index.pkl", 'wb') as f:
            pickle.dump({
                'embeddings': self.embeddings,
                'chunks': self.chunks,
                'model_name': self.model_name,
                'normalize_embeddings': self.normalize_embeddings,
                'embedding_dim': self.embedding_dim
            }, f)
    
    def load_index(self, index_dir: str) -> None:
        """Load FAISS index from disk.
        
        Args:
            index_dir: Directory containing index
        """
        index_path = Path(index_dir)
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path / "faiss_index.bin"))
        
        # Load metadata
        with open(index_path / "dense_index.pkl", 'rb') as f:
            data = pickle.load(f)
        
        self.embeddings = data['embeddings']
        self.chunks = data['chunks']
        self.embedding_dim = data['embedding_dim']
        
        # Note: Model should already be loaded in __init__
        print(f"Loaded index with {self.index.ntotal} vectors")
    
    def get_index_stats(self) -> dict:
        """Get statistics about the index.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'num_chunks': len(self.chunks),
            'embedding_dim': self.embedding_dim,
            'model_name': self.model_name,
            'normalize_embeddings': self.normalize_embeddings,
            'device': self.device
        }
