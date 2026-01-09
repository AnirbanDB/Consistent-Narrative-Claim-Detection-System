"""Semantic chunking with character-awareness.

**WHY THIS APPROACH:**
- Fixed-size chunking loses semantic boundaries (splits mid-sentence/paragraph)
- Character backstories span multiple sentences, need coherent context
- Overlapping chunks ensure no information is lost at boundaries
- Metadata enables targeted retrieval and filtering

**INNOVATIONS:**
1. Sentence-boundary aware chunking (never split mid-sentence)
2. Character mention extraction for character-focused retrieval
3. Semantic overlap (last sentences of chunk N = first sentences of chunk N+1)
4. Rich metadata (chapter, position, characters mentioned)
"""

from dataclasses import dataclass
from typing import List, Dict, Set, Optional
import numpy as np
from pathlib import Path
import json

from ..utils.text_utils import extract_sentences, count_tokens, tokenize


@dataclass
class ChunkMetadata:
    """Metadata for a text chunk."""
    chunk_id: str
    book_name: str
    chapter: str
    chunk_index: int
    start_sentence: int
    end_sentence: int
    num_tokens: int
    characters_mentioned: List[str]
    text: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'chunk_id': self.chunk_id,
            'book_name': self.book_name,
            'chapter': self.chapter,
            'chunk_index': self.chunk_index,
            'start_sentence': self.start_sentence,
            'end_sentence': self.end_sentence,
            'num_tokens': self.num_tokens,
            'characters_mentioned': self.characters_mentioned,
            'text': self.text
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'ChunkMetadata':
        """Create from dictionary."""
        return cls(**data)


class SemanticChunker:
    """Chunk text into semantically meaningful units.
    
    **Strategy:**
    - Use sentence boundaries to preserve semantic coherence
    - Target chunk size in tokens, but respect sentence boundaries
    - Overlap sentences between chunks to prevent information loss
    - Extract character mentions for targeted retrieval
    """
    
    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 100,
        min_chunk_size: int = 100,
        character_names: Optional[List[str]] = None
    ):
        """Initialize chunker.
        
        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks in tokens
            min_chunk_size: Minimum chunk size in tokens
            character_names: List of character names to track
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.character_names = character_names or []
        
        # Normalize character names for matching
        self.character_names_lower = [name.lower() for name in self.character_names]
    
    def chunk_text(
        self,
        text: str,
        book_name: str = "",
        chapter: str = "Full Book"
    ) -> List[ChunkMetadata]:
        """Chunk text into semantic units.
        
        Args:
            text: Input text to chunk
            book_name: Name of the book
            chapter: Chapter name/number
            
        Returns:
            List of ChunkMetadata objects
        """
        # Extract sentences
        sentences = extract_sentences(text)
        
        if not sentences:
            return []
        
        # Calculate tokens per sentence
        sentence_tokens = [count_tokens(sent) for sent in sentences]
        
        chunks = []
        chunk_index = 0
        sent_idx = 0
        
        while sent_idx < len(sentences):
            # Accumulate sentences until we reach chunk_size
            chunk_sentences = []
            chunk_token_count = 0
            start_sent_idx = sent_idx
            
            while sent_idx < len(sentences):
                sent_tokens = sentence_tokens[sent_idx]
                
                # Check if adding this sentence would exceed chunk_size
                if chunk_token_count + sent_tokens > self.chunk_size and chunk_sentences:
                    break
                
                chunk_sentences.append(sentences[sent_idx])
                chunk_token_count += sent_tokens
                sent_idx += 1
                
                # If we've reached a good chunk size, stop
                if chunk_token_count >= self.chunk_size:
                    break
            
            # Create chunk if it meets minimum size
            if chunk_token_count >= self.min_chunk_size or sent_idx >= len(sentences):
                chunk_text = ' '.join(chunk_sentences)
                
                # Extract character mentions
                characters = self._extract_character_mentions(chunk_text)
                
                # Create metadata
                chunk_id = f"{book_name}_{chapter}_chunk_{chunk_index}"
                metadata = ChunkMetadata(
                    chunk_id=chunk_id,
                    book_name=book_name,
                    chapter=chapter,
                    chunk_index=chunk_index,
                    start_sentence=start_sent_idx,
                    end_sentence=sent_idx - 1,
                    num_tokens=chunk_token_count,
                    characters_mentioned=characters,
                    text=chunk_text
                )
                
                chunks.append(metadata)
                chunk_index += 1
            
            # Calculate overlap: move back to create overlap
            if sent_idx < len(sentences):
                # Calculate how many sentences to go back
                overlap_tokens = 0
                overlap_sentences = 0
                
                # Don't go back further than half the chunk (prevent infinite loop)
                max_overlap_sentences = max(1, (sent_idx - start_sent_idx) // 2)
                
                for i in range(sent_idx - 1, start_sent_idx - 1, -1):
                    if overlap_sentences >= max_overlap_sentences:
                        break
                    if overlap_tokens + sentence_tokens[i] <= self.chunk_overlap:
                        overlap_tokens += sentence_tokens[i]
                        overlap_sentences += 1
                    else:
                        break
                
                # Move back for overlap, but ensure we always advance by at least 1
                sent_idx -= overlap_sentences
                if sent_idx <= start_sent_idx:
                    sent_idx = start_sent_idx + 1  # Ensure forward progress
        
        return chunks
    
    def chunk_chapters(
        self,
        chapters: Dict[str, str],
        book_name: str = ""
    ) -> List[ChunkMetadata]:
        """Chunk multiple chapters.
        
        Args:
            chapters: Dictionary mapping chapter names to chapter text
            book_name: Name of the book
            
        Returns:
            List of ChunkMetadata objects for all chapters
        """
        all_chunks = []
        
        for chapter_name, chapter_text in chapters.items():
            chunks = self.chunk_text(
                text=chapter_text,
                book_name=book_name,
                chapter=chapter_name
            )
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def _extract_character_mentions(self, text: str) -> List[str]:
        """Extract character mentions from text.
        
        Args:
            text: Input text
            
        Returns:
            List of character names mentioned in text
        """
        text_lower = text.lower()
        mentioned = []
        
        for char_name, char_lower in zip(self.character_names, self.character_names_lower):
            if char_lower in text_lower:
                mentioned.append(char_name)
        
        return mentioned
    
    def save_chunks(self, chunks: List[ChunkMetadata], output_dir: str) -> None:
        """Save chunks to disk.
        
        Args:
            chunks: List of chunk metadata
            output_dir: Directory to save chunks
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save as JSONL (one chunk per line)
        chunks_file = output_path / "chunks.jsonl"
        with open(chunks_file, 'w') as f:
            for chunk in chunks:
                f.write(json.dumps(chunk.to_dict()) + '\n')
        
        # Save summary statistics
        stats = {
            'total_chunks': len(chunks),
            'avg_tokens': np.mean([c.num_tokens for c in chunks]),
            'min_tokens': min([c.num_tokens for c in chunks]),
            'max_tokens': max([c.num_tokens for c in chunks]),
            'books': list(set([c.book_name for c in chunks])),
            'total_characters_tracked': len(self.character_names)
        }
        
        stats_file = output_path / "chunk_stats.json"
        with open(stats_file, 'w') as f:
            json.dumps(stats, f, indent=2)
    
    @staticmethod
    def load_chunks(chunks_dir: str) -> List[ChunkMetadata]:
        """Load chunks from disk.
        
        Args:
            chunks_dir: Directory containing chunks
            
        Returns:
            List of chunk metadata
        """
        chunks_file = Path(chunks_dir) / "chunks.jsonl"
        chunks = []
        
        with open(chunks_file, 'r') as f:
            for line in f:
                data = json.loads(line)
                chunks.append(ChunkMetadata.from_dict(data))
        
        return chunks
