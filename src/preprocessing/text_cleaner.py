"""Book text cleaning and preprocessing.

Handles removal of Project Gutenberg headers, normalization, and structure extraction.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass

from ..utils.text_utils import clean_text, extract_sentences


@dataclass
class BookMetadata:
    """Metadata extracted from book."""
    title: str
    author: str = ""
    chapters: List[Tuple[str, int]] = None  # (chapter_title, start_line)
    total_lines: int = 0
    total_sentences: int = 0


class BookCleaner:
    """Clean and preprocess book text files.
    
    This class handles:
    - Removal of Project Gutenberg headers/footers
    - Chapter detection and extraction
    - Text normalization
    - Metadata extraction
    """
    
    def __init__(self, remove_gutenberg: bool = True):
        """Initialize cleaner.
        
        Args:
            remove_gutenberg: Remove Project Gutenberg metadata
        """
        self.remove_gutenberg = remove_gutenberg
        
        # Chapter patterns (common in novels)
        self.chapter_patterns = [
            r'^Chapter\s+(\d+|[IVXLCDM]+)[\.\:]?\s*(.*)$',
            r'^CHAPTER\s+(\d+|[IVXLCDM]+)[\.\:]?\s*(.*)$',
            r'^(\d+|[IVXLCDM]+)\.\s+(.+)$',
        ]
    
    def load_book(self, file_path: str) -> str:
        """Load book from file.
        
        Args:
            file_path: Path to book text file
            
        Returns:
            Raw book text
        """
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    
    def clean_book(self, text: str) -> str:
        """Clean book text.
        
        Args:
            text: Raw book text
            
        Returns:
            Cleaned text
        """
        return clean_text(
            text,
            remove_gutenberg=self.remove_gutenberg,
            normalize_whitespace=True
        )
    
    def extract_chapters(self, text: str) -> Dict[str, str]:
        """Extract chapters from book text.
        
        Args:
            text: Book text
            
        Returns:
            Dictionary mapping chapter titles to chapter text
        """
        lines = text.split('\n')
        chapters = {}
        current_chapter = None
        current_text = []
        
        for line in lines:
            # Check if line is a chapter header
            is_chapter = False
            for pattern in self.chapter_patterns:
                match = re.match(pattern, line.strip())
                if match:
                    # Save previous chapter
                    if current_chapter is not None:
                        chapters[current_chapter] = '\n'.join(current_text).strip()
                    
                    # Start new chapter
                    current_chapter = line.strip()
                    current_text = []
                    is_chapter = True
                    break
            
            if not is_chapter and current_chapter is not None:
                current_text.append(line)
        
        # Save last chapter
        if current_chapter is not None:
            chapters[current_chapter] = '\n'.join(current_text).strip()
        
        # If no chapters found, treat entire book as one chapter
        if not chapters:
            chapters['Full Book'] = text
        
        return chapters
    
    def extract_metadata(self, text: str, book_name: str = "") -> BookMetadata:
        """Extract metadata from book.
        
        Args:
            text: Book text
            book_name: Name of the book
            
        Returns:
            BookMetadata object
        """
        lines = text.split('\n')
        sentences = extract_sentences(text)
        
        # Extract chapters
        chapters = []
        for i, line in enumerate(lines):
            for pattern in self.chapter_patterns:
                if re.match(pattern, line.strip()):
                    chapters.append((line.strip(), i))
                    break
        
        # Try to extract title and author from first few lines
        title = book_name
        author = ""
        
        # Look for common patterns in first 50 lines
        for line in lines[:50]:
            line = line.strip()
            if line.startswith('Title:'):
                title = line.split(':', 1)[1].strip()
            elif line.startswith('Author:'):
                author = line.split(':', 1)[1].strip()
        
        return BookMetadata(
            title=title,
            author=author,
            chapters=chapters,
            total_lines=len(lines),
            total_sentences=len(sentences)
        )
    
    def process_book_file(self, file_path: str) -> Tuple[str, BookMetadata]:
        """Load, clean, and extract metadata from book file.
        
        Args:
            file_path: Path to book file
            
        Returns:
            Tuple of (cleaned_text, metadata)
        """
        # Load
        raw_text = self.load_book(file_path)
        
        # Clean
        cleaned_text = self.clean_book(raw_text)
        
        # Extract metadata
        book_name = Path(file_path).stem
        metadata = self.extract_metadata(cleaned_text, book_name)
        
        return cleaned_text, metadata
