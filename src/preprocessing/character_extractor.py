"""Character extraction from dataset.

Extracts unique character names from the training data to enable
character-aware chunking and retrieval.
"""

from typing import List, Set, Dict
import pandas as pd
from pathlib import Path
import json


class CharacterExtractor:
    """Extract and manage character names from dataset."""
    
    def __init__(self):
        """Initialize extractor."""
        self.characters = set()
        self.book_characters = {}  # Map book -> characters
    
    def extract_from_csv(self, csv_path: str) -> Set[str]:
        """Extract character names from CSV file.
        
        Args:
            csv_path: Path to CSV file with 'char' column
            
        Returns:
            Set of unique character names
        """
        df = pd.read_csv(csv_path)
        
        if 'char' not in df.columns:
            raise ValueError("CSV must have 'char' column")
        
        # Extract unique characters
        characters = set()
        for char in df['char'].dropna().unique():
            char = char.strip()
            if char:
                characters.add(char)
        
        # Also track by book
        if 'book_name' in df.columns:
            for book in df['book_name'].unique():
                book_chars = df[df['book_name'] == book]['char'].dropna().unique()
                self.book_characters[book] = list(book_chars)
        
        self.characters.update(characters)
        return characters
    
    def get_all_characters(self) -> List[str]:
        """Get all extracted character names.
        
        Returns:
            Sorted list of character names
        """
        return sorted(list(self.characters))
    
    def get_characters_for_book(self, book_name: str) -> List[str]:
        """Get characters for a specific book.
        
        Args:
            book_name: Name of the book
            
        Returns:
            List of character names in that book
        """
        return self.book_characters.get(book_name, [])
    
    def save(self, output_path: str) -> None:
        """Save character list to file.
        
        Args:
            output_path: Path to save character list
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        data = {
            'all_characters': self.get_all_characters(),
            'book_characters': self.book_characters
        }
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    @staticmethod
    def load(input_path: str) -> 'CharacterExtractor':
        """Load character list from file.
        
        Args:
            input_path: Path to character list file
            
        Returns:
            CharacterExtractor instance
        """
        extractor = CharacterExtractor()
        
        with open(input_path, 'r') as f:
            data = json.load(f)
        
        extractor.characters = set(data['all_characters'])
        extractor.book_characters = data['book_characters']
        
        return extractor
