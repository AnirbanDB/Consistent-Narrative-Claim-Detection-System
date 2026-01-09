"""
Step 1: Preprocess books and build chunks.

This script:
1. Loads book text files
2. Cleans and normalizes text
3. Extracts character names from train.csv
4. Chunks books using semantic boundaries
5. Saves chunks with metadata

Usage:
    python scripts/01_preprocess_books.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing import BookCleaner, SemanticChunker, CharacterExtractor
from src.utils import load_config, setup_logger, get_logger
import json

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
    logger.info("STEP 1: Preprocessing Books")
    logger.info("="*60)
    
    # Step 1: Extract character names from train.csv
    logger.info("Extracting character names from training data...")
    char_extractor = CharacterExtractor()
    char_extractor.extract_from_csv(config.data.train_file)
    
    all_characters = char_extractor.get_all_characters()
    logger.info(f"Found {len(all_characters)} unique characters")
    
    # Save character list
    char_file = Path(config.data.processed_dir) / "metadata" / "characters.json"
    char_extractor.save(str(char_file))
    logger.info(f"Saved character list to {char_file}")
    
    # Step 2: Load and clean books
    logger.info("\nLoading and cleaning books...")
    cleaner = BookCleaner(remove_gutenberg=config.preprocessing.remove_gutenberg_headers)
    
    books_dir = Path(config.data.books_dir)
    book_files = list(books_dir.glob("*.txt"))
    
    logger.info(f"Found {len(book_files)} book files")
    
    all_chunks = []
    
    for book_file in book_files:
        logger.info(f"\nProcessing: {book_file.name}")
        
        # Clean book
        cleaned_text, metadata = cleaner.process_book_file(str(book_file))
        
        logger.info(f"  Title: {metadata.title}")
        logger.info(f"  Total lines: {metadata.total_lines}")
        logger.info(f"  Total sentences: {metadata.total_sentences}")
        logger.info(f"  Chapters detected: {len(metadata.chapters)}")
        
        # Extract chapters
        chapters = cleaner.extract_chapters(cleaned_text)
        logger.info(f"  Extracted {len(chapters)} chapters")
        
        # Get characters for this book
        book_name = metadata.title
        book_characters = char_extractor.get_characters_for_book(book_name)
        
        if not book_characters:
            # If no book-specific characters, use all
            book_characters = all_characters
        
        logger.info(f"  Tracking {len(book_characters)} characters")
        
        # Step 3: Chunk the book
        logger.info("  Chunking book...")
        chunker = SemanticChunker(
            chunk_size=config.preprocessing.chunk_size,
            chunk_overlap=config.preprocessing.chunk_overlap,
            min_chunk_size=config.preprocessing.min_chunk_size,
            character_names=book_characters
        )
        
        chunks = chunker.chunk_chapters(chapters, book_name=book_name)
        logger.info(f"  Created {len(chunks)} chunks")
        
        # Statistics
        avg_tokens = sum(c.num_tokens for c in chunks) / len(chunks)
        logger.info(f"  Average chunk size: {avg_tokens:.1f} tokens")
        
        all_chunks.extend(chunks)
    
    # Step 4: Save all chunks
    logger.info(f"\nTotal chunks created: {len(all_chunks)}")
    
    chunks_dir = Path(config.data.processed_dir) / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    
    # Save using chunker method
    chunker.save_chunks(all_chunks, str(chunks_dir))
    
    logger.info(f"Chunks saved to {chunks_dir}")
    
    # Save summary
    summary = {
        'total_chunks': len(all_chunks),
        'total_characters': len(all_characters),
        'books_processed': len(book_files),
        'config': {
            'chunk_size': config.preprocessing.chunk_size,
            'chunk_overlap': config.preprocessing.chunk_overlap,
            'min_chunk_size': config.preprocessing.min_chunk_size
        }
    }
    
    summary_file = chunks_dir / "preprocessing_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"\nPreprocessing complete! Summary saved to {summary_file}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
