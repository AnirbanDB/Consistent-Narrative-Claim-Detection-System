"""Text processing utilities.

Functions for cleaning, tokenizing, and processing text.
"""

import re
import sys
import unicodedata
from typing import List, Optional
import spacy
from nltk.tokenize import sent_tokenize, word_tokenize
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# Load spaCy model (lazy loading)
_nlp = None


def get_spacy_model(model: str = "en_core_web_sm"):
    """Get spaCy model (lazy loading).
    
    Args:
        model: Name of spaCy model to load
        
    Returns:
        Loaded spaCy model
    """
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(model)
        except OSError:
            # Model not found, download it
            from loguru import logger
            logger.info(f"Downloading spaCy model: {model}")
            import subprocess
            subprocess.run([sys.executable, "-m", "spacy", "download", model], check=True)
            _nlp = spacy.load(model)
    return _nlp


def clean_text(text: str, 
               remove_gutenberg: bool = True,
               normalize_whitespace: bool = True) -> str:
    """Clean and normalize text.
    
    Args:
        text: Input text to clean
        remove_gutenberg: Remove Project Gutenberg headers/footers
        normalize_whitespace: Normalize whitespace
        
    Returns:
        Cleaned text
    """
    if not text:
        return ""
    
    # Remove Project Gutenberg headers and footers
    if remove_gutenberg:
        # Find the start marker
        start_markers = [
            "*** START OF THE PROJECT GUTENBERG EBOOK",
            "*** START OF THIS PROJECT GUTENBERG EBOOK"
        ]
        for marker in start_markers:
            if marker in text:
                text = text.split(marker, 1)[1]
                # Remove the line with the marker
                text = '\n'.join(text.split('\n')[1:])
                break
        
        # Find the end marker
        end_markers = [
            "*** END OF THE PROJECT GUTENBERG EBOOK",
            "*** END OF THIS PROJECT GUTENBERG EBOOK"
        ]
        for marker in end_markers:
            if marker in text:
                text = text.split(marker, 1)[0]
                break
    
    # Normalize unicode
    text = unicodedata.normalize('NFKC', text)
    
    # Fix common OCR/encoding errors
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    
    # Normalize whitespace
    if normalize_whitespace:
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline (paragraph break)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        # Remove leading/trailing whitespace from lines
        text = '\n'.join(line.strip() for line in text.split('\n'))
    
    return text.strip()


def extract_sentences(text: str, use_spacy: bool = False) -> List[str]:
    """Extract sentences from text.
    
    Args:
        text: Input text
        use_spacy: Use spaCy for sentence splitting (more accurate but slower)
        
    Returns:
        List of sentences
    """
    if not text:
        return []
    
    if use_spacy:
        nlp = get_spacy_model()
        doc = nlp(text)
        return [sent.text.strip() for sent in doc.sents]
    else:
        # Use NLTK (faster)
        return [s.strip() for s in sent_tokenize(text) if s.strip()]


def tokenize(text: str, lowercase: bool = True) -> List[str]:
    """Tokenize text into words.
    
    Args:
        text: Input text
        lowercase: Convert to lowercase
        
    Returns:
        List of tokens
    """
    if not text:
        return []
    
    if lowercase:
        text = text.lower()
    
    tokens = word_tokenize(text)
    return tokens


def extract_character_mentions(
    text: str,
    character_name: str,
    window_sentences: int = 2
) -> List[str]:
    """Extract text windows around character mentions.
    
    Args:
        text: Input text
        character_name: Character name to search for
        window_sentences: Number of sentences before/after to include
        
    Returns:
        List of text windows containing character mentions
    """
    sentences = extract_sentences(text)
    mentions = []
    
    # Normalize character name for matching
    char_lower = character_name.lower()
    
    for i, sentence in enumerate(sentences):
        if char_lower in sentence.lower():
            # Extract window
            start_idx = max(0, i - window_sentences)
            end_idx = min(len(sentences), i + window_sentences + 1)
            
            window = ' '.join(sentences[start_idx:end_idx])
            mentions.append(window)
    
    return mentions


def count_tokens(text: str, tokenizer: Optional[callable] = None) -> int:
    """Count number of tokens in text.
    
    Args:
        text: Input text
        tokenizer: Custom tokenizer function (default: word_tokenize)
        
    Returns:
        Number of tokens
    """
    if not text:
        return 0
    
    if tokenizer is None:
        return len(word_tokenize(text))
    else:
        return len(tokenizer(text))


def normalize_character_name(name: str) -> str:
    """Normalize character name for consistent matching.
    
    Args:
        name: Character name
        
    Returns:
        Normalized name
    """
    if not name:
        return ""
    
    # Remove extra whitespace
    name = ' '.join(name.split())
    
    # Common normalizations
    # Handle names like "Tom Ayrton/Ben Joyce" -> extract both
    names = re.split(r'[/,]', name)
    
    return names[0].strip()  # Use primary name
