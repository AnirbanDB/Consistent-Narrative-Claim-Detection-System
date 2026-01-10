"""Claim Decomposition Module.

**PURPOSE:**
Break complex backstory claims into atomic facts for better retrieval.

**WHY DECOMPOSITION:**
- Complex claims like "John was born in Paris and became a sailor at age 20"
  contain multiple facts that should be verified separately
- Atomic claims are easier to match against passages
- Reduces false negatives (missing evidence for one part of compound claim)

**EXAMPLE:**
Input: "Edmond Dantès was imprisoned in Château d'If for 14 years and escaped by switching with a dead body"
Output: [
    "Edmond Dantès was imprisoned in Château d'If",
    "Edmond Dantès was imprisoned for 14 years",
    "Edmond Dantès escaped from prison",
    "Edmond Dantès escaped by switching with a dead body"
]
"""

from typing import List, Optional
import re
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class ClaimDecomposer:
    """Decompose complex claims into atomic facts.
    
    Uses rule-based decomposition with optional LLM enhancement.
    """
    
    def __init__(self, use_llm: bool = False, character_name: str = ""):
        """Initialize decomposer.
        
        Args:
            use_llm: Whether to use LLM for decomposition
            character_name: Name of character for context
        """
        self.use_llm = use_llm
        self.character_name = character_name
        
        # Initialize Groq client if using LLM
        if use_llm:
            api_key = os.getenv("GROQ_API_KEY")
            if api_key and api_key != "your_groq_api_key_here":
                self.client = OpenAI(
                    api_key=api_key,
                    base_url="https://api.groq.com/openai/v1"
                )
                self.model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            else:
                self.client = None
                self.use_llm = False
    
    def decompose(self, claim: str) -> List[str]:
        """Decompose claim into atomic facts.
        
        Args:
            claim: Complex backstory claim
            
        Returns:
            List of atomic claims
        """
        if self.use_llm and self.client:
            return self._decompose_with_llm(claim)
        else:
            return self._decompose_rule_based(claim)
    
    def _decompose_rule_based(self, claim: str) -> List[str]:
        """Rule-based claim decomposition.
        
        Splits on conjunctions and handles common patterns.
        
        Args:
            claim: Complex claim
            
        Returns:
            List of atomic claims
        """
        atomic_claims = []
        
        # Clean the claim
        claim = claim.strip()
        if not claim:
            return [claim] if claim else []
        
        # Split on common conjunctions
        # Pattern: "X and Y", "X, and Y", "X; Y", "X. Y"
        
        # First, split on sentence boundaries
        sentences = re.split(r'(?<=[.!?])\s+', claim)
        
        for sentence in sentences:
            # Split on "and" but be careful with "and" in names
            # e.g., "born and raised" should split, but "Rock and Roll" shouldn't
            
            # Split on ", and" or " and " when followed by a verb indicator
            parts = re.split(r',?\s+and\s+(?=[a-z])', sentence, flags=re.IGNORECASE)
            
            for part in parts:
                part = part.strip()
                if part:
                    # Further split on semicolons
                    sub_parts = [p.strip() for p in part.split(';') if p.strip()]
                    atomic_claims.extend(sub_parts)
        
        # If no decomposition happened, return original
        if not atomic_claims:
            atomic_claims = [claim]
        
        # Add character context if missing
        if self.character_name:
            atomic_claims = self._add_character_context(atomic_claims)
        
        return atomic_claims
    
    def _add_character_context(self, claims: List[str]) -> List[str]:
        """Add character name to claims that lack subject.
        
        Args:
            claims: List of atomic claims
            
        Returns:
            Claims with character context added
        """
        result = []
        for claim in claims:
            # Check if claim starts with a verb (missing subject)
            words = claim.split()
            if words and words[0].lower() in [
                'was', 'is', 'had', 'has', 'became', 'worked', 'lived',
                'married', 'died', 'born', 'escaped', 'killed', 'loved',
                'hated', 'found', 'discovered', 'learned', 'knew'
            ]:
                claim = f"{self.character_name} {claim}"
            result.append(claim)
        return result
    
    def _decompose_with_llm(self, claim: str) -> List[str]:
        """Use LLM for sophisticated claim decomposition.
        
        Args:
            claim: Complex claim
            
        Returns:
            List of atomic claims
        """
        prompt = f"""Break down this character backstory claim into atomic facts.
Each atomic fact should be:
- A single, verifiable statement
- Self-contained (can be verified independently)
- About one specific fact

Character: {self.character_name}
Claim: "{claim}"

Return ONLY a numbered list of atomic facts, nothing else.
Example format:
1. [First atomic fact]
2. [Second atomic fact]

Atomic facts:"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You decompose complex claims into atomic facts. Be precise and concise."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )
            
            # Parse response
            text = response.choices[0].message.content.strip()
            
            # Extract numbered items
            atomic_claims = []
            for line in text.split('\n'):
                # Remove numbering and clean
                cleaned = re.sub(r'^\d+[\.\)]\s*', '', line.strip())
                if cleaned and len(cleaned) > 5:
                    atomic_claims.append(cleaned)
            
            return atomic_claims if atomic_claims else [claim]
            
        except Exception as e:
            print(f"LLM decomposition failed: {e}")
            return self._decompose_rule_based(claim)


def decompose_claim(claim: str, character_name: str = "", use_llm: bool = False) -> List[str]:
    """Convenience function to decompose a claim.
    
    Args:
        claim: Backstory claim
        character_name: Name of character
        use_llm: Whether to use LLM
        
    Returns:
        List of atomic claims
    """
    decomposer = ClaimDecomposer(use_llm=use_llm, character_name=character_name)
    return decomposer.decompose(claim)
