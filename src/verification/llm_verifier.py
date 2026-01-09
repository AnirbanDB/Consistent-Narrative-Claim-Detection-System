"""LLM-based Reasoning Verifier using Grok.

**PIPELINE POSITION:**
This is the FINAL step (Step 5) after:
1. Claim decomposition → atomic claims
2. Dense retrieval (top-20) → semantic search
3. Cross-encoder reranking → top-5 passages
4. NLI scoring → contradiction/support labels

**WHY LLM FOR FINAL REASONING:**
- Can synthesize evidence from multiple passages
- Handles nuanced cases where NLI is uncertain
- Provides explainable reasoning
- Can detect subtle contradictions humans would catch

**PROMPTING STRATEGY:**
1. System prompt: Expert literary analyst role
2. Context: Book name, character name, retrieved passages with NLI scores
3. Task: Determine if backstory is consistent or contradicts
4. Output: Structured response with reasoning

**GROK API:**
- Uses OpenAI-compatible API format
- Endpoint: https://api.x.ai/v1
- Models: grok-beta, grok-2-latest
"""

from typing import List, Dict, Optional, Tuple
import os
import json
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LLMVerifier:
    """LLM-based verifier using Grok for final reasoning.
    
    Takes aggregated evidence (passages + NLI scores) and uses
    Grok LLM to make the final consistent/contradict decision.
    """
    
    # System prompt defining the LLM's role and expertise
    SYSTEM_PROMPT = """You are an expert literary analyst specializing in character backstory verification.

Your task is to determine if a character backstory claim is CONSISTENT with or CONTRADICTS the source text.

**Your Expertise:**
- Deep understanding of narrative structures
- Ability to detect subtle contradictions
- Careful analysis of character details (names, dates, relationships, events)
- Recognition of paraphrased information

**Important Rules:**
1. Only use the provided passages as evidence
2. If the passages don't contain relevant information, lean toward "consistent" (absence of contradiction)
3. A claim CONTRADICTS only if the text explicitly states something different
4. Pay attention to:
   - Names and spellings
   - Dates and time periods
   - Relationships (family, friends, enemies)
   - Events and their sequence
   - Locations and places
   - Character traits and professions

**Output Format:**
Always respond with a JSON object:
{
    "prediction": "consistent" or "contradict",
    "confidence": 0.0 to 1.0,
    "reasoning": "Step-by-step explanation",
    "key_evidence": "Most relevant quote from passages"
}"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = None,
        temperature: float = 0.1
    ):
        """Initialize LLM verifier.
        
        Args:
            api_key: Grok API key (or from env)
            model: Model name (default: from env or grok-beta)
            temperature: Sampling temperature (lower = more deterministic)
        """
        # Get API key from parameter or environment
        self.api_key = api_key or os.getenv("GROK_API_KEY")
        
        if not self.api_key or self.api_key == "your_grok_api_key_here":
            raise ValueError(
                "Grok API key not found. Please set GROK_API_KEY in .env file.\n"
                "Get your API key from: https://console.x.ai/"
            )
        
        # Initialize client
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.x.ai/v1"
        )
        
        # Model configuration
        self.model = model or os.getenv("GROK_MODEL", "grok-beta")
        self.temperature = temperature
    
    def verify(
        self,
        book_name: str,
        character: str,
        claim: str,
        evidence_passages: List[Dict],
        nli_summary: Dict
    ) -> Dict:
        """Verify claim using LLM reasoning.
        
        Args:
            book_name: Name of the book
            character: Character name
            claim: Backstory claim to verify
            evidence_passages: List of passage dicts with text and scores
            nli_summary: Summary of NLI analysis
            
        Returns:
            Verification result with prediction, confidence, reasoning
        """
        # Build the prompt
        prompt = self._build_prompt(
            book_name=book_name,
            character=character,
            claim=claim,
            evidence_passages=evidence_passages,
            nli_summary=nli_summary
        )
        
        try:
            # Call Grok API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1000,
                response_format={"type": "json_object"}  # Ensure JSON output
            )
            
            # Parse response
            result = self._parse_response(response.choices[0].message.content)
            result['model'] = self.model
            result['raw_response'] = response.choices[0].message.content
            
            return result
            
        except Exception as e:
            # Return fallback result on error
            return {
                'prediction': nli_summary.get('prediction', 'consistent'),
                'confidence': 0.5,
                'reasoning': f"LLM verification failed: {str(e)}. Using NLI fallback.",
                'key_evidence': '',
                'error': str(e)
            }
    
    def _build_prompt(
        self,
        book_name: str,
        character: str,
        claim: str,
        evidence_passages: List[Dict],
        nli_summary: Dict
    ) -> str:
        """Build the verification prompt.
        
        **PROMPTING STRATEGY:**
        1. Clear context (book, character)
        2. The claim to verify
        3. Retrieved passages with relevance scores
        4. NLI pre-analysis hints
        5. Specific instructions for analysis
        
        Args:
            book_name: Book title
            character: Character name
            claim: Claim to verify
            evidence_passages: Retrieved passages with scores
            nli_summary: NLI analysis summary
            
        Returns:
            Formatted prompt string
        """
        # Format passages with their scores
        passages_text = self._format_passages(evidence_passages)
        
        # Format NLI hints
        nli_hints = self._format_nli_hints(nli_summary)
        
        prompt = f"""## Verification Task

**Book:** {book_name}
**Character:** {character}

**Claim to Verify:**
"{claim}"

---

## Retrieved Evidence Passages

{passages_text}

---

## Pre-Analysis (NLI Model)
{nli_hints}

---

## Your Task

Analyze the evidence passages and determine if the claim about {character} is:
- **CONSISTENT**: The passages support the claim OR don't contradict it
- **CONTRADICT**: The passages explicitly state something different from the claim

**Analysis Steps:**
1. Identify what the claim states about {character}
2. Find relevant information in the passages
3. Compare the claim with the passage information
4. Check for explicit contradictions (not just missing info)
5. Make your final decision

**Remember:**
- Missing information is NOT a contradiction
- Only explicit contradictions count as "contradict"
- Be careful with names, dates, and relationships

Provide your response as a JSON object with: prediction, confidence, reasoning, key_evidence"""

        return prompt
    
    def _format_passages(self, evidence_passages: List[Dict]) -> str:
        """Format passages for the prompt.
        
        Args:
            evidence_passages: List of passage dictionaries
            
        Returns:
            Formatted string
        """
        if not evidence_passages:
            return "No relevant passages found."
        
        formatted = []
        for i, passage in enumerate(evidence_passages, 1):
            text = passage.get('text', passage.get('passage', ''))
            score = passage.get('score', passage.get('relevance_score', 0))
            nli_label = passage.get('nli_label', 'unknown')
            nli_conf = passage.get('nli_confidence', 0)
            
            formatted.append(f"""**Passage {i}** (Relevance: {score:.2f})
NLI: {nli_label} ({nli_conf:.2f})
```
{text[:1000]}{'...' if len(text) > 1000 else ''}
```
""")
        
        return "\n".join(formatted)
    
    def _format_nli_hints(self, nli_summary: Dict) -> str:
        """Format NLI summary as hints.
        
        Args:
            nli_summary: NLI analysis summary
            
        Returns:
            Formatted string
        """
        if not nli_summary:
            return "No NLI analysis available."
        
        prediction = nli_summary.get('prediction', 'unknown')
        confidence = nli_summary.get('confidence', 0)
        reasoning = nli_summary.get('reasoning', '')
        
        ent_score = nli_summary.get('entailment_score', 0)
        con_score = nli_summary.get('contradiction_score', 0)
        neu_score = nli_summary.get('neutral_score', 0)
        
        return f"""- **NLI Prediction:** {prediction} (confidence: {confidence:.2f})
- **Score Breakdown:** Entailment={ent_score:.2f}, Contradiction={con_score:.2f}, Neutral={neu_score:.2f}
- **NLI Reasoning:** {reasoning}

Note: NLI is a statistical model. Use your judgment to verify or override its prediction."""
    
    def _parse_response(self, response_text: str) -> Dict:
        """Parse LLM response into structured result.
        
        Args:
            response_text: Raw LLM response
            
        Returns:
            Parsed result dictionary
        """
        try:
            # Try to parse as JSON
            result = json.loads(response_text)
            
            # Normalize prediction
            prediction = result.get('prediction', 'consistent').lower().strip()
            if prediction not in ['consistent', 'contradict']:
                # Handle variations
                if 'contradict' in prediction:
                    prediction = 'contradict'
                else:
                    prediction = 'consistent'
            
            return {
                'prediction': prediction,
                'confidence': float(result.get('confidence', 0.8)),
                'reasoning': result.get('reasoning', ''),
                'key_evidence': result.get('key_evidence', '')
            }
            
        except json.JSONDecodeError:
            # If JSON parsing fails, extract from text
            response_lower = response_text.lower()
            
            if 'contradict' in response_lower:
                prediction = 'contradict'
            else:
                prediction = 'consistent'
            
            return {
                'prediction': prediction,
                'confidence': 0.7,
                'reasoning': response_text[:500],
                'key_evidence': ''
            }
    
    def batch_verify(
        self,
        verification_requests: List[Dict]
    ) -> List[Dict]:
        """Verify multiple claims.
        
        Args:
            verification_requests: List of verification request dicts
            
        Returns:
            List of verification results
        """
        results = []
        for request in verification_requests:
            result = self.verify(
                book_name=request['book_name'],
                character=request['character'],
                claim=request['claim'],
                evidence_passages=request['evidence_passages'],
                nli_summary=request['nli_summary']
            )
            results.append(result)
        
        return results


class HybridVerifier:
    """Hybrid verifier combining NLI and LLM.
    
    Uses NLI for fast initial classification, then LLM for:
    - Low confidence cases
    - Edge cases
    - Providing explanations
    """
    
    def __init__(
        self,
        nli_verifier,
        use_llm: bool = True,
        llm_threshold: float = 0.7
    ):
        """Initialize hybrid verifier.
        
        Args:
            nli_verifier: NLI verifier instance
            use_llm: Whether to use LLM
            llm_threshold: Confidence threshold for LLM fallback
        """
        self.nli_verifier = nli_verifier
        self.use_llm = use_llm
        self.llm_threshold = llm_threshold
        
        # Initialize LLM verifier if enabled
        if use_llm:
            try:
                self.llm_verifier = LLMVerifier()
            except ValueError as e:
                print(f"Warning: {e}")
                print("LLM verification disabled. Using NLI only.")
                self.llm_verifier = None
                self.use_llm = False
        else:
            self.llm_verifier = None
    
    def verify(
        self,
        book_name: str,
        character: str,
        claim: str,
        evidence_passages: List[str],
        passage_scores: List[float] = None
    ) -> Dict:
        """Verify claim using hybrid approach.
        
        Args:
            book_name: Book name
            character: Character name
            claim: Claim to verify
            evidence_passages: Retrieved passages
            passage_scores: Relevance scores for passages
            
        Returns:
            Verification result
        """
        # Step 1: NLI verification
        nli_result = self.nli_verifier.verify_claim(claim, evidence_passages)
        
        # Check if we should use LLM
        use_llm_for_this = (
            self.use_llm and 
            self.llm_verifier and 
            nli_result['confidence'] < self.llm_threshold
        )
        
        if not use_llm_for_this:
            # Return NLI result directly
            return {
                'prediction': nli_result['prediction'],
                'confidence': nli_result['confidence'],
                'reasoning': nli_result['reasoning'],
                'method': 'nli',
                'nli_result': nli_result
            }
        
        # Step 2: Prepare evidence for LLM
        evidence_with_scores = []
        for i, (passage, score_info) in enumerate(zip(
            evidence_passages, 
            nli_result.get('evidence_scores', [{}] * len(evidence_passages))
        )):
            evidence_with_scores.append({
                'text': passage,
                'score': passage_scores[i] if passage_scores else 0.5,
                'nli_label': score_info.get('label', 'neutral'),
                'nli_confidence': score_info.get('confidence', 0.5)
            })
        
        # NLI summary for LLM
        nli_summary = {
            'prediction': nli_result['prediction'],
            'confidence': nli_result['confidence'],
            'reasoning': nli_result['reasoning'],
            'entailment_score': sum(
                1 for e in nli_result.get('evidence_scores', []) 
                if e.get('label') == 'entailment'
            ) / max(len(evidence_passages), 1),
            'contradiction_score': sum(
                1 for e in nli_result.get('evidence_scores', [])
                if e.get('label') == 'contradiction'
            ) / max(len(evidence_passages), 1),
            'neutral_score': sum(
                1 for e in nli_result.get('evidence_scores', [])
                if e.get('label') == 'neutral'
            ) / max(len(evidence_passages), 1)
        }
        
        # Step 3: LLM verification
        llm_result = self.llm_verifier.verify(
            book_name=book_name,
            character=character,
            claim=claim,
            evidence_passages=evidence_with_scores,
            nli_summary=nli_summary
        )
        
        return {
            'prediction': llm_result['prediction'],
            'confidence': llm_result['confidence'],
            'reasoning': llm_result['reasoning'],
            'key_evidence': llm_result.get('key_evidence', ''),
            'method': 'llm',
            'nli_result': nli_result,
            'llm_result': llm_result
        }
