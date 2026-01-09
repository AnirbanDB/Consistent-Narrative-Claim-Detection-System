"""NLI (Natural Language Inference) based fact verification.

**WHY NLI FOR VERIFICATION:**
- NLI models trained to detect entailment/contradiction
- Perfect for our task: does backstory claim entail/contradict book passage?
- DeBERTa-v3 achieves SOTA on MNLI benchmark

**TASK MAPPING:**
- Premise: Retrieved passage from book
- Hypothesis: Character backstory claim
- Labels: entailment (consistent), contradiction (contradict), neutral

**AGGREGATION STRATEGY:**
- Collect evidence from multiple passages
- Majority voting or weighted voting
- Confidence based on agreement and NLI scores
"""

from typing import List, Dict, Tuple
from sentence_transformers import CrossEncoder
import numpy as np

from ..preprocessing.chunker import ChunkMetadata


class NLIVerifier:
    """NLI-based fact verification for character backstories.
    
    Uses Natural Language Inference to verify if character backstory
    claims are consistent with or contradict retrieved book passages.
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        device: str = "cpu"
    ):
        """Initialize NLI verifier.
        
        Args:
            model_name: Name of NLI cross-encoder model
            device: Device to use ('cpu', 'cuda', or 'auto')
        """
        self.model_name = model_name
        
        # Determine device
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        
        # Load NLI model
        self.model = CrossEncoder(model_name, device=device)
        
        # Label mapping (model-dependent, check model card)
        # For nli-deberta-v3: [contradiction, neutral, entailment]
        self.label_mapping = {
            0: 'contradiction',
            1: 'neutral',
            2: 'entailment'
        }
    
    def verify_claim(
        self,
        claim: str,
        evidence_passages: List[str]
    ) -> Dict[str, any]:
        """Verify claim against evidence passages.
        
        Args:
            claim: Character backstory claim to verify
            evidence_passages: List of retrieved passages
            
        Returns:
            Dictionary with verification results:
            - prediction: 'consistent' or 'contradict'
            - confidence: confidence score (0-1)
            - evidence_scores: list of (passage, label, score) tuples
            - reasoning: explanation of decision
        """
        if not evidence_passages:
            return {
                'prediction': 'neutral',
                'confidence': 0.0,
                'evidence_scores': [],
                'reasoning': 'No evidence passages provided'
            }
        
        # Score each passage against claim
        # Format: premise (passage), hypothesis (claim)
        pairs = [[passage, claim] for passage in evidence_passages]
        
        # Get predictions (returns probabilities for each label)
        predictions = self.model.predict(
            pairs,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # predictions shape: (num_passages, 3) for [contradiction, neutral, entailment]
        evidence_scores = []
        
        for i, (passage, pred) in enumerate(zip(evidence_passages, predictions)):
            # Get label with highest probability
            label_idx = np.argmax(pred)
            label = self.label_mapping[label_idx]
            confidence = float(pred[label_idx])
            
            evidence_scores.append({
                'passage': passage,
                'label': label,
                'confidence': confidence,
                'probabilities': {
                    'contradiction': float(pred[0]),
                    'neutral': float(pred[1]),
                    'entailment': float(pred[2])
                }
            })
        
        # Aggregate scores to make final decision
        final_prediction, final_confidence, reasoning = self._aggregate_evidence(
            evidence_scores
        )
        
        return {
            'prediction': final_prediction,
            'confidence': final_confidence,
            'evidence_scores': evidence_scores,
            'reasoning': reasoning
        }
    
    def _aggregate_evidence(
        self,
        evidence_scores: List[Dict]
    ) -> Tuple[str, float, str]:
        """Aggregate evidence scores to make final decision.
        
        **Strategy:**
        - Count votes for entailment vs contradiction
        - Weight by confidence
        - If strong contradiction found, lean toward 'contradict'
        - If multiple entailments and no contradictions, lean toward 'consistent'
        
        Args:
            evidence_scores: List of evidence score dictionaries
            
        Returns:
            Tuple of (prediction, confidence, reasoning)
        """
        if not evidence_scores:
            return 'neutral', 0.0, 'No evidence'
        
        # Count labels weighted by confidence
        entailment_score = 0.0
        contradiction_score = 0.0
        neutral_score = 0.0
        
        for evidence in evidence_scores:
            label = evidence['label']
            conf = evidence['confidence']
            
            if label == 'entailment':
                entailment_score += conf
            elif label == 'contradiction':
                contradiction_score += conf
            else:
                neutral_score += conf
        
        # Normalize
        total = entailment_score + contradiction_score + neutral_score
        if total > 0:
            entailment_score /= total
            contradiction_score /= total
            neutral_score /= total
        
        # Decision logic
        # If contradiction score is high, predict contradict
        if contradiction_score > 0.3:  # threshold
            prediction = 'contradict'
            confidence = contradiction_score
            reasoning = f"Found contradictory evidence (score: {contradiction_score:.2f})"
        
        # If entailment score is high and low contradiction, predict consistent
        elif entailment_score > 0.4 and contradiction_score < 0.2:
            prediction = 'consistent'
            confidence = entailment_score
            reasoning = f"Found supporting evidence (score: {entailment_score:.2f})"
        
        # If mostly neutral or mixed
        else:
            # Use majority
            if entailment_score > contradiction_score:
                prediction = 'consistent'
                confidence = entailment_score
                reasoning = f"Weak support (ent: {entailment_score:.2f}, con: {contradiction_score:.2f})"
            else:
                prediction = 'contradict'
                confidence = contradiction_score
                reasoning = f"Weak contradiction (ent: {entailment_score:.2f}, con: {contradiction_score:.2f})"
        
        return prediction, confidence, reasoning
    
    def batch_verify(
        self,
        claims: List[str],
        evidence_passages_list: List[List[str]]
    ) -> List[Dict[str, any]]:
        """Verify multiple claims.
        
        Args:
            claims: List of claims to verify
            evidence_passages_list: List of evidence passage lists
            
        Returns:
            List of verification results
        """
        results = []
        for claim, passages in zip(claims, evidence_passages_list):
            results.append(self.verify_claim(claim, passages))
        
        return results
