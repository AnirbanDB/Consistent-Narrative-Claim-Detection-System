"""Evidence aggregation utilities.

Combines retrieved passages and NLI scores to extract
the most relevant evidence for decision making.
"""

from typing import List, Dict, Tuple
import numpy as np

from ..preprocessing.chunker import ChunkMetadata


class EvidenceAggregator:
    """Aggregate and rank evidence passages."""
    
    def __init__(
        self,
        min_evidence: int = 3,
        max_evidence: int = 10
    ):
        """Initialize evidence aggregator.
        
        Args:
            min_evidence: Minimum number of evidence passages
            max_evidence: Maximum number of evidence passages
        """
        self.min_evidence = min_evidence
        self.max_evidence = max_evidence
    
    def aggregate_evidence(
        self,
        retrieval_results: List[Tuple[ChunkMetadata, float]],
        nli_scores: List[Dict] = None
    ) -> List[Dict[str, any]]:
        """Aggregate evidence from retrieval and NLI.
        
        Args:
            retrieval_results: List of (chunk, retrieval_score) tuples
            nli_scores: List of NLI score dictionaries (optional)
            
        Returns:
            List of evidence dictionaries with combined scores
        """
        evidence = []
        
        for i, (chunk, retrieval_score) in enumerate(retrieval_results):
            evidence_item = {
                'chunk_id': chunk.chunk_id,
                'text': chunk.text,
                'book': chunk.book_name,
                'chapter': chunk.chapter,
                'retrieval_score': retrieval_score,
                'rank': i + 1
            }
            
            # Add NLI scores if available
            if nli_scores and i < len(nli_scores):
                nli_item = nli_scores[i]
                evidence_item['nli_label'] = nli_item['label']
                evidence_item['nli_confidence'] = nli_item['confidence']
                evidence_item['nli_probabilities'] = nli_item['probabilities']
                
                # Combined score (retrieval + NLI)
                # Normalize retrieval score to 0-1 range
                evidence_item['combined_score'] = (
                    0.4 * retrieval_score + 
                    0.6 * nli_item['confidence']
                )
            else:
                evidence_item['combined_score'] = retrieval_score
            
            evidence.append(evidence_item)
        
        # Sort by combined score
        evidence.sort(key=lambda x: x['combined_score'], reverse=True)
        
        # Return top evidence
        return evidence[:self.max_evidence]
    
    def extract_supporting_evidence(
        self,
        evidence: List[Dict[str, any]],
        prediction: str
    ) -> List[str]:
        """Extract passages that support the prediction.
        
        Args:
            evidence: List of evidence dictionaries
            prediction: Prediction label ('consistent' or 'contradict')
            
        Returns:
            List of supporting passage texts
        """
        supporting = []
        
        target_label = 'entailment' if prediction == 'consistent' else 'contradiction'
        
        for item in evidence:
            if 'nli_label' in item and item['nli_label'] == target_label:
                supporting.append(item['text'])
        
        return supporting
    
    def get_confidence_score(
        self,
        evidence: List[Dict[str, any]],
        prediction: str
    ) -> float:
        """Calculate overall confidence score.
        
        Args:
            evidence: List of evidence dictionaries
            prediction: Prediction label
            
        Returns:
            Confidence score (0-1)
        """
        if not evidence:
            return 0.0
        
        target_label = 'entailment' if prediction == 'consistent' else 'contradiction'
        
        # Calculate weighted average of NLI confidences for supporting evidence
        supporting_confidences = []
        for item in evidence:
            if 'nli_label' in item and item['nli_label'] == target_label:
                supporting_confidences.append(item['nli_confidence'])
        
        if supporting_confidences:
            return float(np.mean(supporting_confidences))
        else:
            return 0.0
