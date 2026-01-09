"""End-to-end RAG pipeline for character backstory verification.

**PIPELINE STAGES:**
1. Query Analysis: Extract book, character, backstory claim
2. Retrieval: Hybrid BM25 + dense retrieval with character boosting
3. Reranking: Cross-encoder reranking of top candidates
4. Verification: NLI-based fact verification
5. Evidence Aggregation: Combine evidence and make final decision

**WHY THIS ARCHITECTURE:**
- Modular: Each stage can be improved independently
- Scalable: Can add more sophisticated components (LLM reasoning, etc.)
- Interpretable: Each stage provides intermediate outputs for debugging
- Accurate: Multi-stage refinement improves precision
"""

from typing import List, Dict, Optional, Tuple
import pandas as pd
from pathlib import Path
import json
from tqdm import tqdm

from ..retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from ..reranking import CrossEncoderReranker
from ..verification import NLIVerifier, EvidenceAggregator
from ..utils.config_loader import Config
from ..utils.logger import get_logger

logger = get_logger()


class RAGPipeline:
    """End-to-end RAG pipeline for character backstory verification.
    
    Orchestrates retrieval, reranking, and verification to classify
    character backstory claims as consistent or contradictory.
    """
    
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        config: Config
    ):
        """Initialize pipeline.
        
        Args:
            bm25_retriever: BM25 retriever instance
            dense_retriever: Dense retriever instance
            config: Configuration object
        """
        self.config = config
        
        # Retrieval
        self.hybrid_retriever = HybridRetriever(
            bm25_retriever=bm25_retriever,
            dense_retriever=dense_retriever,
            bm25_weight=config.retrieval.bm25_weight,
            dense_weight=config.retrieval.dense_weight,
            fusion_method="rrf"
        )
        
        # Reranking
        if config.reranking.enabled:
            logger.info(f"Loading reranker: {config.reranking.model_name}")
            self.reranker = CrossEncoderReranker(
                model_name=config.reranking.model_name,
                device=config.system.device,
                batch_size=config.reranking.batch_size
            )
        else:
            self.reranker = None
        
        # Verification
        if config.verification.enabled:
            logger.info(f"Loading NLI verifier: {config.verification.model_name}")
            self.verifier = NLIVerifier(
                model_name=config.verification.model_name,
                device=config.system.device
            )
            self.evidence_aggregator = EvidenceAggregator(
                min_evidence=config.verification.min_evidence_passages,
                max_evidence=config.verification.max_evidence_passages
            )
        else:
            self.verifier = None
            self.evidence_aggregator = None
    
    def process_single(
        self,
        book_name: str,
        character: str,
        content: str,
        return_evidence: bool = False
    ) -> Dict[str, any]:
        """Process a single backstory claim.
        
        Args:
            book_name: Name of the book
            character: Character name
            content: Backstory content to verify
            return_evidence: Whether to return evidence passages
            
        Returns:
            Dictionary with prediction and metadata
        """
        # Stage 1: Construct query
        # Combine character and content for better retrieval
        query = f"{character}: {content}"
        
        # Stage 2: Hybrid Retrieval
        retrieval_results = self.hybrid_retriever.search(
            query=query,
            top_k=self.config.retrieval.top_k_rerank,
            character_name=character,
            retrieve_k=self.config.retrieval.top_k_retrieval
        )
        
        # Stage 3: Reranking (optional)
        if self.reranker is not None:
            reranked_results = self.reranker.rerank(
                query=content,  # Use content for reranking
                chunks=retrieval_results,
                top_k=self.config.retrieval.top_k_final
            )
        else:
            reranked_results = retrieval_results[:self.config.retrieval.top_k_final]
        
        # Stage 4: NLI Verification
        if self.verifier is not None:
            # Extract passages
            evidence_passages = [chunk.text for chunk, score in reranked_results]
            
            # Verify claim
            verification_result = self.verifier.verify_claim(
                claim=content,
                evidence_passages=evidence_passages
            )
            
            prediction = verification_result['prediction']
            confidence = verification_result['confidence']
            
            # Aggregate evidence
            if self.evidence_aggregator is not None:
                aggregated_evidence = self.evidence_aggregator.aggregate_evidence(
                    retrieval_results=reranked_results,
                    nli_scores=verification_result['evidence_scores']
                )
            else:
                aggregated_evidence = []
        
        else:
            # Fallback: use retrieval scores only
            # Higher score = more relevant = consistent
            avg_score = sum(score for _, score in reranked_results[:5]) / 5
            prediction = 'consistent' if avg_score > 0.5 else 'contradict'
            confidence = avg_score
            aggregated_evidence = []
        
        result = {
            'prediction': prediction,
            'confidence': confidence,
        }
        
        if return_evidence:
            result['evidence'] = aggregated_evidence
            result['retrieval_results'] = [
                {
                    'text': chunk.text[:200] + '...',
                    'score': score,
                    'book': chunk.book_name,
                    'chapter': chunk.chapter
                }
                for chunk, score in reranked_results[:5]
            ]
        
        return result
    
    def process_batch(
        self,
        df: pd.DataFrame,
        return_evidence: bool = False,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """Process a batch of backstory claims.
        
        Args:
            df: DataFrame with columns: book_name, char, content, (label)
            return_evidence: Whether to return evidence
            show_progress: Show progress bar
            
        Returns:
            DataFrame with predictions added
        """
        results = []
        
        iterator = tqdm(df.iterrows(), total=len(df)) if show_progress else df.iterrows()
        
        for idx, row in iterator:
            result = self.process_single(
                book_name=row['book_name'],
                character=row['char'],
                content=row['content'],
                return_evidence=return_evidence
            )
            
            results.append({
                'id': row.get('id', idx),
                'prediction': result['prediction'],
                'confidence': result['confidence']
            })
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Merge with original
        output_df = df.copy()
        output_df['prediction'] = results_df['prediction']
        output_df['confidence'] = results_df['confidence']
        
        return output_df
    
    def evaluate(
        self,
        df: pd.DataFrame,
        label_column: str = 'label'
    ) -> Dict[str, float]:
        """Evaluate pipeline on labeled data.
        
        Args:
            df: DataFrame with predictions and labels
            label_column: Name of label column
            
        Returns:
            Dictionary of metrics
        """
        from ..utils.metrics import compute_metrics
        
        y_true = df[label_column].tolist()
        y_pred = df['prediction'].tolist()
        
        metrics = compute_metrics(y_true, y_pred)
        
        return metrics
    
    def save_predictions(
        self,
        df: pd.DataFrame,
        output_path: str
    ) -> None:
        """Save predictions to file.
        
        Args:
            df: DataFrame with predictions
            output_path: Path to save predictions
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        df.to_csv(output_file, index=False)
        logger.info(f"Predictions saved to {output_path}")
