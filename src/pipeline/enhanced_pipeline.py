"""Enhanced RAG Pipeline with LLM Reasoning.

**5-STEP PIPELINE:**
1. Claim Decomposition → Break into atomic claims
2. Dense Retrieval (top-20) → Semantic search with filters
3. Cross-Encoder Reranking → Reduce to top-5 per claim
4. NLI Scoring → Identify support/contradiction
5. LLM Reasoning → Final decision with Grok

**WHY THIS ARCHITECTURE:**
- Step 1: Handles complex multi-fact claims
- Step 2: Semantic understanding beyond keywords
- Step 3: Precise relevance scoring
- Step 4: Quick contradiction detection
- Step 5: Nuanced reasoning for edge cases

**FLOW:**
```
Claim: "Edmond was a sailor who was imprisoned for 14 years"
    ↓
Step 1: ["Edmond was a sailor", "Edmond was imprisoned for 14 years"]
    ↓
Step 2: Retrieve top-20 passages for each atomic claim
    ↓
Step 3: Rerank to top-5 most relevant
    ↓
Step 4: NLI scores for each passage
    ↓
Step 5: Grok LLM makes final decision with all evidence
    ↓
Output: {"prediction": "consistent", "confidence": 0.92, "reasoning": "..."}
```
"""

from typing import List, Dict, Optional, Tuple
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import numpy as np

from ..retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from ..reranking import CrossEncoderReranker
from ..verification import NLIVerifier
from ..verification.claim_decomposer import ClaimDecomposer
from ..verification.llm_verifier import LLMVerifier, HybridVerifier
from ..utils.config_loader import Config
from ..utils.logger import get_logger


class EnhancedRAGPipeline:
    """Enhanced RAG pipeline with 5-step verification.
    
    Implements the complete pipeline:
    1. Claim decomposition
    2. Dense retrieval (top-20)
    3. Cross-encoder reranking (top-5)
    4. NLI scoring
    5. LLM reasoning (Grok)
    """
    
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        config: Config,
        use_llm: bool = True,
        llm_confidence_threshold: float = 0.7
    ):
        """Initialize enhanced pipeline.
        
        Args:
            bm25_retriever: BM25 retriever instance
            dense_retriever: Dense retriever instance
            config: Configuration object
            use_llm: Whether to use LLM for final reasoning
            llm_confidence_threshold: NLI confidence below which to use LLM
        """
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.config = config
        self.use_llm = use_llm
        self.llm_threshold = llm_confidence_threshold
        
        self.logger = get_logger()
        
        # Initialize hybrid retriever
        self.hybrid_retriever = HybridRetriever(
            bm25_retriever=bm25_retriever,
            dense_retriever=dense_retriever,
            bm25_weight=config.retrieval.bm25_weight,
            dense_weight=config.retrieval.dense_weight
        )
        
        # Initialize cross-encoder reranker
        self.reranker = CrossEncoderReranker(
            model_name=config.reranking.model_name,
            device=config.system.device
        )
        
        # Initialize NLI verifier
        self.nli_verifier = NLIVerifier(
            model_name=config.verification.model_name,
            device=config.system.device
        )
        
        # Initialize LLM verifier (if enabled)
        if use_llm:
            try:
                self.llm_verifier = LLMVerifier()
                self.logger.info("LLM verifier (Grok) initialized successfully")
            except ValueError as e:
                self.logger.warning(f"LLM verifier disabled: {e}")
                self.llm_verifier = None
                self.use_llm = False
        else:
            self.llm_verifier = None
        
        # Pipeline parameters
        self.top_k_retrieval = 20  # Step 2: Dense retrieval
        self.top_k_rerank = 5      # Step 3: After cross-encoder
        
    def process_single(
        self,
        book_name: str,
        character: str,
        content: str,
        return_evidence: bool = False
    ) -> Dict:
        """Process a single verification request through 5-step pipeline.
        
        Args:
            book_name: Name of the book
            character: Character name
            content: Backstory claim to verify
            return_evidence: Whether to return detailed evidence
            
        Returns:
            Verification result dictionary
        """
        result = {
            'prediction': 'consistent',
            'confidence': 0.0,
            'reasoning': '',
            'method': ''
        }
        
        # ===== STEP 1: Claim Decomposition =====
        decomposer = ClaimDecomposer(
            use_llm=False,  # Use rule-based for speed
            character_name=character
        )
        atomic_claims = decomposer.decompose(content)
        
        self.logger.debug(f"Decomposed into {len(atomic_claims)} atomic claims")
        
        # ===== STEP 2: Dense Retrieval (top-20) =====
        all_passages = []
        all_scores = []
        
        for claim in atomic_claims:
            # Build query with character context
            query = f"{character}: {claim}"
            
            # Retrieve with character boost
            retrieval_results = self.hybrid_retriever.search(
                query=query,
                character_name=character,
                top_k=self.top_k_retrieval
            )
            
            for chunk, score in retrieval_results:
                # Filter by book name
                if book_name.lower() in chunk.book_name.lower() or \
                   chunk.book_name.lower() in book_name.lower():
                    all_passages.append(chunk)
                    all_scores.append(score)
        
        if not all_passages:
            # No passages found - return default
            return {
                'prediction': 'consistent',
                'confidence': 0.5,
                'reasoning': 'No relevant passages found in book',
                'method': 'no_evidence'
            }
        
        # Deduplicate passages
        seen_texts = set()
        unique_passages = []
        unique_scores = []
        
        for chunk, score in zip(all_passages, all_scores):
            text_hash = hash(chunk.text[:200])
            if text_hash not in seen_texts:
                seen_texts.add(text_hash)
                unique_passages.append(chunk)
                unique_scores.append(score)
        
        # Take top-20 unique passages
        sorted_indices = np.argsort(unique_scores)[::-1][:self.top_k_retrieval]
        top_passages = [unique_passages[i] for i in sorted_indices]
        top_scores = [unique_scores[i] for i in sorted_indices]
        
        self.logger.debug(f"Retrieved {len(top_passages)} unique passages")
        
        # ===== STEP 3: Cross-Encoder Reranking (top-5) =====
        reranked_results = self.reranker.rerank(
            query=content,  # Use full claim for reranking
            chunks=list(zip(top_passages, top_scores)),
            top_k=self.top_k_rerank
        )
        
        reranked_passages = [chunk for chunk, score in reranked_results]
        reranked_scores = [score for chunk, score in reranked_results]
        
        self.logger.debug(f"Reranked to {len(reranked_passages)} passages")
        
        # ===== STEP 4: NLI Scoring =====
        evidence_texts = [chunk.text for chunk in reranked_passages]
        
        nli_result = self.nli_verifier.verify_claim(
            claim=content,
            evidence_passages=evidence_texts
        )
        
        self.logger.debug(f"NLI prediction: {nli_result['prediction']} ({nli_result['confidence']:.2f})")
        
        # ===== STEP 5: LLM Reasoning (if needed) =====
        # Use LLM if:
        # 1. LLM is enabled and available
        # 2. NLI confidence is below threshold
        
        use_llm_for_this = (
            self.use_llm and 
            self.llm_verifier and
            nli_result['confidence'] < self.llm_threshold
        )
        
        if use_llm_for_this:
            # Prepare evidence for LLM
            evidence_for_llm = []
            for i, (chunk, score) in enumerate(zip(reranked_passages, reranked_scores)):
                nli_score = nli_result['evidence_scores'][i] if i < len(nli_result['evidence_scores']) else {}
                evidence_for_llm.append({
                    'text': chunk.text,
                    'score': score,
                    'nli_label': nli_score.get('label', 'neutral'),
                    'nli_confidence': nli_score.get('confidence', 0.5)
                })
            
            # Prepare NLI summary
            nli_summary = {
                'prediction': nli_result['prediction'],
                'confidence': nli_result['confidence'],
                'reasoning': nli_result['reasoning']
            }
            
            # Call LLM
            llm_result = self.llm_verifier.verify(
                book_name=book_name,
                character=character,
                claim=content,
                evidence_passages=evidence_for_llm,
                nli_summary=nli_summary
            )
            
            result = {
                'prediction': llm_result['prediction'],
                'confidence': llm_result['confidence'],
                'reasoning': llm_result['reasoning'],
                'key_evidence': llm_result.get('key_evidence', ''),
                'method': 'llm'
            }
            
            self.logger.debug(f"LLM prediction: {result['prediction']} ({result['confidence']:.2f})")
            
        else:
            # Use NLI result directly
            result = {
                'prediction': nli_result['prediction'],
                'confidence': nli_result['confidence'],
                'reasoning': nli_result['reasoning'],
                'method': 'nli'
            }
        
        # Add evidence if requested
        if return_evidence:
            result['evidence'] = {
                'atomic_claims': atomic_claims,
                'passages': [
                    {
                        'text': chunk.text[:500],
                        'book': chunk.book_name,
                        'score': score
                    }
                    for chunk, score in zip(reranked_passages, reranked_scores)
                ],
                'nli_scores': nli_result['evidence_scores']
            }
        
        return result
    
    def process_batch(
        self,
        df: pd.DataFrame,
        return_evidence: bool = False,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """Process batch of verification requests.
        
        Args:
            df: DataFrame with columns: book_name, character, content
            return_evidence: Whether to return evidence
            show_progress: Show progress bar
            
        Returns:
            DataFrame with predictions
        """
        results = []
        
        iterator = tqdm(df.iterrows(), total=len(df), desc="Processing") if show_progress else df.iterrows()
        
        for idx, row in iterator:
            # Handle column name variations ('char' vs 'character')
            character = row.get('character', row.get('char', 'Unknown'))
            
            result = self.process_single(
                book_name=row['book_name'],
                character=character,
                content=row['content'],
                return_evidence=return_evidence
            )
            
            results.append({
                'id': row.get('id', idx),
                'prediction': result['prediction'],
                'confidence': result['confidence'],
                'reasoning': result.get('reasoning', ''),
                'method': result.get('method', '')
            })
        
        result_df = pd.DataFrame(results)
        
        # Merge with original
        output_df = df.copy()
        output_df['predicted_label'] = result_df['prediction']
        output_df['confidence'] = result_df['confidence']
        output_df['reasoning'] = result_df['reasoning']
        output_df['method'] = result_df['method']
        
        return output_df
    
    def evaluate(
        self,
        df: pd.DataFrame,
        label_column: str = 'label'
    ) -> Dict[str, float]:
        """Evaluate pipeline on labeled data.
        
        Args:
            df: DataFrame with predictions and labels
            label_column: Column name for true labels
            
        Returns:
            Metrics dictionary
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        y_true = df[label_column].values
        y_pred = df['predicted_label'].values
        
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, pos_label='consistent', average='binary'),
            'recall': recall_score(y_true, y_pred, pos_label='consistent', average='binary'),
            'f1': f1_score(y_true, y_pred, pos_label='consistent', average='binary')
        }
    
    def save_predictions(
        self,
        df: pd.DataFrame,
        output_path: str,
        submission_format: bool = False
    ):
        """Save predictions to file.
        
        Args:
            df: DataFrame with predictions
            output_path: Output file path
            submission_format: If True, save only id and label columns
        """
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if submission_format:
            submission_df = df[['id', 'predicted_label']].copy()
            submission_df.columns = ['id', 'label']
            submission_df.to_csv(output_path, index=False)
        else:
            df.to_csv(output_path, index=False)
        
        self.logger.info(f"Predictions saved to {output_path}")
