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
                self.logger.info("LLM verifier (Groq/Llama 3.1 8B) initialized successfully")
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
        # Use LLM for complex claims (based on config)
        use_llm_decomposition = (
            self.use_llm and 
            self.llm_verifier and
            len(content) > 100  # Use LLM for longer/complex claims
        )
        
        decomposer = ClaimDecomposer(
            use_llm=use_llm_decomposition,
            character_name=character
        )
        atomic_claims = decomposer.decompose(content)
        
        self.logger.debug(f"Decomposed into {len(atomic_claims)} atomic claims (LLM={use_llm_decomposition})")
        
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
        
        # ===== STEP 5: LLM Reasoning (ALWAYS RUN BOTH) =====
        # NEW: Always run both NLI and LLM, then use ensemble decision
        # This improves accuracy by combining two different verification approaches
        
        llm_result = None
        if self.use_llm and self.llm_verifier:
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
            try:
                llm_result = self.llm_verifier.verify(
                    book_name=book_name,
                    character=character,
                    claim=content,
                    evidence_passages=evidence_for_llm,
                    nli_summary=nli_summary
                )
                self.logger.debug(f"LLM prediction: {llm_result['prediction']} ({llm_result['confidence']:.2f})")
            except Exception as e:
                self.logger.warning(f"LLM verification failed: {e}")
                llm_result = None
        
        # ===== ENSEMBLE DECISION =====
        # Combine NLI and LLM predictions with weighted voting
        if llm_result:
            result = self._ensemble_decision(nli_result, llm_result)
        else:
            # Fallback to NLI only
            result = {
                'prediction': nli_result['prediction'],
                'confidence': nli_result['confidence'],
                'reasoning': nli_result['reasoning'],
                'rationale': nli_result.get('reasoning', 'NLI-based verification')[:100],
                'method': 'nli_only'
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
                'rationale': result.get('rationale', ''),
                'method': result.get('method', '')
            })
        
        result_df = pd.DataFrame(results)
        
        # Merge with original
        output_df = df.copy()
        output_df['predicted_label'] = result_df['prediction']
        output_df['confidence'] = result_df['confidence']
        output_df['reasoning'] = result_df['reasoning']
        output_df['rationale'] = result_df['rationale']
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
            submission_format: If True, save in competition format (id, prediction, rationale)
        """
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if submission_format:
            # Competition submission format: id, prediction (0/1), rationale
            submission_df = df[['id']].copy()
            
            # Convert prediction to 0/1
            submission_df['prediction'] = df['predicted_label'].apply(
                lambda x: 1 if x == 'consistent' else 0
            )
            
            # Add rationale (truncate to reasonable length)
            submission_df['rationale'] = df['rationale'].apply(
                lambda x: str(x)[:200] if pd.notna(x) else 'Verification result'
            )
            
            submission_df.to_csv(output_path, index=False)
            self.logger.info(f"Submission saved: {len(submission_df)} rows, columns: {list(submission_df.columns)}")
        else:
            df.to_csv(output_path, index=False)
        
        self.logger.info(f"Predictions saved to {output_path}")
    
    def _ensemble_decision(self, nli_result: Dict, llm_result: Dict) -> Dict:
        """Combine NLI and LLM predictions using weighted ensemble.
        
        **OPTION 2+3 FIX (Jan 10, 2026):**
        Problem: 45% accuracy, predicting contradict 57 times (should be ~29)
        
        **Option 2 - Rebalanced Weights:**
        - NLI_WEIGHT: 0.25 → 0.60 (trust NLI more - it's less biased)
        - LLM_WEIGHT: 0.75 → 0.40 (reduce LLM - it over-predicts contradict)
        
        **Option 3 - Consistency Bias:**
        - Add 0.20 bias to consistent score (training data is 64% consistent)
        - Require contradict_score > 0.65 to predict contradict
        
        Args:
            nli_result: NLI verification result
            llm_result: LLM verification result
            
        Returns:
            Combined result dictionary
        """
        # Convert to binary (1=consistent, 0=contradict)
        nli_pred = 1 if nli_result['prediction'] == 'consistent' else 0
        
        # Handle LLM prediction (could be int or string)
        if isinstance(llm_result['prediction'], int):
            llm_pred = llm_result['prediction']
        else:
            llm_pred = 1 if llm_result['prediction'] == 'consistent' else 0
        
        nli_conf = nli_result['confidence']
        llm_conf = llm_result['confidence']
        
        # ============ OPTION 2: REBALANCED WEIGHTS ============
        # Equal weight gives best balance between NLI and LLM
        NLI_WEIGHT = 0.55   # Slightly favor NLI (less biased)
        LLM_WEIGHT = 0.45   # LLM provides context
        
        # ============ OPTION 3: CONSISTENCY BIAS (OPTIMAL) ============
        # Tuning results:
        #   Bias=0.20 → 65% acc, 79/1 split (too biased to consistent)
        #   Bias=0.08 → 65% acc, 67/13 split (BEST BALANCE!) ✓
        #   Bias=0.05 → 62.5% acc, 5S7/23 split (too many contradicts)
        CONSISTENCY_BIAS = 0.08      # Optimal value
        CONTRADICT_THRESHOLD = 0.55  # Optimal threshold
        
        # Calculate weighted scores
        consistent_score = (
            nli_pred * nli_conf * NLI_WEIGHT +      # NLI vote for consistent
            llm_pred * llm_conf * LLM_WEIGHT +      # LLM vote for consistent
            CONSISTENCY_BIAS                         # Bias toward consistent
        )
        
        contradict_score = (
            (1 - nli_pred) * nli_conf * NLI_WEIGHT +  # NLI vote for contradict
            (1 - llm_pred) * llm_conf * LLM_WEIGHT    # LLM vote for contradict
        )
        
        # ============ DECISION LOGIC ============
        # Key insight: Balance between catching contradicts and not over-predicting
        
        if nli_pred == llm_pred:
            # BOTH AGREE - trust the consensus strongly
            agreement_status = "AGREED"
            if nli_pred == 1:  # Both say consistent
                final_pred = 'consistent'
                final_conf = min(0.95, (nli_conf + llm_conf) / 2 * 1.05)
            else:  # Both say contradict - TRUST THIS!
                final_pred = 'contradict'
                final_conf = min(0.95, (nli_conf + llm_conf) / 2 * 1.1)  # Boost when both agree contradict
        else:
            # DISAGREE - use weighted scores
            agreement_status = "DISAGREED"
            
            # Apply consistency bias in disagreement
            if consistent_score + CONSISTENCY_BIAS > contradict_score:
                final_pred = 'consistent'
                final_conf = min(0.90, consistent_score)
            else:
                # Only contradict if score is strong enough
                if contradict_score > CONTRADICT_THRESHOLD:
                    final_pred = 'contradict'
                    final_conf = min(0.90, contradict_score)
                else:
                    final_pred = 'consistent'  # Default when uncertain
                    final_conf = 0.55
        
        # Final safety check: require high confidence for contradict
        if final_pred == 'contradict' and final_conf < CONTRADICT_THRESHOLD:
            final_pred = 'consistent'
            final_conf = 0.55
        
        # Generate combined reasoning
        reasoning = f"[Ensemble v2] NLI: {nli_result['prediction']} ({nli_conf:.2f}) | LLM: {llm_result['prediction']} ({llm_conf:.2f}) → {agreement_status}. "
        reasoning += llm_result.get('reasoning', '')[:300]
        
        # Get rationale from LLM result
        rationale = llm_result.get('rationale', llm_result.get('reasoning', 'Ensemble verification')[:100])
        
        return {
            'prediction': final_pred,
            'confidence': round(final_conf, 3),
            'reasoning': reasoning,
            'rationale': rationale,
            'key_evidence': llm_result.get('key_evidence', ''),
            'method': 'ensemble_v2',
            'nli_pred': nli_result['prediction'],
            'llm_pred': llm_result['prediction'],
            'agreement': agreement_status
        }
