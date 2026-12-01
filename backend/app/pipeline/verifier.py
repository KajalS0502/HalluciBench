import re
from typing import List, Optional, Tuple
import numpy as np
from app.pipeline.base import BaseNLIVerifier
from app.schemas.experiment import EvidenceSnippet, FeedbackClaim
from app.core.config import settings
from app.core.logger import logger

# Lazy model initialization for Sentence Transformers
_sentence_model = None

def get_sentence_transformer():
    global _sentence_model
    if _sentence_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"[Verifier] Loading Sentence Transformer model '{settings.SEMANTIC_MODEL_NAME}'...")
            _sentence_model = SentenceTransformer(settings.SEMANTIC_MODEL_NAME)
            logger.info(f"[Verifier] Sentence Transformer '{settings.SEMANTIC_MODEL_NAME}' loaded successfully.")
        except Exception as e:
            logger.warning(f"[Verifier] Could not load SentenceTransformer ('{e}'). Using fallback similarity calculator.")
            _sentence_model = False
    return _sentence_model


class HybridClaimVerifier(BaseNLIVerifier):
    """
    Phase 3A Hybrid Claim Verification Engine.
    Combines Semantic Embedding Similarity (all-MiniLM-L6-v2) and Lexical Matching (RapidFuzz).
    Determines SUPPORTED, UNSUPPORTED, or CONTRADICTION status with exact threshold evaluation.
    """

    def _compute_lexical_similarity(self, text1: str, text2: str) -> float:
        """Computes normalized lexical similarity in range [0.0, 1.0] using RapidFuzz."""
        try:
            from rapidfuzz import fuzz
            ratio = fuzz.token_set_ratio(text1.lower(), text2.lower())
            return round(ratio / 100.0, 4)
        except Exception:
            # Fallback word-intersection Jaccard similarity
            words1 = set(re.findall(r'\w+', text1.lower()))
            words2 = set(re.findall(r'\w+', text2.lower()))
            if not words1 or not words2:
                return 0.0
            intersection = words1.intersection(words2)
            union = words1.union(words2)
            return round(len(intersection) / len(union), 4)

    def _compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """Computes cosine semantic embedding similarity in range [0.0, 1.0]."""
        model = get_sentence_transformer()
        if model:
            try:
                embeddings = model.encode([text1, text2], normalize_embeddings=True)
                cosine_sim = float(np.dot(embeddings[0], embeddings[1]))
                return round(max(0.0, min(1.0, cosine_sim)), 4)
            except Exception as e:
                logger.warning(f"[Verifier] Embedding calculation fallback due to: {e}")
        
        # Fallback heuristic similarity if model loading is unavailable
        return self._compute_lexical_similarity(text1, text2)

    def _check_contradiction_hook(self, claim: str, evidence_text: str, combined_score: float) -> bool:
        """
        Architecture hook for Contradiction Detection.
        Checks for semantic overlap combined with explicit negation flips.
        Note: Full Cross-Encoder / NLI (DeBERTa-MNLI) verification will be integrated in Phase 3B.
        """
        if combined_score < settings.FINAL_CONTRADICTION_THRESHOLD:
            return False

        negation_words = {"not", "never", "no", "cannot", "contraindicated", "avoid", "prohibited", "neither"}
        claim_words = set(re.findall(r'\w+', claim.lower()))
        evidence_words = set(re.findall(r'\w+', evidence_text.lower()))

        claim_has_neg = bool(claim_words.intersection(negation_words))
        evidence_has_neg = bool(evidence_words.intersection(negation_words))

        # Explicit polarity flip detection
        return (claim_has_neg != evidence_has_neg) and (combined_score >= 0.50)

    async def verify_claims(self, claims: List[str], evidence: List[EvidenceSnippet]) -> List[FeedbackClaim]:
        """
        Evaluates extracted atomic claims against retrieved evidence snippets.
        Assigns real computed scores and verification statuses.
        """
        verified_claims: List[FeedbackClaim] = []

        if not claims:
            return []

        for idx, claim in enumerate(claims, start=1):
            if not evidence:
                # No evidence snippets provided
                fc = FeedbackClaim(
                    id=idx,
                    text=claim,
                    status="UNSUPPORTED",
                    evidenceId=None,
                    similarityScore=0.0,
                    sourceText=None,
                    semanticScore=0.0,
                    lexicalScore=0.0,
                    combinedScore=0.0,
                    matchedEvidence=None
                )
                logger.info(
                    f"[Verifier] Claim: \"{claim[:60]}...\" | Matched Evidence: None | "
                    f"Semantic: 0.0 | Lexical: 0.0 | Combined: 0.0 | Decision: UNSUPPORTED (No Evidence)"
                )
                verified_claims.append(fc)
                continue

            best_evidence: Optional[EvidenceSnippet] = None
            best_combined: float = -1.0
            best_semantic: float = 0.0
            best_lexical: float = 0.0

            claim_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', claim.lower()))
            stop_words = {"this", "that", "with", "from", "have", "been", "were", "should", "would", "could", "also", "used", "than", "more"}
            content_words = claim_words - stop_words

            for ev in evidence:
                sem_score = self._compute_semantic_similarity(claim, ev.text)
                lex_score = self._compute_lexical_similarity(claim, ev.text)
                
                # Compute content word coverage precision
                if content_words:
                    ev_words = set(re.findall(r'\b[a-zA-Z]{4,}\b', ev.text.lower()))
                    matched_content = content_words.intersection(ev_words)
                    coverage = len(matched_content) / len(content_words)
                else:
                    coverage = 1.0

                raw_comb = (settings.SEMANTIC_WEIGHT * sem_score) + (settings.LEXICAL_WEIGHT * lex_score)
                
                # Modulate combined score with entity coverage precision (0.5 base + 0.5 * coverage)
                comb_score = round(raw_comb * (0.4 + 0.6 * coverage), 4)

                if comb_score > best_combined:
                    best_combined = comb_score
                    best_semantic = sem_score
                    best_lexical = lex_score
                    best_evidence = ev

            # Decision Logic
            is_contradiction = self._check_contradiction_hook(claim, best_evidence.text if best_evidence else "", best_combined)

            if is_contradiction:
                decision = "CONTRADICTION"
            elif best_combined >= settings.FINAL_SUPPORT_THRESHOLD:
                decision = "SUPPORTED"
            else:
                decision = "UNSUPPORTED"

            fc = FeedbackClaim(
                id=idx,
                text=claim,
                status=decision,
                evidenceId=best_evidence.id if best_evidence else None,
                similarityScore=best_combined,
                sourceText=best_evidence.text if best_evidence else None,
                semanticScore=best_semantic,
                lexicalScore=best_lexical,
                combinedScore=best_combined,
                matchedEvidence=best_evidence.source if best_evidence else None
            )

            logger.info(
                f"[Verifier] Claim: \"{claim[:60]}\" | "
                f"Matched Evidence: {best_evidence.id if best_evidence else 'None'} | "
                f"Semantic: {best_semantic:.2f} | Lexical: {best_lexical:.2f} | Combined: {best_combined:.2f} | "
                f"Decision: {decision}"
            )

            verified_claims.append(fc)

        return verified_claims


def get_verifier() -> BaseNLIVerifier:
    """
    Factory function returning the active verification engine.
    Supports HybridClaimVerifier and NLIModelVerifier.
    """
    verifier_type = settings.VERIFIER_TYPE.lower() if settings.VERIFIER_TYPE else "nli"
    
    if verifier_type == "hybrid":
        return HybridClaimVerifier()
    elif verifier_type == "nli":
        from app.pipeline.verifier_nli import get_nli_verifier
        return get_nli_verifier()
    else:
        logger.warning(f"[VerifierFactory] Unknown VERIFIER_TYPE '{verifier_type}'. Defaulting to NLIModelVerifier.")
        from app.pipeline.verifier_nli import get_nli_verifier
        return get_nli_verifier()
