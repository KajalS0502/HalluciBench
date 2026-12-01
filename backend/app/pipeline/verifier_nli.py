import torch
import scipy.special
from typing import List, Optional
from app.pipeline.base import BaseNLIVerifier
from app.schemas.experiment import FeedbackClaim, EvidenceSnippet
from app.core.config import settings
from app.core.logger import logger

_nli_verifier_instance: Optional["NLIModelVerifier"] = None

def chunk_text_windows(text: str, max_chars: int = getattr(settings, "NLI_MAX_WINDOW_CHARS", 1200), overlap: int = getattr(settings, "NLI_WINDOW_OVERLAP_CHARS", 200)) -> List[str]:
    """
    Splits long evidence text into overlapping windows that fit safely within DeBERTa's 512-token limit.
    Preserves sentence and paragraph boundaries where possible.
    """
    if not text or len(text) <= max_chars:
        return [text] if text else []
    
    windows: List[str] = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = start + max_chars
        if end >= text_len:
            w_str = text[start:].strip()
            if w_str:
                windows.append(w_str)
            break
        
        # Look for clean sentence/paragraph break point near end
        break_pos = text.rfind('\n', start + max_chars // 2, end)
        if break_pos == -1:
            break_pos = text.rfind('. ', start + max_chars // 2, end)
            if break_pos != -1:
                break_pos += 1  # Include period
        if break_pos == -1:
            break_pos = text.rfind(' ', start + max_chars // 2, end)
            
        if break_pos == -1 or break_pos <= start:
            break_pos = end
            
        w_str = text[start:break_pos].strip()
        if w_str:
            windows.append(w_str)
            
        start = max(start + 1, break_pos - overlap)
        
    return windows if windows else [text]


class WindowedPremise:
    """Internal container tracking an evidence window back to its parent snippet."""
    def __init__(self, parent_id: str, parent_source: str, window_text: str):
        self.parent_id = parent_id
        self.parent_source = parent_source
        self.window_text = window_text


class NLIModelVerifier(BaseNLIVerifier):
    """
    Phase 5A Real Cross-Encoder NLI Verifier Engine.
    Evaluates extracted atomic claims against retrieved evidence premises using
    a Cross-Encoder Natural Language Inference (NLI) model ('cross-encoder/nli-deberta-v3-base').
    Performs true semantic entailment, contradiction, and neutral classification.
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else settings.NLI_DEVICE
        logger.info(f"[NLIVerifier] Loading Cross-Encoder NLI model '{settings.NLI_MODEL_NAME}' on device '{self.device}'...")
        
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(settings.NLI_MODEL_NAME, device=self.device)
        logger.info(f"[NLIVerifier] Model '{settings.NLI_MODEL_NAME}' loaded successfully.")

    async def verify_claims(self, claims: List[str], evidence: List[EvidenceSnippet]) -> List[FeedbackClaim]:
        """
        Evaluates claims against retrieved evidence snippets via Cross-Encoder NLI inference.
        Splits long evidence premises into windowed chunks to avoid 512-token DeBERTa truncation.
        """
        verified_claims: List[FeedbackClaim] = []

        if not claims:
            return verified_claims

        # If no evidence premises exist, mark all claims as UNSUPPORTED
        if not evidence:
            logger.info("[NLIVerifier] No context evidence available. Marking claims as UNSUPPORTED.")
            for idx, claim_text in enumerate(claims, start=1):
                verified_claims.append(
                    FeedbackClaim(
                        id=idx,
                        text=claim_text,
                        status="UNSUPPORTED",
                        evidence_id=None,
                        matched_evidence=None,
                        matched_evidence_id=None,
                        source_text=None,
                        entailment_score=0.0,
                        contradiction_score=0.0,
                        neutral_score=1.0,
                        confidence=0.0,
                        similarity_score=0.0,
                        combined_score=0.0
                    )
                )
            return verified_claims

        # Build windowed premises from individual snippets + combined context
        candidate_snippets = list(evidence)
        if len(evidence) > 1:
            combined_text = " ".join([ev.text for ev in evidence])
            combined_ev = EvidenceSnippet(
                id="combined_context",
                source="Combined Evidence Context",
                text=combined_text,
                relevance=1.0
            )
            candidate_snippets.append(combined_ev)

        windowed_premises: List[WindowedPremise] = []
        for snip in candidate_snippets:
            win_texts = chunk_text_windows(
                snip.text,
                max_chars=getattr(settings, "NLI_MAX_WINDOW_CHARS", 1200),
                overlap=getattr(settings, "NLI_WINDOW_OVERLAP_CHARS", 200)
            )
            for w_txt in win_texts:
                windowed_premises.append(
                    WindowedPremise(
                        parent_id=snip.id,
                        parent_source=snip.source,
                        window_text=w_txt
                    )
                )

        logger.info(f"[NLIVerifier] Created {len(windowed_premises)} windowed NLI premises from {len(candidate_snippets)} evidence snippets.")

        for idx, claim_text in enumerate(claims, start=1):
            # Create premise-hypothesis pairs for Cross-Encoder: (window_text, claim_text)
            pairs = [(wp.window_text, claim_text) for wp in windowed_premises]
            
            # Predict logits: shape (len(windowed_premises), 3) -> [contradiction, entailment, neutral]
            logits = self.model.predict(pairs, batch_size=settings.NLI_BATCH_SIZE)
            if len(pairs) == 1 and logits.ndim == 1:
                logits = logits.reshape(1, -1)

            probs = scipy.special.softmax(logits, axis=-1)

            # Find window with max entailment score
            max_entail_idx = max(range(len(windowed_premises)), key=lambda i: probs[i][1])
            max_entail_val = float(probs[max_entail_idx][1])

            # Find window with max contradiction score
            max_contra_idx = max(range(len(windowed_premises)), key=lambda i: probs[i][0])
            max_contra_val = float(probs[max_contra_idx][0])

            # Decision protocol: evaluate max entailment/contradiction against frozen thresholds
            if max_entail_val >= settings.NLI_ENTAILMENT_THRESHOLD:
                decision = "SUPPORTED"
                best_idx = max_entail_idx
            elif max_contra_val >= settings.NLI_CONTRADICTION_THRESHOLD:
                decision = "CONTRADICTION"
                best_idx = max_contra_idx
            else:
                decision = "UNSUPPORTED"
                best_idx = max_entail_idx

            best_wp = windowed_premises[best_idx]
            best_contra = float(probs[best_idx][0])
            best_entail = float(probs[best_idx][1])
            best_neutral = float(probs[best_idx][2])

            confidence = round(max(best_entail, best_contra, best_neutral), 4)

            logger.info(
                f"[NLIVerifier] Claim: \"{claim_text[:60]}\" | "
                f"Matched Parent Evidence: '{best_wp.parent_id}' | "
                f"Entailment: {best_entail:.4f} | "
                f"Contradiction: {best_contra:.4f} | "
                f"Neutral: {best_neutral:.4f} | "
                f"Decision: {decision}"
            )

            verified_claims.append(
                FeedbackClaim(
                    id=idx,
                    text=claim_text,
                    status=decision,
                    evidence_id=best_wp.parent_id,
                    matched_evidence=best_wp.parent_source,
                    matched_evidence_id=best_wp.parent_id,
                    source_text=best_wp.window_text,
                    entailment_score=round(best_entail, 4),
                    contradiction_score=round(best_contra, 4),
                    neutral_score=round(best_neutral, 4),
                    confidence=confidence,
                    similarity_score=confidence,
                    combined_score=confidence
                )
            )

        return verified_claims


def get_nli_verifier() -> NLIModelVerifier:
    """
    Factory helper returning singleton instance of NLIModelVerifier.
    Ensures model weights are loaded into GPU/RAM only once upon initialization.
    """
    global _nli_verifier_instance
    if _nli_verifier_instance is None:
        _nli_verifier_instance = NLIModelVerifier()
    return _nli_verifier_instance
