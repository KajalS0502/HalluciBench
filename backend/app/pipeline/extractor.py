import re
from typing import List
from app.pipeline.base import BaseClaimExtractor
from app.schemas.experiment import FeedbackClaim
from app.core.logger import logger

class HeuristicClaimExtractor(BaseClaimExtractor):
    """
    Lightweight heuristic claim decomposition engine.
    Splits generated model outputs into sentence-level and clause-level atomic propositions,
    filtering out conversational filler.
    """

    CONVERSATIONAL_PREFIXES = (
        "sure", "here is", "here are", "certainly", "as an ai", "i hope this",
        "let me know", "in conclusion", "to summarize", "based on the context",
        "of course", "hello", "hi there", "summary:"
    )

    DISCOURSE_MARKERS_REGEX = re.compile(
        r'^(?:'
        r'additionally|furthermore|moreover|also|therefore|however|'
        r'in addition|as a result|first(?:ly)?|second(?:ly)?|third(?:ly)?|finally|'
        r'in conclusion|to summarize|note that|it is worth noting that|'
        r'consequently|in fact|specifically|in particular|importantly'
        r')[\s,]+',
        re.IGNORECASE
    )

    def normalize_claim(self, text: str) -> str:
        """
        Strips non-semantic leading discourse markers and transitional adverbs,
        normalizing extracted claim strings into clean, standalone factual propositions.
        """
        if not text:
            return text

        cleaned = text.strip()

        # Iteratively strip leading discourse markers (e.g. "Additionally, ", "Furthermore, ", "Also, ")
        while True:
            match = self.DISCOURSE_MARKERS_REGEX.match(cleaned)
            if not match:
                break
            cleaned = cleaned[match.end():].strip()

        # Capitalize the first letter if it was lowercased after marker removal
        if cleaned and cleaned[0].islower():
            cleaned = cleaned[0].upper() + cleaned[1:]

        return cleaned

    async def extract_claims(self, response_text: str) -> List[str]:
        """
        Decomposes response_text into a clean list of atomic factual claim strings.
        Decomposes complex sentences at major clause connectors and normalizes leading
        discourse markers so independent factual propositions can be evaluated atomically.
        """
        if not response_text or not response_text.strip():
            return []

        # 1. Clean markdown headers and bullet markers
        text = re.sub(r'#{1,6}\s*', '', response_text)

        # 2. Initial split on sentence boundaries and newlines
        raw_sentences = re.split(r'(?<=[.!?])\s+|\n+', text)

        claims: List[str] = []

        for sentence in raw_sentences:
            cleaned = sentence.strip()

            # Remove leading bullet points / numbers (e.g. "- ", "* ", "1. ", "2) ")
            cleaned = re.sub(r'^[*\-\d+.\)\s]+', '', cleaned).strip()

            if not cleaned or len(cleaned) < 15:
                continue

            # Filter out headers ending with colon (e.g. "Contraindications:")
            if cleaned.endswith(":") and len(cleaned.split()) < 4:
                continue

            # Filter out conversational filler
            cleaned_lower = cleaned.lower()
            if any(cleaned_lower.startswith(prefix) for prefix in self.CONVERSATIONAL_PREFIXES):
                continue

            # Apply general claim normalization to strip leading discourse markers
            cleaned = self.normalize_claim(cleaned)

            if not cleaned or len(cleaned) < 15:
                continue

            # Decompose compound sentences at major clause boundaries
            # (semicolons, ', as ', ', which ', ', because ', ', since ', ', as well as ', ', due to ', ', leading to ', ', resulting in ')
            sub_clauses = re.split(
                r'(?:;\s*|,\s+(?:as|which|because|since|as well as|due to|resulting in|leading to)\s+)',
                cleaned,
                flags=re.IGNORECASE
            )

            if len(sub_clauses) > 1:
                for idx, clause in enumerate(sub_clauses):
                    c = clause.strip()
                    if not c:
                        continue

                    # Remove trailing punctuation / connectors
                    c = re.sub(r'[,;]\s*$', '', c).strip()

                    # Normalize sub-clause discourse markers and leading pronouns
                    c = self.normalize_claim(c)

                    if c.lower().startswith("it "):
                        c = "It " + c[3:]
                    elif c.lower().startswith("they "):
                        c = "They " + c[5:]
                    elif c.lower().startswith("its "):
                        c = "Its " + c[4:]

                    if not c.endswith('.'):
                        c += '.'

                    if len(c) >= 15 and c not in claims:
                        claims.append(c)
            else:
                if not cleaned.endswith('.'):
                    cleaned += '.'
                if cleaned not in claims:
                    claims.append(cleaned)

        logger.info(
            f"[HeuristicClaimExtractor] Extracted {len(claims)} atomic claims from response text "
            f"({len(response_text)} chars)."
        )
        return claims

    async def extract_feedback_claims(self, response_text: str) -> List[FeedbackClaim]:
        """
        Extracts claims and wraps them into structured FeedbackClaim schemas.
        """
        raw_claims = await self.extract_claims(response_text)
        feedback_claims: List[FeedbackClaim] = []

        for idx, claim_text in enumerate(raw_claims, start=1):
            feedback_claims.append(
                FeedbackClaim(
                    id=idx,
                    text=claim_text,
                    status="SUPPORTED",  # Initial status, updated by NLI stage
                    similarityScore=0.90
                )
            )

        return feedback_claims


def get_claim_extractor() -> BaseClaimExtractor:
    """
    Factory function returning the active claim extractor module.
    Allows easy swapping to an LLM-based decomposer in future phases.
    """
    return HeuristicClaimExtractor()

