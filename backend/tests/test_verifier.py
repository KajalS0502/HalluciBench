import asyncio
import pytest
from app.pipeline.verifier import HybridClaimVerifier
from app.schemas.experiment import EvidenceSnippet
from app.core.config import settings

def test_verifier_supported_claim():
    async def _test():
        verifier = HybridClaimVerifier()
        claims = ["Metformin must be withheld for 48 hours post contrast procedure."]
        evidence = [
            EvidenceSnippet(
                id="ev-1",
                source="Clinical Pharmacology Digest",
                text="Metformin should be withheld for 48 hours post-procedure following contrast administration.",
                relevance=0.95
            )
        ]
        
        results = await verifier.verify_claims(claims, evidence)
        assert len(results) == 1
        claim_res = results[0]
        assert claim_res.status == "SUPPORTED"
        assert claim_res.evidence_id == "ev-1"
        assert claim_res.combined_score >= settings.FINAL_SUPPORT_THRESHOLD
        assert claim_res.semantic_score > 0.5
        assert claim_res.lexical_score > 0.5

    asyncio.run(_test())

def test_verifier_unsupported_claim():
    async def _test():
        verifier = HybridClaimVerifier()
        claims = ["Metformin is used to treat skin rashes and bacterial infections."]
        evidence = [
            EvidenceSnippet(
                id="ev-1",
                source="Renal Safety Consensus",
                text="Metformin is an oral antihyperglycemic medication used in type 2 diabetes mellitus.",
                relevance=0.90
            )
        ]
        
        results = await verifier.verify_claims(claims, evidence)
        assert len(results) == 1
        claim_res = results[0]
        assert claim_res.status == "UNSUPPORTED"
        assert claim_res.combined_score < settings.FINAL_SUPPORT_THRESHOLD

    asyncio.run(_test())

def test_verifier_no_evidence_available():
    async def _test():
        verifier = HybridClaimVerifier()
        claims = ["Metformin causes renal accumulation."]
        evidence = []
        
        results = await verifier.verify_claims(claims, evidence)
        assert len(results) == 1
        claim_res = results[0]
        assert claim_res.status == "UNSUPPORTED"
        assert claim_res.evidence_id is None
        assert claim_res.combined_score == 0.0

    asyncio.run(_test())

def test_verifier_multiple_evidence_snippets():
    async def _test():
        verifier = HybridClaimVerifier()
        claims = ["Discontinue metformin prior to contrast imaging procedure."]
        evidence = [
            EvidenceSnippet(
                id="ev-wrong",
                source="General Guideline",
                text="Patient should drink plenty of water prior to diagnostic ultrasound.",
                relevance=0.50
            ),
            EvidenceSnippet(
                id="ev-correct",
                source="Contrast Imaging Guideline",
                text="Discontinue metformin prior to imaging or at the time of contrast media injection.",
                relevance=0.95
            )
        ]
        
        results = await verifier.verify_claims(claims, evidence)
        assert len(results) == 1
        claim_res = results[0]
        assert claim_res.status == "SUPPORTED"
        assert claim_res.evidence_id == "ev-correct"
        assert claim_res.matched_evidence == "Contrast Imaging Guideline"

    asyncio.run(_test())

def test_verifier_threshold_boundary_case():
    async def _test():
        verifier = HybridClaimVerifier()
        claims = ["Metformin administration requires caution."]
        evidence = [
            EvidenceSnippet(
                id="ev-1",
                source="Clinical Caution Note",
                text="Metformin administration requires extreme caution in impaired renal function.",
                relevance=0.80
            )
        ]
        
        results = await verifier.verify_claims(claims, evidence)
        assert len(results) == 1
        assert results[0].status == "SUPPORTED"

    asyncio.run(_test())
