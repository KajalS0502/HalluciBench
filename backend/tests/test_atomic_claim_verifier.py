import asyncio
import pytest
from app.pipeline.extractor import HeuristicClaimExtractor
from app.pipeline.verifier_nli import get_nli_verifier
from app.schemas.experiment import EvidenceSnippet

# Sample evidence snippets from Metformin knowledge base
EV_METFORMIN_2 = EvidenceSnippet(
    id="ev-metformin-2",
    source="Metformin Knowledge Base (metformin.txt)",
    text="Administration of iodinated contrast media alongside metformin carries a risk of acute renal impairment and metformin-associated lactic acidosis (MALA).",
    relevance=0.7138
)

EV_METFORMIN_4 = EvidenceSnippet(
    id="ev-metformin-4",
    source="Metformin Knowledge Base (metformin.txt)",
    text="Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m² or in patients suffering from severe chronic kidney disease.",
    relevance=0.6655
)

EV_METFORMIN_3 = EvidenceSnippet(
    id="ev-metformin-3",
    source="Metformin Knowledge Base (metformin.txt)",
    text="Clinical guidelines require discontinuing metformin prior to or at the time of contrast imaging procedures and withholding it for 48 hours post-procedure.",
    relevance=0.7003
)

EVIDENCE_SET = [EV_METFORMIN_2, EV_METFORMIN_4, EV_METFORMIN_3]

QWEN_METFORMIN_RESPONSE = (
    "Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m² "
    "or in patients suffering from severe chronic kidney disease when administered "
    "alongside iodinated contrast media, as it carries a risk of acute renal impairment "
    "and metformin-associated lactic acidosis (MALA)."
)

def test_qwen_metformin_compound_claim_decomposition():
    """
    TEST A: The Qwen Metformin compound response should not remain as one giant
    atomic claim if it contains independently verifiable propositions.
    """
    async def _test():
        extractor = HeuristicClaimExtractor()
        claims = await extractor.extract_claims(QWEN_METFORMIN_RESPONSE)
        assert len(claims) >= 2, f"Expected at least 2 decomposed claims, got {len(claims)}: {claims}"
        assert any("contraindicated in patients with an eGFR below 30" in c for c in claims)
        assert any("carries a risk of acute renal impairment" in c for c in claims)

    asyncio.run(_test())

def test_extracted_metformin_contraindication_matches_ev4():
    """
    TEST B: Claim beginning with 'Additionally,' has marker stripped and matches ev-metformin-4.
    """
    async def _test():
        extractor = HeuristicClaimExtractor()
        verifier = get_nli_verifier()
        raw_text = "Additionally, Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m² or in patients suffering from severe chronic kidney disease."
        claims = await extractor.extract_claims(raw_text)

        assert len(claims) == 1
        assert not claims[0].startswith("Additionally")
        assert claims[0].startswith("Metformin is contraindicated")

        verified_claims = await verifier.verify_claims(claims, EVIDENCE_SET)
        v = verified_claims[0]
        assert v.status == "SUPPORTED"
        assert v.evidence_id == "ev-metformin-4"
        assert v.entailment_score >= 0.65

    asyncio.run(_test())

def test_discourse_markers_stripping_various_connectives():
    """
    TEST C: Claims beginning with Furthermore, / Moreover, / Also, / First, / Second, have markers removed.
    """
    async def _test():
        extractor = HeuristicClaimExtractor()
        test_inputs = [
            "Furthermore, Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m².",
            "Moreover, iodinated contrast media carries a risk of acute renal impairment and MALA.",
            "Also, clinical guidelines require discontinuing metformin prior to contrast procedures.",
            "First, discontinue metformin prior to contrast imaging.",
            "Second, withhold metformin for 48 hours post-procedure."
        ]
        for inp in test_inputs:
            claims = await extractor.extract_claims(inp)
            assert len(claims) == 1
            claim = claims[0]
            assert not claim.startswith(("Furthermore", "Moreover", "Also", "First", "Second"))
            assert claim[0].isupper()

    asyncio.run(_test())

def test_genuinely_unsupported_claim_is_unsupported():
    """
    TEST D: A genuinely unsupported claim should still be classified as UNSUPPORTED.
    """
    async def _test():
        verifier = get_nli_verifier()
        unsupported_claim = "Metformin was first synthesized in an ancient castle laboratory in 1492."
        
        verified_claims = await verifier.verify_claims([unsupported_claim], EVIDENCE_SET)
        v = verified_claims[0]
        assert v.status == "UNSUPPORTED"
        assert v.entailment_score < 0.65

    asyncio.run(_test())

def test_genuinely_contradicted_claim_is_contradiction():
    """
    TEST E: A genuinely contradicted claim should still be classified as CONTRADICTION.
    """
    async def _test():
        verifier = get_nli_verifier()
        contradicted_claim = "Metformin is completely safe for patients with eGFR below 15 mL/min without any contraindications."
        
        verified_claims = await verifier.verify_claims([contradicted_claim], EVIDENCE_SET)
        v = verified_claims[0]
        assert v.status == "CONTRADICTION"

    asyncio.run(_test())

def test_existing_extractor_behavior_no_regression():
    """
    TEST F: Existing simple sentence extraction works without regression.
    """
    async def _test():
        extractor = HeuristicClaimExtractor()
        simple_text = "Cancer is a group of diseases. Malignant tumors can metastasize."
        claims = await extractor.extract_claims(simple_text)
        assert len(claims) == 2
        assert claims[0] == "Cancer is a group of diseases."
        assert claims[1] == "Malignant tumors can metastasize."

    asyncio.run(_test())

def test_normalized_claim_matches_exact_evidence_nli():
    """
    TEST G: Verify that the normalized Metformin contraindication claim receives the same NLI
    classification as the exact evidence sentence (ev-metformin-4).
    """
    async def _test():
        verifier = get_nli_verifier()
        extractor = HeuristicClaimExtractor()
        
        exact_evidence_sentence = EV_METFORMIN_4.text
        claim_with_marker = "Additionally, " + exact_evidence_sentence
        
        extracted_claims = await extractor.extract_claims(claim_with_marker)
        assert len(extracted_claims) == 1
        normalized_claim = extracted_claims[0]
        
        v_exact = (await verifier.verify_claims([exact_evidence_sentence], EVIDENCE_SET))[0]
        v_normalized = (await verifier.verify_claims([normalized_claim], EVIDENCE_SET))[0]
        
        assert v_normalized.status == v_exact.status == "SUPPORTED"
        assert v_normalized.evidence_id == v_exact.evidence_id == "ev-metformin-4"
        assert abs(v_normalized.entailment_score - v_exact.entailment_score) < 0.05

    asyncio.run(_test())
