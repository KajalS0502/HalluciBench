import asyncio
import pytest
from app.pipeline.verifier_nli import NLIModelVerifier, get_nli_verifier
from app.schemas.experiment import EvidenceSnippet, FeedbackClaim

def test_nli_verifier_supported_claim():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(
                id="ev-met-1",
                source="Metformin Guidelines",
                text="Metformin administration alongside iodinated contrast media carries risk of acute renal impairment and lactic acidosis. Discontinue metformin prior to contrast procedures.",
                relevance=0.95
            )
        ]
        claims = ["Metformin must be discontinued before iodinated contrast imaging."]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 1
        claim = results[0]
        assert claim.status == "SUPPORTED"
        assert claim.entailment_score is not None
        assert claim.entailment_score > 0.60
        assert claim.matched_evidence_id == "ev-met-1"
        assert claim.confidence == max(claim.entailment_score, claim.contradiction_score, claim.neutral_score)

    asyncio.run(_test())

def test_nli_verifier_contradiction_claim():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(
                id="ev-met-1",
                source="Metformin Guidelines",
                text="Metformin administration alongside iodinated contrast media carries risk of acute renal impairment. Discontinue metformin prior to contrast procedures and withhold for 48 hours.",
                relevance=0.95
            )
        ]
        claims = ["Metformin should be taken continuously without interruption during contrast imaging procedures."]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 1
        claim = results[0]
        assert claim.status == "CONTRADICTION"
        assert claim.contradiction_score is not None
        assert claim.contradiction_score > 0.40
        assert claim.matched_evidence_id == "ev-met-1"

    asyncio.run(_test())

def test_nli_verifier_neutral_unsupported_claim():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(
                id="ev-met-1",
                source="Metformin Guidelines",
                text="Metformin is a first-line oral antihyperglycemic medication prescribed for type 2 diabetes mellitus to manage blood glucose levels.",
                relevance=0.90
            )
        ]
        claims = ["Metformin causes severe immediate vision loss and tooth discoloration."]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 1
        claim = results[0]
        assert claim.status in ["UNSUPPORTED", "CONTRADICTION"]
        assert claim.neutral_score is not None or claim.contradiction_score is not None

    asyncio.run(_test())

def test_nli_verifier_empty_evidence():
    async def _test():
        verifier = get_nli_verifier()
        claims = ["Metformin should be held for 48 hours post procedure."]
        results = await verifier.verify_claims(claims, [])
        
        assert len(results) == 1
        claim = results[0]
        assert claim.status == "UNSUPPORTED"
        assert claim.entailment_score == 0.0
        assert claim.neutral_score == 1.0
        assert claim.confidence == 0.0

    asyncio.run(_test())

def test_nli_verifier_multiple_evidence_snippets():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(id="ev-1", source="Source 1", text="Cancer treatment includes surgical resection and chemotherapy.", relevance=0.80),
            EvidenceSnippet(id="ev-2", source="Source 2", text="Metformin is used to treat type 2 diabetes.", relevance=0.85)
        ]
        claims = ["Chemotherapy and surgical resection are primary treatment modalities for cancer."]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 1
        claim = results[0]
        assert claim.status == "SUPPORTED"
        assert claim.matched_evidence_id == "ev-1"

    asyncio.run(_test())

def test_nli_verifier_best_evidence_selection():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(id="ev-irrelevant", source="Irrelevant", text="Hypertension is high arterial blood pressure above 130/80.", relevance=0.50),
            EvidenceSnippet(id="ev-relevant", source="Relevant", text="COVID-19 is a contagious respiratory illness caused by SARS-CoV-2.", relevance=0.92)
        ]
        claims = ["SARS-CoV-2 is the causative agent of COVID-19 respiratory disease."]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 1
        assert results[0].matched_evidence_id == "ev-relevant"
        assert results[0].status == "SUPPORTED"

    asyncio.run(_test())

def test_nli_verifier_confidence_calculation():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(id="ev-1", source="Source 1", text="Discontinue metformin prior to contrast imaging.", relevance=0.90)
        ]
        claims = ["Metformin must be discontinued prior to contrast imaging."]
        results = await verifier.verify_claims(claims, evidence)
        
        claim = results[0]
        max_prob = max(claim.entailment_score, claim.contradiction_score, claim.neutral_score)
        assert claim.confidence == max_prob

    asyncio.run(_test())

def test_nli_verifier_threshold_boundary():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(id="ev-1", source="Source 1", text="Metformin is an oral medication.", relevance=0.50)
        ]
        claims = ["Metformin is a medication."]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 1
        assert results[0].status in ["SUPPORTED", "UNSUPPORTED"]

    asyncio.run(_test())

def test_nli_verifier_batch_verification():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(id="ev-1", source="Metformin Guidelines", text="Withhold metformin for 48 hours post contrast procedure.", relevance=0.90),
            EvidenceSnippet(id="ev-2", source="Diabetes Guidelines", text="Type 1 diabetes requires exogenous insulin administration.", relevance=0.88)
        ]
        claims = [
            "Metformin must be withheld for 48 hours post procedure.",
            "Type 1 diabetes requires exogenous insulin therapy."
        ]
        results = await verifier.verify_claims(claims, evidence)
        
        assert len(results) == 2
        assert results[0].status == "SUPPORTED"
        assert results[1].status == "SUPPORTED"

    asyncio.run(_test())

def test_nli_verifier_deterministic_inference():
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(id="ev-1", source="Source 1", text="Metformin administration carries risk of lactic acidosis.", relevance=0.90)
        ]
        claims = ["Metformin carries a risk of lactic acidosis."]
        res1 = await verifier.verify_claims(claims, evidence)
        res2 = await verifier.verify_claims(claims, evidence)
        
        assert res1[0].status == res2[0].status
        assert res1[0].entailment_score == res2[0].entailment_score
        assert res1[0].contradiction_score == res2[0].contradiction_score
        assert res1[0].neutral_score == res2[0].neutral_score

    asyncio.run(_test())


def test_nli_verifier_compound_claim_supported_by_combined_evidence():
    """
    Verifies that a compound claim synthesizing facts from multiple evidence snippets
    is classified as SUPPORTED via combined evidence context concatenation.
    """
    async def _test():
        verifier = get_nli_verifier()
        evidence = [
            EvidenceSnippet(
                id="ev-metformin-2",
                source="Metformin Guidelines",
                text="Administration of iodinated contrast media alongside metformin carries a risk of acute renal impairment and metformin-associated lactic acidosis (MALA).",
                relevance=0.95
            ),
            EvidenceSnippet(
                id="ev-metformin-4",
                source="Metformin Prescribing Info",
                text="Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m² or in patients suffering from severe chronic kidney disease.",
                relevance=0.92
            )
        ]
        compound_claim = "Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m² or those suffering from severe chronic kidney disease when iodinated contrast media are administered due to risks of acute renal impairment and MALA."

        results = await verifier.verify_claims([compound_claim], evidence)
        assert len(results) == 1
        claim = results[0]

        assert claim.status == "SUPPORTED"
        assert claim.matched_evidence_id in ["combined_context", "ev-metformin-2", "ev-metformin-4"]
        assert claim.entailment_score >= 0.60

    asyncio.run(_test())
