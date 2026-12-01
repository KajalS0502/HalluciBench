import asyncio
from app.pipeline.extractor import HeuristicClaimExtractor

def test_claim_extraction_sentence_splitting():
    async def _test():
        extractor = HeuristicClaimExtractor()
        sample_text = (
            "Sure! Here is the clinical information you requested. "
            "Metformin administration can cause lactic acidosis when combined with iodinated contrast media. "
            "Patients with eGFR below 30 mL/min should not receive metformin. "
            "Let me know if you need more details!"
        )
        
        claims = await extractor.extract_claims(sample_text)
        
        # Conversational filler like "Sure!..." and "Let me know..." should be filtered out
        assert len(claims) == 2
        assert "Metformin administration can cause lactic acidosis" in claims[0]
        assert "Patients with eGFR below 30" in claims[1]
        
    asyncio.run(_test())

def test_claim_extraction_feedback_schema():
    async def _test():
        extractor = HeuristicClaimExtractor()
        sample_text = (
            "1. Iodinated contrast impairs renal function.\n"
            "2. Metformin must be held for 48 hours post-procedure."
        )
        
        feedback_claims = await extractor.extract_feedback_claims(sample_text)
        
        assert len(feedback_claims) == 2
        assert feedback_claims[0].id == 1
        assert feedback_claims[0].text == "Iodinated contrast impairs renal function."
        assert feedback_claims[1].id == 2
        assert feedback_claims[1].text == "Metformin must be held for 48 hours post-procedure."

    asyncio.run(_test())
