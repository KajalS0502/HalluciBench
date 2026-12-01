import os
import json
import asyncio
from unittest.mock import MagicMock, patch
from app.pipeline.retriever_vector import VectorRetriever
from app.schemas.experiment import EvidenceSnippet
from app.pipeline.verifier_nli import NLIModelVerifier
from app.pipeline.extractor import HeuristicClaimExtractor


def test_medquad_pilot_pipeline_integration():
    asyncio.run(_run_test_medquad_pilot_pipeline_integration())


async def _run_test_medquad_pilot_pipeline_integration():
    """
    Pilot Integration Test: Demonstrates end-to-end integration flow from
    MedQuAD Question -> MedQuAD Retrieval Corpus -> VectorRetriever -> Evidence -> Frozen Phase 5B Evaluator.
    Does NOT modify the frozen Phase 5B evaluator.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    corpus_path = os.path.join(base_dir, "data", "medquad", "benchmark", "medquad_pilot_corpus.json")
    subset_path = os.path.join(base_dir, "data", "medquad", "benchmark", "medquad_pilot_subset.json")

    assert os.path.exists(corpus_path), f"MedQuAD pilot corpus missing at '{corpus_path}'"
    assert os.path.exists(subset_path), f"MedQuAD pilot subset missing at '{subset_path}'"

    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus_chunks = json.load(f)

    with open(subset_path, "r", encoding="utf-8") as f:
        subset_items = json.load(f)

    test_items = subset_items[:5]
    assert len(test_items) == 5

    # Step 1: Initialize VectorRetriever with MedQuAD pilot corpus chunks
    retriever = VectorRetriever(corpus_path=corpus_path)

    # Instantiate frozen Phase 5B components
    extractor = HeuristicClaimExtractor()

    # Mock CrossEncoder.predict to avoid slow CPU inference while testing pipeline flow
    import numpy as np
    mock_cross_encoder = MagicMock()
    mock_cross_encoder.predict.side_effect = lambda pairs, batch_size=None: np.tile([-2.0, 5.0, -2.0], (len(pairs), 1))

    with patch("sentence_transformers.CrossEncoder", return_value=mock_cross_encoder):
        verifier = NLIModelVerifier()

        for item in test_items:
            q_text = item["question"]
            ref_answer = item["reference_answer"]

            # 1. Query VectorRetriever for MedQuAD question
            retrieved_evidence = await retriever.retrieve(query=q_text, domain_id="healthcare", rag_enabled=True, top_k=3)
            assert isinstance(retrieved_evidence, list)

            # 2. Extract atomic claims from MedQuAD reference answer
            claims = await extractor.extract_claims(ref_answer)
            assert isinstance(claims, list)

            if claims and retrieved_evidence:
                # 3. Pass through frozen Phase 5B NLI Verifier engine
                claim_records = await verifier.verify_claims(claims, retrieved_evidence)
                
                assert isinstance(claim_records, list)
                assert len(claim_records) == len(claims)
                assert claim_records[0].status in ["SUPPORTED", "UNSUPPORTED", "CONTRADICTION"]
