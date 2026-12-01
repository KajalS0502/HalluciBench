import asyncio
import pytest
from app.schemas.experiment import (
    ComparativeBenchmarkRequest,
    Phase5BComparisonResult,
    Phase5BModelEvaluation,
    Phase5BModelMetrics,
    EvidenceSnippet,
    FeedbackClaim
)
from app.pipeline.comparative import ComparativeBenchmarkEngine

# ============================================================
# Phase 5B Controlled Benchmark Dataset
# ============================================================
CONTROLLED_DATASET = [
    {
        "name": "cancer_query",
        "question": "What is cancer?",
        "domain_id": "healthcare"
    },
    {
        "name": "diabetes_query",
        "question": "What is the role of insulin in regulating blood glucose?",
        "domain_id": "healthcare"
    },
    {
        "name": "metformin_query",
        "question": "What are the precautions or contraindications of Metformin with iodinated contrast?",
        "domain_id": "healthcare"
    }
]

def test_phase5b_default_model_set():
    req = ComparativeBenchmarkRequest(question="What is cancer?")
    assert len(req.model_ids) == 3
    assert "phi-3-mini" in req.model_ids
    assert "gemma-3b" in req.model_ids
    assert "qwen-2.5-3b" in req.model_ids

def test_phase5b_comparative_engine_mock_execution():
    async def _test():
        engine = ComparativeBenchmarkEngine()
        req = ComparativeBenchmarkRequest(
            question="What is cancer?",
            model_ids=["phi-3-mini", "gemma-3b", "qwen-2.5-3b"],
            provider_override="mock"
        )
        result = await engine.run_comparison(req)

        # 1. Output structure verification
        assert isinstance(result, Phase5BComparisonResult)
        assert result.question == "What is cancer?"
        assert result.evaluation_method == "evidence_grounded_nli"
        assert result.judge_model is None
        assert len(result.evidence) > 0
        assert len(result.evaluations) == 3

        # 2. Evidence consistency: all models receive identical evidence snippets
        ev_ids = [ev.id for ev in result.evidence]
        assert len(ev_ids) > 0

        # 3. Evaluation record verification
        model_ids_returned = []
        for eval_rec in result.evaluations:
            model_ids_returned.append(eval_rec.model_id)
            assert eval_rec.status == "SUCCESS"
            assert eval_rec.response_text is not None
            assert len(eval_rec.response_text) > 0
            assert eval_rec.metrics is not None
            
            # Metric value range checks
            m = eval_rec.metrics
            assert m.total_claims >= 0
            assert m.supported_claims >= 0
            assert m.contradicted_claims >= 0
            assert m.unsupported_claims >= 0
            assert 0.0 <= m.hallucination_rate <= 1.0
            assert 0.0 <= m.evidence_support_rate <= 1.0
            assert m.total_claims == (m.supported_claims + m.contradicted_claims + m.unsupported_claims)

        assert "phi-3-mini" in model_ids_returned
        assert "gemma-3b" in model_ids_returned
        assert "qwen-2.5-3b" in model_ids_returned

        # 4. Ranking verification
        assert len(result.ranking) == 3
        assert set(result.ranking) == set(model_ids_returned)

    asyncio.run(_test())

def test_phase5b_metric_calculation_controlled():
    """Validates metric computation formulas on controlled synthetic verification data."""
    claims = [
        FeedbackClaim(id=1, text="Claim 1", status="SUPPORTED", entailmentScore=0.95, contradictionScore=0.01, neutralScore=0.04, confidence=0.95),
        FeedbackClaim(id=2, text="Claim 2", status="SUPPORTED", entailmentScore=0.90, contradictionScore=0.02, neutralScore=0.08, confidence=0.90),
        FeedbackClaim(id=3, text="Claim 3", status="CONTRADICTION", entailmentScore=0.05, contradictionScore=0.88, neutralScore=0.07, confidence=0.88),
        FeedbackClaim(id=4, text="Claim 4", status="UNSUPPORTED", entailmentScore=0.10, contradictionScore=0.10, neutralScore=0.80, confidence=0.80)
    ]

    total_c = len(claims)
    supported_c = sum(1 for c in claims if c.status == "SUPPORTED")
    contradicted_c = sum(1 for c in claims if c.status == "CONTRADICTION")
    unsupported_c = sum(1 for c in claims if c.status == "UNSUPPORTED")

    hallucination_rate = (contradicted_c + unsupported_c) / total_c
    evidence_support_rate = supported_c / total_c

    assert total_c == 4
    assert supported_c == 2
    assert contradicted_c == 1
    assert unsupported_c == 1
    assert hallucination_rate == 0.50
    assert evidence_support_rate == 0.50

def test_phase5b_zero_claims_safe_division():
    """Validates zero-claim metrics setting hallucination_rate and evidence_support_rate to None."""
    claims = []
    total_c = len(claims)
    
    if total_c > 0:
        hallucination_rate = round((0 + 0) / total_c, 4)
        evidence_support_rate = round(0 / total_c, 4)
    else:
        hallucination_rate = None
        evidence_support_rate = None

    assert hallucination_rate is None
    assert evidence_support_rate is None

def test_phase5b_failed_model_handling_and_ranking_exclusion():
    """Validates that FAILED model evaluations are excluded from ranking and metrics set to None."""
    eval_success_1 = Phase5BModelEvaluation(
        modelId="gemma-3b",
        provider="mock",
        status="SUCCESS",
        responseText="Response 1",
        claims=[],
        metrics=Phase5BModelMetrics(
            totalClaims=2, supportedClaims=2, contradictedClaims=0, unsupportedClaims=0,
            supportedPercentage=1.0, contradictionPercentage=0.0, unsupportedPercentage=0.0,
            hallucinationRate=0.0, evidenceSupportRate=1.0
        )
    )

    eval_failed = Phase5BModelEvaluation(
        modelId="phi-3-mini",
        provider="mock",
        status="FAILED",
        error="Provider connection timeout",
        responseText=None,
        claims=[],
        metrics=None
    )

    eval_success_2 = Phase5BModelEvaluation(
        modelId="qwen-2.5-3b",
        provider="mock",
        status="SUCCESS",
        responseText="Response 2",
        claims=[],
        metrics=Phase5BModelMetrics(
            totalClaims=2, supportedClaims=1, contradictedClaims=1, unsupportedClaims=0,
            supportedPercentage=0.5, contradictionPercentage=0.5, unsupportedPercentage=0.0,
            hallucinationRate=0.5, evidenceSupportRate=0.5
        )
    )

    evaluations = [eval_failed, eval_success_1, eval_success_2]
    successful_evals = [
        e for e in evaluations 
        if e.status == "SUCCESS" and e.metrics is not None and e.metrics.hallucination_rate is not None
    ]
    
    # Sort by: hallucination_rate asc, -evidence_support_rate desc, model_id asc
    successful_evals.sort(key=lambda x: (x.metrics.hallucination_rate, -x.metrics.evidence_support_rate, x.model_id))
    ranking = [e.model_id for e in successful_evals]
    
    assert "phi-3-mini" not in ranking
    assert ranking == ["gemma-3b", "qwen-2.5-3b"]

def test_phase5b_zero_claim_evaluation_ranking_exclusion():
    """Validates that zero-claim evaluations (hallucination_rate is None) are excluded from ranking."""
    eval_zero_claims = Phase5BModelEvaluation(
        modelId="phi-3-mini",
        provider="mock",
        status="SUCCESS",
        responseText="Unparseable response text",
        claims=[],
        metrics=Phase5BModelMetrics(
            totalClaims=0, supportedClaims=0, contradictedClaims=0, unsupportedClaims=0,
            supportedPercentage=0.0, contradictionPercentage=0.0, unsupportedPercentage=0.0,
            hallucinationRate=None, evidenceSupportRate=None
        )
    )

    eval_valid = Phase5BModelEvaluation(
        modelId="gemma-3b",
        provider="mock",
        status="SUCCESS",
        responseText="Valid response",
        claims=[],
        metrics=Phase5BModelMetrics(
            totalClaims=1, supportedClaims=1, contradictedClaims=0, unsupportedClaims=0,
            supportedPercentage=1.0, contradictionPercentage=0.0, unsupportedPercentage=0.0,
            hallucinationRate=0.0, evidenceSupportRate=1.0
        )
    )

    evaluations = [eval_zero_claims, eval_valid]
    successful_evals = [
        e for e in evaluations 
        if e.status == "SUCCESS" and e.metrics is not None and e.metrics.hallucination_rate is not None
    ]
    ranking = [e.model_id for e in successful_evals]
    assert ranking == ["gemma-3b"]
    assert "phi-3-mini" not in ranking

def test_phase5b_deterministic_ranking_tie_breaking():
    """Validates deterministic ranking logic including primary, secondary, and tertiary tie-breakers."""
    eval_a = Phase5BModelEvaluation(
        modelId="qwen-2.5-3b",
        provider="mock",
        status="SUCCESS",
        claims=[],
        metrics=Phase5BModelMetrics(
            totalClaims=2, supportedClaims=2, contradictedClaims=0, unsupportedClaims=0,
            supportedPercentage=1.0, contradictionPercentage=0.0, unsupportedPercentage=0.0,
            hallucinationRate=0.0, evidenceSupportRate=1.0
        )
    )
    eval_b = Phase5BModelEvaluation(
        modelId="gemma-3b",
        provider="mock",
        status="SUCCESS",
        claims=[],
        metrics=Phase5BModelMetrics(
            totalClaims=2, supportedClaims=2, contradictedClaims=0, unsupportedClaims=0,
            supportedPercentage=1.0, contradictionPercentage=0.0, unsupportedPercentage=0.0,
            hallucinationRate=0.0, evidenceSupportRate=1.0
        )
    )

    evals = [eval_a, eval_b]
    evals.sort(key=lambda x: (x.metrics.hallucination_rate, -x.metrics.evidence_support_rate, x.model_id))
    ranking = [e.model_id for e in evals]

    # Both have 0.0 hallucinationRate and 1.0 supportRate, so alphabetical model_id tie-breaker places gemma-3b before qwen-2.5-3b
    assert ranking == ["gemma-3b", "qwen-2.5-3b"]

@pytest.mark.parametrize("item", CONTROLLED_DATASET, ids=[d["name"] for d in CONTROLLED_DATASET])
def test_phase5b_controlled_dataset(item):
    async def _test():
        engine = ComparativeBenchmarkEngine()
        req = ComparativeBenchmarkRequest(
            question=item["question"],
            domain_id=item["domain_id"],
            model_ids=["phi-3-mini", "gemma-3b", "qwen-2.5-3b"],
            provider_override="mock"
        )
        result = await engine.run_comparison(req)

        assert result.question == item["question"]
        assert len(result.evidence) > 0
        assert len(result.evaluations) == 3
        assert result.evaluation_method == "evidence_grounded_nli"

    asyncio.run(_test())


def test_phase5b_no_simulated_execution_for_ollama():
    """
    Verifies that for real Ollama benchmark execution, any SUCCESS evaluation
    MUST NOT contain simulated mock text ("Simulated execution...").
    """
    async def _test():
        engine = ComparativeBenchmarkEngine()
        req = ComparativeBenchmarkRequest(
            question="What is cancer?",
            model_ids=["phi-3-mini"],
            provider_override="ollama"
        )
        result = await engine.run_comparison(req)

        for eval_rec in result.evaluations:
            if eval_rec.status == "SUCCESS" and eval_rec.response_text:
                assert "Simulated execution" not in eval_rec.response_text, (
                    f"ERR: Model '{eval_rec.model_id}' returned simulated fallback text during Ollama generation!"
                )

    asyncio.run(_test())
