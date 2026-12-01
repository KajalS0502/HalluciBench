import time
import datetime
from typing import List, Optional
from app.schemas.experiment import (
    ComparativeBenchmarkRequest,
    Phase5BComparisonResult,
    Phase5BModelEvaluation,
    Phase5BModelMetrics,
    EvidenceSnippet,
    FeedbackClaim,
    ExperimentConfig
)
from app.pipeline.generator import SLMGenerator
from app.pipeline.extractor import get_claim_extractor
from app.pipeline.verifier import get_verifier
from app.pipeline.retriever import get_retriever
from app.core.config import settings
from app.core.logger import logger

class ComparativeBenchmarkEngine:
    """
    Phase 5B Multi-SLM Comparative Hallucination Benchmarking Engine.
    Evaluates multiple Small Language Models (e.g. Phi-3 Mini, Gemma 2B, Qwen 2.5 3B)
    under identical question and evidence conditions using the Phase 5A Cross-Encoder NLI Verifier.
    """

    def __init__(self):
        self.retriever = get_retriever()
        self.generator = SLMGenerator()
        self.extractor = get_claim_extractor()
        self.verifier = get_verifier()

    async def run_comparison(self, request: ComparativeBenchmarkRequest) -> Phase5BComparisonResult:
        logger.info(f"[Phase5B] Starting comparative benchmark for question: \"{request.question}\"")
        
        # 1. Single Evidence Retrieval Stage (Retrieved EXACTLY ONCE for all models)
        evidence: List[EvidenceSnippet] = []
        if request.rag_enabled:
            logger.info(f"[Phase5B] Retrieving context evidence for domain '{request.domain_id}'...")
            evidence = await self.retriever.retrieve(
                query=request.question,
                domain_id=request.domain_id,
                rag_enabled=request.rag_enabled,
                top_k=settings.TOP_K
            )
            logger.info(f"[Phase5B] Single retrieval completed: {len(evidence)} evidence snippets loaded.")
        else:
            logger.info("[Phase5B] RAG disabled for comparative benchmark. Bypassing context retrieval.")

        evaluations: List[Phase5BModelEvaluation] = []

        # 2. Multi-SLM Evaluation Loop
        for model_id in request.model_ids:
            logger.info(f"[Phase5B] Model: {model_id}")
            try:
                config = ExperimentConfig(
                    domainId=request.domain_id,
                    modelIds=[model_id],
                    ragEnabled=request.rag_enabled,
                    promptStrategy="zero-shot",
                    question=request.question,
                    providerOverride=request.provider_override
                )

                # Generation (Explicitly scoped to Phase 5B: temperature=0.0, seed=42)
                gen_out = await self.generator.generate_response(
                    model_id=model_id,
                    prompt=request.question,
                    evidence=evidence,
                    config=config,
                    temperature=0.0,
                    extra_params={"seed": 42}
                )
                response_text = gen_out["response_text"]
                provider_name = gen_out.get("provider", request.provider_override or settings.DEFAULT_PROVIDER)

                # Claim Extraction (Reusing existing HeuristicClaimExtractor)
                claim_strings = await self.extractor.extract_claims(response_text)
                logger.info(f"[Phase5B] Model '{model_id}' generated {len(claim_strings)} claims.")

                # NLI Verification (Reusing existing Phase 5A NLIModelVerifier)
                verified_claims: List[FeedbackClaim] = await self.verifier.verify_claims(claim_strings, evidence)

                # Calculate Phase 5B Metrics
                total_c = len(verified_claims)
                supported_c = sum(1 for c in verified_claims if c.status == "SUPPORTED")
                contradicted_c = sum(1 for c in verified_claims if c.status == "CONTRADICTION")
                unsupported_c = sum(1 for c in verified_claims if c.status == "UNSUPPORTED")

                if total_c > 0:
                    supported_pct = round(supported_c / total_c, 4)
                    contra_pct = round(contradicted_c / total_c, 4)
                    unsupported_pct = round(unsupported_c / total_c, 4)
                    hallucination_rate = round((contradicted_c + unsupported_c) / total_c, 4)
                    evidence_support_rate = round(supported_c / total_c, 4)
                else:
                    supported_pct = 0.0
                    contra_pct = 0.0
                    unsupported_pct = 0.0
                    hallucination_rate = None
                    evidence_support_rate = None

                metrics = Phase5BModelMetrics(
                    totalClaims=total_c,
                    supportedClaims=supported_c,
                    contradictedClaims=contradicted_c,
                    unsupportedClaims=unsupported_c,
                    supportedPercentage=supported_pct,
                    contradictionPercentage=contra_pct,
                    unsupportedPercentage=unsupported_pct,
                    hallucinationRate=hallucination_rate,
                    evidenceSupportRate=evidence_support_rate
                )

                eval_record = Phase5BModelEvaluation(
                    modelId=model_id,
                    provider=provider_name,
                    status="SUCCESS",
                    error=None,
                    responseText=response_text,
                    claims=verified_claims,
                    metrics=metrics
                )

                logger.info(
                    f"[Phase5B] {model_id}: supported={supported_c}, "
                    f"contradicted={contradicted_c}, unsupported={unsupported_c}, "
                    f"hallucination_rate={hallucination_rate}"
                )
                evaluations.append(eval_record)

            except Exception as e:
                logger.error(f"[Phase5B] Evaluation for model '{model_id}' failed: {e}")
                evaluations.append(
                    Phase5BModelEvaluation(
                        modelId=model_id,
                        provider=request.provider_override or settings.DEFAULT_PROVIDER,
                        status="FAILED",
                        error=str(e),
                        responseText=None,
                        claims=[],
                        metrics=None
                    )
                )

        # 3. Deterministic Ranking Logic (SUCCESS evaluations with valid non-None metrics only)
        successful_evals = [
            e for e in evaluations 
            if e.status == "SUCCESS" and e.metrics is not None and e.metrics.hallucination_rate is not None
        ]
        
        # Primary: lowest hallucination_rate
        # Secondary: highest evidence_support_rate (-rate)
        # Tertiary: model_id ascending
        successful_evals.sort(key=lambda x: (x.metrics.hallucination_rate, -x.metrics.evidence_support_rate, x.model_id))
        
        ranking = [e.model_id for e in successful_evals]

        result = Phase5BComparisonResult(
            question=request.question,
            domainId=request.domain_id,
            evidence=evidence,
            evaluations=evaluations,
            ranking=ranking,
            evaluationMethod="evidence_grounded_nli",
            judgeModel=None,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z"
        )

        logger.info(f"[Phase5B] Comparative benchmark completed. Ranking: {ranking}")
        return result
