import os
import json
import time
import datetime
from typing import List, Optional, Dict, Any

from app.pipeline.comparative import ComparativeBenchmarkEngine
from app.schemas.experiment import (
    ComparativeBenchmarkRequest,
    Phase5BComparisonResult,
    Phase5BModelEvaluation,
    Phase5BModelMetrics,
    EvidenceSnippet,
    FeedbackClaim,
    ExperimentConfig
)
from app.core.config import settings
from app.core.logger import logger

class MedQuADComparativeEngine(ComparativeBenchmarkEngine):
    """
    Enhanced Comparative Benchmark Engine handling both:
    1. RAG-ON (rag_enabled=True): Retrieves Top-10 evidence via VectorRetriever from MedQuAD corpus,
       builds context prompt, and evaluates claims against Top-10 snippets.
    2. RAG-OFF (rag_enabled=False): Bypasses VectorRetriever, does NOT put reference answer in prompt
       (SLMs generate zero-shot), matches question to MedQuAD pilot subset record, and uses
       record['reference_answer'] ONLY as evaluation ground truth for NLI verification.
    """

    def __init__(self):
        super().__init__()
        backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.subset_path = os.path.join(backend_dir, "data", "medquad", "benchmark", "medquad_pilot_subset.json")
        self._subset_records: Optional[List[Dict[str, Any]]] = None

    def _load_subset_records(self) -> List[Dict[str, Any]]:
        if self._subset_records is None:
            if not os.path.exists(self.subset_path):
                raise FileNotFoundError(f"[MedQuADEngine] MedQuAD pilot subset not found at '{self.subset_path}'.")
            with open(self.subset_path, "r", encoding="utf-8") as f:
                self._subset_records = json.load(f)
        return self._subset_records

    def _find_medquad_record(self, question: str) -> Optional[Dict[str, Any]]:
        records = self._load_subset_records()
        q_norm = question.strip().lower()
        
        # 1. Exact match
        for r in records:
            if r.get("question", "").strip().lower() == q_norm:
                return r
                
        # 2. Substring match fallback
        for r in records:
            if q_norm in r.get("question", "").strip().lower() or r.get("question", "").strip().lower() in q_norm:
                return r
                
        return None

    async def run_comparison(self, request: ComparativeBenchmarkRequest) -> Phase5BComparisonResult:
        if request.rag_enabled:
            # RAG-ON: Use frozen Phase 5B ComparativeBenchmarkEngine pipeline directly
            logger.info("[MedQuADEngine] Executing RAG-ON benchmark via VectorRetriever...")
            return await super().run_comparison(request)

        # RAG-OFF: MedQuAD Ground-Truth Reference Answer Evaluation
        logger.info(f"[MedQuADEngine] Executing RAG-OFF benchmark for question: \"{request.question}\"")
        logger.info("[MedQuADEngine] VectorRetriever is BYPASSED (0 evidence chunks retrieved for prompt construction).")

        record = self._find_medquad_record(request.question)
        if not record:
            raise ValueError(f"Question '{request.question}' was not found in MedQuAD pilot subset dataset.")

        ref_answer = record.get("reference_answer", "")
        if not ref_answer:
            raise ValueError(f"MedQuAD record '{record.get('record_id')}' contains no reference answer.")

        # Ground-truth evidence object for NLI evaluation ONLY
        gt_evidence = [
            EvidenceSnippet(
                id=f"gt-{record.get('record_id', 'medquad')}",
                source="MedQuAD Ground-Truth Reference Answer",
                text=ref_answer,
                relevance=1.0
            )
        ]

        evaluations: List[Phase5BModelEvaluation] = []

        for model_id in request.model_ids:
            logger.info(f"[MedQuADEngine] Model (RAG-OFF): {model_id}")
            try:
                config = ExperimentConfig(
                    domainId=request.domain_id,
                    modelIds=[model_id],
                    ragEnabled=False, # Explicitly RAG OFF
                    promptStrategy="zero-shot",
                    question=request.question,
                    providerOverride=request.provider_override
                )

                # Generation: Pass evidence=[] and ragEnabled=False
                # Model receives ZERO external context in prompt
                gen_out = await self.generator.generate_response(
                    model_id=model_id,
                    prompt=request.question,
                    evidence=[], # Empty evidence for prompt generator
                    config=config,
                    temperature=0.0,
                    extra_params={"seed": 42}
                )
                response_text = gen_out["response_text"]
                provider_name = gen_out.get("provider", request.provider_override or settings.DEFAULT_PROVIDER)

                # Claim Extraction (Reusing frozen extractor.py)
                claim_strings = await self.extractor.extract_claims(response_text)
                logger.info(f"[MedQuADEngine] Model '{model_id}' generated {len(claim_strings)} claims.")

                # NLI Verification against ground-truth reference answer (Reusing frozen verifier_nli.py)
                verified_claims: List[FeedbackClaim] = await self.verifier.verify_claims(claim_strings, gt_evidence)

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
                    f"[MedQuADEngine] {model_id} (RAG-OFF): supported={supported_c}, "
                    f"contradicted={contradicted_c}, unsupported={unsupported_c}, "
                    f"hallucination_rate={hallucination_rate}"
                )
                evaluations.append(eval_record)

            except Exception as e:
                logger.error(f"[MedQuADEngine] Evaluation for model '{model_id}' failed: {e}")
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

        # Deterministic Ranking
        successful_evals = [
            e for e in evaluations 
            if e.status == "SUCCESS" and e.metrics is not None and e.metrics.hallucination_rate is not None
        ]
        successful_evals.sort(key=lambda x: (x.metrics.hallucination_rate, -x.metrics.evidence_support_rate, x.model_id))
        ranking = [e.model_id for e in successful_evals]

        result = Phase5BComparisonResult(
            question=request.question,
            domainId=request.domain_id,
            evidence=gt_evidence,
            evaluations=evaluations,
            ranking=ranking,
            evaluationMethod="ground_truth_reference_nli",
            judgeModel=None,
            timestamp=datetime.datetime.utcnow().isoformat() + "Z"
        )

        logger.info(f"[MedQuADEngine] RAG-OFF comparative benchmark completed. Ranking: {ranking}")
        return result
