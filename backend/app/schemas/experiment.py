from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Literal

class PipelineStageInfo(BaseModel):
    stage: Literal["question", "retrieval", "generation", "extraction", "verification", "scoring", "final"]
    status: Literal["idle", "running", "completed", "skipped", "failed"]
    duration_ms: Optional[int] = Field(default=None, alias="durationMs")
    output_summary: Optional[str] = Field(default=None, alias="outputSummary")

    class Config:
        populate_by_name = True

class ExperimentConfig(BaseModel):
    domain_id: str = Field(..., alias="domainId")
    model_ids: List[str] = Field(..., alias="modelIds")
    rag_enabled: bool = Field(default=True, alias="ragEnabled")
    prompt_strategy: str = Field(default="zero-shot", alias="promptStrategy")
    question: str
    provider_override: Optional[str] = Field(default=None, alias="providerOverride")

    class Config:
        populate_by_name = True

class FeedbackClaim(BaseModel):
    id: int
    text: str
    status: Literal["SUPPORTED", "CONTRADICTION", "UNSUPPORTED"]
    evidence_id: Optional[str] = Field(default=None, alias="evidenceId")
    similarity_score: Optional[float] = Field(default=None, alias="similarityScore")
    source_text: Optional[str] = Field(default=None, alias="sourceText")
    semantic_score: Optional[float] = Field(default=None, alias="semanticScore")
    lexical_score: Optional[float] = Field(default=None, alias="lexicalScore")
    combined_score: Optional[float] = Field(default=None, alias="combinedScore")
    matched_evidence: Optional[str] = Field(default=None, alias="matchedEvidence")
    matched_evidence_id: Optional[str] = Field(default=None, alias="matchedEvidenceId")
    entailment_score: Optional[float] = Field(default=None, alias="entailmentScore")
    contradiction_score: Optional[float] = Field(default=None, alias="contradictionScore")
    neutral_score: Optional[float] = Field(default=None, alias="neutralScore")
    confidence: Optional[float] = Field(default=None, alias="confidence")

    class Config:
        populate_by_name = True

class MetricsBreakdown(BaseModel):
    hallucination_score: float = Field(..., alias="hallucinationScore")
    faithfulness: float
    confidence: float
    latency: int
    prompt_tokens: int = Field(..., alias="promptTokens")
    completion_tokens: int = Field(..., alias="completionTokens")
    total_tokens: int = Field(..., alias="totalTokens")
    context_precision: float = Field(..., alias="contextPrecision")
    context_recall: float = Field(..., alias="contextRecall")
    citation_accuracy: float = Field(..., alias="citationAccuracy")
    unsupported_claims: int = Field(..., alias="unsupportedClaims")

    class Config:
        populate_by_name = True

class ModelOutputResult(BaseModel):
    model_id: str = Field(..., alias="modelId")
    response_text: str = Field(..., alias="responseText")
    claims: List[FeedbackClaim]
    metrics: MetricsBreakdown

    class Config:
        populate_by_name = True

class EvidenceSnippet(BaseModel):
    id: str
    source: str
    text: str
    relevance: float

class ExperimentRecord(BaseModel):
    id: str
    timestamp: str
    config: ExperimentConfig
    pipeline_stages: List[PipelineStageInfo] = Field(..., alias="pipelineStages")
    results: List[ModelOutputResult]
    evidence: List[EvidenceSnippet]

    class Config:
        populate_by_name = True


# ============================================================
# Phase 5B Multi-SLM Comparative Benchmarking Schemas
# ============================================================

class Phase5BModelMetrics(BaseModel):
    total_claims: int = Field(..., alias="totalClaims")
    supported_claims: int = Field(..., alias="supportedClaims")
    contradicted_claims: int = Field(..., alias="contradictedClaims")
    unsupported_claims: int = Field(..., alias="unsupportedClaims")
    supported_percentage: float = Field(..., alias="supportedPercentage")
    contradiction_percentage: float = Field(..., alias="contradictionPercentage")
    unsupported_percentage: float = Field(..., alias="unsupportedPercentage")
    hallucination_rate: Optional[float] = Field(default=None, alias="hallucinationRate")
    evidence_support_rate: Optional[float] = Field(default=None, alias="evidenceSupportRate")

    class Config:
        populate_by_name = True


class Phase5BModelEvaluation(BaseModel):
    model_id: str = Field(..., alias="modelId")
    provider: str
    status: Literal["SUCCESS", "FAILED"]
    error: Optional[str] = None
    response_text: Optional[str] = Field(default=None, alias="responseText")
    claims: List[FeedbackClaim] = Field(default_factory=list)
    metrics: Optional[Phase5BModelMetrics] = None

    class Config:
        populate_by_name = True


class Phase5BComparisonResult(BaseModel):
    question: str
    domain_id: str = Field(..., alias="domainId")
    evidence: List[EvidenceSnippet]
    evaluations: List[Phase5BModelEvaluation]
    ranking: List[str]
    evaluation_method: str = Field(default="evidence_grounded_nli", alias="evaluationMethod")
    judge_model: Optional[str] = Field(default=None, alias="judgeModel")
    timestamp: str

    class Config:
        populate_by_name = True


class ComparativeBenchmarkRequest(BaseModel):
    question: str
    domain_id: str = Field(default="healthcare", alias="domainId")
    model_ids: List[str] = Field(
        default_factory=lambda: ["phi-3-mini", "gemma-3b", "qwen-2.5-3b"],
        alias="modelIds"
    )
    rag_enabled: bool = Field(default=True, alias="ragEnabled")
    provider_override: Optional[str] = Field(default=None, alias="providerOverride")

    class Config:
        populate_by_name = True
