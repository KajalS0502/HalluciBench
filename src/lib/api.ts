import {
  ExperimentConfig,
  Experiment,
  PipelineStageInfo,
  runExperimentMock,
  BENCHMARK_HISTORY,
} from "@/data/experiments";
import { SUPPORTED_MODELS, Model } from "@/data/models";
import { EvidenceSnippet } from "@/data/domains";

const API_BASE_URL = (
  process.env.NEXT_PUBLIC_BACKEND_URL || 
  process.env.NEXT_PUBLIC_API_URL || 
  "http://localhost:8000/api/v1"
).replace(/\/$/, "");

/**
 * Health check helper for FastAPI AI backend with explicit diagnostic logging.
 */
export async function checkBackendHealth(): Promise<boolean> {
  const healthUrl = `${API_BASE_URL}/health`;
  console.log(`[NetworkDebug] API Base URL = ${API_BASE_URL}`);
  console.log(`[NetworkDebug] Health Check URL = ${healthUrl}`);

  try {
    const res = await fetch(healthUrl, { cache: "no-store" });
    console.log(`[NetworkDebug] Response Status = ${res.status}`);

    if (!res.ok) {
      console.error(`[NetworkDebug] Health check HTTP error ${res.status}`);
      return false;
    }

    const data = await res.json();
    console.log(`[NetworkDebug] Response Body =`, data);

    const isOnline = data && (data.status === "online" || data.status === "ok");
    return isOnline;
  } catch (e: unknown) {
    console.error(`[NetworkDebug] Health check fetch exception:`, e);
    return false;
  }
}

/**
 * Fetch supported model catalog from Python backend (with fallback).
 */
export async function fetchModels(): Promise<Model[]> {
  try {
    const res = await fetch(`${API_BASE_URL}/models`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP error ${res.status}`);
    const data = await res.json();
    return data;
  } catch (e) {
    console.warn("[NetworkDebug] Backend models catalog fetch failed. Using fallback catalog:", e);
    return SUPPORTED_MODELS;
  }
}

/**
 * Run benchmark execution via FastAPI backend (with fallback to mock runner).
 */
export async function runBenchmarkAPI(
  config: ExperimentConfig,
  onStageChange?: (stages: PipelineStageInfo[]) => void
): Promise<Experiment> {
  console.log(`[NetworkDebug] Triggering runBenchmarkAPI for query: "${config.question}"`);
  
  const isHealthy = await checkBackendHealth();
  if (!isHealthy) {
    console.error("[NetworkDebug] Backend health check returned FALSE. Triggering local fallback.");
    throw new Error("Backend offline. Falling back to local runner.");
  }

  try {
    const targetUrl = `${API_BASE_URL}/benchmark/run`;
    console.log(`[NetworkDebug] Dispatching benchmark run to ${targetUrl}...`);

    const res = await fetch(targetUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config)
    });

    if (!res.ok) {
      console.error(`[NetworkDebug] Benchmark API returned error status ${res.status}`);
      throw new Error(`Backend error ${res.status}`);
    }

    const data: Experiment = await res.json();
    console.log(`[NetworkDebug] Benchmark execution returned successfully. Experiment ID: ${data.id}`);

    if (onStageChange && data.pipelineStages) {
      onStageChange(data.pipelineStages);
    }
    
    return data;
  } catch (e) {
    console.warn("[NetworkDebug] Executing via mock fallback engine due to exception:", e);
    return runExperimentMock(config, onStageChange || (() => {}));
  }
}

export interface ComparativeBenchmarkRequest {
  question: string;
  domainId?: string;
  modelIds?: string[];
  ragEnabled?: boolean;
  providerOverride?: string | null;
}

export interface Phase5BModelMetrics {
  totalClaims: number;
  supportedClaims: number;
  contradictedClaims: number;
  unsupportedClaims: number;
  supportedPercentage: number;
  contradictionPercentage: number;
  unsupportedPercentage: number;
  hallucinationRate: number | null;
  evidenceSupportRate: number | null;
}

export interface Phase5BClaim {
  id: number;
  text: string;
  status: "SUPPORTED" | "CONTRADICTION" | "CONTRADICTED" | "UNSUPPORTED";
  evidenceId?: string | null;
  similarityScore?: number | null;
  sourceText?: string | null;
  semanticScore?: number | null;
  lexicalScore?: number | null;
  combinedScore?: number | null;
  matchedEvidence?: string | null;
  matchedEvidenceId?: string | null;
  entailmentScore?: number | null;
  contradictionScore?: number | null;
  neutralScore?: number | null;
  confidence?: number | null;
}

export interface Phase5BModelEvaluation {
  modelId: string;
  provider: string;
  status: "SUCCESS" | "FAILED";
  error?: string | null;
  responseText?: string | null;
  claims: Phase5BClaim[];
  metrics?: Phase5BModelMetrics | null;
}

export interface Phase5BComparisonResult {
  question: string;
  domainId: string;
  evidence: EvidenceSnippet[];
  evaluations: Phase5BModelEvaluation[];
  ranking: string[];
  evaluationMethod: string;
  judgeModel?: string | null;
  timestamp: string;
}

/**
 * Execute Phase 5B Multi-SLM Comparative Benchmark via FastAPI backend (NO mock fallback).
 */
export async function runComparativeBenchmarkAPI(
  request: ComparativeBenchmarkRequest
): Promise<Phase5BComparisonResult> {
  console.log(`[NetworkDebug] Triggering runComparativeBenchmarkAPI for query: "${request.question}"`);

  const isHealthy = await checkBackendHealth();
  if (!isHealthy) {
    throw new Error("Backend API is offline. Please start the backend using the CUDA-enabled backend/venv312 environment.");
  }

  const targetUrl = `${API_BASE_URL}/benchmark/compare`;
  console.log(`[NetworkDebug] Dispatching comparative benchmark to ${targetUrl}...`);

  const res = await fetch(targetUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question: request.question,
      domainId: request.domainId || "healthcare",
      modelIds: request.modelIds || ["phi-3-mini", "gemma-3b", "qwen-2.5-3b"],
      ragEnabled: request.ragEnabled !== undefined ? request.ragEnabled : true,
      providerOverride: request.providerOverride || null
    })
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(`Comparative API returned HTTP ${res.status}: ${errText || res.statusText}`);
  }

  const data: Phase5BComparisonResult = await res.json();
  console.log(`[NetworkDebug] Comparative benchmark completed. Ranking:`, data.ranking);
  return data;
}

/**
 * Fetch experiment history for Leaderboard & Research comparison (with fallback).
 */
export async function fetchExperiments(): Promise<Experiment[]> {
  try {
    const res = await fetch(`${API_BASE_URL}/experiments`, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP error ${res.status}`);
    const data: Experiment[] = await res.json();
    return data.length > 0 ? data : BENCHMARK_HISTORY;
  } catch (e) {
    console.warn("[NetworkDebug] Backend experiment history fetch failed. Using fallback history:", e);
    return BENCHMARK_HISTORY;
  }
}

