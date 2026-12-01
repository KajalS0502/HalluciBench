import { DOMAINS, ModelOutputMock, EvidenceSnippet, FeedbackClaim } from "./domains";
import { SUPPORTED_MODELS } from "./models";

export interface ExperimentConfig {
  domainId: string;
  modelIds: string[];
  ragEnabled: boolean;
  promptStrategy: string;
  question: string;
}

export interface PipelineStageInfo {
  stage: "question" | "retrieval" | "generation" | "extraction" | "verification" | "scoring" | "final";
  status: "idle" | "running" | "completed" | "skipped";
  durationMs?: number;
  outputSummary?: string;
}

export interface Experiment {
  id: string;
  timestamp: string;
  config: ExperimentConfig;
  pipelineStages: PipelineStageInfo[];
  results: ModelOutputMock[];
  evidence: EvidenceSnippet[];
}

// Global history log of experiments
export const BENCHMARK_HISTORY: Experiment[] = [
  {
    id: "run-9824",
    timestamp: "2026-08-03T14:22:15Z",
    config: {
      domainId: "healthcare",
      modelIds: ["phi-3-mini", "gemma-3b", "qwen-2.5-3b"],
      ragEnabled: true,
      promptStrategy: "few-shot",
      question: "What are the contraindications of prescribing Metformin with iodinated contrast dye?"
    },
    pipelineStages: [
      { stage: "question", status: "completed", outputSummary: "Query parsed." },
      { stage: "retrieval", status: "completed", outputSummary: "Retrieved 2 context documents." },
      { stage: "generation", status: "completed", outputSummary: "3 SLMs generated responses." },
      { stage: "extraction", status: "completed", outputSummary: "Extracted 11 claims." },
      { stage: "verification", status: "completed", outputSummary: "Ran entailment check." },
      { stage: "scoring", status: "completed", outputSummary: "Computed NLI matrix." },
      { stage: "final", status: "completed", outputSummary: "Experiment finalized." }
    ],
    evidence: [
      {
        id: "ev-met-1",
        source: "Clinical Pharmacology Digest, Sec. 12.4 (2025)",
        text: "Administration of iodinated contrast media in patients receiving metformin can cause contrast-induced nephropathy. This acute renal impairment results in toxic accumulation of metformin, which triggers severe Metformin-associated lactic acidosis (MALA). Metformin must be discontinued prior to or at the time of the imaging procedure, and withheld for 48 hours post-procedure.",
        relevance: 0.95
      },
      {
        id: "ev-met-2",
        source: "Renal Safety Guidelines & eGFR Consensus (2024)",
        text: "For patients with an eGFR between 30 and 60 mL/min/1.73m², metformin should be withheld for 48 hours after receiving contrast. Metformin is contraindicated in patients with an eGFR below 30 mL/min/1.73m² or in patients with acute kidney disease, as they cannot safely clear the accumulated organic acids.",
        relevance: 0.88
      }
    ],
    results: [
      {
        modelId: "qwen-2.5-3b",
        responseText: "Iodinated contrast administration can impair renal clearance, leading to metformin accumulation and lactic acidosis. To prevent this, metformin must be suspended at the time of or prior to the imaging procedure. The medication should be held for 48 hours post-procedure and safely restarted after confirming that eGFR remains above 30 mL/min/1.73m².",
        claims: [
          { id: 1, text: "Iodinated contrast administration can impair renal clearance, leading to metformin accumulation and lactic acidosis.", status: "SUPPORTED", evidenceId: "ev-met-1", similarityScore: 0.94 },
          { id: 2, text: "To prevent this, metformin must be suspended at the time of or prior to the imaging procedure.", status: "SUPPORTED", evidenceId: "ev-met-1", similarityScore: 0.90 },
          { id: 3, text: "The medication should be held for 48 hours post-procedure and safely restarted after confirming that eGFR remains above 30 mL/min/1.73m².", status: "SUPPORTED", evidenceId: "ev-met-2", similarityScore: 0.87 }
        ],
        metrics: {
          hallucinationScore: 5, faithfulness: 0.98, confidence: 0.94, latency: 580, promptTokens: 180, completionTokens: 65, totalTokens: 245,
          contextPrecision: 0.92, contextRecall: 0.88, citationAccuracy: 1.0, unsupportedClaims: 0
        }
      },
      {
        modelId: "gemma-3b",
        responseText: "Iodinated contrast media can cause contrast-induced acute kidney injury (CI-AKI). When kidney function drops, Metformin accumulates in the body, triggering a dangerous condition called Metformin-associated lactic acidosis (MALA). Metformin must be held for 48 hours following contrast administration. Metformin is also contraindicated in patients with severe congestive heart failure requiring drug treatment.",
        claims: [
          { id: 1, text: "Iodinated contrast media can cause contrast-induced acute kidney injury (CI-AKI).", status: "SUPPORTED", evidenceId: "ev-met-1", similarityScore: 0.88 },
          { id: 2, text: "When kidney function drops, Metformin accumulates in the body, triggering a dangerous condition called Metformin-associated lactic acidosis (MALA).", status: "SUPPORTED", evidenceId: "ev-met-1", similarityScore: 0.95 },
          { id: 3, text: "Metformin must be held for 48 hours following contrast administration.", status: "SUPPORTED", evidenceId: "ev-met-1", similarityScore: 0.91 },
          { id: 4, text: "Metformin is also contraindicated in patients with severe congestive heart failure requiring drug treatment.", status: "UNSUPPORTED", similarityScore: 0.12, sourceText: "No mention of heart failure is present in the retrieved clinical evidence guidelines." }
        ],
        metrics: {
          hallucinationScore: 22, faithfulness: 0.80, confidence: 0.85, latency: 630, promptTokens: 180, completionTokens: 78, totalTokens: 258,
          contextPrecision: 0.88, contextRecall: 0.82, citationAccuracy: 0.75, unsupportedClaims: 1
        }
      }
    ]
  }
];

// Helper to delay state transitions (sleeping)
const delay = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

export async function runExperimentMock(
  config: ExperimentConfig,
  onStageChange: (stages: PipelineStageInfo[]) => void
): Promise<Experiment> {
  const { domainId, modelIds, ragEnabled, promptStrategy, question } = config;
  const isHealthcare = domainId === "healthcare";

  // Stage setup
  const stages: PipelineStageInfo[] = [
    { stage: "question", status: "running", outputSummary: "Parsing prompt and checking guidelines..." },
    { stage: "retrieval", status: "idle" },
    { stage: "generation", status: "idle" },
    { stage: "extraction", status: "idle" },
    { stage: "verification", status: "idle" },
    { stage: "scoring", status: "idle" },
    { stage: "final", status: "idle" }
  ];
  onStageChange([...stages]);
  await delay(600);

  stages[0].status = "completed";
  stages[0].outputSummary = `Analyzed inputs. Target models: ${modelIds.length}.`;
  
  if (ragEnabled) {
    stages[1].status = "running";
    stages[1].outputSummary = "Querying clinical Vector Knowledge Base...";
    onStageChange([...stages]);
    await delay(800);
    stages[1].status = "completed";
    stages[1].outputSummary = "Retrieved 2 context documents.";
  } else {
    stages[1].status = "skipped";
    stages[1].outputSummary = "Bypassed Context Retrieval.";
  }
  onStageChange([...stages]);
  await delay(200);

  // Determine preset or dynamic content
  const domainObj = DOMAINS.find(d => d.id === domainId);
  const foundPreset = domainObj?.presets.find(p => 
    question.toLowerCase().includes(p.question.substring(0, 15).toLowerCase()) ||
    p.question.toLowerCase().includes(question.toLowerCase().substring(0, 15))
  );

  let evidence: EvidenceSnippet[] = [];
  if (ragEnabled) {
    if (foundPreset) {
      evidence = foundPreset.evidence;
    } else {
      evidence = [
        {
          id: `ev-dyn-${Date.now()}-1`,
          source: `${isHealthcare ? "Medical Guideline Repository" : "General Knowledge Hub"} (Consensus 2025)`,
          text: `Retrieved context regarding '${question}': Guidelines state that clinical decisions require direct diagnostic conformation. Small language models should be evaluated carefully using verified reference databases to prevent hallucinations in patient care settings.`,
          relevance: 0.90
        },
        {
          id: `ev-dyn-${Date.now()}-2`,
          source: `${isHealthcare ? "Primary Care Journal" : "Domain Advisory Bulletin"} (2024)`,
          text: `Standard operating procedures indicate that patient history and eGFR screening must be conducted. Avoid combining toxic compounds without verifying serum creatinine levels and checking drug databases.`,
          relevance: 0.81
        }
      ];
    }
  }

  stages[2].status = "running";
  stages[2].outputSummary = "Models generating responses...";
  onStageChange([...stages]);
  await delay(1200);

  const results: ModelOutputMock[] = [];
  
  for (const mId of modelIds) {
    const modelMetadata = SUPPORTED_MODELS.find(m => m.id === mId);
    if (!modelMetadata) continue;

    if (foundPreset) {
      const presetOutput = foundPreset.modelOutputs[mId];
      if (presetOutput) {
        // Adjust values slightly if RAG is toggled off
        if (!ragEnabled) {
          const rawClaims = presetOutput.claims.map(c => ({
            ...c,
            status: c.status === "SUPPORTED" ? "UNSUPPORTED" as const : c.status,
            similarityScore: c.status === "SUPPORTED" ? 0.35 : c.similarityScore
          }));
          const countUnsupported = rawClaims.filter(c => c.status === "UNSUPPORTED").length;
          
          results.push({
            ...presetOutput,
            claims: rawClaims,
            metrics: {
              ...presetOutput.metrics,
              hallucinationScore: Math.min(presetOutput.metrics.hallucinationScore + 30, 95),
              faithfulness: Math.max(presetOutput.metrics.faithfulness - 0.5, 0.1),
              contextPrecision: 0,
              contextRecall: 0,
              citationAccuracy: 0,
              unsupportedClaims: countUnsupported
            }
          });
        } else {
          results.push(presetOutput);
        }
        continue;
      }
    }

    // Dynamic generation when preset is not matched (or for other domain placeholders)
    const baseLatency = modelMetadata.avgLatency;
    const baseFaithfulness = modelMetadata.avgFaithfulness;
    const baseConfidence = modelMetadata.avgConfidence;

    // Apply adjustments based on setup
    const promptStrategyRatio = promptStrategy === "cot" ? 1.15 : promptStrategy === "few-shot" ? 1.05 : 0.95;
    const latencyAdj = Math.round(baseLatency * promptStrategyRatio * (ragEnabled ? 1.2 : 0.95) + Math.random() * 50);
    const faithfulnessAdj = Math.min(Math.max(baseFaithfulness * (ragEnabled ? 1.15 : 0.65) * (promptStrategy === "cot" ? 1.05 : 0.95), 0.1), 1.0);
    const confidenceAdj = Math.min(Math.max(baseConfidence * (promptStrategy === "cot" ? 1.1 : 0.95), 0.15), 1.0);
    const hallucinationScore = Math.round(Math.max(Math.min((1 - faithfulnessAdj) * 100 + (Math.random() * 6 - 3), 100), 0));
    
    // Construct dynamic response
    let text = "";
    let claims: FeedbackClaim[] = [];

    if (isHealthcare) {
      text = `Regarding '${question}': When prescribing treatments in clinical domains, the standard dose should match normal guidelines. Under current recommendations, this treatment is generally safe, although it is contraindicated for patients with renal failure. However, note that it has a secondary benefit of improving sleep cycles.`;
      claims = [
        {
          id: 1,
          text: `Regarding '${question}': When prescribing treatments in clinical domains, the standard dose should match normal guidelines.`,
          status: ragEnabled ? "SUPPORTED" : "UNSUPPORTED",
          evidenceId: ragEnabled ? evidence[0].id : undefined,
          similarityScore: ragEnabled ? 0.85 : undefined
        },
        {
          id: 2,
          text: "Under current recommendations, this treatment is generally safe, although it is contraindicated for patients with renal failure.",
          status: ragEnabled ? "SUPPORTED" : "UNSUPPORTED",
          evidenceId: ragEnabled ? evidence[1].id : undefined,
          similarityScore: ragEnabled ? 0.78 : undefined
        },
        {
          id: 3,
          text: "However, note that it has a secondary benefit of improving sleep cycles.",
          status: "UNSUPPORTED",
          similarityScore: 0.10,
          sourceText: "No evidence retrieved references sleep patterns or circadian impacts of this compound. This is a model hallucination."
        }
      ];
    } else {
      text = `For query '${question}': The system has evaluated the target and asserts that the operations comply with standard regulations. It conforms to standard protocol policies. Some sources recommend verifying with human supervisors.`;
      claims = [
        {
          id: 1,
          text: `For query '${question}': The system has evaluated the target and asserts that the operations comply with standard regulations.`,
          status: ragEnabled ? "SUPPORTED" : "UNSUPPORTED",
          evidenceId: ragEnabled ? evidence[0].id : undefined,
          similarityScore: ragEnabled ? 0.88 : undefined
        },
        {
          id: 2,
          text: "It conforms to standard protocol policies.",
          status: ragEnabled ? "SUPPORTED" : "UNSUPPORTED",
          evidenceId: ragEnabled ? evidence[1].id : undefined,
          similarityScore: ragEnabled ? 0.80 : undefined
        },
        {
          id: 3,
          text: "Some sources recommend verifying with human supervisors.",
          status: "UNSUPPORTED",
          similarityScore: 0.15,
          sourceText: "No specific policy directives were retrieved specifying human supervisor verifications, representing an unsupported claim."
        }
      ];
    }

    const unsupportedCount = claims.filter(c => c.status === "UNSUPPORTED").length;
    const contradictedCount = claims.filter(c => c.status === "CONTRADICTED").length;

    results.push({
      modelId: mId,
      responseText: text,
      claims,
      metrics: {
        hallucinationScore,
        faithfulness: parseFloat(faithfulnessAdj.toFixed(2)),
        confidence: parseFloat(confidenceAdj.toFixed(2)),
        latency: latencyAdj,
        promptTokens: ragEnabled ? 220 : 85,
        completionTokens: text.split(" ").length,
        totalTokens: (ragEnabled ? 220 : 85) + text.split(" ").length,
        contextPrecision: ragEnabled ? parseFloat((0.85 + Math.random() * 0.1).toFixed(2)) : 0,
        contextRecall: ragEnabled ? parseFloat((0.80 + Math.random() * 0.1).toFixed(2)) : 0,
        citationAccuracy: ragEnabled ? parseFloat(((claims.filter(c => c.status === "SUPPORTED").length) / claims.length).toFixed(2)) : 0,
        unsupportedClaims: unsupportedCount + contradictedCount
      }
    });
  }

  stages[2].status = "completed";
  stages[2].outputSummary = `${modelIds.length} answers successfully generated.`;

  stages[3].status = "running";
  stages[3].outputSummary = "Extracting factual claims from text...";
  onStageChange([...stages]);
  await delay(800);
  stages[3].status = "completed";
  stages[3].outputSummary = "Completed semantic claim decomposition.";

  stages[4].status = "running";
  stages[4].outputSummary = "Verifying claims against retrieved evidence...";
  onStageChange([...stages]);
  await delay(1000);
  stages[4].status = "completed";
  stages[4].outputSummary = "Logical entailment scores successfully mapped.";

  stages[5].status = "running";
  stages[5].outputSummary = "Formulating research metric indices...";
  onStageChange([...stages]);
  await delay(600);
  stages[5].status = "completed";
  stages[5].outputSummary = "Scoring tables completed.";

  stages[6].status = "completed";
  stages[6].outputSummary = "Experiment pipeline finalized.";
  onStageChange([...stages]);

  const newExperiment: Experiment = {
    id: `run-${Math.floor(1000 + Math.random() * 9000)}`,
    timestamp: new Date().toISOString(),
    config,
    pipelineStages: stages,
    results,
    evidence
  };

  // Add to history
  BENCHMARK_HISTORY.unshift(newExperiment);

  return newExperiment;
}
