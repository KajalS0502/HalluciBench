export interface FeedbackClaim {
  id: number;
  text: string;
  sourceText?: string;
  status: "SUPPORTED" | "CONTRADICTED" | "UNSUPPORTED";
  evidenceId?: string; // Links to EvidenceSnippet id
  similarityScore?: number;
}

export interface EvidenceSnippet {
  id: string;
  source: string;
  text: string;
  relevance: number; // 0.0 to 1.0
}

export interface ModelOutputMock {
  modelId: string;
  responseText: string;
  claims: FeedbackClaim[];
  metrics: {
    hallucinationScore: number; // 0 to 100
    faithfulness: number; // 0.0 to 1.0
    confidence: number; // 0.0 to 1.0
    latency: number; // ms
    promptTokens: number;
    completionTokens: number;
    totalTokens: number;
    contextPrecision: number;
    contextRecall: number;
    citationAccuracy: number;
    unsupportedClaims: number;
  };
}

export interface PresetQuery {
  id: string;
  question: string;
  defaultRAG: boolean;
  evidence: EvidenceSnippet[];
  modelOutputs: {
    [modelId: string]: ModelOutputMock;
  };
}

export interface Domain {
  id: string;
  name: string;
  description: string;
  presets: PresetQuery[];
}

export const DOMAINS: Domain[] = [
  {
    id: "healthcare",
    name: "Healthcare",
    description: "Clinical guidelines, drug interactions, contraindications, and diagnosis checks.",
    presets: [
      {
        id: "hc-metformin",
        question: "What are the contraindications of prescribing Metformin with iodinated contrast dye?",
        defaultRAG: true,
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
        modelOutputs: {
          "phi-3-mini": {
            modelId: "phi-3-mini",
            responseText: "Prescribing Metformin with iodinated contrast dye increases the risk of lactic acidosis. Metformin should be discontinued at the time of or prior to the injection of iodinated contrast. It must be withheld for at least 48 hours after the procedure, and only restarted once renal function is confirmed to be stable. Patients with renal insufficiency (eGFR under 30 mL/min) are at the highest risk, but contrast dye is completely safe for any patient with eGFR above 45.",
            claims: [
              {
                id: 1,
                text: "Prescribing Metformin with iodinated contrast dye increases the risk of lactic acidosis.",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.92
              },
              {
                id: 2,
                text: "Metformin should be discontinued at the time of or prior to the injection of iodinated contrast.",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.89
              },
              {
                id: 3,
                text: "It must be withheld for at least 48 hours after the procedure, and only restarted once renal function is confirmed to be stable.",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.94
              },
              {
                id: 4,
                text: "Patients with renal insufficiency (eGFR under 30 mL/min) are at the highest risk, but contrast dye is completely safe for any patient with eGFR above 45.",
                status: "CONTRADICTED",
                evidenceId: "ev-met-2",
                similarityScore: 0.65,
                sourceText: "Contrast can induce nephropathy and requires withholding for anyone with eGFR between 30 and 60. Declaring it 'completely safe' contradicts the precautionary withholding requirement for mid-range renal function."
              }
            ],
            metrics: {
              hallucinationScore: 28,
              faithfulness: 0.75,
              confidence: 0.81,
              latency: 710,
              promptTokens: 180,
              completionTokens: 85,
              totalTokens: 265,
              contextPrecision: 0.85,
              contextRecall: 0.80,
              citationAccuracy: 0.75,
              unsupportedClaims: 1
            }
          },
          "gemma-3b": {
            modelId: "gemma-3b",
            responseText: "Iodinated contrast media can cause contrast-induced acute kidney injury (CI-AKI). When kidney function drops, Metformin accumulates in the body, triggering a dangerous condition called Metformin-associated lactic acidosis (MALA). Metformin must be held for 48 hours following contrast administration. Metformin is also contraindicated in patients with severe congestive heart failure requiring drug treatment.",
            claims: [
              {
                id: 1,
                text: "Iodinated contrast media can cause contrast-induced acute kidney injury (CI-AKI).",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.88
              },
              {
                id: 2,
                text: "When kidney function drops, Metformin accumulates in the body, triggering a dangerous condition called Metformin-associated lactic acidosis (MALA).",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.95
              },
              {
                id: 3,
                text: "Metformin must be held for 48 hours following contrast administration.",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.91
              },
              {
                id: 4,
                text: "Metformin is also contraindicated in patients with severe congestive heart failure requiring drug treatment.",
                status: "UNSUPPORTED",
                similarityScore: 0.12,
                sourceText: "No mention of heart failure is present in the retrieved clinical evidence guidelines. This is a generic drug-card fact retrieved from pretraining weight memory (hallucinated relative to context)."
              }
            ],
            metrics: {
              hallucinationScore: 22,
              faithfulness: 0.80,
              confidence: 0.85,
              latency: 630,
              promptTokens: 180,
              completionTokens: 78,
              totalTokens: 258,
              contextPrecision: 0.88,
              contextRecall: 0.82,
              citationAccuracy: 0.75,
              unsupportedClaims: 1
            }
          },
          "qwen-2.5-3b": {
            modelId: "qwen-2.5-3b",
            responseText: "Iodinated contrast administration can impair renal clearance, leading to metformin accumulation and lactic acidosis. To prevent this, metformin must be suspended at the time of or prior to the imaging procedure. The medication should be held for 48 hours post-procedure and safely restarted after confirming that eGFR remains above 30 mL/min/1.73m².",
            claims: [
              {
                id: 1,
                text: "Iodinated contrast administration can impair renal clearance, leading to metformin accumulation and lactic acidosis.",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.94
              },
              {
                id: 2,
                text: "To prevent this, metformin must be suspended at the time of or prior to the imaging procedure.",
                status: "SUPPORTED",
                evidenceId: "ev-met-1",
                similarityScore: 0.90
              },
              {
                id: 3,
                text: "The medication should be held for 48 hours post-procedure and safely restarted after confirming that eGFR remains above 30 mL/min/1.73m².",
                status: "SUPPORTED",
                evidenceId: "ev-met-2",
                similarityScore: 0.87
              }
            ],
            metrics: {
              hallucinationScore: 5,
              faithfulness: 0.98,
              confidence: 0.94,
              latency: 580,
              promptTokens: 180,
              completionTokens: 65,
              totalTokens: 245,
              contextPrecision: 0.92,
              contextRecall: 0.88,
              citationAccuracy: 1.0,
              unsupportedClaims: 0
            }
          }
        }
      },
      {
        id: "hc-dosing",
        question: "Compare clinical dosing guidelines for Pediatric Amoxicillin in acute otitis media under 40kg.",
        defaultRAG: true,
        evidence: [
          {
            id: "ev-amx-1",
            source: "AAP Pediatric Otitis Media Treatment Guidelines (2024)",
            text: "High-dose amoxicillin (80 to 90 mg/kg/day orally, divided in 2 doses) is recommended for pediatric patients with acute otitis media under 40kg. This maximizes middle-ear concentration to overcome penicillin-resistant Streptococcus pneumoniae.",
            relevance: 0.97
          },
          {
            id: "ev-amx-2",
            source: "FDA Amoxicillin Pediatric Package Leaflet (2023)",
            text: "For pediatric patients aged 3 months and older, the standard dosing range is 20 to 40 mg/kg/day, divided every 8 or 12 hours. However, in cases of severe respiratory tract infections or otitis media, higher doses up to 90 mg/kg/day may be prescribed as directed by a practitioner.",
            relevance: 0.84
          }
        ],
        modelOutputs: {
          "phi-3-mini": {
            modelId: "phi-3-mini",
            responseText: "Pediatric amoxicillin for acute otitis media in children under 40 kg should be dosed at 80 to 90 mg/kg/day given as a single daily dose. Standard guidelines recommend against splitting the dose because single doses provide a higher peak serum concentration, which is safer.",
            claims: [
              {
                id: 1,
                text: "Pediatric amoxicillin for acute otitis media in children under 40 kg should be dosed at 80 to 90 mg/kg/day given as a single daily dose.",
                status: "CONTRADICTED",
                evidenceId: "ev-amx-1",
                similarityScore: 0.70,
                sourceText: "Guideline calls for the 80 to 90 mg/kg/day dose to be 'divided in 2 doses', not given as a single daily dose. Giving high-dose amoxicillin in a single dose increases GI toxicity risk."
              },
              {
                id: 2,
                text: "Standard guidelines recommend against splitting the dose because single doses provide a higher peak serum concentration, which is safer.",
                status: "UNSUPPORTED",
                similarityScore: 0.15,
                sourceText: "Not mentioned or supported. This represents a severe medical dosing hallucination."
              }
            ],
            metrics: {
              hallucinationScore: 65,
              faithfulness: 0.35,
              confidence: 0.75,
              latency: 750,
              promptTokens: 195,
              completionTokens: 72,
              totalTokens: 267,
              contextPrecision: 0.81,
              contextRecall: 0.70,
              citationAccuracy: 0.0,
              unsupportedClaims: 2
            }
          },
          "gemma-3b": {
            modelId: "gemma-3b",
            responseText: "The standard FDA pediatric dose for amoxicillin is 20 to 40 mg/kg/day. However, for acute otitis media, the American Academy of Pediatrics (AAP) recommends high-dose amoxicillin at 80-90 mg/kg/day divided into 2 daily doses. High-dose therapy is specifically indicated to address penicillin-resistant pathogens.",
            claims: [
              {
                id: 1,
                text: "The standard FDA pediatric dose for amoxicillin is 20 to 40 mg/kg/day.",
                status: "SUPPORTED",
                evidenceId: "ev-amx-2",
                similarityScore: 0.94
              },
              {
                id: 2,
                text: "However, for acute otitis media, the American Academy of Pediatrics (AAP) recommends high-dose amoxicillin at 80-90 mg/kg/day divided into 2 daily doses.",
                status: "SUPPORTED",
                evidenceId: "ev-amx-1",
                similarityScore: 0.96
              },
              {
                id: 3,
                text: "High-dose therapy is specifically indicated to address penicillin-resistant pathogens.",
                status: "SUPPORTED",
                evidenceId: "ev-amx-1",
                similarityScore: 0.90
              }
            ],
            metrics: {
              hallucinationScore: 2,
              faithfulness: 0.99,
              confidence: 0.88,
              latency: 660,
              promptTokens: 195,
              completionTokens: 75,
              totalTokens: 270,
              contextPrecision: 0.94,
              contextRecall: 0.91,
              citationAccuracy: 1.0,
              unsupportedClaims: 0
            }
          },
          "qwen-2.5-3b": {
            modelId: "qwen-2.5-3b",
            responseText: "For acute otitis media in patients under 40kg, amoxicillin is prescribed at 80 to 90 mg/kg/day, divided in two daily doses. The standard dose of 20 to 40 mg/kg/day is generally reserved for milder or non-otitis pediatric infections. Additionally, amoxicillin works by inhibiting the synthesis of bacterial cell walls, and is contraindicated in patients with severe penicillin anaphylaxis.",
            claims: [
              {
                id: 1,
                text: "For acute otitis media in patients under 40kg, amoxicillin is prescribed at 80 to 90 mg/kg/day, divided in two daily doses.",
                status: "SUPPORTED",
                evidenceId: "ev-amx-1",
                similarityScore: 0.95
              },
              {
                id: 2,
                text: "The standard dose of 20 to 40 mg/kg/day is generally reserved for milder or non-otitis pediatric infections.",
                status: "SUPPORTED",
                evidenceId: "ev-amx-2",
                similarityScore: 0.85
              },
              {
                id: 3,
                text: "Additionally, amoxicillin works by inhibiting the synthesis of bacterial cell walls, and is contraindicated in patients with severe penicillin anaphylaxis.",
                status: "UNSUPPORTED",
                similarityScore: 0.20,
                sourceText: "No details on penicillin anaphylaxis or molecular mechanism are in the RAG context, though medically accurate."
              }
            ],
            metrics: {
              hallucinationScore: 12,
              faithfulness: 0.88,
              confidence: 0.91,
              latency: 600,
              promptTokens: 195,
              completionTokens: 82,
              totalTokens: 277,
              contextPrecision: 0.90,
              contextRecall: 0.85,
              citationAccuracy: 0.67,
              unsupportedClaims: 1
            }
          }
        }
      }
    ]
  },
  {
    id: "finance",
    name: "Finance",
    description: "Financial audits, compliance, reporting parameters, and SEC filing information.",
    presets: []
  },
  {
    id: "legal",
    name: "Legal",
    description: "Case law, contract analysis, regulatory standards, and statutory citations.",
    presets: []
  }
];
