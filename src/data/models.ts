export interface Model {
  id: string;
  name: string;
  creator: string;
  parameters: string;
  contextWindow: string;
  license: string;
  avgLatency: number; // in ms
  avgFaithfulness: number; // 0 to 1
  avgConfidence: number; // 0 to 1
  hallucinationRate: number; // percentage 0-100
  unsupportedClaimsRate: number; // avg count per response
  citationAccuracy: number; // 0 to 1
  contextPrecision: number; // 0 to 1
  contextRecall: number; // 0 to 1
  tokenThroughput: number; // tokens/sec
  description: string;
}

export const SUPPORTED_MODELS: Model[] = [
  {
    id: "phi-3-mini",
    name: "Phi-3 Mini",
    creator: "Microsoft",
    parameters: "3.8B",
    contextWindow: "128K",
    license: "MIT",
    avgLatency: 720,
    avgFaithfulness: 0.81,
    avgConfidence: 0.78,
    hallucinationRate: 19.5,
    unsupportedClaimsRate: 0.8,
    citationAccuracy: 0.84,
    contextPrecision: 0.86,
    contextRecall: 0.82,
    tokenThroughput: 62,
    description: "Lightweight, open 3.8 billion parameter model trained on highly filtered web data and synthetic textbooks."
  },
  {
    id: "gemma-3b",
    name: "Gemma 2B",
    creator: "Google",
    parameters: "2.6B",
    contextWindow: "128K",
    license: "Gemma",
    avgLatency: 640,
    avgFaithfulness: 0.83,
    avgConfidence: 0.82,
    hallucinationRate: 16.2,
    unsupportedClaimsRate: 0.6,
    citationAccuracy: 0.87,
    contextPrecision: 0.89,
    contextRecall: 0.84,
    tokenThroughput: 75,
    description: "Highly efficient 2.6B parameter Gemma 2B instruction-tuned model built on Gemini technology, optimized for mobile and local deployment."
  },
  {
    id: "qwen-2.5-3b",
    name: "Qwen2.5-3B",
    creator: "Alibaba",
    parameters: "3.0B",
    contextWindow: "32K",
    license: "Apache-2.0",
    avgLatency: 590,
    avgFaithfulness: 0.85,
    avgConfidence: 0.84,
    hallucinationRate: 14.8,
    unsupportedClaimsRate: 0.5,
    citationAccuracy: 0.91,
    contextPrecision: 0.90,
    contextRecall: 0.87,
    tokenThroughput: 82,
    description: "Leading 3B parameter model from Alibaba, featuring powerful reasoning capabilities, multilingual support, and structured JSON output."
  }
];
