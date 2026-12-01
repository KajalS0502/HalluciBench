"use client";

import { 
  BookOpen, 
  ArrowRight,
  BrainCircuit,
  Percent,
  TrendingDown
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

export default function AboutPage() {
  const pipelineSteps = [
    {
      num: "01",
      title: "Query Analysis & Decomposition",
      desc: "Deconstructs the user prompt to identify clinical intent, target entity, drug markers, and question focus parameters."
    },
    {
      num: "02",
      title: "Knowledge Context Retrieval",
      desc: "Queries the local clinical MedQuAD vector index using dense embeddings, fetching top-K medically grounded document fragments."
    },
    {
      num: "03",
      title: "Autoregressive SLM Generation",
      desc: "Small Language Models (2B–4B parameters) perform in-context generation constrained by prompt boundaries and retrieved context."
    },
    {
      num: "04",
      title: "Factual Claim Extraction",
      desc: "Decomposes generated answers into discrete semantic propositions (claims) employing a regex-bound parsing model."
    },
    {
      num: "05",
      title: "Natural Language Inference",
      desc: "Computes entailment matrices comparing each proposition to the retrieved context chunks using cross-encoder NLI classifiers."
    },
    {
      num: "06",
      title: "Factual Score Formulations",
      desc: "Synthesizes final indices: Faithfulness, Recall, Citation accuracy, and logs the compound Hallucination score to DB."
    }
  ];

  return (
    <div className="mx-auto max-w-5xl px-4 py-8 sm:px-6 lg:px-8">
      
      {/* Title */}
      <div className="mb-10 border-b border-border pb-5">
        <h1 className="text-3xl font-extrabold tracking-tight text-foreground flex items-center gap-2">
          <BookOpen className="h-6 w-6 text-emerald-500" />
          Methodology & Evaluation Pipeline
        </h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Scientific framework details, NLI verification formulas, and pipeline architecture for HalluciBench Healthcare (MedQuAD).
        </p>
      </div>

      {/* Abstract Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-8 mb-12">
        <div className="flex flex-col justify-center">
          <h2 className="text-xl font-bold text-foreground">Evaluating SLMs in Healthcare</h2>
          <p className="text-xs text-muted-foreground mt-3 leading-relaxed">
            Deploying resource-constrained Small Language Models (SLMs) on consumer-grade hardware or edge devices is highly advantageous for data privacy and operation costs. However, smaller models suffer from reduced parametric knowledge capacity, causing heightened hallucination rates when responding to complex clinical and medical prompts.
          </p>
          <p className="text-xs text-muted-foreground mt-2 leading-relaxed">
            **HalluciBench** is designed to measure and visualize this deficit. By integrating Retrieval-Augmented Generation (RAG) and sentence-level Natural Language Inference (NLI), we provide a robust playground interface to trace where models fail, and how prompt mitigation strategies (like Chain-of-Thought or In-Context Few-Shot learning) reduce factual leaks.
          </p>
        </div>
        <Card className="border-border/60 bg-card/65">
          <CardHeader className="py-4">
            <CardTitle className="text-xs font-bold text-muted-foreground uppercase tracking-widest flex items-center gap-1.5">
              <BrainCircuit className="h-4 w-4 text-emerald-500" />
              Primary Contributor Indicators
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-4 text-xs">
            <div className="flex gap-3">
              <div className="flex-shrink-0 h-6 w-6 rounded-full bg-emerald-500/10 text-emerald-500 border border-emerald-500/20 flex items-center justify-center font-bold text-[10px]">
                HS
              </div>
              <div>
                <h4 className="font-bold text-foreground">Hallucination Index</h4>
                <p className="text-muted-foreground text-[11px] mt-0.5">Calculated by measuring contradicted and unsupported assertions relative to the density of the generated text block.</p>
              </div>
            </div>
            <div className="flex gap-3">
              <div className="flex-shrink-0 h-6 w-6 rounded-full bg-blue-500/10 text-blue-500 border border-blue-500/20 flex items-center justify-center font-bold text-[10px]">
                FT
              </div>
              <div>
                <h4 className="font-bold text-foreground">RAG Triad Metrics</h4>
                <p className="text-muted-foreground text-[11px] mt-0.5">Captures the triple alignment: Context Relevance (to query), Faithfulness (generation to context), and Answer Relevance (generation to query).</p>
              </div>
            </div>
            <div className="flex gap-3">
              <div className="flex-shrink-0 h-6 w-6 rounded-full bg-purple-500/10 text-purple-500 border border-purple-500/20 flex items-center justify-center font-bold text-[10px]">
                NLI
              </div>
              <div>
                <h4 className="font-bold text-foreground">Semantic Entailment Check</h4>
                <p className="text-muted-foreground text-[11px] mt-0.5">Deconstructs sentences and runs cross-encoder entailment checks, leaving no room for vague sentence-level hallucination.</p>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Pipeline SVG Interactive Block */}
      <div className="mb-16">
        <h3 className="text-lg font-bold text-foreground mb-4">Verification Flow Architecture</h3>
        <Card className="border-border/60 bg-card/65 p-6 overflow-x-auto">
          <div className="min-w-[800px] flex items-center justify-between py-6">
            
            {/* Box 1 */}
            <div className="flex flex-col items-center gap-2">
              <div className="h-12 w-32 border border-slate-500 rounded bg-card flex flex-col justify-center items-center text-center">
                <span className="text-[9px] font-bold text-muted-foreground font-mono leading-none">INPUT</span>
                <span className="text-xs font-bold text-foreground">User Query</span>
              </div>
              <span className="text-[10px] text-muted-foreground font-mono">Domain: Healthcare (MedQuAD)</span>
            </div>

            <ArrowRight className="h-5 w-5 text-muted-foreground/40" />

            {/* Box 2 */}
            <div className="flex flex-col items-center gap-2">
              <div className="h-12 w-32 border border-cyan-500/20 rounded bg-cyan-500/5 flex flex-col justify-center items-center text-center">
                <span className="text-[9px] font-bold text-cyan-500 font-mono leading-none flex items-center gap-0.5">RAG (OPTIONAL)</span>
                <span className="text-xs font-bold text-foreground">Context Retrieval</span>
              </div>
              <span className="text-[10px] text-muted-foreground font-mono">Vector Embeddings</span>
            </div>

            <ArrowRight className="h-5 w-5 text-muted-foreground/40" />

            {/* Box 3 */}
            <div className="flex flex-col items-center gap-2">
              <div className="h-12 w-32 border border-purple-500/20 rounded bg-purple-500/5 flex flex-col justify-center items-center text-center">
                <span className="text-[9px] font-bold text-purple-500 font-mono leading-none">INFERENCE</span>
                <span className="text-xs font-bold text-foreground">SLM Generation</span>
              </div>
              <span className="text-[10px] text-muted-foreground font-mono">Phi-3 / Gemma / Qwen</span>
            </div>

            <ArrowRight className="h-5 w-5 text-muted-foreground/40" />

            {/* Box 4 */}
            <div className="flex flex-col items-center gap-2">
              <div className="h-12 w-32 border border-indigo-500/20 rounded bg-indigo-500/5 flex flex-col justify-center items-center text-center">
                <span className="text-[9px] font-bold text-indigo-500 font-mono leading-none">FACT DECOMP</span>
                <span className="text-xs font-bold text-foreground">Claim Extraction</span>
              </div>
              <span className="text-[10px] text-muted-foreground font-mono">Claim Segmentation</span>
            </div>

            <ArrowRight className="h-5 w-5 text-muted-foreground/40" />

            {/* Box 5 */}
            <div className="flex flex-col items-center gap-2">
              <div className="h-12 w-32 border border-emerald-500/20 rounded bg-emerald-500/5 flex flex-col justify-center items-center text-center">
                <span className="text-[9px] font-bold text-emerald-500 font-mono leading-none">AUDITING</span>
                <span className="text-xs font-bold text-foreground">NLI Verification</span>
              </div>
              <span className="text-[10px] text-muted-foreground font-mono">Check Entailment</span>
            </div>

            <ArrowRight className="h-5 w-5 text-muted-foreground/40" />

            {/* Box 6 */}
            <div className="flex flex-col items-center gap-2">
              <div className="h-12 w-32 border border-amber-500/20 rounded bg-amber-500/5 flex flex-col justify-center items-center text-center">
                <span className="text-[9px] font-bold text-amber-500 font-mono leading-none">EVALUATION</span>
                <span className="text-xs font-bold text-foreground text-amber-500">Metric Output</span>
              </div>
              <span className="text-[10px] text-muted-foreground font-mono">Database Log</span>
            </div>

          </div>
        </Card>
      </div>

      {/* Equations and models breakdown */}
      <div className="mb-16">
        <h3 className="text-lg font-bold text-foreground mb-4">Scientific Parameters & Formula Specs</h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Card className="border-border/60 bg-card/65 text-xs">
            <CardHeader className="py-4 border-b border-border/40">
              <CardTitle className="text-xs font-bold text-muted-foreground uppercase flex items-center gap-1">
                <Percent className="h-4 w-4 text-emerald-500" />
                Faithfulness Equation
              </CardTitle>
            </CardHeader>
            <CardContent className="pt-4 leading-relaxed flex flex-col gap-3">
              <p className="text-muted-foreground">
                Faithfulness measures the percentage of claims from the model response that can be directly entailed by the retrieved context. High values indicate the generation stays close to factual context source materials.
              </p>
              <div className="p-3 bg-secondary/35 rounded-lg border border-border text-center font-mono my-2 text-foreground font-bold">
                Faithfulness = count(Supported Claims) / [ count(Supported) + count(Contradicted) + count(Unsupported) ]
              </div>
              <p className="text-muted-foreground">
                Where claims are extracted using standard sentence boundaries and NLI scores are determined via cross-encoders mapping parameters to probability profiles.
              </p>
            </CardContent>
          </Card>

          <Card className="border-border/60 bg-card/65 text-xs">
            <CardHeader className="py-4 border-b border-border/40">
              <CardTitle className="text-xs font-bold text-muted-foreground uppercase flex items-center gap-1">
                <TrendingDown className="h-4 w-4 text-rose-500" />
                Context Relevance & Recalls
              </CardTitle>
            </CardHeader>
            <CardContent className="pt-4 leading-relaxed flex flex-col gap-3">
              <p className="text-muted-foreground">
                Context Recall and Precision metrics evaluate the retrieval system rather than the generator itself, representing key aspects of the classic RAG Triad framework.
              </p>
              <div className="p-3 bg-secondary/35 rounded-lg border border-border text-center font-mono my-2 text-foreground font-bold flex flex-col gap-1 text-[11px]">
                <span>Precision = count(Relevant Retrieved Chunks) / count(Total Retrieved)</span>
                <span className="text-[10px] text-muted-foreground border-t border-border/40 pt-1.5 mt-1">Recall = count(Relevant Retrieved) / count(True Factual Sources Needed)</span>
              </div>
              <p className="text-muted-foreground">
                Ensuring high precision prevents the Small Language Model from suffering distraction, which frequently triggers fact leaks.
              </p>
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Step Checklist of flow */}
      <h3 className="text-lg font-bold text-foreground mb-4">Detailed Pipeline Milestones</h3>
      <div className="border border-border rounded-xl bg-card/45 backdrop-blur-sm divide-y divide-border">
        {pipelineSteps.map((step, idx) => (
          <div key={idx} className="p-4 flex gap-4 text-xs items-start">
            <span className="font-mono font-bold text-emerald-500 text-sm bg-emerald-500/10 px-2 py-0.5 border border-emerald-500/20 rounded">
              {step.num}
            </span>
            <div>
              <h4 className="font-bold text-foreground">{step.title}</h4>
              <p className="text-muted-foreground text-[11px] mt-1 leading-relaxed">{step.desc}</p>
            </div>
          </div>
        ))}
      </div>

    </div>
  );
}
