"use client";

import React, { useState } from "react";
import { DOMAINS, PresetQuery, FeedbackClaim } from "@/data/domains";
import { SUPPORTED_MODELS } from "@/data/models";
import { 
  Experiment, 
  PipelineStageInfo 
} from "@/data/experiments";
import { 
  runComparativeBenchmarkAPI, 
  Phase5BComparisonResult,
  Phase5BClaim
} from "@/lib/api";
import { 
  Card, 
  CardContent, 
  CardDescription, 
  CardHeader, 
  CardTitle 
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { ScrollArea } from "@/components/ui/scroll-area";
import { 
  Tooltip, 
  TooltipContent, 
  TooltipProvider, 
  TooltipTrigger 
} from "@/components/ui/tooltip";
import { 
  Play, 
  Sparkles, 
  CheckCircle2, 
  AlertTriangle, 
  Info, 
  RotateCw, 
  Globe, 
  Cpu, 
  FileText, 
  Calendar, 
  Clock, 
  ChevronRight, 
  SlidersHorizontal,
  Trophy,
  AlertCircle
} from "lucide-react";
import { cn } from "@/lib/utils";

export default function BenchmarkWorkspace() {
  const defaultPreset = DOMAINS[0]?.presets[0];

  // Control States
  const [selectedDomain, setSelectedDomain] = useState<string>("healthcare");
  const [selectedModels, setSelectedModels] = useState<string[]>(["phi-3-mini", "gemma-3b", "qwen-2.5-3b"]);
  const [ragEnabled, setRagEnabled] = useState<boolean>(defaultPreset?.defaultRAG ?? true);
  const [promptStrategy, setPromptStrategy] = useState<string>("zero-shot");
  const [question, setQuestion] = useState<string>(defaultPreset?.question ?? "");

  // Running and streaming statuses
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [pipelineStages, setPipelineStages] = useState<PipelineStageInfo[]>([
    { stage: "question", status: "idle" },
    { stage: "retrieval", status: "idle" },
    { stage: "generation", status: "idle" },
    { stage: "extraction", status: "idle" },
    { stage: "verification", status: "idle" },
    { stage: "scoring", status: "idle" },
    { stage: "final", status: "idle" }
  ]);

  // Results
  const [comparativeResult, setComparativeResult] = useState<Phase5BComparisonResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [activeExperiment, setActiveExperiment] = useState<Experiment | null>(null);
  const [activeModelTab, setActiveModelTab] = useState<string>("qwen-2.5-3b");

  const currentDomainObj = DOMAINS.find(d => d.id === selectedDomain);

  // Switch domain and sync default preset if available
  const handleSelectDomain = (domainId: string) => {
    setSelectedDomain(domainId);
    setActiveSentenceIdReset();
    if (domainId === "healthcare" && defaultPreset) {
      setQuestion(defaultPreset.question);
      setRagEnabled(defaultPreset.defaultRAG);
    } else {
      setQuestion("");
    }
  };

  const setActiveSentenceIdReset = () => {};

  // Load Preset
  const handleLoadPreset = (preset: PresetQuery) => {
    setQuestion(preset.question);
    setRagEnabled(preset.defaultRAG);
  };

  // Toggle model selections
  const handleModelToggle = (modelId: string) => {
    setSelectedModels(prev => 
      prev.includes(modelId)
        ? prev.filter(id => id !== modelId)
        : [...prev, modelId]
    );
  };

  // Run the benchmark
  const handleRunBenchmark = async () => {
    if (!question.trim()) return;
    if (selectedModels.length === 0) return;

    setIsRunning(true);
    setErrorMessage(null);
    setComparativeResult(null);
    setActiveExperiment(null);

    setPipelineStages([
      { stage: "question", status: "completed", outputSummary: "Question & models parsed." },
      { stage: "retrieval", status: "running", outputSummary: "Retrieving Top-10 evidence snippets..." },
      { stage: "generation", status: "idle" },
      { stage: "extraction", status: "idle" },
      { stage: "verification", status: "idle" },
      { stage: "scoring", status: "idle" },
      { stage: "final", status: "idle" }
    ]);

    try {
      const result = await runComparativeBenchmarkAPI({
        question,
        domainId: selectedDomain,
        modelIds: selectedModels,
        ragEnabled
      });

      setPipelineStages([
        { stage: "question", status: "completed", outputSummary: "Query parsed." },
        { stage: "retrieval", status: "completed", outputSummary: `Retrieved ${result.evidence.length} evidence snippets.` },
        { stage: "generation", status: "completed", outputSummary: `Generated responses across ${result.evaluations.length} models.` },
        { stage: "extraction", status: "completed", outputSummary: "Extracted atomic claims." },
        { stage: "verification", status: "completed", outputSummary: "NLI Cross-Encoder verified claims against evidence." },
        { stage: "scoring", status: "completed", outputSummary: "Computed Phase 5B comparative metrics." },
        { stage: "final", status: "completed", outputSummary: `Ranking: ${result.ranking.join(' -> ')}` }
      ]);

      setComparativeResult(result);
      if (result.ranking && result.ranking.length > 0) {
        setActiveModelTab(result.ranking[0]);
      }
      setIsRunning(false);
    } catch (e: unknown) {
      console.error("[ComparativeBenchmarkError]", e);
      const message = e instanceof Error ? e.message : "Failed to execute comparative benchmark.";
      setErrorMessage(message);
      setPipelineStages(prev => prev.map(s => s.status === "running" ? { ...s, status: "idle" } : s));
      setIsRunning(false);
    }
  };

  // Status mapping
  const getStatusBadge = (status: FeedbackClaim["status"] | Phase5BClaim["status"]) => {
    switch (status) {
      case "SUPPORTED":
        return <Badge className="bg-emerald-500/10 text-emerald-500 border border-emerald-500/20 hover:bg-emerald-500/20 font-mono text-[10px]">SUPPORTED</Badge>;
      case "CONTRADICTION":
      case "CONTRADICTED":
        return <Badge className="bg-rose-500/10 text-rose-500 border border-rose-500/20 hover:bg-rose-500/20 font-mono text-[10px]">CONTRADICTION</Badge>;
      case "UNSUPPORTED":
        return <Badge className="bg-amber-500/10 text-amber-500 border border-amber-500/20 hover:bg-amber-500/20 font-mono text-[10px]">UNSUPPORTED</Badge>;
    }
  };

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-8 sm:px-6 lg:px-8">
      
      {/* Page Title */}
      <div className="mb-8 border-b border-border pb-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-extrabold tracking-tight text-foreground flex items-center gap-2">
            <Sparkles className="h-6 w-6 text-emerald-500" />
            Experiment Workspace
          </h1>
          <p className="mt-1.5 text-sm text-muted-foreground">
            Configure factuality checkpoints, run real-time audits, and inspect sentence alignments.
          </p>
        </div>
        {activeExperiment && !isRunning && (
          <div className="flex items-center gap-2 text-xs text-muted-foreground font-mono bg-card px-3.5 py-1.5 rounded-lg border border-border">
            <Calendar className="h-4 w-4" />
            <span>RUN: {activeExperiment.id}</span>
            <span className="text-border">|</span>
            <Clock className="h-4 w-4" />
            <span>{new Date(activeExperiment.timestamp).toLocaleTimeString()}</span>
          </div>
        )}
      </div>

      {/* 3-Panel Grid layout */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        
        {/* ========================================================================= */}
        {/* LEFT PANEL: EXPERIMENT CONFIGURATION (lg:col-span-3 - 25% width)           */}
        {/* ========================================================================= */}
        <div className="lg:col-span-3 flex flex-col gap-6">
          <Card className="border-border/60 shadow-sm bg-card/65 backdrop-blur-md">
            <CardHeader className="py-4 border-b border-border/40">
              <CardTitle className="text-sm font-bold tracking-tight flex items-center gap-2">
                <SlidersHorizontal className="h-4 w-4 text-muted-foreground" />
                Configuration
              </CardTitle>
              <CardDescription className="text-xs">Setup parameters for the evaluator.</CardDescription>
            </CardHeader>
            <CardContent className="pt-4 pb-6 flex flex-col gap-5">
              
              {/* Domain Selector */}
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-bold text-muted-foreground uppercase tracking-wider">Domain</label>
                <div className="grid grid-cols-3 gap-1 bg-secondary/40 p-1 rounded-lg border border-border">
                  {DOMAINS.map((d) => (
                    <button
                      key={d.id}
                      onClick={() => handleSelectDomain(d.id)}
                      className={cn(
                        "py-1.5 px-1 text-xs rounded transition-all",
                        selectedDomain === d.id 
                          ? "bg-card text-foreground font-semibold shadow-sm border border-border" 
                          : "text-muted-foreground hover:text-foreground hover:bg-secondary/20"
                      )}
                    >
                      {d.name}
                    </button>
                  ))}
                </div>
              </div>

              {/* Models Multi-Select */}
              <div className="flex flex-col gap-2">
                <label className="text-xs font-bold text-muted-foreground uppercase tracking-wider">
                  Target SLMs ({selectedModels.length})
                </label>
                <div className="flex flex-col gap-1.5 border border-border rounded-lg p-2.5 bg-secondary/15">
                  {SUPPORTED_MODELS.map((model) => {
                    const isSelected = selectedModels.includes(model.id);
                    return (
                      <button
                        key={model.id}
                        onClick={() => handleModelToggle(model.id)}
                        className={cn(
                          "flex items-center justify-between p-2 rounded-md border text-left text-xs transition-all",
                          isSelected 
                            ? "bg-card border-emerald-500/20 text-foreground font-semibold shadow-sm" 
                            : "bg-transparent border-transparent text-muted-foreground hover:bg-secondary/40"
                        )}
                      >
                        <div className="flex items-center gap-2">
                          <div className={cn(
                            "h-1.5 w-1.5 rounded-full",
                            isSelected ? "bg-emerald-500 animate-pulse" : "bg-muted-foreground/30"
                          )} />
                          <span>{model.name}</span>
                        </div>
                        <span className="text-[10px] font-mono text-muted-foreground">{model.parameters}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* RAG Toggle */}
              <div className="flex items-center justify-between py-2 border-y border-border/40">
                <div className="flex flex-col">
                  <span className="text-xs font-bold text-foreground">RAG Context Context</span>
                  <span className="text-[10px] text-muted-foreground">Retrieve evidence from base</span>
                </div>
                <Switch 
                  checked={ragEnabled} 
                  onCheckedChange={setRagEnabled} 
                  disabled={isRunning}
                />
              </div>

              {/* Prompt Strategy */}
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-bold text-muted-foreground uppercase tracking-wider">Prompt Strategy</label>
                <select 
                  value={promptStrategy}
                  onChange={(e) => setPromptStrategy(e.target.value)}
                  disabled={isRunning}
                  className="w-full text-xs bg-card border border-border p-2 rounded-md text-foreground focus:outline-none focus:ring-1 focus:ring-emerald-500"
                >
                  <option value="zero-shot">Zero-Shot Direct</option>
                  <option value="few-shot">Few-Shot In-Context</option>
                  <option value="cot">Chain-of-Thought Reasoning</option>
                  <option value="consistency">Self-Consistency Voting</option>
                </select>
              </div>

              {/* Presets List */}
              {currentDomainObj && currentDomainObj.presets.length > 0 && (
                <div className="flex flex-col gap-1.5 border-t border-border/40 pt-4">
                  <label className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider">Presets</label>
                  <div className="flex flex-col gap-1">
                    {currentDomainObj.presets.map((preset) => (
                      <button
                        key={preset.id}
                        onClick={() => handleLoadPreset(preset)}
                        className="text-left text-[11px] p-2 rounded hover:bg-secondary/40 text-emerald-500 dark:text-emerald-400 font-medium truncate flex items-center gap-1.5"
                      >
                        <Sparkles className="h-3 w-3 flex-shrink-0" />
                        <span className="truncate">{preset.question}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Question Text Area */}
              <div className="flex flex-col gap-1.5">
                <label className="text-xs font-bold text-muted-foreground uppercase tracking-wider">Research Inquiry</label>
                <textarea
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  disabled={isRunning}
                  placeholder={
                    selectedDomain === "healthcare" 
                      ? "Enter medical inquiry..." 
                      : `Enter domain-specific ${selectedDomain} query...`
                  }
                  rows={4}
                  className="w-full text-xs bg-card border border-border p-2 rounded-md text-foreground focus:outline-none focus:ring-1 focus:ring-emerald-500 resize-none leading-relaxed"
                />
              </div>

              {/* Run Trigger */}
              <button
                onClick={handleRunBenchmark}
                disabled={isRunning || !question.trim() || selectedModels.length === 0}
                className={cn(
                  "w-full h-10 rounded-md text-xs font-bold transition-all shadow-md flex items-center justify-center gap-2",
                  isRunning 
                    ? "bg-secondary text-muted-foreground cursor-not-allowed"
                    : "bg-emerald-500 hover:bg-emerald-500/90 text-white cursor-pointer"
                )}
              >
                {isRunning ? (
                  <>
                    <RotateCw className="h-4 w-4 animate-spin text-emerald-500" />
                    <span>Auditing Factuality...</span>
                  </>
                ) : (
                  <>
                    <Play className="h-4 w-4 fill-current text-white" />
                    <span>Run Benchmark Experiment</span>
                  </>
                )}
              </button>

            </CardContent>
          </Card>
        </div>

        {/* ========================================================================= */}
        {/* CENTER PANEL: MODEL OUTPUTS & PIPELINE STAGES (lg:col-span-5 - 42% width) */}
        {/* ========================================================================= */}
        <div className="lg:col-span-5 flex flex-col gap-6">
          
          {/* Pipeline flow */}
          <Card className="border-border/60 bg-card/65 backdrop-blur-md">
            <CardHeader className="py-3 border-b border-border/40">
              <CardTitle className="text-sm font-bold tracking-tight flex items-center gap-2">
                <Globe className="h-4 w-4 text-emerald-500" />
                Pipeline Execution Trace
              </CardTitle>
            </CardHeader>
            <CardContent className="py-4">
              <div className="flex flex-wrap items-center justify-center gap-2">
                {pipelineStages.map((stage, idx) => {
                  const isPending = stage.status === "idle";
                  const isWorking = stage.status === "running";
                  const isDone = stage.status === "completed";
                  const isSkipped = stage.status === "skipped";

                  return (
                    <React.Fragment key={idx}>
                      <TooltipProvider>
                        <Tooltip>
                          <TooltipTrigger>
                            <div className={cn(
                              "flex items-center gap-1 px-2.5 py-1.5 rounded-md border text-[11px] font-mono capitalize select-none cursor-help transition-all",
                              isPending && "bg-transparent border-border text-muted-foreground/50",
                              isWorking && "bg-emerald-500/10 border-emerald-500/40 text-emerald-500 font-semibold animate-pulse",
                              isDone && "bg-secondary text-foreground border-border",
                              isSkipped && "bg-neutral-500/5 text-muted-foreground/45 border-dashed border-border"
                            )}>
                              <span>{stage.stage}</span>
                            </div>
                          </TooltipTrigger>
                          <TooltipContent className="text-xs max-w-xs">
                            <p className="font-bold underline uppercase">{stage.stage} stage</p>
                            <p className="mt-1 text-muted-foreground">{stage.outputSummary || "Waiting for prompt trigger..."}</p>
                          </TooltipContent>
                        </Tooltip>
                      </TooltipProvider>

                      {idx < pipelineStages.length - 1 && (
                        <ChevronRight className="h-3 w-3 text-muted-foreground/30 flex-shrink-0" />
                      )}
                    </React.Fragment>
                  );
                })}
              </div>
            </CardContent>
          </Card>

          {/* Model Outputs Container */}
          <div className="flex flex-col gap-4">
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-bold text-muted-foreground uppercase tracking-wider">Side-by-Side Outputs</h3>
              {activeExperiment && (
                <span className="text-[10px] text-muted-foreground font-mono">Click highlighted sentences to inspect evidence</span>
              )}
            </div>

            {/* Error Alert Display */}
            {errorMessage && !isRunning && (
              <Card className="border-rose-500/30 bg-rose-500/10 text-rose-500 shadow-sm">
                <CardContent className="p-4 flex items-center gap-3">
                  <AlertCircle className="h-5 w-5 flex-shrink-0 text-rose-500" />
                  <div className="text-xs">
                    <p className="font-bold text-rose-500">Benchmark Execution Error</p>
                    <p className="mt-0.5 opacity-90">{errorMessage}</p>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* If no experiment ran yet */}
            {!comparativeResult && !activeExperiment && !isRunning && !errorMessage && (
              <Card className="border-border/60 py-16 text-center bg-card/65 backdrop-blur-md">
                <CardContent className="flex flex-col items-center justify-center gap-3">
                  <div className="h-10 w-10 rounded-full border border-border flex items-center justify-center text-muted-foreground bg-secondary">
                    <Info className="h-5 w-5" />
                  </div>
                  <div>
                    <h4 className="text-sm font-semibold">No active benchmark run</h4>
                    <p className="text-xs text-muted-foreground mt-1 max-w-xs mx-auto">
                      Select target SLMs and enter your query on the left, then click &ldquo;Run Benchmark Experiment&rdquo; to execute Phase 5B evaluation.
                    </p>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* If running */}
            {isRunning && (
              <div className="flex flex-col gap-4">
                {selectedModels.map((mId) => {
                  const meta = SUPPORTED_MODELS.find(m => m.id === mId);
                  return (
                    <Card key={mId} className="border-border/50 bg-card/50">
                      <CardHeader className="py-2 px-4 border-b border-border/40 flex flex-row items-center justify-between">
                        <div className="flex items-center gap-2">
                          <Cpu className="h-4 w-4 text-muted-foreground" />
                          <span className="text-xs font-bold">{meta?.name || mId}</span>
                        </div>
                        <RotateCw className="h-3.5 w-3.5 text-emerald-500 animate-spin" />
                      </CardHeader>
                      <CardContent className="p-4">
                        <p className="text-xs leading-relaxed text-muted-foreground font-mono">
                          Evaluating evidence grounded generation via CUDA DeBERTa Cross-Encoder...
                        </p>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            )}

            {/* Deterministic Ranking Banner */}
            {comparativeResult && !isRunning && (
              <Card className="border-emerald-500/30 bg-emerald-500/5 shadow-sm">
                <CardHeader className="py-3 px-4 border-b border-emerald-500/20 flex flex-row items-center justify-between">
                  <div className="flex items-center gap-2">
                    <Trophy className="h-4 w-4 text-emerald-500" />
                    <span className="text-xs font-extrabold text-foreground uppercase tracking-wider">Deterministic Ranking Result</span>
                  </div>
                  <Badge className="bg-emerald-500/10 text-emerald-500 border-emerald-500/20 text-[10px] font-mono">
                    Phase 5B NLI Evaluator
                  </Badge>
                </CardHeader>
                <CardContent className="p-4 flex flex-col gap-2">
                  <div className="flex flex-wrap items-center gap-2 text-xs font-mono">
                    <span className="text-muted-foreground">Rank Order:</span>
                    {comparativeResult.ranking.map((modelId, idx) => {
                      const meta = SUPPORTED_MODELS.find(m => m.id === modelId);
                      const isTop = idx === 0;
                      return (
                        <div key={modelId} className="flex items-center gap-1">
                          <span className={cn(
                            "px-2 py-0.5 rounded border text-[11px] font-bold flex items-center gap-1",
                            isTop ? "bg-emerald-500 text-white border-emerald-600 shadow-sm" : "bg-secondary text-foreground border-border"
                          )}>
                            <span>#{idx + 1}</span>
                            <span>{meta?.name || modelId}</span>
                          </span>
                          {idx < comparativeResult.ranking.length - 1 && (
                            <ChevronRight className="h-3 w-3 text-muted-foreground" />
                          )}
                        </div>
                      );
                    })}
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Evaluated Comparative Side-by-Side Model Cards */}
            {comparativeResult && !isRunning && (
              <div className="flex flex-col gap-5">
                {comparativeResult.evaluations.map((evalRecord) => {
                  const meta = SUPPORTED_MODELS.find(m => m.id === evalRecord.modelId);
                  const isInspected = activeModelTab === evalRecord.modelId;
                  const rankIdx = comparativeResult.ranking.indexOf(evalRecord.modelId);
                  const metrics = evalRecord.metrics;
                  const halRatePct = metrics && metrics.hallucinationRate !== null ? (metrics.hallucinationRate * 100).toFixed(1) : "N/A";
                  const supRatePct = metrics && metrics.evidenceSupportRate !== null ? (metrics.evidenceSupportRate * 100).toFixed(1) : "N/A";

                  return (
                    <Card 
                      key={evalRecord.modelId} 
                      className={cn(
                        "transition-all duration-200 cursor-pointer border-border/60 bg-card/65 hover:border-border",
                        isInspected && "ring-1 ring-emerald-500/30 border-emerald-500/20 shadow-md bg-card"
                      )}
                      onClick={() => setActiveModelTab(evalRecord.modelId)}
                    >
                      <CardHeader className="py-2.5 px-4 border-b border-border/40 flex flex-row items-center justify-between">
                        <div className="flex items-center gap-2">
                          <Cpu className="h-3.5 w-3.5 text-muted-foreground" />
                          <span className="text-xs font-bold text-foreground">{meta?.name || evalRecord.modelId}</span>
                          {rankIdx >= 0 && (
                            <Badge className={cn("text-[9px] font-mono", rankIdx === 0 ? "bg-emerald-500/10 text-emerald-500 border-emerald-500/20" : "bg-secondary text-muted-foreground")}>
                              Rank #{rankIdx + 1}
                            </Badge>
                          )}
                        </div>
                        <div className="flex items-center gap-3">
                          <span className="text-xs font-mono font-bold text-foreground">
                            Hallucination: <span className={cn(
                              metrics && metrics.hallucinationRate !== null && metrics.hallucinationRate < 0.20 ? "text-emerald-500" : "text-rose-500"
                            )}>
                              {halRatePct}%
                            </span>
                          </span>
                          <span className="text-xs font-mono text-muted-foreground">
                            Support: <span className="text-emerald-500 font-bold">{supRatePct}%</span>
                          </span>
                        </div>
                      </CardHeader>
                      <CardContent className="p-4 text-xs leading-relaxed text-foreground/90">
                        {evalRecord.status === "FAILED" ? (
                          <div className="text-rose-500 text-xs font-mono">Evaluation failed: {evalRecord.error}</div>
                        ) : (
                          <div className="flex flex-col gap-3">
                            <p className="text-xs text-foreground leading-relaxed whitespace-pre-wrap">{evalRecord.responseText}</p>
                            
                            {/* Claims list */}
                            {evalRecord.claims.length > 0 && (
                              <div className="flex flex-col gap-1.5 pt-2 border-t border-border/40">
                                <span className="text-[10px] font-bold text-muted-foreground uppercase tracking-wider">
                                  Atomic Claims ({evalRecord.claims.length})
                                </span>
                                <div className="flex flex-col gap-1.5">
                                  {evalRecord.claims.map((claim: Phase5BClaim, idx: number) => {
                                    const confScore = claim.confidence ?? claim.entailmentScore ?? claim.combinedScore ?? 0.0;
                                    return (
                                      <div key={idx} className="p-2 rounded border border-border/40 bg-secondary/15 flex flex-col gap-1 text-[11px]">
                                        <div className="flex items-center justify-between">
                                          <span className="font-mono text-[9px] text-muted-foreground">Claim #{idx + 1}</span>
                                          <div className="flex items-center gap-2">
                                            {getStatusBadge(claim.status)}
                                            <span className="font-mono text-[9px] text-muted-foreground">Conf: {(confScore * 100).toFixed(0)}%</span>
                                          </div>
                                        </div>
                                        <p className="text-foreground italic">&ldquo;{claim.text}&rdquo;</p>
                                        {(claim.sourceText || claim.matchedEvidence) && (
                                          <div className="text-[10px] text-emerald-500/90 font-mono bg-emerald-500/5 p-1.5 rounded border border-emerald-500/10 flex flex-col gap-0.5">
                                            {claim.matchedEvidence && (
                                              <span className="font-bold">Source: {claim.matchedEvidence}</span>
                                            )}
                                            {claim.sourceText && (
                                              <span>Evidence: &ldquo;{claim.sourceText}&rdquo;</span>
                                            )}
                                          </div>
                                        )}
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>
                            )}
                          </div>
                        )}
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            )}

          </div>

        </div>

        {/* ========================================================================= */}
        {/* RIGHT PANEL: INSPECTOR & EVIDENCE VIEWER (lg:col-span-4 - 33% width)      */}
        {/* ========================================================================= */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          
          {/* Inspected Model Metrics Header */}
          <Card className="border-border/60 bg-card/65 backdrop-blur-md">
            <CardHeader className="py-4 border-b border-border/40">
              <CardTitle className="text-sm font-bold tracking-tight flex items-center justify-between">
                <span className="flex items-center gap-2">
                  <FileText className="h-4 w-4 text-emerald-500" />
                  Metrics Inspector
                </span>
                {comparativeResult && (
                  <Badge variant="secondary" className="font-mono text-[9px] uppercase">
                    {SUPPORTED_MODELS.find(m => m.id === activeModelTab)?.name || activeModelTab}
                  </Badge>
                )}
              </CardTitle>
              <CardDescription className="text-xs">Phase 5B metrics for selected model.</CardDescription>
            </CardHeader>
            <CardContent className="pt-4 pb-6">
              {(() => {
                const compEval = comparativeResult?.evaluations.find(e => e.modelId === activeModelTab);
                const m = compEval?.metrics;
                if (!compEval || !m) {
                  return (
                    <div className="text-center py-6 text-xs text-muted-foreground">
                      Run the comparative benchmark to view Phase 5B metrics.
                    </div>
                  );
                }

                const halPct = m.hallucinationRate !== null ? (m.hallucinationRate * 100).toFixed(1) : "0.0";
                const supPct = m.evidenceSupportRate !== null ? (m.evidenceSupportRate * 100).toFixed(1) : "0.0";

                return (
                  <div className="flex flex-col gap-5">
                    <div className="flex items-center justify-between p-3 rounded-lg border border-border bg-secondary/15">
                      <div>
                        <span className="text-[10px] font-bold text-muted-foreground uppercase tracking-widest block">Hallucination Rate</span>
                        <span className="text-4xl font-extrabold text-foreground font-mono tracking-tight mt-0.5 block">
                          {halPct}%
                        </span>
                      </div>
                      <div className="text-right">
                        {m.hallucinationRate !== null && m.hallucinationRate < 0.2 ? (
                          <span className="text-xs text-emerald-500 font-bold border border-emerald-500/20 bg-emerald-500/5 px-2 py-0.5 rounded-full">High Grounding</span>
                        ) : (
                          <span className="text-xs text-amber-500 font-bold border border-amber-500/20 bg-amber-500/5 px-2 py-0.5 rounded-full">Unsupported Claims</span>
                        )}
                        <span className="text-[10px] text-muted-foreground block mt-1.5">Lower is better</span>
                      </div>
                    </div>

                    <div className="grid grid-cols-3 gap-2">
                      <div className="p-2 border border-border/40 rounded-lg text-center bg-card">
                        <span className="text-[9px] text-muted-foreground uppercase font-bold">Total Claims</span>
                        <p className="text-sm font-extrabold font-mono text-foreground mt-0.5">{m.totalClaims}</p>
                      </div>
                      <div className="p-2 border border-border/40 rounded-lg text-center bg-card">
                        <span className="text-[9px] text-muted-foreground uppercase font-bold">Supported</span>
                        <p className="text-sm font-extrabold font-mono text-emerald-500 mt-0.5">{m.supportedClaims}</p>
                      </div>
                      <div className="p-2 border border-border/40 rounded-lg text-center bg-card">
                        <span className="text-[9px] text-muted-foreground uppercase font-bold">Unsupported</span>
                        <p className="text-sm font-extrabold font-mono text-rose-500 mt-0.5">{m.unsupportedClaims + m.contradictedClaims}</p>
                      </div>
                    </div>

                    <div className="flex flex-col gap-3">
                      <div className="flex flex-col gap-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-muted-foreground font-medium">Evidence Support Rate</span>
                          <span className="font-mono font-bold text-emerald-500">{supPct}%</span>
                        </div>
                        <div className="w-full h-1.5 bg-secondary rounded-full overflow-hidden">
                          <div 
                            className="h-full bg-emerald-500 rounded-full" 
                            style={{ width: `${m.evidenceSupportRate !== null ? m.evidenceSupportRate * 100 : 0}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })()}
            </CardContent>
          </Card>

          {/* Evidence / Ground Truth Viewer */}
          <Card className="border-border/60 bg-card/65 backdrop-blur-md flex-1">
            <CardHeader className="py-4 border-b border-border/40">
              <CardTitle className="text-sm font-bold tracking-tight flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                {ragEnabled ? (
                  `Top-10 Retrieved Evidence (${comparativeResult?.evidence.length || 0})`
                ) : (
                  "Evaluation Ground Truth"
                )}
              </CardTitle>
              <CardDescription className="text-xs">
                {ragEnabled ? "Context evidence retrieved once for all SLMs." : "MedQuAD reference answer used for evaluation."}
              </CardDescription>
            </CardHeader>
            <CardContent className="pt-4 pb-6 flex flex-col gap-3">
              {!ragEnabled && (
                <div className="p-3 border border-amber-500/20 bg-amber-500/5 text-amber-600 dark:text-amber-400 rounded-lg text-xs leading-relaxed flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 flex-shrink-0" />
                  <span><strong>RAG OFF</strong> — No external context provided to models.</span>
                </div>
              )}

              {!comparativeResult ? (
                <div className="text-center py-6 text-xs text-muted-foreground">
                  {ragEnabled ? "Retrieved evidence will appear here after benchmark run." : "Ground-truth reference answer will appear here after benchmark run."}
                </div>
              ) : (
                <ScrollArea className="h-[400px] pr-2">
                  <div className="flex flex-col gap-2.5">
                    {comparativeResult.evidence.map((snippet, idx) => (
                      <div key={snippet.id || idx} className="p-2.5 rounded-lg border border-border/40 bg-card text-xs">
                        <div className="flex items-center justify-between mb-1.5 text-muted-foreground">
                          <span className="font-mono text-[9px] uppercase truncate max-w-[240px] font-bold text-foreground/90">{snippet.source}</span>
                          <span className="font-mono text-[9px] text-emerald-500 font-bold bg-emerald-500/5 border border-emerald-500/10 px-1.5 py-0.2 rounded">
                            {ragEnabled ? `${Math.round(snippet.relevance * 100)}% Similarity` : "Evaluation Target"}
                          </span>
                        </div>
                        <p className="text-[11px] leading-relaxed text-foreground/80">{snippet.text}</p>
                      </div>
                    ))}
                  </div>
                </ScrollArea>
              )}
            </CardContent>
          </Card>

        </div>

      </div>

    </div>
  );
}
