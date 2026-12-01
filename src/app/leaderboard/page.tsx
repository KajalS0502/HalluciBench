"use client";

import React, { useState, useEffect, useSyncExternalStore } from "react";
import { 
  Radar, 
  RadarChart, 
  PolarGrid, 
  PolarAngleAxis, 
  PolarRadiusAxis, 
  ScatterChart, 
  Scatter, 
  XAxis, 
  YAxis, 
  ZAxis, 
  CartesianGrid, 
  Tooltip as ChartTooltip, 
  Legend, 
  ResponsiveContainer,
  BarChart,
  Bar
} from "recharts";
import { SUPPORTED_MODELS, Model } from "@/data/models";
import { BENCHMARK_HISTORY, Experiment } from "@/data/experiments";
import { fetchExperiments } from "@/lib/api";
import { 
  Card, 
  CardContent, 
  CardDescription, 
  CardHeader, 
  CardTitle 
} from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { 
  Search, 
  Filter, 
  Trophy, 
  ArrowUpDown, 
  Clock, 
  Activity, 
  History, 
  Cpu
} from "lucide-react";
import { cn } from "@/lib/utils";

export default function LeaderboardPage() {
  const mounted = useSyncExternalStore(
    () => () => {},
    () => true,
    () => false
  );
  const [searchQuery, setSearchQuery] = useState("");
  const [sortBy, setSortBy] = useState<keyof Model>("hallucinationRate");
  const [sortOrder, setSortOrder] = useState<"asc" | "desc">("asc"); // asc is default for HallucinationRate (lower is better!)
  const [experiments, setExperiments] = useState<Experiment[]>(BENCHMARK_HISTORY);

  useEffect(() => {
    let active = true;
    fetchExperiments().then(data => {
      if (active && data && data.length > 0) {
        setExperiments(data);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  const handleSort = (field: keyof Model) => {
    if (sortBy === field) {
      setSortOrder(prev => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortBy(field);
      // Default order: desc for goodness metrics, asc for badness metrics/latency
      const ascFields: (keyof Model)[] = ["hallucinationRate", "avgLatency", "unsupportedClaimsRate"];
      setSortOrder(ascFields.includes(field) ? "asc" : "desc");
    }
  };

  const filteredModels = SUPPORTED_MODELS.filter(model => 
    model.name.toLowerCase().includes(searchQuery.toLowerCase()) ||
    model.creator.toLowerCase().includes(searchQuery.toLowerCase())
  ).sort((a, b) => {
    const aValue = a[sortBy];
    const bValue = b[sortBy];

    if (typeof aValue === "number" && typeof bValue === "number") {
      return sortOrder === "asc" ? aValue - bValue : bValue - aValue;
    }
    if (typeof aValue === "string" && typeof bValue === "string") {
      return sortOrder === "asc" ? aValue.localeCompare(bValue) : bValue.localeCompare(aValue);
    }
    return 0;
  });

  // 1. Radar Chart Data: Multi-dimensional properties
  const radarData = [
    { subject: "Faithfulness", "Phi-3 Mini": 81, "Gemma 2B": 83, "Qwen2.5-3B": 85 },
    { subject: "Confidence", "Phi-3 Mini": 78, "Gemma 2B": 82, "Qwen2.5-3B": 84 },
    { subject: "Citation Acc.", "Phi-3 Mini": 84, "Gemma 2B": 87, "Qwen2.5-3B": 91 },
    { subject: "Context Prec.", "Phi-3 Mini": 86, "Gemma 2B": 89, "Qwen2.5-3B": 90 },
    { subject: "Context Rec.", "Phi-3 Mini": 82, "Gemma 2B": 84, "Qwen2.5-3B": 87 },
    { subject: "Factual Integrity", "Phi-3 Mini": 100 - 19.5, "Gemma 2B": 100 - 16.2, "Qwen2.5-3B": 100 - 14.8 }
  ];

  // 2. Scatter Plot Data: Latency vs Faithfulness
  const scatterData = SUPPORTED_MODELS.map(model => ({
    name: model.name,
    latency: model.avgLatency, // X axis
    faithfulness: model.avgFaithfulness * 100, // Y axis
    throughput: model.tokenThroughput // size aspect
  }));

  // 3. Strategy Bar Chart Data: Hallucination score under different strategies
  // (Zero-shot vs Few-Shot vs Chain-Of-Thought)
  const strategyData = [
    { strategy: "Zero-Shot Direct", "Phi-3 Mini": 28, "Gemma 2B": 24, "Qwen2.5-3B": 19 },
    { strategy: "Few-Shot Examples", "Phi-3 Mini": 21, "Gemma 2B": 17, "Qwen2.5-3B": 12 },
    { strategy: "Chain-of-Thought", "Phi-3 Mini": 12, "Gemma 2B": 9, "Qwen2.5-3B": 4 }
  ];

  const getSortIcon = (field: keyof Model) => {
    if (sortBy !== field) return <ArrowUpDown className="h-3 w-3 ml-1 text-muted-foreground/50" />;
    return <ArrowUpDown className="h-3 w-3 ml-1 text-emerald-500 font-bold" />;
  };

  return (
    <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6 lg:px-8">
      
      {/* Title */}
      <div className="mb-8 border-b border-border pb-5">
        <h1 className="text-3xl font-extrabold tracking-tight text-foreground flex items-center gap-2">
          <Trophy className="h-6 w-6 text-emerald-500" />
          Model Leaderboard & Analytics
        </h1>
        <p className="mt-1.5 text-sm text-muted-foreground">
          Compare evaluated Small Language Models on Healthcare (MedQuAD) tasks across latency budgets, faithfulness, and hallucination trade-offs.
        </p>
      </div>

      {/* Grid of charts (Top) */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-10">
        
        {/* Radar Chart */}
        <Card className="border-border/60 bg-card/65 backdrop-blur-md">
          <CardHeader className="py-4 border-b border-border/40">
            <CardTitle className="text-xs font-bold text-muted-foreground uppercase tracking-wider flex items-center gap-1.5">
              <Activity className="h-4 w-4 text-emerald-500" />
              Multi-Dimensional Capabilities
            </CardTitle>
            <CardDescription className="text-[11px]">Normalized performance indicators (Higher is better).</CardDescription>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            {mounted ? (
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart cx="50%" cy="50%" outerRadius="70%" data={radarData}>
                  <PolarGrid stroke="var(--border)" strokeWidth={1} />
                  <PolarAngleAxis dataKey="subject" tick={{ fill: "var(--muted-foreground)", fontSize: 10 }} />
                  <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: "var(--muted-foreground)", fontSize: 8 }} />
                  <Radar name="Phi-3 Mini" dataKey="Phi-3 Mini" stroke="#cbd5e1" fill="#cbd5e1" fillOpacity={0.1} />
                  <Radar name="Gemma 2B" dataKey="Gemma 2B" stroke="#0ea5e9" fill="#0ea5e9" fillOpacity={0.1} />
                  <Radar name="Qwen2.5-3B" dataKey="Qwen2.5-3B" stroke="#10b981" fill="#10b981" fillOpacity={0.1} />
                  <ChartTooltip 
                    contentStyle={{ backgroundColor: "var(--card)", borderColor: "var(--border)", borderRadius: "6px", fontSize: "11px" }}
                  />
                </RadarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-muted-foreground">Loading chart data...</div>
            )}
          </CardContent>
        </Card>

        {/* Scatter Chart (Latency vs Faithfulness) */}
        <Card className="border-border/60 bg-card/65 backdrop-blur-md">
          <CardHeader className="py-4 border-b border-border/40">
            <CardTitle className="text-xs font-bold text-muted-foreground uppercase tracking-wider flex items-center gap-1.5">
              <Clock className="h-4 w-4 text-emerald-500" />
              Latency vs. Faithfulness
            </CardTitle>
            <CardDescription className="text-[11px]">Bottom Right represents the ideal quadrant (Faster, More Faithful).</CardDescription>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            {mounted ? (
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis 
                    type="number" 
                    dataKey="latency" 
                    name="Latency" 
                    unit="ms" 
                    tick={{ fill: "var(--muted-foreground)", fontSize: 9 }}
                    domain={[400, 900]}
                  />
                  <YAxis 
                    type="number" 
                    dataKey="faithfulness" 
                    name="Faithfulness" 
                    unit="%" 
                    tick={{ fill: "var(--muted-foreground)", fontSize: 9 }}
                    domain={[60, 100]}
                  />
                  <ZAxis type="number" dataKey="throughput" range={[100, 450]} name="Throughput" unit=" t/s" />
                  <ChartTooltip 
                    cursor={{ strokeDasharray: '3 3' }}
                    contentStyle={{ backgroundColor: "var(--card)", borderColor: "var(--border)", borderRadius: "6px", fontSize: "11px" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "10px" }} />
                  <Scatter name="Phi-3 Mini" data={[scatterData[0]]} fill="#cbd5e1" />
                  <Scatter name="Gemma 2B" data={[scatterData[1]]} fill="#0ea5e9" />
                  <Scatter name="Qwen2.5-3B" data={[scatterData[2]]} fill="#10b981" />
                </ScatterChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-muted-foreground">Loading chart data...</div>
            )}
          </CardContent>
        </Card>

        {/* Strategy Bar Chart */}
        <Card className="border-border/60 bg-card/65 backdrop-blur-md">
          <CardHeader className="py-4 border-b border-border/40">
            <CardTitle className="text-xs font-bold text-muted-foreground uppercase tracking-wider flex items-center gap-1.5">
              <Filter className="h-4 w-4 text-emerald-500" />
              Strategy Mitigation Impact
            </CardTitle>
            <CardDescription className="text-[11px]">Avg Hallucination Rate (%) across Prompting Strategies.</CardDescription>
          </CardHeader>
          <CardContent className="h-72 pt-4">
            {mounted ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={strategyData} margin={{ top: 20, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis tick={{ fill: "var(--muted-foreground)", fontSize: 8 }} dataKey="strategy" />
                  <YAxis tick={{ fill: "var(--muted-foreground)", fontSize: 9 }} domain={[0, 40]} />
                  <ChartTooltip 
                    contentStyle={{ backgroundColor: "var(--card)", borderColor: "var(--border)", borderRadius: "6px", fontSize: "11px" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "10px" }} />
                  <Bar dataKey="Phi-3 Mini" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Gemma 2B" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Qwen2.5-3B" fill="#34d399" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="h-full flex items-center justify-center text-xs text-muted-foreground">Loading chart data...</div>
            )}
          </CardContent>
        </Card>

      </div>

      {/* Search and Table Matrix */}
      <div className="flex flex-col gap-4">
        
        {/* Toolbar */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="relative flex-1 max-w-sm">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-muted-foreground" />
            <input
              type="text"
              placeholder="Search evaluated models..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="w-full text-xs pl-9 pr-4 py-2 border border-border rounded-lg bg-card/60 focus:outline-none focus:ring-1 focus:ring-emerald-500"
            />
          </div>
          <div className="text-xs text-muted-foreground font-mono">
            Displaying {filteredModels.length} of {SUPPORTED_MODELS.length} evaluated models
          </div>
        </div>

        {/* Leaderboard Table */}
        <div className="overflow-x-auto rounded-xl border border-border bg-card/45 backdrop-blur-sm">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-border bg-secondary/20">
                <th className="p-3.5 font-semibold text-muted-foreground">Rank</th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none" onClick={() => handleSort("name")}>
                  <span className="flex items-center">Model Name {getSortIcon("name")}</span>
                </th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none" onClick={() => handleSort("creator")}>
                  <span className="flex items-center">Creator {getSortIcon("creator")}</span>
                </th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none text-right" onClick={() => handleSort("hallucinationRate")}>
                  <span className="flex items-center justify-end">Hallucination Rate {getSortIcon("hallucinationRate")}</span>
                </th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none text-right" onClick={() => handleSort("avgFaithfulness")}>
                  <span className="flex items-center justify-end">Faithfulness {getSortIcon("avgFaithfulness")}</span>
                </th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none text-right" onClick={() => handleSort("avgLatency")}>
                  <span className="flex items-center justify-end">Avg Latency {getSortIcon("avgLatency")}</span>
                </th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none text-right" onClick={() => handleSort("tokenThroughput")}>
                  <span className="flex items-center justify-end">Throughput {getSortIcon("tokenThroughput")}</span>
                </th>
                <th className="p-3.5 font-semibold text-foreground cursor-pointer select-none text-right" onClick={() => handleSort("citationAccuracy")}>
                  <span className="flex items-center justify-end">Citation Acc. {getSortIcon("citationAccuracy")}</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {filteredModels.map((model) => {
                const globalRank = SUPPORTED_MODELS.findIndex(m => m.id === model.id) + 1;
                return (
                  <tr key={model.id} className="border-b border-border/50 hover:bg-secondary/10 transition-colors">
                    <td className="p-3.5 font-mono font-bold text-foreground">
                      #{globalRank}
                    </td>
                    <td className="p-3.5">
                      <div className="font-bold flex items-center gap-1.5">
                        <Cpu className="h-3.5 w-3.5 text-muted-foreground" />
                        {model.name}
                        <Badge variant="outline" className="text-[9px] font-mono font-normal">
                          {model.parameters}
                        </Badge>
                      </div>
                    </td>
                    <td className="p-3.5 text-muted-foreground">{model.creator}</td>
                    <td className="p-3.5 text-right font-mono font-bold">
                      <span className={cn(
                        model.hallucinationRate < 15 && "text-emerald-500",
                        model.hallucinationRate >= 15 && model.hallucinationRate < 19 && "text-amber-500",
                        model.hallucinationRate >= 19 && "text-rose-500"
                      )}>
                        {model.hallucinationRate}%
                      </span>
                    </td>
                    <td className="p-3.5 text-right font-mono font-bold">
                      {Math.round(model.avgFaithfulness * 100)}%
                    </td>
                    <td className="p-3.5 text-right font-mono text-muted-foreground">
                      {model.avgLatency}ms
                    </td>
                    <td className="p-3.5 text-right font-mono text-muted-foreground">
                      {model.tokenThroughput} t/s
                    </td>
                    <td className="p-3.5 text-right font-mono font-bold text-foreground/80">
                      {Math.round(model.citationAccuracy * 100)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

      </div>

      {/* Benchmark History Log */}
      <div className="mt-12">
        <h3 className="text-sm font-bold text-muted-foreground uppercase tracking-wider mb-4 flex items-center gap-2">
          <History className="h-4 w-4" />
          Experiment Audit History
        </h3>

        <div className="flex flex-col gap-3">
          {experiments.map((exp) => (
            <Card key={exp.id} className="border-border/60 bg-card/45 hover:bg-card transition-all">
              <CardContent className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-4 text-xs">
                
                <div className="flex items-center gap-3">
                  <div className="h-8 w-8 rounded-full border border-border flex items-center justify-center bg-secondary font-mono text-[10px] font-bold text-foreground">
                    HC
                  </div>
                  <div>
                    <div className="font-bold text-foreground">{exp.config.question}</div>
                    <div className="flex items-center gap-2 text-muted-foreground text-[10px] mt-0.5 font-mono">
                      <span>RAG: {exp.config.ragEnabled ? "ENABLED" : "BYPASSED"}</span>
                      <span>•</span>
                      <span>Strategy: {exp.config.promptStrategy}</span>
                      <span>•</span>
                      <span>Run ID: {exp.id}</span>
                      <span>•</span>
                      <span>{new Date(exp.timestamp).toLocaleString()}</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {exp.results.map((res) => {
                    const mMeta = SUPPORTED_MODELS.find(m => m.id === res.modelId);
                    return (
                      <div 
                        key={res.modelId} 
                        className="px-2.5 py-1 border border-border/80 rounded bg-card flex items-center gap-1.5 font-mono text-[9px]"
                      >
                        <span className="font-bold text-foreground">{mMeta?.name || res.modelId}</span>
                        <span className={cn(
                          "font-bold",
                          res.metrics.hallucinationScore < 10 && "text-emerald-500",
                          res.metrics.hallucinationScore >= 10 && res.metrics.hallucinationScore < 30 && "text-amber-500",
                          res.metrics.hallucinationScore >= 30 && "text-rose-500"
                        )}>
                          H:{res.metrics.hallucinationScore}%
                        </span>
                      </div>
                    );
                  })}
                </div>

              </CardContent>
            </Card>
          ))}
        </div>
      </div>

    </div>
  );
}
