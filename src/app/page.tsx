"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { 
  Cpu, 
  Play, 
  ChevronRight, 
  Activity, 
  Lock, 
  Search, 
  Zap, 
  GitBranch, 
  Sparkles 
} from "lucide-react";

export default function Home() {
  const containerVariants = {
    hidden: { opacity: 0 },
    visible: {
      opacity: 1,
      transition: { staggerChildren: 0.15 }
    }
  };

  const itemVariants = {
    hidden: { opacity: 0, y: 20 },
    visible: { opacity: 1, y: 0, transition: { duration: 0.5, ease: "easeOut" as const } }
  };

  const features = [
    {
      icon: Cpu,
      title: "Optimized for SLMs",
      description: "Tailored specifically for resource-efficient models (1B to 7B parameters) such as Phi-3, Gemma, and Qwen, highlighting weaknesses in clinical medical QA tasks."
    },
    {
      icon: Search,
      title: "RAG Verification Integration",
      description: "Verify generated claims side-by-side with retrieved knowledge-base documents using advanced overlap and semantic similarity checks."
    },
    {
      icon: GitBranch,
      title: "Granular Logical Verification",
      description: "Parse model generations sentence-by-sentence with Entailment (Supported), Contradiction, and Unsupported claim categorization."
    },
    {
      icon: Activity,
      title: "Research-Oriented Metric Suite",
      description: "Includes detailed RAG Triad scores, faithfulness ratings, context recall and precision indices, token throughput, and citation accuracy."
    },
    {
      icon: Lock,
      title: "Privacy and Edge-First",
      description: "Built to accommodate local model hosting and closed-network deployments, protecting sensitive clinical and patient-care documents."
    },
    {
      icon: Zap,
      title: "Performance Trade-off Analysis",
      description: "Find the sweet spot where small models outperform larger models, plotting custom latency budgets against factual correctness thresholds."
    }
  ];

  const pipelineSteps = [
    { label: "User Prompt", detail: "Clinical context querying", activeColor: "border-slate-500 text-slate-500 dark:text-slate-400 dark:border-slate-800" },
    { label: "Context Retrieval", detail: "Vector DB check", activeColor: "border-cyan-500/30 text-cyan-500 bg-cyan-500/5 dark:bg-cyan-950/20" },
    { label: "SLM Generation", detail: "Factual generation", activeColor: "border-purple-500/30 text-purple-500 bg-purple-500/5 dark:bg-purple-950/20" },
    { label: "Claim Decomposition", detail: "Sentence parser", activeColor: "border-indigo-500/30 text-indigo-500 bg-indigo-500/5 dark:bg-indigo-950/20" },
    { label: "NLI Entailment", detail: "Factual check", activeColor: "border-emerald-500/30 text-emerald-500 bg-emerald-500/5 dark:bg-emerald-950/20" },
    { label: "Scoring Matrix", detail: "Compute rates", activeColor: "border-amber-500/30 text-amber-500 bg-amber-500/5 dark:bg-amber-950/20" }
  ];

  return (
    <div className="relative isolate px-4 sm:px-6 lg:px-8 py-10 sm:py-20 max-w-7xl mx-auto overflow-hidden">
      
      {/* Background Decorative Glow (Faded) */}
      <div className="absolute inset-x-0 -top-40 -z-10 transform-gpu overflow-hidden blur-3xl sm:-top-80" aria-hidden="true">
        <div className="relative left-[calc(50%-11rem)] aspect-1155/678 w-[36rem] -translate-x-1/2 rotate-[30deg] bg-gradient-to-tr from-emerald-400 to-cyan-500 opacity-20 sm:left-[calc(50%-30rem)] sm:w-[72.1875rem]" />
      </div>

      {/* Hero Section */}
      <motion.div 
        variants={containerVariants}
        initial="hidden"
        animate="visible"
        className="text-center"
      >
        <motion.div variants={itemVariants} className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/10 border border-emerald-500/20 text-emerald-600 dark:text-emerald-400 mb-6">
          <Sparkles className="h-3 w-3" />
          <span>Evaluating Small Model Factuality</span>
        </motion.div>

        <motion.h1 
          variants={itemVariants}
          className="text-4xl font-extrabold tracking-tight text-foreground sm:text-6xl max-w-4xl mx-auto"
        >
          State-of-the-Art <span className="bg-gradient-to-r from-emerald-500 to-cyan-500 bg-clip-text text-transparent">Hallucination Benchmarking</span> for Small Language Models
        </motion.h1>
        
        <motion.p 
          variants={itemVariants}
          className="mt-6 text-lg leading-8 text-muted-foreground max-w-2xl mx-auto"
        >
          A modular, research-oriented evaluation sandbox built to dissect, track, and score factuality in SLMs (Phi-3, Gemma, Qwen) performing Healthcare (MedQuAD) clinical tasks.
        </motion.p>
        
        <motion.div 
          variants={itemVariants}
          className="mt-10 flex items-center justify-center gap-x-4"
        >
          <Link
            href="/benchmark"
            className="group inline-flex items-center gap-1.5 h-11 px-5 rounded-md bg-foreground text-background font-semibold hover:bg-foreground/90 transition-all duration-200 shadow-lg text-sm"
          >
            <Play className="h-4 w-4 fill-current text-background" />
            Launch Experiment Workspace
            <ChevronRight className="h-4 w-4 group-hover:translate-x-0.5 transition-transform" />
          </Link>
          <Link
            href="/about"
            className="inline-flex items-center gap-1.5 h-11 px-5 rounded-md border border-border bg-card hover:bg-secondary transition-all duration-200 text-sm font-medium"
          >
            Read Methodology
          </Link>
        </motion.div>
      </motion.div>

      {/* Metrics Banner */}
      <motion.div 
        initial={{ opacity: 0, scale: 0.95 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.5, duration: 0.5 }}
        className="mt-16 sm:mt-24 grid grid-cols-2 md:grid-cols-4 gap-6 p-6 rounded-2xl border border-border bg-card/60 backdrop-blur-sm"
      >
        {[
          { metric: "14.8%", text: "Avg Hallucination Rate" },
          { metric: "720ms", text: "Low-Latency SLM Target" },
          { metric: "100%", opacity: "Factual Trace Logs" },
          { metric: "99.1%", opacity: "eGFR/Clinical Spec Match" }
        ].map((stat, i) => (
          <div key={i} className="text-center">
            <p className="text-3xl font-extrabold text-foreground">{stat.metric}</p>
            <p className="text-xs text-muted-foreground font-medium mt-1 uppercase tracking-wider">{stat.opacity || stat.text}</p>
          </div>
        ))}
      </motion.div>

      {/* Pipeline Preview Visualizer */}
      <div className="mt-20 sm:mt-32">
        <div className="text-center max-w-3xl mx-auto mb-12">
          <h2 className="text-3xl font-bold tracking-tight text-foreground">Interactive Evaluation Pipeline</h2>
          <p className="text-sm text-muted-foreground mt-2">
            The sequential tracing logic that converts raw SLM generations into verified, scored research checkpoints.
          </p>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-6 gap-4 p-6 rounded-2xl border border-border bg-card/40 relative">
          {pipelineSteps.map((step, idx) => (
            <div 
              key={idx}
              className={`p-4 rounded-xl border flex flex-col justify-between h-32 relative transition-all duration-200 ${step.activeColor} hover:shadow-md`}
            >
              <div>
                <span className="font-mono text-xs font-bold text-muted-foreground block mb-1">0{idx + 1}</span>
                <h3 className="font-bold text-sm tracking-tight">{step.label}</h3>
              </div>
              <p className="text-[11px] text-muted-foreground leading-normal">{step.detail}</p>
              
              {/* Connector lines on larger screens */}
              {idx < 5 && (
                <div className="hidden md:block absolute top-[50%] -right-3.5 translate-y-[-50%] z-20 text-muted-foreground">
                  <ChevronRight className="h-4 w-4" />
                </div>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Features Grid */}
      <div className="mt-24 sm:mt-36">
        <div className="text-center max-w-3xl mx-auto mb-16">
          <h2 className="text-3xl font-bold tracking-tight text-foreground">Platform Capabilities</h2>
          <p className="text-sm text-muted-foreground mt-3">
            HalluciBench provides researchers with the necessary diagnostic lenses to deploy smaller, faster models securely.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {features.map((feature, idx) => {
            const Icon = feature.icon;
            return (
              <motion.div 
                key={idx}
                initial={{ opacity: 0, y: 15 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true }}
                transition={{ delay: idx * 0.05, duration: 0.4 }}
                className="flex flex-col p-6 rounded-xl border border-border bg-card/75 hover:bg-card hover:border-card-foreground/15 transition-all duration-200"
              >
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-emerald-500/10 text-emerald-500 border border-emerald-500/20 mb-4">
                  <Icon className="h-5 w-5" />
                </div>
                <h3 className="text-base font-bold text-foreground tracking-tight">{feature.title}</h3>
                <p className="text-sm text-muted-foreground mt-2 leading-relaxed">{feature.description}</p>
              </motion.div>
            );
          })}
        </div>
      </div>

      {/* Contribution Section */}
      <div className="mt-24 sm:mt-36 p-8 rounded-2xl border border-border bg-gradient-to-r from-card to-secondary/30 relative">
        <div className="max-w-2xl">
          <h2 className="text-2xl font-bold text-foreground">Why HalluciBench?</h2>
          <p className="text-sm mt-3 text-muted-foreground leading-relaxed">
            Standard benchmarks (e.g. MMLU, GSM8k) evaluate general knowledge, which fails to capture a model&apos;s tendency to write highly plausible hallucinations in healthcare. An unsupported medical claim about diagnoses or medication timings can have critical consequences. We address this gap by evaluating edge-ready SLMs against evidence-grounded MedQuAD clinical datasets.
          </p>
          <div className="mt-6">
            <Link 
              href="/about" 
              className="inline-flex items-center gap-1 text-sm font-semibold text-emerald-500 dark:text-emerald-400 hover:underline"
            >
              Explore our verification formula
              <ChevronRight className="h-4 w-4" />
            </Link>
          </div>
        </div>
      </div>

    </div>
  );
}
