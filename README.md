# HalluciBench

**Evidence-Grounded Hallucination Benchmarking Framework for Small Language Models (SLMs)**

HalluciBench is a full-stack research and evaluation platform designed to measure, decompose, and analyze factual hallucinations in Small Language Models (SLMs) under controlled **RAG-OFF** (parametric memory only) and **RAG-ON** (retrieval-augmented) conditions. It combines a FastAPI evaluation backend—using dense vector retrieval, heuristic atomic claim decomposition, and Cross-Encoder Natural Language Inference (NLI)—with a Next.js interactive workbench and leaderboard.

---

## Table of Contents

1. [Problem Statement & Objectives](#problem-statement--objectives)
2. [System Architecture](#system-architecture)
3. [RAG-ON vs. RAG-OFF Workflow](#rag-on-vs-rag-off-workflow)
4. [Technology Stack](#technology-stack)
5. [Project Directory Structure](#project-directory-structure)
6. [Installation & Setup](#installation--setup)
7. [Environment Configuration](#environment-configuration)
8. [Running the Application](#running-the-application)
9. [Running the 800-Question Benchmark & Analysis](#running-the-800-question-benchmark--analysis)
10. [Experimental Configuration](#experimental-configuration)
11. [Final 800-Question MedQuAD Benchmark Results](#final-800-question-medquad-benchmark-results)
12. [Limitations & Reproducibility Notes](#limitations--reproducibility-notes)

---

## Problem Statement & Objectives

Small Language Models (2B–4B parameters) are attractive for edge, privacy-sensitive, and clinical deployments, yet their limited parametric memory makes them prone to plausible-sounding factual hallucinations. Standard general-knowledge benchmarks (such as MMLU or GSM8K) aggregate final answers and do not isolate *which individual claims* in a generated response are supported, contradicted, or unsupported relative to retrieved evidence.

**Objectives of HalluciBench:**
- Evaluate multiple locally hosted SLMs (**Phi-3 Mini**, **Gemma 2B**, and **Qwen 2.5 3B**) under deterministic, identical prompt and evidence conditions.
- Decompose model responses into atomic factual propositions and verify each claim independently via Cross-Encoder NLI (`SUPPORTED`, `CONTRADICTION`, `UNSUPPORTED`).
- Quantify the exact impact of dense Retrieval-Augmented Generation (**RAG-ON** vs. **RAG-OFF**) across **800 stratified MedQuAD medical QA items** (**4,800 total evaluations**).
- Separate **retriever omission error** (gold evidence absent from Top-3 context) from **SLM grounding failure** (gold evidence present in Top-3 context).

---

## System Architecture

```mermaid
flowchart LR
    Q["MedQuAD Question (800 Stratified Items)"] --> COND{"Condition"}
    COND -->|"RAG-ON"| RET["VectorRetriever (all-MiniLM-L6-v2, Top-10 over 800 chunks)"]
    COND -->|"RAG-OFF"| NOCTX["Zero External Context (Question Only)"]

    RET -->|"Question + Top-10 Retrieved Evidence"| SLM["Ollama SLM Inference (phi3:mini, gemma2:2b, qwen2.5:3b | temp=0.0, seed=42, num_ctx=32768)"]
    NOCTX -->|"Question Only"| SLM

    SLM --> EXT["HeuristicClaimExtractor (Atomic Claim Decomposition)"]
    EXT --> NLI["NLIModelVerifier (cross-encoder/nli-deberta-v3-base, Windowed Premise Scoring)"]

    RET -->|"RAG-ON Evidence"| NLI
    GT["MedQuAD Reference Answer (Held Out During Generation)"] -->|"RAG-OFF Ground-Truth Evidence"| NLI

    NLI --> MET["Metrics & Summary (Support Rate, Hallucination Rate, Recall Diagnostics)"]
```

---

## RAG-ON vs. RAG-OFF Workflow

HalluciBench enforces strict separation between generation context and verification evidence across both experimental conditions:

| Stage | **RAG-ON** | **RAG-OFF** |
| :--- | :--- | :--- |
| **Generation Input** | Prompt includes the question **and** the Top-10 MedQuAD chunks retrieved by `VectorRetriever`. | Prompt includes **only the question** (zero external context). |
| **Claim Extraction** | `HeuristicClaimExtractor` decomposes the generated answer into atomic factual claims. | `HeuristicClaimExtractor` decomposes the generated answer into atomic factual claims. |
| **Verification Evidence** | Claims are verified against the **Top-10 retrieved MedQuAD evidence chunks** (plus combined context windowing). | Claims are verified against the **MedQuAD ground-truth `reference_answer`**, which was **not supplied to the LLM during generation**. |
| **Decision Protocol** | `NLIModelVerifier` classifies each claim as `SUPPORTED`, `CONTRADICTION`, or `UNSUPPORTED`. | `NLIModelVerifier` classifies each claim as `SUPPORTED`, `CONTRADICTION`, or `UNSUPPORTED`. |

**Metric Definitions:**
- **Evidence Support Rate (ESR)** = $\frac{\text{Supported Claims}}{\text{Total Claims}}$
- **Hallucination Rate (HR)** = $\frac{\text{Contradicted Claims} + \text{Unsupported Claims}}{\text{Total Claims}} = 1 - \text{ESR}$

---

## Technology Stack

- **Frontend**: Next.js `16.2.12` (App Router, Turbopack), React `19.2.4`, TypeScript `5`, Tailwind CSS `4`, Recharts, Framer Motion, Lucide React
- **Backend API**: FastAPI, Uvicorn, Pydantic v2, Pydantic Settings, HTTPX, SSE-Starlette
- **Retrieval & NLP Verification**: PyTorch, Sentence-Transformers (`all-MiniLM-L6-v2` embeddings, `cross-encoder/nli-deberta-v3-base` NLI), NumPy, SciPy, RapidFuzz
- **Local SLM Runtime**: Ollama (`phi3:mini`, `gemma2:2b`, `qwen2.5:3b`)
- **Dataset**: MedQuAD (NIH medical question-answering corpus, stratified 800-question pilot subset)

---

## Project Directory Structure

```text
HalluciBench/
├── .env.example                                  # Safe environment variable template
├── .gitignore                                    # Excludes .env*, venvs, caches, raw data, >100MB checkpoint
├── package.json                                  # Frontend dependencies and scripts
├── README.md                                     # Project documentation
├── src/                                          # Next.js App Router frontend
│   ├── app/
│   │   ├── page.tsx                              # Overview landing page
│   │   ├── benchmark/page.tsx                    # Interactive experiment playground
│   │   ├── leaderboard/page.tsx                  # Model leaderboard & analytics charts
│   │   └── about/page.tsx                        # Evaluation methodology & formulas
│   ├── components/                               # Navbar and UI primitives
│   ├── context/ThemeContext.tsx                  # Dark/light theme provider
│   ├── data/                                     # Domain presets, model specs, mock fallback data
│   └── lib/api.ts                                # Backend API client
└── backend/
    ├── pytest.ini                                # Pytest configuration (`testpaths = tests`)
    ├── requirements.txt                          # Python backend dependencies
    ├── app/
    │   ├── main.py                               # FastAPI application entrypoint
    │   ├── api/v1/                               # Health, models, and benchmark/experiment routes
    │   ├── core/
    │   │   ├── config.py                         # Settings, model mappings, retrieval/NLI thresholds
    │   │   └── logger.py                         # Structured stdout logger
    │   ├── data/medquad_loader.py                # MedQuAD XML parser and deduplicator
    │   ├── pipeline/
    │   │   ├── base.py                           # Pipeline abstract interfaces
    │   │   ├── comparative.py                    # Frozen Phase 5B comparative evaluator
    │   │   ├── extractor.py                      # Frozen heuristic atomic claim extractor
    │   │   ├── verifier_nli.py                   # Frozen Cross-Encoder NLI verifier
    │   │   ├── retriever_vector.py               # Dense cosine VectorRetriever
    │   │   ├── medquad_comparative.py            # MedQuAD RAG-ON / RAG-OFF comparative engine
    │   │   ├── generator.py / manager.py / retriever.py / verifier.py
    │   ├── providers/                            # Ollama, OpenRouter, and Mock (disabled) adapters
    │   ├── schemas/                              # Pydantic request/response schemas
    │   └── storage/repository.py                 # JSON experiment history persistence
    ├── data/medquad/benchmark/
    │   ├── medquad_pilot_subset.json             # 800 stratified MedQuAD benchmark questions
    │   ├── medquad_pilot_corpus.json             # 800 MedQuAD evidence chunks
    │   ├── full_800_rag_off_results.json         # Final 2,400 RAG-OFF evaluation records
    │   ├── full_800_rag_on_results.json          # Final 2,400 RAG-ON evaluation records
    │   ├── full_800_retrieval_results.json       # Top-1 / Top-3 / Top-10 retrieval recall diagnostics
    │   ├── full_800_failures.json                # Explicit failure log (0 failures)
    │   ├── full_800_benchmark_summary.json       # Final aggregate metrics JSON
    │   └── full_800_benchmark_summary.md         # Final Kaggle-generated benchmark summary report
    ├── knowledge/                                # Baseline local domain text files
    ├── scripts/
    │   ├── prepare_medquad.py                    # Stratified dataset ingestion & sampling script
    │   ├── run_full_800_benchmark.py             # Resumable 800-question benchmark runner
    │   └── analyze_full_800_benchmark.py         # 11-point integrity checker & report generator
    └── tests/                                    # Backend pytest suite (78 tests)
```

---

## Installation & Setup

### Prerequisites
- **Node.js** `>= 20` and `npm`
- **Python** `3.10–3.13`
- **Ollama** installed and running locally ([ollama.com](https://ollama.com))

### 1. Clone and Install Frontend Dependencies
```bash
git clone https://github.com/<USERNAME>/<REPO_NAME>.git
cd <REPO_NAME>
npm install
```

### 2. Create Python Virtual Environment & Install Backend Dependencies
```bash
cd backend
python -m venv .venv
```
Activate the environment and install dependencies:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  pip install -r requirements.txt
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  pip install -r requirements.txt
  ```

### 3. Pull Required Ollama Models
```bash
ollama pull phi3:mini
ollama pull gemma2:2b
ollama pull qwen2.5:3b
```

---

## Environment Configuration

Copy `.env.example` to `.env.local` in the repository root for the Next.js frontend:
```bash
cp .env.example .env.local
```

Key environment variables (defined in [backend/app/core/config.py](backend/app/core/config.py) and [.env.example](.env.example)):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `NEXT_PUBLIC_BACKEND_URL` | `http://localhost:8000/api/v1` | FastAPI API base URL used by Next.js |
| `DEFAULT_PROVIDER` | `ollama` | Active LLM runtime provider |
| `ENABLE_FALLBACK_TO_MOCK` | `false` | Must remain `false` for authentic SLM benchmarking |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Local Ollama server endpoint |
| `OLLAMA_NUM_CTX` | `32768` | Context window size passed to Ollama |
| `NLI_BATCH_SIZE` | `8` | Cross-Encoder batch size (reduce to `2` on 8 GB RAM CPU machines) |
| `NLI_DEVICE` | `cpu` | Automatically upgrades to `cuda` when a CUDA GPU is available |

---

## Running the Application

### Start Ollama
```bash
ollama serve
```

### Start the FastAPI Backend (`http://127.0.0.1:8000`)
From `backend/`:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
API docs are available at `http://127.0.0.1:8000/docs`, and health check at `http://127.0.0.1:8000/api/v1/health`.

### Start the Next.js Frontend (`http://localhost:3000`)
From the repository root:
```bash
npm run dev
```

### Run Automated Tests & Linting
- **Backend tests** (from `backend/`):
  ```bash
  python -m pytest -v tests
  ```
- **Frontend checks** (from repo root):
  ```bash
  npm run lint
  npx tsc --noEmit
  npm run build
  ```

---

## Running the 800-Question Benchmark & Analysis

To execute or resume the full 800-question benchmark (`800` questions × `3` SLMs × `2` conditions = `4,800` evaluations) from `backend/`:
```bash
python -m scripts.run_full_800_benchmark --num-ctx 32768 --top-k 10
```
*(Or set `PYTHONPATH=.` before calling `python scripts/run_full_800_benchmark.py --num-ctx 32768 --top-k 10`.)*

To run the 11-point programmatic integrity check and regenerate `full_800_benchmark_summary.json` and `full_800_benchmark_summary.md` from the checkpoint:
```bash
python -m scripts.analyze_full_800_benchmark
```

---

## Experimental Configuration

All 4,800 benchmark evaluations were executed with identical frozen evaluator settings:

- **Dataset**: `backend/data/medquad/benchmark/medquad_pilot_subset.json` (`800` stratified QA records across NIH MedQuAD collections and `qtype` categories; `seed=42`)
- **Models Evaluated** (internal ID → Ollama tag):
  - `phi-3-mini` → **Phi-3 Mini (`phi3:mini`, ~3.8B parameters)**
  - `gemma-3b` → **Gemma 2B (`gemma2:2b`, ~2.6B parameters)** *(internal ID `gemma-3b` preserved for backward compatibility with experiment records and API mappings)*
  - `qwen-2.5-3b` → **Qwen 2.5 3B (`qwen2.5:3b`, ~3.0B parameters)**
- **Generation Parameters**: `provider="ollama"`, `temperature=0.0`, `seed=42`, `max_tokens=256`, `num_ctx=32768`, `ENABLE_FALLBACK_TO_MOCK=False`
- **Retrieval Engine**: `VectorRetriever` (`sentence-transformers/all-MiniLM-L6-v2`, normalized cosine similarity, `top_k=10`, `VECTOR_BATCH_SIZE=32` over `800` chunks in `backend/data/medquad/benchmark/medquad_pilot_corpus.json`)
- **Claim Extraction**: `HeuristicClaimExtractor` (sentence & clause decomposition + discourse marker normalization)
- **NLI Verification**: `NLIModelVerifier` (`cross-encoder/nli-deberta-v3-base`, `NLI_ENTAILMENT_THRESHOLD=0.65`, `NLI_CONTRADICTION_THRESHOLD=0.65`, `NLI_MAX_WINDOW_CHARS=1200`, `NLI_WINDOW_OVERLAP_CHARS=200`, individual snippet windows + combined evidence context)

---

## Final 800-Question MedQuAD Benchmark Results

### Execution & Integrity Summary
- **Unique MedQuAD Questions**: `800`
- **Total Evaluations**: `4,800 / 4,800` (`100%` `SUCCESS`, `0` `FAILED`, `0` mock fallbacks)
- **Raw Artifact Files**:
  - `backend/data/medquad/benchmark/full_800_rag_off_results.json` (`2,400` records)
  - `backend/data/medquad/benchmark/full_800_rag_on_results.json` (`2,400` records)
  - `backend/data/medquad/benchmark/full_800_retrieval_results.json` (`800` diagnostics)
  - `backend/data/medquad/benchmark/full_800_failures.json` (`0` failures)
  - `backend/data/medquad/benchmark/full_800_benchmark_summary.json` and `full_800_benchmark_summary.md`

### Retrieval Corpus Recall (`VectorRetriever`, `top_k=10`)
| Metric | Gold Evidence Chunks Hit | Recall Rate |
| :--- | :---: | :---: |
| **Top-1 Recall** | `580 / 800` | **72.50%** |
| **Top-3 Recall** | `696 / 800` | **87.00%** |
| **Top-10 Recall** | `748 / 800` | **93.50%** |

### Model Performance Matrix (RAG-OFF vs. RAG-ON)
| Model | Condition | Total Claims | Supported (S) | Contradicted (C) | Unsupported (U) | Evidence Support Rate | Hallucination Rate | Avg Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Phi-3 Mini (`phi3:mini`)** | RAG-OFF | 6,419 | 518 | 258 | 5,643 | 8.07% | 91.93% | 7.25s |
| **Phi-3 Mini (`phi3:mini`)** | RAG-ON | 937 | 495 | 184 | 258 | **52.83%** | **47.17%** | 15.60s |
| **Gemma 2B (`gemma2:2b`)** | RAG-OFF | 10,636 | 716 | 507 | 9,413 | 6.73% | 93.27% | 9.74s |
| **Gemma 2B (`gemma2:2b`)** | RAG-ON | 864 | 392 | 226 | 246 | 45.37% | 54.63% | 6.65s |
| **Qwen 2.5 3B (`qwen2.5:3b`)** | RAG-OFF | 8,629 | 664 | 335 | 7,630 | 7.69% | 92.31% | 7.45s |
| **Qwen 2.5 3B (`qwen2.5:3b`)** | RAG-ON | 1,807 | 857 | 356 | 594 | 47.43% | 52.57% | 8.72s |

### Comparative RAG-ON Impact ($\Delta$ vs. RAG-OFF)
| Model | $\Delta$ Support Rate | $\Delta$ Hallucination Rate | $\Delta$ Total Claims | $\Delta$ Supported | $\Delta$ Contradicted | $\Delta$ Unsupported |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **Phi-3 Mini (`phi3:mini`)** | **+44.76%** | **-44.76%** | -5,482 | -23 | -74 | -5,385 |
| **Gemma 2B (`gemma2:2b`)** | +38.64% | -38.64% | -9,772 | -324 | -281 | -9,167 |
| **Qwen 2.5 3B (`qwen2.5:3b`)** | +39.74% | -39.74% | -6,822 | +193 | +21 | -7,036 |

### RAG-ON Grounding Analysis: Retrieval Hit vs. Retrieval Omission
| Subgroup Condition | Evaluations | Total Claims | Supported | Contradicted | Unsupported | Support Rate | Hallucination Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Gold Evidence IN Top-3 Context** | 2,088 | 3,131 | 1,561 | 650 | 920 | **49.86%** | **50.14%** |
| **Gold Evidence ABSENT from Top-3** | 312 | 477 | 183 | 116 | 178 | 38.36% | 61.64% |

---

## Limitations & Reproducibility Notes

1. **Large Checkpoint Distribution (`109.22 MB`)**: Because `backend/data/medquad/benchmark/full_800_checkpoint.json` (`114,528,505` bytes) exceeds GitHub's 100 MB file limit, it is excluded via `.gitignore` and distributed as a **GitHub Release** asset. All 4,800 individual evaluations are still included in the repository across `full_800_rag_off_results.json` (`45.36 MB`) and `full_800_rag_on_results.json` (`65.23 MB`).
2. **Strict Grounding Evaluation**: Under `RAG-OFF`, claims are verified exclusively against the single MedQuAD `reference_answer`; medically true statements omitted from that reference passage are conservatively scored as `UNSUPPORTED`.
3. **Dataset Regeneration**: Raw MedQuAD XML files (`backend/data/medquad/raw/`) and the full deduplicated intermediate dump (`backend/data/medquad/processed/medquad_all_processed.json`) are excluded from Git and can be regenerated at any time by running `python -m scripts.prepare_medquad` from `backend/`.
4. **Domain Scope**: While the UI exposes Healthcare, Finance, and Legal selectors for interactive experimentation, the 800-question empirical benchmark specifically evaluates the **Healthcare (MedQuAD)** corpus.
