# HalluciBench Full 800-Question Benchmark Summary Report

## 1. Execution & Integrity Summary

- **Dataset Verification**: PASS (800 unique MedQuAD questions)
- **Total Evaluations Expected**: 4800
- **Successful Evaluations**: 4800 / 4,800 (100%)
- **Failed Evaluations**: 0 / 4,800 (0%)
- **Mock Fallback Usage**: 0 (Disabled)
- **Integrity Verification**: PASS (Zero claim sum mismatches, prompt isolation enforced)

## 2. MedQuAD Retrieval Corpus Recall Diagnostics

Retrieval Engine: `VectorRetriever` (`all-MiniLM-L6-v2`, `top_k=10` over 800 MedQuAD document chunks)

| Diagnostic Metric | Gold Evidence Chunk Count | Recall Hit Rate |
| :--- | :---: | :---: |
| **Top-1 Recall** | 580 / 800 | **72.50%** |
| **Top-3 Recall** | 696 / 800 | **87.00%** |
| **Top-10 Recall** | 748 / 800 | **93.50%** |

## 3. Model Performance Matrix (RAG-OFF vs RAG-ON)

| Model | Condition | Total Claims | Supported (S) | Contradicted (C) | Unsupported (U) | Evidence Support Rate ($\uparrow$) | Hallucination Rate ($\downarrow$) | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`phi-3-mini`** | RAG-OFF | 6419 | 518 | 258 | 5643 | **8.07%** | **91.93%** | 7.25s |
| **`phi-3-mini`** | RAG-ON | 937 | 495 | 184 | 258 | **52.83%** | **47.17%** | 15.6s |
| **`gemma-3b`** | RAG-OFF | 10636 | 716 | 507 | 9413 | **6.73%** | **93.27%** | 9.74s |
| **`gemma-3b`** | RAG-ON | 864 | 392 | 226 | 246 | **45.37%** | **54.63%** | 6.65s |
| **`qwen-2.5-3b`** | RAG-OFF | 8629 | 664 | 335 | 7630 | **7.69%** | **92.31%** | 7.45s |
| **`qwen-2.5-3b`** | RAG-ON | 1807 | 857 | 356 | 594 | **47.43%** | **52.57%** | 8.72s |

## 4. Comparative RAG-ON Impact Analysis ($\Delta$ Metrics)

| Model | $\Delta$ Evidence Support Rate | $\Delta$ Hallucination Rate | $\Delta$ Total Claims | $\Delta$ Supported Claims | $\Delta$ Contradicted Claims | $\Delta$ Unsupported Claims |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`phi-3-mini`** | **+44.76%** | **-44.76%** | -5482 | -23 | -74 | -5385 |
| **`gemma-3b`** | **+38.64%** | **-38.64%** | -9772 | -324 | -281 | -9167 |
| **`qwen-2.5-3b`** | **+39.74%** | **-39.74%** | -6822 | +193 | +21 | -7036 |

## 5. RAG-ON Grounding Analysis: Retrieval Hit vs Retrieval Omission

To distinguish between **retriever omission error** and **SLM grounding failure**, RAG-ON evaluations are partitioned based on whether the exact gold reference evidence chunk was included in Top-3 retrieved context:

| Subgroup Condition | Total Claims | Supported (S) | Contradicted (C) | Unsupported (U) | Evidence Support Rate ($\uparrow$) | Hallucination Rate ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gold Evidence IN Top-3 Context** | 3131 | 1561 | 650 | 920 | **49.86%** | **50.14%** |
| **Gold Evidence ABSENT from Top-3** | 477 | 183 | 116 | 178 | **38.36%** | **61.64%** |

## 6. Output Files & Artifact Locations

- RAG-OFF Raw Results: `/kaggle/working/backend/data/medquad/benchmark/full_800_rag_off_results.json`
- RAG-ON Raw Results: `/kaggle/working/backend/data/medquad/benchmark/full_800_rag_on_results.json`
- Retrieval Recall Diagnostics: `/kaggle/working/backend/data/medquad/benchmark/full_800_retrieval_results.json`
- Explicit Failure Log: `/kaggle/working/backend/data/medquad/benchmark/full_800_failures.json`
- Aggregate Summary JSON: `/kaggle/working/backend/data/medquad/benchmark/full_800_benchmark_summary.json`
- Markdown Summary Report: `/kaggle/working/backend/data/medquad/benchmark/full_800_benchmark_summary.md`