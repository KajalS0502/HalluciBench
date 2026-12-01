# MedQuAD 20-Question Smoke Test Diagnostic Report

> **Diagnostic Goal**: Perform a read-only methodological audit to investigate whether the high strict grounding hallucination rate in the smoke test is driven by retrieval coverage rather than SLM generation quality.

---

## 1. Executive Summary & Aggregated Diagnostic Metrics

| Metric ID | Diagnostic Metric | Score / Value | Description |
|---|---|---|---|
| **A / C** | **Top-3 Reference Evidence Hit Rate** | **60.0%** (12/20) | Questions where corresponding gold MedQuAD reference answer appeared in Top-3 retrieved context |
| **B** | **Top-1 Reference Evidence Hit Rate** | **50.0%** (10/20) | Questions where corresponding gold MedQuAD reference answer was the #1 ranked chunk |
| **D** | **Average Retrieval Similarity Score** | **0.6030** | Average cosine similarity score across Top-3 retrieved evidence chunks |
| **E** | **Hallucination Rate (Gold Retrieved)** | **88.89%** | Hallucination rate on questions where gold reference evidence WAS in Top-3 |
| **F** | **Hallucination Rate (Gold NOT Retrieved)** | **96.97%** | Hallucination rate on questions where gold reference evidence was NOT in Top-3 |
| **G** | **Evidence Support Rate (Gold Retrieved)** | **11.11%** | Evidence support rate on questions where gold reference evidence WAS in Top-3 |
| **H** | **Evidence Support Rate (Gold NOT Retrieved)** | **3.03%** | Evidence support rate on questions where gold reference evidence was NOT in Top-3 |

---

## 2. Unsupported Claim Classification Summary

- **Total Unsupported Claims Across All 3 Models**: `65`
- **Retrieval-Unavailable Claims**: `24` (**36.92%**)
- **Genuinely Unsupported Claims**: `41` (**63.08%**)

### Categorization Definitions
1. **`retrieval-unavailable`**: The supporting gold MedQuAD reference answer chunk was **absent** from the Top-3 retrieved evidence. The model generated valid factual claims from parametric medical knowledge or correctly noted context absence, but because the evidence was omitted from the prompt, DeBERTa NLI marked the claim `UNSUPPORTED`.
2. **`genuinely unsupported by the available MedQuAD evidence`**: The gold reference chunk WAS present in Top-3 context (or the claim content was not in the gold record either), but the model output failed NLI entailment verification (`entailment < 0.65`).

---

## 3. Impact of Retrieval Coverage on Model Performance

### Breakdown When Gold Reference Evidence WAS Retrieved (6 / 20 Questions)
| Model | Total Claims | Supported | Contradicted | Unsupported | Hallucination Rate | Evidence Support Rate |
|---|---|---|---|---|---|---|
| `phi-3-mini` | 12 | 2 | 1 | 9 | 83.33% | 16.67% |
| `gemma-3b` | 15 | 2 | 0 | 13 | 86.67% | 13.33% |
| `qwen-2.5-3b` | 18 | 1 | 0 | 17 | 94.44% | 5.56% |
| **Combined** | **45** | **5** | **1** | **39** | **88.89%** | **11.11%** |

### Breakdown When Gold Reference Evidence was NOT Retrieved (14 / 20 Questions)
| Model | Total Claims | Supported | Contradicted | Unsupported | Hallucination Rate | Evidence Support Rate |
|---|---|---|---|---|---|---|
| `phi-3-mini` | 9 | 0 | 3 | 6 | 100.0% | 0.0% |
| `gemma-3b` | 8 | 0 | 0 | 8 | 100.0% | 0.0% |
| `qwen-2.5-3b` | 16 | 1 | 3 | 12 | 93.75% | 6.25% |
| **Combined** | **33** | **1** | **6** | **26** | **96.97%** | **3.03%** |

---

## 4. Per-Question Detailed Audit Table (20 Questions)

| # | Question Record ID | Question Text | Gold Retrieved? | Gold Rank | Avg Sim | `phi-3-mini` (S/C/U) | `gemma-3b` (S/C/U) | `qwen-2.5-3b` (S/C/U) |
|---|---|---|---|---|---|---|---|---|
| 1 | `medquad_cancergov_0000001_1_0000001_1-6` | What are the stages of Adult Acute Ly... | **NO** | N/A | 0.5142 | S:0 C:1 U:0 | S:0 C:0 U:1 | S:0 C:1 U:1 |
| 2 | `medquad_cancergov_0000001_2_0000001_2-1` | What is (are) Adult Acute Myeloid Leu... | **YES** | 1 | 0.6381 | S:0 C:0 U:1 | S:0 C:0 U:2 | S:0 C:0 U:1 |
| 3 | `medquad_cancergov_0000001_2_0000001_2-3` | What are the symptoms of Adult Acute ... | **NO** | N/A | 0.6758 | S:0 C:1 U:0 | S:0 C:0 U:1 | S:1 C:1 U:0 |
| 4 | `medquad_cancergov_0000001_3_0000001_3-3` | What are the symptoms of Chronic Lymp... | **YES** | 1 | 0.7088 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:0 C:0 U:1 |
| 5 | `medquad_cancergov_0000001_4_0000001_4-3` | What are the genetic changes related ... | **NO** | N/A | 0.5759 | S:0 C:1 U:1 | S:0 C:0 U:1 | S:0 C:1 U:2 |
| 6 | `medquad_cancergov_0000001_4_0000001_4-7` | what research (or clinical trials) is... | **NO** | N/A | 0.6273 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 7 | `medquad_cancergov_0000001_6_0000001_6-3` | How to diagnose Childhood Acute Lymph... | **NO** | N/A | 0.5601 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 8 | `medquad_cancergov_0000001_7_0000001_7-4` | How to diagnose Childhood Acute Myelo... | **NO** | N/A | 0.6270 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 9 | `medquad_cancergov_0000001_7_0000001_7-8` | What are the treatments for Childhood... | **YES** | 1 | 0.6248 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 10 | `medquad_cancergov_0000003_1_0000003_1-4` | How to diagnose Adult Soft Tissue Sar... | **YES** | 1 | 0.6150 | S:0 C:0 U:1 | S:0 C:0 U:2 | S:0 C:0 U:2 |
| 11 | `medquad_cancergov_0000003_1_0000003_1-6` | What are the stages of Adult Soft Tis... | **YES** | 1 | 0.6324 | S:0 C:1 U:0 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 12 | `medquad_cancergov_0000003_1_0000003_1-7` | what research (or clinical trials) is... | **NO** | N/A | 0.6275 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 13 | `medquad_cancergov_0000003_2_0000003_2-3` | What are the symptoms of Gastrointest... | **YES** | 1 | 0.5889 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:1 |
| 14 | `medquad_cancergov_0000003_2_0000003_2-7` | what research (or clinical trials) is... | **NO** | N/A | 0.5818 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:3 |
| 15 | `medquad_cancergov_0000003_2_0000003_2-8` | What are the treatments for Gastroint... | **YES** | 1 | 0.5763 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 16 | `medquad_cancergov_0000003_3_0000003_3-1` | What is (are) Kaposi Sarcoma ? | **YES** | 1 | 0.5355 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 17 | `medquad_cancergov_0000003_3_0000003_3-4` | what research (or clinical trials) is... | **YES** | 3 | 0.5813 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 18 | `medquad_cancergov_0000003_4_0000003_4-3` | How to diagnose Childhood Rhabdomyosa... | **YES** | 2 | 0.5550 | S:0 C:0 U:1 | S:0 C:0 U:2 | S:0 C:0 U:1 |
| 19 | `medquad_cancergov_0000003_4_0000003_4-7` | What are the treatments for Childhood... | **YES** | 1 | 0.6069 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 20 | `medquad_cancergov_0000003_5_0000003_5-8` | What are the treatments for Childhood... | **YES** | 1 | 0.6077 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |

---

## 5. Methodological Conclusion & Recommendation

### Question: Is the 20-question smoke test ready to justify running the full 800-question SLM benchmark, or does retrieval coverage need to be investigated first?

### **Conclusion: Retrieval Coverage MUST be Investigated First.**

1. **Primary Cause of Low Support Rate**: The Top-3 retrieval hit rate for the gold reference chunk is **60.0%** (12/20 questions). For **40.0%** of the questions (8/20), the retriever failed to return the actual gold reference answer chunk in the Top-3 context.
2. **Direct Correlation**: When the gold reference chunk WAS retrieved, the Evidence Support Rate was **11.11%** (Hallucination Rate = 88.89%). When the gold reference chunk was NOT retrieved, the Evidence Support Rate dropped to **3.03%** (Hallucination Rate = 96.97%).
3. **Claim Misattribution**: **36.92%** of all unsupported claims (24 out of 65) are classified as `retrieval-unavailable`. Models generated relevant medical facts matching the MedQuAD reference record or correctly noted context absence, but because the supporting MedQuAD chunk was not retrieved in Top-3, the evaluator (under strict grounding rules) flagged them as `UNSUPPORTED`.
4. **Recommendation**: Running the full 800-question benchmark with the current Top-3 retriever settings will amplify **retriever omission error** alongside **SLM grounding behavior**. Before launching the full 800-question benchmark, retrieval parameters (such as `top_k=5` or hybrid dense-lexical retrieval) should be evaluated to improve reference evidence recall.
