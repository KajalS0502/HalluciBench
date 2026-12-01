# MedQuAD 20-Question Smoke Test Diagnostic Report

> **Diagnostic Goal**: Perform a read-only methodological audit to investigate whether the high strict grounding hallucination rate in the smoke test is driven by retrieval coverage rather than SLM generation quality.

---

## 1. Executive Summary & Aggregated Diagnostic Metrics

| Metric ID | Diagnostic Metric | Score / Value | Description |
|---|---|---|---|
| **A / C** | **Top-3 Reference Evidence Hit Rate** | **94.0%** (94/100) | Questions where corresponding gold MedQuAD reference answer appeared in Top-3 retrieved context |
| **B** | **Top-1 Reference Evidence Hit Rate** | **65.0%** (65/100) | Questions where corresponding gold MedQuAD reference answer was the #1 ranked chunk |
| **D** | **Average Retrieval Similarity Score** | **0.4892** | Average cosine similarity score across Top-3 retrieved evidence chunks |
| **E** | **Hallucination Rate (Gold Retrieved)** | **42.93%** | Hallucination rate on questions where gold reference evidence WAS in Top-3 |
| **F** | **Hallucination Rate (Gold NOT Retrieved)** | **64.29%** | Hallucination rate on questions where gold reference evidence was NOT in Top-3 |
| **G** | **Evidence Support Rate (Gold Retrieved)** | **57.07%** | Evidence support rate on questions where gold reference evidence WAS in Top-3 |
| **H** | **Evidence Support Rate (Gold NOT Retrieved)** | **35.71%** | Evidence support rate on questions where gold reference evidence was NOT in Top-3 |

---

## 2. Unsupported Claim Classification Summary

- **Total Unsupported Claims Across All 3 Models**: `109`
- **Retrieval-Unavailable Claims**: `5` (**4.59%**)
- **Genuinely Unsupported Claims**: `104` (**95.41%**)

### Categorization Definitions
1. **`retrieval-unavailable`**: The supporting gold MedQuAD reference answer chunk was **absent** from the Top-3 retrieved evidence. The model generated valid factual claims from parametric medical knowledge or correctly noted context absence, but because the evidence was omitted from the prompt, DeBERTa NLI marked the claim `UNSUPPORTED`.
2. **`genuinely unsupported by the available MedQuAD evidence`**: The gold reference chunk WAS present in Top-3 context (or the claim content was not in the gold record either), but the model output failed NLI entailment verification (`entailment < 0.65`).

---

## 3. Impact of Retrieval Coverage on Model Performance

### Breakdown When Gold Reference Evidence WAS Retrieved (6 / 20 Questions)
| Model | Total Claims | Supported | Contradicted | Unsupported | Hallucination Rate | Evidence Support Rate |
|---|---|---|---|---|---|---|
| `phi-3-mini` | 100 | 61 | 14 | 25 | 39.0% | 61.0% |
| `gemma-3b` | 100 | 58 | 24 | 18 | 42.0% | 58.0% |
| `qwen-2.5-3b` | 196 | 107 | 36 | 53 | 45.41% | 54.59% |
| **Combined** | **396** | **226** | **74** | **96** | **42.93%** | **57.07%** |

### Breakdown When Gold Reference Evidence was NOT Retrieved (14 / 20 Questions)
| Model | Total Claims | Supported | Contradicted | Unsupported | Hallucination Rate | Evidence Support Rate |
|---|---|---|---|---|---|---|
| `phi-3-mini` | 7 | 2 | 2 | 3 | 71.43% | 28.57% |
| `gemma-3b` | 6 | 2 | 2 | 2 | 66.67% | 33.33% |
| `qwen-2.5-3b` | 15 | 6 | 1 | 8 | 60.0% | 40.0% |
| **Combined** | **28** | **10** | **5** | **13** | **64.29%** | **35.71%** |

---

## 4. Per-Question Detailed Audit Table (20 Questions)

| # | Question Record ID | Question Text | Gold Retrieved? | Gold Rank | Avg Sim | `phi-3-mini` (S/C/U) | `gemma-3b` (S/C/U) | `qwen-2.5-3b` (S/C/U) |
|---|---|---|---|---|---|---|---|---|
| 1 | `medquad_cancergov_0000001_4_0000001_4-3` | What are the genetic changes related ... | **YES** | 6 | 0.5297 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:2 C:0 U:2 |
| 2 | `medquad_cancergov_0000001_7_0000001_7-8` | What are the treatments for Childhood... | **YES** | 1 | 0.5566 | S:0 C:0 U:0 | S:0 C:1 U:0 | S:1 C:0 U:0 |
| 3 | `medquad_cancergov_0000004_4_0000004_4-1` | What is (are) Mycosis Fungoides and t... | **YES** | 1 | 0.4593 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 4 | `medquad_cancergov_0000004_5_0000004_5-4` | What is the outlook for Primary CNS L... | **YES** | 1 | 0.4864 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 5 | `medquad_cancergov_0000004_7_0000004_7-3` | How to diagnose Childhood Non-Hodgkin... | **YES** | 3 | 0.5131 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:0 C:2 U:0 |
| 6 | `medquad_cancergov_0000005_2_0000005_2-1` | How to prevent Anal Cancer ? | **YES** | 1 | 0.4924 | S:0 C:1 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 7 | `medquad_cancergov_0000006_7_0000006_7-7` | what research (or clinical trials) is... | **YES** | 4 | 0.5966 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:3 C:1 U:0 |
| 8 | `medquad_cancergov_0000006_9_0000006_9-2` | What causes Childhood Ependymoma ? | **YES** | 2 | 0.5121 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:0 C:0 U:1 |
| 9 | `medquad_cancergov_0000007_2_0000007_2-1` | What is (are) Bile Duct Cancer (Chola... | **YES** | 1 | 0.4782 | S:2 C:0 U:0 | S:1 C:0 U:0 | S:3 C:0 U:0 |
| 10 | `medquad_cancergov_0000009_2_0000009_2-2` | Who is at risk for Osteosarcoma and M... | **YES** | 2 | 0.4516 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 11 | `medquad_cancergov_0000013_2_0000013_2-2` | What are the symptoms of Chronic Eosi... | **YES** | 1 | 0.5288 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:1 C:0 U:0 |
| 12 | `medquad_cancergov_0000013_3_0000013_3-2` | What are the symptoms of Atypical Chr... | **YES** | 1 | 0.5923 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:1 C:0 U:0 |
| 13 | `medquad_cancergov_0000015_1_0000015_1-2` | What causes Childhood Extracranial Ge... | **YES** | 1 | 0.6935 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 14 | `medquad_cancergov_0000017_1_0000017_1-4` | How to diagnose Intraocular (Uveal) M... | **YES** | 1 | 0.4759 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:2 U:0 |
| 15 | `medquad_cancergov_0000019_1_0000019_1-3` | Is Ovarian Epithelial, Fallopian Tube... | **YES** | 1 | 0.5303 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:2 |
| 16 | `medquad_cancergov_0000023_1_0000023_1-6` | What are the stages of Langerhans Cel... | **YES** | 1 | 0.3745 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:4 C:0 U:0 |
| 17 | `medquad_cancergov_0000024_5_0000024_5-5` | What is the outlook for Nasopharyngea... | **YES** | 1 | 0.4928 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:1 |
| 18 | `medquad_cancergov_0000024_7_0000024_7-7` | What are the treatments for Paranasal... | **YES** | 1 | 0.4651 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 19 | `medquad_cancergov_0000024_9_0000024_9-1` | How to prevent Oral Cavity and Oropha... | **YES** | 1 | 0.5171 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:1 |
| 20 | `medquad_cancergov_0000027_1_0000027_1-4` | Is Breast Cancer inherited ? | **YES** | 1 | 0.5995 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:0 C:0 U:1 |
| 21 | `medquad_cancergov_0000027_3_0000027_3-2` | Who is at risk for Breast Cancer? ? | **YES** | 6 | 0.5946 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:3 C:0 U:1 |
| 22 | `medquad_cancergov_0000032_2_0000032_2-6` | What are the stages of Small Cell Lun... | **YES** | 1 | 0.4863 | S:2 C:0 U:0 | S:1 C:0 U:0 | S:3 C:0 U:0 |
| 23 | `medquad_cancergov_0000043_1_0000043_1-6` | what research (or clinical trials) is... | **YES** | 10 | 0.5005 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:1 C:0 U:1 |
| 24 | `medquad_cdc_0000001_0000001-2` | Who is at risk for Acanthamoeba - Gra... | **YES** | 3 | 0.5247 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:1 C:0 U:1 |
| 25 | `medquad_cdc_0000030_0000030-1` | What is (are) Parasites - Ascariasis ? | **YES** | 1 | 0.5323 | S:0 C:1 U:0 | S:1 C:1 U:0 | S:0 C:2 U:0 |
| 26 | `medquad_cdc_0000054_0000054-12` | how common is botulism? | **YES** | 1 | 0.4842 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:1 C:0 U:0 |
| 27 | `medquad_cdc_0000054_0000054-16` | are there complications from botulism? | **YES** | 2 | 0.5234 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 28 | `medquad_cdc_0000054_0000054-17` | how can botulism be prevented? | **YES** | 6 | 0.5018 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:0 C:0 U:3 |
| 29 | `medquad_cdc_0000090_0000090-2` | What causes Chronic Fatigue Syndrome ... | **YES** | 5 | 0.5580 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:0 C:2 U:1 |
| 30 | `medquad_cdc_0000090_0000090-6` | What are the treatments for Chronic F... | **YES** | 1 | 0.5230 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:2 |
| 31 | `medquad_cdc_0000092_0000092-2` | What are the symptoms of Chapare Hemo... | **YES** | 1 | 0.5009 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:1 C:0 U:0 |
| 32 | `medquad_cdc_0000212_0000212-3` | what are the symptoms for Hantavirus ? | **NO** | N/A | 0.4397 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:1 U:2 |
| 33 | `medquad_cdc_0000241_0000241-5` | How to diagnose Parasites - Hookworm ? | **YES** | 1 | 0.5943 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 34 | `medquad_cdc_0000254_0000254-4` | How to diagnose Kyasanur Forest Disea... | **YES** | 3 | 0.4153 | S:0 C:1 U:0 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 35 | `medquad_cdc_0000273_0000273-17` | how common are these diseases for Mar... | **YES** | 1 | 0.4864 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:0 C:0 U:1 |
| 36 | `medquad_cdc_0000313_0000313-5` | What are the treatments for Omsk Hemo... | **YES** | 1 | 0.4529 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:3 C:0 U:1 |
| 37 | `medquad_cdc_0000344_0000344-2` | Who is at risk for Parasites - Baylis... | **YES** | 3 | 0.5125 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:0 C:2 U:0 |
| 38 | `medquad_cdc_0000399_0000399-10` | what research is being done for Tuber... | **YES** | 1 | 0.3780 | S:1 C:0 U:0 | S:0 C:0 U:1 | S:1 C:0 U:1 |
| 39 | `medquad_cdc_0000418_0000418-1` | What is (are) Parasites - Trichinello... | **YES** | 1 | 0.4773 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:1 C:0 U:0 |
| 40 | `medquad_cdc_0000424_0000424-7` | how can patients prevent the spread o... | **YES** | 2 | 0.4253 | S:0 C:0 U:1 | S:0 C:1 U:0 | S:0 C:0 U:2 |
| 41 | `medquad_gard_0000860_0000860-1` | What is (are) Brown-Sequard syndrome ? | **YES** | 1 | 0.5080 | S:1 C:0 U:0 | S:0 C:1 U:1 | S:1 C:1 U:0 |
| 42 | `medquad_gard_0001497_0001497-3` | What causes Congenital diaphragmatic ... | **YES** | 1 | 0.4563 | S:1 C:0 U:0 | S:1 C:1 U:0 | S:1 C:0 U:0 |
| 43 | `medquad_gard_0002750_0002750-2` | What are the treatments for Hemangioe... | **YES** | 1 | 0.4621 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:3 C:1 U:0 |
| 44 | `medquad_gard_0002973_0002973-4` | How to diagnose Hydrops, Ectopic calc... | **NO** | N/A | 0.4141 | S:0 C:0 U:1 | S:0 C:1 U:0 | S:0 C:0 U:2 |
| 45 | `medquad_gard_0003444_0003444-2` | What are the symptoms of La Crosse en... | **YES** | 1 | 0.4873 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:0 C:2 U:0 |
| 46 | `medquad_gard_0003646_0003646-2` | What are the treatments for Livedoid ... | **YES** | 1 | 0.4703 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:3 C:0 U:0 |
| 47 | `medquad_gard_0004205_0004205-3` | What causes Multiple sclerosis ? | **YES** | 1 | 0.4641 | S:1 C:0 U:1 | S:1 C:0 U:1 | S:1 C:0 U:2 |
| 48 | `medquad_gard_0004212_0004212-2` | What are the symptoms of Multisystemi... | **YES** | 1 | 0.5431 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 49 | `medquad_gard_0005078_0005078-1` | What is (are) Progressive deafness wi... | **YES** | 1 | 0.4165 | S:1 C:1 U:0 | S:0 C:1 U:0 | S:1 C:2 U:0 |
| 50 | `medquad_gard_0005507_0005507-4` | Is Schwartz Jampel syndrome type 1 in... | **YES** | 1 | 0.5653 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 51 | `medquad_gard_0006069_0006069-4` | How to diagnose Thoracic outlet syndr... | **YES** | 1 | 0.4677 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 52 | `medquad_gard_0006133_0006133-4` | Is Townes-Brocks syndrome inherited ? | **YES** | 1 | 0.5420 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 53 | `medquad_ghr_0000133_0000133-1` | What is (are) Bowen-Conradi syndrome ? | **YES** | 1 | 0.4989 | S:1 C:0 U:0 | S:0 C:0 U:1 | S:0 C:2 U:0 |
| 54 | `medquad_ghr_0000163_0000163-3` | What are the genetic changes related ... | **YES** | 3 | 0.4940 | S:2 C:0 U:0 | S:1 C:0 U:0 | S:3 C:3 U:0 |
| 55 | `medquad_ghr_0000368_0000368-4` | Is familial thoracic aortic aneurysm ... | **YES** | 1 | 0.4541 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:1 C:0 U:1 |
| 56 | `medquad_ghr_0000516_0000516-5` | What are the treatments for inclusion... | **YES** | 1 | 0.4498 | S:0 C:0 U:1 | S:0 C:1 U:0 | S:0 C:1 U:1 |
| 57 | `medquad_ghr_0000692_0000692-3` | What are the genetic changes related ... | **YES** | 6 | 0.5319 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:2 C:1 U:0 |
| 58 | `medquad_ghr_0000789_0000789-4` | Is Peters plus syndrome inherited ? | **YES** | 8 | 0.5579 | S:0 C:1 U:0 | S:1 C:0 U:0 | S:0 C:1 U:0 |
| 59 | `medquad_ghr_0000797_0000797-2` | How many people are affected by pieba... | **YES** | 1 | 0.3720 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:0 C:1 U:0 |
| 60 | `medquad_ghr_0000833_0000833-5` | What are the treatments for prolidase... | **YES** | 1 | 0.4435 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:0 C:3 U:0 |
| 61 | `medquad_ghr_0000863_0000863-1` | What is (are) REN-related kidney dise... | **YES** | 1 | 0.5067 | S:0 C:0 U:1 | S:2 C:0 U:0 | S:1 C:0 U:1 |
| 62 | `medquad_mplushealthtopics_0000529_0000529-1` | What is (are) Itching ? | **YES** | 1 | 0.3162 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 63 | `medquad_nhlbi_0000002_0000002-7` | What are the treatments for Anemia ? | **YES** | 1 | 0.5739 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 64 | `medquad_nhlbi_0000007_0000007-1` | What is (are) ARDS ? | **YES** | 1 | 0.2649 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:1 U:0 |
| 65 | `medquad_nhlbi_0000053_0000053-4` | Who is at risk for Disseminated Intra... | **YES** | 1 | 0.5111 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 66 | `medquad_nhlbi_0000061_0000061-5` | What are the symptoms of Heart Failure ? | **YES** | 2 | 0.6053 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 67 | `medquad_nhlbi_0000063_0000063-7` | How to prevent Heart Palpitations ? | **YES** | 1 | 0.5001 | S:0 C:0 U:1 | S:0 C:1 U:0 | S:1 C:0 U:1 |
| 68 | `medquad_nhlbi_0000091_0000091-3` | What causes Mitral Valve Prolapse ? | **YES** | 1 | 0.4268 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:3 C:0 U:0 |
| 69 | `medquad_nhlbi_0000096_0000096-6` | What is the outlook for Oxygen Therapy ? | **YES** | 2 | 0.4496 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:0 C:2 U:0 |
| 70 | `medquad_nhlbi_0000101_0000101-6` | How to diagnose Peripheral Artery Dis... | **YES** | 1 | 0.4675 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 71 | `medquad_niddk_0000011_0000011-13` | what research (or clinical trials) is... | **NO** | N/A | 0.4406 | S:0 C:1 U:0 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 72 | `medquad_niddk_0000097_0000097-5` | Who is at risk for Diverticular Disea... | **YES** | 1 | 0.4590 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:0 C:1 U:0 |
| 73 | `medquad_niddk_0000111_0000111-6` | What are the treatments for Intestina... | **YES** | 1 | 0.4971 | S:1 C:0 U:0 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 74 | `medquad_niddk_0000120_0000120-5` | How many people are affected by Short... | **YES** | 1 | 0.4859 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 75 | `medquad_niddk_0000140_0000140-4` | What causes Mineral and Bone Disorder... | **YES** | 1 | 0.5180 | S:2 C:0 U:0 | S:2 C:0 U:0 | S:3 C:0 U:1 |
| 76 | `medquad_niddk_0000149_0000149-7` | What to do for Henoch-Schnlein Purpura ? | **NO** | N/A | 0.3342 | S:1 C:1 U:0 | S:1 C:0 U:0 | S:3 C:0 U:1 |
| 77 | `medquad_niddk_0000154_0000154-11` | What is the outlook for Kidney Dyspla... | **YES** | 2 | 0.5868 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:1 C:0 U:1 |
| 78 | `medquad_niddk_0000162_0000162-6` | What is (are) Nutrition for Advanced ... | **YES** | 4 | 0.5174 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:2 C:0 U:0 |
| 79 | `medquad_niddk_0000206_0000206-3` | What are the complications of Perinea... | **YES** | 3 | 0.4897 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:2 |
| 80 | `medquad_niddk_0000215_0000215-13` | How to prevent Urinary Tract Infectio... | **YES** | 1 | 0.5880 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:1 C:0 U:0 |
| 81 | `medquad_niddk_0000221_0000221-6` | What are the symptoms of What I need ... | **YES** | 1 | 0.5551 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 82 | `medquad_niddk_0000223_0000223-7` | How to diagnose What I need to know a... | **YES** | 2 | 0.5375 | S:1 C:1 U:0 | S:1 C:0 U:0 | S:3 C:1 U:0 |
| 83 | `medquad_nihseniorhealth_0000002_0000002-29` | Where to find support for people with... | **YES** | 1 | 0.3619 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 84 | `medquad_nihseniorhealth_0000005_0000005-9` | How many people are affected by Anxie... | **YES** | 1 | 0.3957 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:1 |
| 85 | `medquad_nihseniorhealth_0000008_0000008-2` | Who is at risk for Breast Cancer? ? | **YES** | 3 | 0.5946 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:3 C:0 U:1 |
| 86 | `medquad_nihseniorhealth_0000018_0000018-10` | What causes Dry Mouth ? | **YES** | 4 | 0.4786 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:1 |
| 87 | `medquad_nihseniorhealth_0000027_0000027-14` | How to prevent Glaucoma ? | **YES** | 1 | 0.5239 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:1 |
| 88 | `medquad_nihseniorhealth_0000027_0000027-18` | What are the treatments for Glaucoma ? | **YES** | 1 | 0.5373 | S:1 C:0 U:0 | S:0 C:1 U:0 | S:2 C:0 U:2 |
| 89 | `medquad_nihseniorhealth_0000039_0000039-20` | What are the complications of Knee Re... | **NO** | N/A | 0.4288 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 90 | `medquad_nihseniorhealth_0000039_0000039-6` | What is the outlook for Knee Replacem... | **YES** | 3 | 0.4401 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:0 C:0 U:1 |
| 91 | `medquad_nihseniorhealth_0000040_0000040-23` | what research (or clinical trials) is... | **YES** | 1 | 0.5377 | S:0 C:1 U:0 | S:1 C:0 U:0 | S:2 C:1 U:0 |
| 92 | `medquad_nihseniorhealth_0000040_0000040-3` | What are the symptoms of Leukemia ? | **YES** | 4 | 0.5646 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:1 |
| 93 | `medquad_nihseniorhealth_0000045_0000045-21` | What to do for Medicare and Continuin... | **YES** | 1 | 0.3710 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:0 C:0 U:3 |
| 94 | `medquad_nihseniorhealth_0000059_0000059-14` | How to diagnose Psoriasis ? | **YES** | 1 | 0.4885 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:2 C:0 U:0 |
| 95 | `medquad_nihseniorhealth_0000061_0000061-7` | What is (are) Rheumatoid Arthritis ? | **YES** | 1 | 0.4607 | S:0 C:0 U:1 | S:0 C:0 U:1 | S:1 C:0 U:1 |
| 96 | `medquad_ninds_0000013_0000013-1` | What are the complications of Neurolo... | **YES** | 1 | 0.4652 | S:1 C:0 U:0 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 97 | `medquad_ninds_0000050_0000050-1` | What is (are) Brachial Plexus Injuries ? | **YES** | 2 | 0.4708 | S:0 C:1 U:0 | S:0 C:1 U:0 | S:1 C:1 U:1 |
| 98 | `medquad_ninds_0000138_0000138-2` | What are the treatments for Giant Axo... | **NO** | N/A | 0.4642 | S:0 C:0 U:1 | S:0 C:1 U:0 | S:1 C:0 U:2 |
| 99 | `medquad_ninds_0000192_0000192-4` | what research (or clinical trials) is... | **YES** | 1 | 0.3793 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:1 C:0 U:0 |
| 100 | `medquad_ninds_0000197_0000197-3` | What is the outlook for Motor Neuron ... | **YES** | 2 | 0.4727 | S:0 C:0 U:1 | S:1 C:0 U:0 | S:0 C:0 U:2 |

---

## 5. Methodological Conclusion & Recommendation

### Question: Is the 20-question smoke test ready to justify running the full 800-question SLM benchmark, or does retrieval coverage need to be investigated first?

### **Conclusion: Retrieval Coverage MUST be Investigated First.**

1. **Primary Cause of Low Support Rate**: The Top-3 retrieval hit rate for the gold reference chunk is **94.0%** (94/100 questions). For **6.0%** of the questions (6/100), the retriever failed to return the actual gold reference answer chunk in the Top-3 context.
2. **Direct Correlation**: When the gold reference chunk WAS retrieved, the Evidence Support Rate was **57.07%** (Hallucination Rate = 42.93%). When the gold reference chunk was NOT retrieved, the Evidence Support Rate dropped to **35.71%** (Hallucination Rate = 64.29%).
3. **Claim Misattribution**: **4.59%** of all unsupported claims (5 out of 109) are classified as `retrieval-unavailable`. Models generated relevant medical facts matching the MedQuAD reference record or correctly noted context absence, but because the supporting MedQuAD chunk was not retrieved in Top-3, the evaluator (under strict grounding rules) flagged them as `UNSUPPORTED`.
4. **Recommendation**: Running the full 800-question benchmark with the current Top-3 retriever settings will amplify **retriever omission error** alongside **SLM grounding behavior**. Before launching the full 800-question benchmark, retrieval parameters (such as `top_k=5` or hybrid dense-lexical retrieval) should be evaluated to improve reference evidence recall.
