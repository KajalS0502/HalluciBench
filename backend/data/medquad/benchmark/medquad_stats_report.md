# MedQuAD Dataset Ingestion & Pilot Corpus Statistical Report

## Executive Summary
- **Total Discovered XML Documents**: `11274`
- **Total Discovered QA Records**: `47441`
- **Valid Answered Records**: `16407`
- **Unanswered / Empty Records**: `31034`
- **Exact Duplicate Records**: `586`
- **Unique Records**: `46855`
- **Pilot Benchmark Subset Size**: `800`
- **Retrieval Corpus Chunks Created**: `800`

---

## Full Dataset Distribution by NIH Source Collection
| NIH Source Collection | Record Count | Percentage |
| :--- | :---: | :---: |
| `ADAM` | 16856 | 35.97% |
| `MPlusDrugs` | 12846 | 27.42% |
| `GHR` | 5430 | 11.59% |
| `GARD` | 5393 | 11.51% |
| `NIDDK` | 1144 | 2.44% |
| `NINDS` | 1088 | 2.32% |
| `MPlusHealthTopics` | 981 | 2.09% |
| `MPlusHerbsSupplements` | 790 | 1.69% |
| `NIHSeniorHealth` | 769 | 1.64% |
| `CancerGov` | 729 | 1.56% |
| `NHLBI` | 559 | 1.19% |
| `CDC` | 270 | 0.58% |

---

## Full Dataset Distribution by Question Type (`qtype`)
| Question Type (`qtype`) | Record Count | Percentage |
| :--- | :---: | :---: |
| `information` | 9005 | 19.22% |
| `symptoms` | 4334 | 9.25% |
| `treatment` | 3899 | 8.32% |
| `causes` | 2416 | 5.16% |
| `outlook` | 2128 | 4.54% |
| `exams and tests` | 2053 | 4.38% |
| `when to contact a medical professional` | 1738 | 3.71% |
| `inheritance` | 1446 | 3.09% |
| `precautions` | 1377 | 2.94% |
| `side effects` | 1301 | 2.78% |
| `other information` | 1280 | 2.73% |
| `indication` | 1258 | 2.68% |
| `usage` | 1244 | 2.65% |
| `brand names` | 1238 | 2.64% |
| `prevention` | 1237 | 2.64% |
| `emergency or overdose` | 1140 | 2.43% |
| `complications` | 1120 | 2.39% |
| `frequency` | 1120 | 2.39% |
| `storage and disposal` | 1117 | 2.38% |
| `forget a dose` | 1098 | 2.34% |
| `dietary` | 1092 | 2.33% |
| `genetic changes` | 1087 | 2.32% |
| `considerations` | 590 | 1.26% |
| `susceptibility` | 469 | 1.00% |
| `important warning` | 468 | 1.00% |
| `research` | 396 | 0.85% |
| `brand names of combination products` | 223 | 0.48% |
| `support groups` | 221 | 0.47% |
| `dose` | 101 | 0.22% |
| `how effective is it` | 99 | 0.21% |
| `how does it work` | 99 | 0.21% |
| `interactions with medications` | 99 | 0.21% |
| `interactions with herbs and supplements` | 99 | 0.21% |
| `interactions with foods` | 99 | 0.21% |
| `stages` | 79 | 0.17% |
| `how can i learn more` | 25 | 0.05% |
| `severe reaction` | 24 | 0.05% |
| `contraindication` | 20 | 0.04% |
| `why get vaccinated` | 16 | 0.03% |

---

## Pilot Subset Stratified Distribution (800 Records)

### Pilot Records by NIH Source Collection
| NIH Source Collection | Pilot Record Count |
| :--- | :---: |
| `CancerGov` | 137 |
| `NIDDK` | 137 |
| `NIHSeniorHealth` | 124 |
| `NHLBI` | 96 |
| `CDC` | 84 |
| `GARD` | 84 |
| `GHR` | 70 |
| `NINDS` | 54 |
| `MPlusHealthTopics` | 14 |

### Pilot Records by Question Type (`qtype`)
| Question Type (`qtype`) | Pilot Record Count |
| :--- | :---: |
| `information` | 122 |
| `treatment` | 107 |
| `symptoms` | 81 |
| `exams and tests` | 80 |
| `susceptibility` | 66 |
| `prevention` | 64 |
| `causes` | 62 |
| `research` | 42 |
| `frequency` | 40 |
| `outlook` | 35 |
| `inheritance` | 33 |
| `complications` | 21 |
| `considerations` | 17 |
| `genetic changes` | 15 |
| `stages` | 14 |
| `support groups` | 1 |
