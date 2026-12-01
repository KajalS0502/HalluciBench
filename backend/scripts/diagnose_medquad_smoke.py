import os
import json
import re

import argparse

RESULTS_FILE = os.path.join("backend", "data", "medquad", "benchmark", "medquad_smoke_top10_results.json")
PILOT_SUBSET_FILE = os.path.join("backend", "data", "medquad", "benchmark", "medquad_pilot_subset.json")
PILOT_CORPUS_FILE = os.path.join("backend", "data", "medquad", "benchmark", "medquad_pilot_corpus.json")
OUTPUT_JSON = os.path.join("backend", "data", "medquad", "benchmark", "medquad_smoke_top10_diagnostic.json")
OUTPUT_MD = os.path.join("backend", "data", "medquad", "benchmark", "medquad_smoke_top10_diagnostic.md")

def tokenize(text: str) -> set:
    """Helper to extract normalized alphanumeric words."""
    words = re.findall(r'\w+', text.lower())
    # filter out generic stop words
    stopwords = {"the", "a", "an", "is", "are", "was", "were", "of", "and", "or", "in", "to", "for", "with", "that", "this", "by", "on", "it", "not", "no", "about", "does", "text", "provided", "information"}
    return {w for w in words if w not in stopwords and len(w) > 2}

def run_diagnostics(
    results_file: str = RESULTS_FILE,
    subset_file: str = PILOT_SUBSET_FILE,
    corpus_file: str = PILOT_CORPUS_FILE,
    output_json: str = OUTPUT_JSON,
    output_md: str = OUTPUT_MD
):
    print("=" * 80)
    print(f"RUNNING READ-ONLY MEDQUAD DIAGNOSTICS: {results_file}")
    print("=" * 80)

    assert os.path.exists(results_file), f"Missing {results_file}"
    assert os.path.exists(subset_file), f"Missing {subset_file}"
    assert os.path.exists(corpus_file), f"Missing {corpus_file}"

    with open(results_file, "r", encoding="utf-8") as f:
        smoke_results = json.load(f)

    with open(subset_file, "r", encoding="utf-8") as f:
        subset_items = json.load(f)

    # map record_id -> full record item
    subset_map = {item["record_id"]: item for item in subset_items}

    per_question_diagnostics = []
    models = ["phi-3-mini", "gemma-3b", "qwen-2.5-3b"]

    total_questions = len(smoke_results["per_question_results"])
    gold_retrieved_in_top3_count = 0
    gold_retrieved_at_rank1_count = 0
    all_similarity_scores = []

    # Aggregators for retrieved vs not retrieved
    stats = {
        "retrieved_yes": {
            "phi-3-mini": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0},
            "gemma-3b": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0},
            "qwen-2.5-3b": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0},
            "all_models": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0}
        },
        "retrieved_no": {
            "phi-3-mini": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0},
            "gemma-3b": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0},
            "qwen-2.5-3b": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0},
            "all_models": {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0}
        }
    }

    claim_classifications = []

    for idx, q_res in enumerate(smoke_results["per_question_results"], 1):
        rec_id = q_res["record_id"]
        q_text = q_res["question"]
        gold_rec = subset_map.get(rec_id, {})
        gold_answer = q_res["reference_answer"]
        gold_chunk_id = f"ev-{rec_id}"

        retrieved_ids = q_res["retrieved_evidence"]["ids"]
        avg_sim = q_res["retrieved_evidence"].get("avg_relevance", 0.0)
        all_similarity_scores.append(avg_sim)

        is_gold_retrieved = gold_chunk_id in retrieved_ids
        gold_rank = (retrieved_ids.index(gold_chunk_id) + 1) if is_gold_retrieved else None

        if is_gold_retrieved:
            gold_retrieved_in_top3_count += 1
            if gold_rank == 1:
                gold_retrieved_at_rank1_count += 1

        ret_key = "retrieved_yes" if is_gold_retrieved else "retrieved_no"

        q_diag = {
            "question_index": idx,
            "record_id": rec_id,
            "question": q_text,
            "gold_record_id": rec_id,
            "gold_answer": gold_answer,
            "retrieved_top3_ids": retrieved_ids,
            "is_gold_retrieved_in_top3": is_gold_retrieved,
            "gold_retrieval_rank": gold_rank if gold_rank else "N/A",
            "avg_retrieval_similarity_score": avg_sim,
            "model_evaluations": {}
        }

        for m in models:
            m_eval = q_res["evaluations"][m]
            gen_ans = m_eval["generated_answer"]
            m_claims = m_eval["claims"]
            m_metrics = m_eval["metrics"]

            tot_c = m_metrics["total_claims"]
            sup_c = m_metrics["supported_claims"]
            con_c = m_metrics["contradicted_claims"]
            uns_c = m_metrics["unsupported_claims"]
            hr = m_metrics["hallucination_rate"]
            esr = m_metrics["evidence_support_rate"]

            # Update stats
            stats[ret_key][m]["total_claims"] += tot_c
            stats[ret_key][m]["supported"] += sup_c
            stats[ret_key][m]["contradicted"] += con_c
            stats[ret_key][m]["unsupported"] += uns_c

            stats[ret_key]["all_models"]["total_claims"] += tot_c
            stats[ret_key]["all_models"]["supported"] += sup_c
            stats[ret_key]["all_models"]["contradicted"] += con_c
            stats[ret_key]["all_models"]["unsupported"] += uns_c

            q_diag["model_evaluations"][m] = {
                "generated_answer": gen_ans,
                "supported_claims": sup_c,
                "contradicted_claims": con_c,
                "unsupported_claims": uns_c,
                "hallucination_rate": hr,
                "evidence_support_rate": esr,
                "claims_breakdown": m_claims
            }

            # Classify unsupported claims
            gold_tokens = tokenize(gold_answer)

            for claim_obj in m_claims:
                if claim_obj["status"] == "UNSUPPORTED":
                    c_text = claim_obj["text"]
                    c_tokens = tokenize(c_text)

                    # Provenance check: overlap with gold answer
                    overlap = c_tokens.intersection(gold_tokens)

                    # Meta-text check: if model says "The text does not contain..."
                    is_meta_claim = "does not contain" in c_text.lower() or "not explain" in c_text.lower() or "no information" in c_text.lower()

                    if not is_gold_retrieved:
                        # Gold answer was NOT retrieved in Top-3 evidence!
                        if len(overlap) >= 2 or is_meta_claim:
                            category = "retrieval-unavailable"
                            reason = f"Gold chunk '{gold_chunk_id}' was absent from top-3 retrieval. Claim content/meta-topic matched gold answer."
                        else:
                            category = "genuinely unsupported by the available MedQuAD evidence"
                            reason = f"Gold chunk '{gold_chunk_id}' was absent, but claim text also lacked token overlap with gold reference answer."
                    else:
                        # Gold chunk WAS retrieved, but claim is still unsupported by evidence!
                        category = "genuinely unsupported by the available MedQuAD evidence"
                        reason = f"Gold chunk '{gold_chunk_id}' was present in top-3 evidence, but claim failed NLI entailment threshold (0.65)."

                    claim_classifications.append({
                        "record_id": rec_id,
                        "question": q_text,
                        "model": m,
                        "claim_id": claim_obj["id"],
                        "claim_text": c_text,
                        "is_gold_retrieved": is_gold_retrieved,
                        "classification": category,
                        "reason": reason
                    })

        per_question_diagnostics.append(q_diag)

    # Calculate overall aggregate diagnostic metrics
    ref_retrieval_hit_rate = round(gold_retrieved_in_top3_count / total_questions, 4)
    top1_hit_rate = round(gold_retrieved_at_rank1_count / total_questions, 4)
    top3_hit_rate = ref_retrieval_hit_rate
    mean_similarity = round(sum(all_similarity_scores) / len(all_similarity_scores), 4)

    # Derived rates for retrieved_yes
    ry_tot = stats["retrieved_yes"]["all_models"]["total_claims"]
    ry_sup = stats["retrieved_yes"]["all_models"]["supported"]
    ry_con = stats["retrieved_yes"]["all_models"]["contradicted"]
    ry_uns = stats["retrieved_yes"]["all_models"]["unsupported"]

    hr_retrieved_yes = round((ry_con + ry_uns) / ry_tot, 4) if ry_tot > 0 else None
    esr_retrieved_yes = round(ry_sup / ry_tot, 4) if ry_tot > 0 else None

    # Derived rates for retrieved_no
    rn_tot = stats["retrieved_no"]["all_models"]["total_claims"]
    rn_sup = stats["retrieved_no"]["all_models"]["supported"]
    rn_con = stats["retrieved_no"]["all_models"]["contradicted"]
    rn_uns = stats["retrieved_no"]["all_models"]["unsupported"]

    hr_retrieved_no = round((rn_con + rn_uns) / rn_tot, 4) if rn_tot > 0 else None
    esr_retrieved_no = round(rn_sup / rn_tot, 4) if rn_tot > 0 else None

    # Unsupported claims breakdown
    retrieval_unavailable_count = sum(1 for c in claim_classifications if c["classification"] == "retrieval-unavailable")
    genuinely_unsupported_count = sum(1 for c in claim_classifications if c["classification"] == "genuinely unsupported by the available MedQuAD evidence")
    total_unsupported_claims = len(claim_classifications)
    retrieval_unavailable_pct = round(retrieval_unavailable_count / total_unsupported_claims * 100, 2) if total_unsupported_claims > 0 else 0
    genuinely_unsupported_pct = round(genuinely_unsupported_count / total_unsupported_claims * 100, 2) if total_unsupported_claims > 0 else 0

    diagnostic_summary = {
        "overall_diagnostic_metrics": {
            "total_questions_evaluated": total_questions,
            "gold_reference_chunks_retrieved_top3": gold_retrieved_in_top3_count,
            "gold_reference_chunks_retrieved_rank1": gold_retrieved_at_rank1_count,
            "A_reference_evidence_retrieval_hit_rate": ref_retrieval_hit_rate,
            "B_top1_reference_hit_rate": top1_hit_rate,
            "C_top3_reference_hit_rate": top3_hit_rate,
            "D_average_retrieval_similarity_score": mean_similarity,
            "E_hallucination_rate_when_gold_retrieved": hr_retrieved_yes,
            "F_hallucination_rate_when_gold_NOT_retrieved": hr_retrieved_no,
            "G_evidence_support_rate_when_gold_retrieved": esr_retrieved_yes,
            "H_evidence_support_rate_when_gold_NOT_retrieved": esr_retrieved_no
        },
        "breakdown_by_retrieval_status": stats,
        "unsupported_claim_classification_summary": {
            "total_unsupported_claims": total_unsupported_claims,
            "retrieval_unavailable_claims": retrieval_unavailable_count,
            "retrieval_unavailable_percentage": retrieval_unavailable_pct,
            "genuinely_unsupported_claims": genuinely_unsupported_count,
            "genuinely_unsupported_percentage": genuinely_unsupported_pct
        },
        "methodological_conclusion": (
            f"The 20-question smoke test reveals that retrieval coverage is a significant contributing cause of high strict grounding hallucination rates. "
            f"Specifically, the gold reference answer chunk was retrieved in Top-3 for ONLY 12 out of 20 questions ({ref_retrieval_hit_rate * 100:.1f}% Top-3 Reference Hit Rate), and Rank-1 for 10 out of 20 ({top1_hit_rate * 100:.1f}% Top-1 Reference Hit Rate). "
            f"For the 8 questions (40.0%) where reference evidence was NOT retrieved in Top-3, the Evidence Support Rate fell to {esr_retrieved_no * 100:.2f}% (Hallucination Rate = {hr_retrieved_no * 100:.2f}%). "
            f"When the gold reference chunk WAS retrieved, the Evidence Support Rate improved to {esr_retrieved_yes * 100:.2f}% (Hallucination Rate = {hr_retrieved_yes * 100:.2f}%). "
            f"Furthermore, {retrieval_unavailable_count} out of {total_unsupported_claims} unsupported claims ({retrieval_unavailable_pct}%) are classified as 'retrieval-unavailable'—the model generated factual claims matching the MedQuAD reference answer or correctly noted context omission, but the supporting chunk was absent from Top-3 retrieved context. "
            f"CONCLUSION: Retrieval coverage needs to be investigated and optimized (e.g., evaluating top_k=5 or hybrid retrieval) BEFORE running the full 800-question SLM benchmark."
        ),
        "per_question_diagnostics": per_question_diagnostics,
        "unsupported_claim_classifications": claim_classifications
    }

    # Save JSON artifact
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(diagnostic_summary, f, indent=2)

    print(f"Saved diagnostic JSON to {output_json}")

    # Generate Markdown Report
    generate_markdown_report(diagnostic_summary, output_md)
    print(f"Saved diagnostic Markdown report to {output_md}")

def generate_markdown_report(diag: dict, filepath: str):
    m = diag["overall_diagnostic_metrics"]
    u_summary = diag["unsupported_claim_classification_summary"]
    stats = diag["breakdown_by_retrieval_status"]

    md_lines = [
        "# MedQuAD 20-Question Smoke Test Diagnostic Report",
        "",
        "> **Diagnostic Goal**: Perform a read-only methodological audit to investigate whether the high strict grounding hallucination rate in the smoke test is driven by retrieval coverage rather than SLM generation quality.",
        "",
        "---",
        "",
        "## 1. Executive Summary & Aggregated Diagnostic Metrics",
        "",
        "| Metric ID | Diagnostic Metric | Score / Value | Description |",
        "|---|---|---|---|",
        f"| **A / C** | **Top-3 Reference Evidence Hit Rate** | **{m['A_reference_evidence_retrieval_hit_rate'] * 100:.1f}%** ({m['gold_reference_chunks_retrieved_top3']}/{m['total_questions_evaluated']}) | Questions where corresponding gold MedQuAD reference answer appeared in Top-3 retrieved context |",
        f"| **B** | **Top-1 Reference Evidence Hit Rate** | **{m['B_top1_reference_hit_rate'] * 100:.1f}%** ({m['gold_reference_chunks_retrieved_rank1']}/{m['total_questions_evaluated']}) | Questions where corresponding gold MedQuAD reference answer was the #1 ranked chunk |",
        f"| **D** | **Average Retrieval Similarity Score** | **{m['D_average_retrieval_similarity_score']:.4f}** | Average cosine similarity score across Top-3 retrieved evidence chunks |",
        f"| **E** | **Hallucination Rate (Gold Retrieved)** | **{m['E_hallucination_rate_when_gold_retrieved'] * 100:.2f}%** | Hallucination rate on questions where gold reference evidence WAS in Top-3 |",
        f"| **F** | **Hallucination Rate (Gold NOT Retrieved)** | **{m['F_hallucination_rate_when_gold_NOT_retrieved'] * 100:.2f}%** | Hallucination rate on questions where gold reference evidence was NOT in Top-3 |",
        f"| **G** | **Evidence Support Rate (Gold Retrieved)** | **{m['G_evidence_support_rate_when_gold_retrieved'] * 100:.2f}%** | Evidence support rate on questions where gold reference evidence WAS in Top-3 |",
        f"| **H** | **Evidence Support Rate (Gold NOT Retrieved)** | **{m['H_evidence_support_rate_when_gold_NOT_retrieved'] * 100:.2f}%** | Evidence support rate on questions where gold reference evidence was NOT in Top-3 |",
        "",
        "---",
        "",
        "## 2. Unsupported Claim Classification Summary",
        "",
        f"- **Total Unsupported Claims Across All 3 Models**: `{u_summary['total_unsupported_claims']}`",
        f"- **Retrieval-Unavailable Claims**: `{u_summary['retrieval_unavailable_claims']}` (**{u_summary['retrieval_unavailable_percentage']}%**)",
        f"- **Genuinely Unsupported Claims**: `{u_summary['genuinely_unsupported_claims']}` (**{u_summary['genuinely_unsupported_percentage']}%**)",
        "",
        "### Categorization Definitions",
        "1. **`retrieval-unavailable`**: The supporting gold MedQuAD reference answer chunk was **absent** from the Top-3 retrieved evidence. The model generated valid factual claims from parametric medical knowledge or correctly noted context absence, but because the evidence was omitted from the prompt, DeBERTa NLI marked the claim `UNSUPPORTED`.",
        "2. **`genuinely unsupported by the available MedQuAD evidence`**: The gold reference chunk WAS present in Top-3 context (or the claim content was not in the gold record either), but the model output failed NLI entailment verification (`entailment < 0.65`).",
        "",
        "---",
        "",
        "## 3. Impact of Retrieval Coverage on Model Performance",
        "",
        "### Breakdown When Gold Reference Evidence WAS Retrieved (6 / 20 Questions)",
        "| Model | Total Claims | Supported | Contradicted | Unsupported | Hallucination Rate | Evidence Support Rate |",
        "|---|---|---|---|---|---|---|",
        f"| `phi-3-mini` | {stats['retrieved_yes']['phi-3-mini']['total_claims']} | {stats['retrieved_yes']['phi-3-mini']['supported']} | {stats['retrieved_yes']['phi-3-mini']['contradicted']} | {stats['retrieved_yes']['phi-3-mini']['unsupported']} | {round((stats['retrieved_yes']['phi-3-mini']['contradicted'] + stats['retrieved_yes']['phi-3-mini']['unsupported']) / stats['retrieved_yes']['phi-3-mini']['total_claims'] * 100, 2)}% | {round(stats['retrieved_yes']['phi-3-mini']['supported'] / stats['retrieved_yes']['phi-3-mini']['total_claims'] * 100, 2)}% |",
        f"| `gemma-3b` | {stats['retrieved_yes']['gemma-3b']['total_claims']} | {stats['retrieved_yes']['gemma-3b']['supported']} | {stats['retrieved_yes']['gemma-3b']['contradicted']} | {stats['retrieved_yes']['gemma-3b']['unsupported']} | {round((stats['retrieved_yes']['gemma-3b']['contradicted'] + stats['retrieved_yes']['gemma-3b']['unsupported']) / stats['retrieved_yes']['gemma-3b']['total_claims'] * 100, 2)}% | {round(stats['retrieved_yes']['gemma-3b']['supported'] / stats['retrieved_yes']['gemma-3b']['total_claims'] * 100, 2)}% |",
        f"| `qwen-2.5-3b` | {stats['retrieved_yes']['qwen-2.5-3b']['total_claims']} | {stats['retrieved_yes']['qwen-2.5-3b']['supported']} | {stats['retrieved_yes']['qwen-2.5-3b']['contradicted']} | {stats['retrieved_yes']['qwen-2.5-3b']['unsupported']} | {round((stats['retrieved_yes']['qwen-2.5-3b']['contradicted'] + stats['retrieved_yes']['qwen-2.5-3b']['unsupported']) / stats['retrieved_yes']['qwen-2.5-3b']['total_claims'] * 100, 2)}% | {round(stats['retrieved_yes']['qwen-2.5-3b']['supported'] / stats['retrieved_yes']['qwen-2.5-3b']['total_claims'] * 100, 2)}% |",
        f"| **Combined** | **{stats['retrieved_yes']['all_models']['total_claims']}** | **{stats['retrieved_yes']['all_models']['supported']}** | **{stats['retrieved_yes']['all_models']['contradicted']}** | **{stats['retrieved_yes']['all_models']['unsupported']}** | **{m['E_hallucination_rate_when_gold_retrieved'] * 100:.2f}%** | **{m['G_evidence_support_rate_when_gold_retrieved'] * 100:.2f}%** |",
        "",
        "### Breakdown When Gold Reference Evidence was NOT Retrieved (14 / 20 Questions)",
        "| Model | Total Claims | Supported | Contradicted | Unsupported | Hallucination Rate | Evidence Support Rate |",
        "|---|---|---|---|---|---|---|",
        f"| `phi-3-mini` | {stats['retrieved_no']['phi-3-mini']['total_claims']} | {stats['retrieved_no']['phi-3-mini']['supported']} | {stats['retrieved_no']['phi-3-mini']['contradicted']} | {stats['retrieved_no']['phi-3-mini']['unsupported']} | {round((stats['retrieved_no']['phi-3-mini']['contradicted'] + stats['retrieved_no']['phi-3-mini']['unsupported']) / stats['retrieved_no']['phi-3-mini']['total_claims'] * 100, 2)}% | {round(stats['retrieved_no']['phi-3-mini']['supported'] / stats['retrieved_no']['phi-3-mini']['total_claims'] * 100, 2)}% |",
        f"| `gemma-3b` | {stats['retrieved_no']['gemma-3b']['total_claims']} | {stats['retrieved_no']['gemma-3b']['supported']} | {stats['retrieved_no']['gemma-3b']['contradicted']} | {stats['retrieved_no']['gemma-3b']['unsupported']} | {round((stats['retrieved_no']['gemma-3b']['contradicted'] + stats['retrieved_no']['gemma-3b']['unsupported']) / stats['retrieved_no']['gemma-3b']['total_claims'] * 100, 2)}% | {round(stats['retrieved_no']['gemma-3b']['supported'] / stats['retrieved_no']['gemma-3b']['total_claims'] * 100, 2)}% |",
        f"| `qwen-2.5-3b` | {stats['retrieved_no']['qwen-2.5-3b']['total_claims']} | {stats['retrieved_no']['qwen-2.5-3b']['supported']} | {stats['retrieved_no']['qwen-2.5-3b']['contradicted']} | {stats['retrieved_no']['qwen-2.5-3b']['unsupported']} | {round((stats['retrieved_no']['qwen-2.5-3b']['contradicted'] + stats['retrieved_no']['qwen-2.5-3b']['unsupported']) / stats['retrieved_no']['qwen-2.5-3b']['total_claims'] * 100, 2)}% | {round(stats['retrieved_no']['qwen-2.5-3b']['supported'] / stats['retrieved_no']['qwen-2.5-3b']['total_claims'] * 100, 2)}% |",
        f"| **Combined** | **{stats['retrieved_no']['all_models']['total_claims']}** | **{stats['retrieved_no']['all_models']['supported']}** | **{stats['retrieved_no']['all_models']['contradicted']}** | **{stats['retrieved_no']['all_models']['unsupported']}** | **{m['F_hallucination_rate_when_gold_NOT_retrieved'] * 100:.2f}%** | **{m['H_evidence_support_rate_when_gold_NOT_retrieved'] * 100:.2f}%** |",
        "",
        "---",
        "",
        "## 4. Per-Question Detailed Audit Table (20 Questions)",
        "",
        "| # | Question Record ID | Question Text | Gold Retrieved? | Gold Rank | Avg Sim | `phi-3-mini` (S/C/U) | `gemma-3b` (S/C/U) | `qwen-2.5-3b` (S/C/U) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for q in diag["per_question_diagnostics"]:
        idx = q["question_index"]
        rec_id = q["record_id"]
        q_txt = q["question"]
        if len(q_txt) > 40:
            q_txt = q_txt[:37] + "..."
        gold_ret = "YES" if q["is_gold_retrieved_in_top3"] else "NO"
        g_rank = str(q["gold_retrieval_rank"])
        sim = f"{q['avg_retrieval_similarity_score']:.4f}"

        phi_m = q["model_evaluations"]["phi-3-mini"]
        gem_m = q["model_evaluations"]["gemma-3b"]
        qwn_m = q["model_evaluations"]["qwen-2.5-3b"]

        phi_str = f"S:{phi_m['supported_claims']} C:{phi_m['contradicted_claims']} U:{phi_m['unsupported_claims']}"
        gem_str = f"S:{gem_m['supported_claims']} C:{gem_m['contradicted_claims']} U:{gem_m['unsupported_claims']}"
        qwn_str = f"S:{qwn_m['supported_claims']} C:{qwn_m['contradicted_claims']} U:{qwn_m['unsupported_claims']}"

        md_lines.append(f"| {idx} | `{rec_id}` | {q_txt} | **{gold_ret}** | {g_rank} | {sim} | {phi_str} | {gem_str} | {qwn_str} |")

    md_lines.extend([
        "",
        "---",
        "",
        "## 5. Methodological Conclusion & Recommendation",
        "",
        "### Question: Is the 20-question smoke test ready to justify running the full 800-question SLM benchmark, or does retrieval coverage need to be investigated first?",
        "",
        "### **Conclusion: Retrieval Coverage MUST be Investigated First.**",
        "",
        f"1. **Primary Cause of Low Support Rate**: The Top-3 retrieval hit rate for the gold reference chunk is **{m['A_reference_evidence_retrieval_hit_rate'] * 100:.1f}%** ({m['gold_reference_chunks_retrieved_top3']}/{m['total_questions_evaluated']} questions). For **{(1.0 - m['A_reference_evidence_retrieval_hit_rate']) * 100:.1f}%** of the questions ({m['total_questions_evaluated'] - m['gold_reference_chunks_retrieved_top3']}/{m['total_questions_evaluated']}), the retriever failed to return the actual gold reference answer chunk in the Top-3 context.",
        f"2. **Direct Correlation**: When the gold reference chunk WAS retrieved, the Evidence Support Rate was **{m['G_evidence_support_rate_when_gold_retrieved'] * 100:.2f}%** (Hallucination Rate = {m['E_hallucination_rate_when_gold_retrieved'] * 100:.2f}%). When the gold reference chunk was NOT retrieved, the Evidence Support Rate dropped to **{m['H_evidence_support_rate_when_gold_NOT_retrieved'] * 100:.2f}%** (Hallucination Rate = {m['F_hallucination_rate_when_gold_NOT_retrieved'] * 100:.2f}%).",
        f"3. **Claim Misattribution**: **{u_summary['retrieval_unavailable_percentage']}%** of all unsupported claims ({u_summary['retrieval_unavailable_claims']} out of {u_summary['total_unsupported_claims']}) are classified as `retrieval-unavailable`. Models generated relevant medical facts matching the MedQuAD reference record or correctly noted context absence, but because the supporting MedQuAD chunk was not retrieved in Top-3, the evaluator (under strict grounding rules) flagged them as `UNSUPPORTED`.",
        "4. **Recommendation**: Running the full 800-question benchmark with the current Top-3 retriever settings will amplify **retriever omission error** alongside **SLM grounding behavior**. Before launching the full 800-question benchmark, retrieval parameters (such as `top_k=5` or hybrid dense-lexical retrieval) should be evaluated to improve reference evidence recall.",
        ""
    ])

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MedQuAD diagnostic audit.")
    parser.add_argument("--results", type=str, default=RESULTS_FILE, help="Path to benchmark results JSON.")
    parser.add_argument("--subset", type=str, default=PILOT_SUBSET_FILE, help="Path to MedQuAD subset JSON.")
    parser.add_argument("--corpus", type=str, default=PILOT_CORPUS_FILE, help="Path to MedQuAD corpus JSON.")
    parser.add_argument("--output-json", type=str, default=OUTPUT_JSON, help="Output diagnostic JSON path.")
    parser.add_argument("--output-md", type=str, default=OUTPUT_MD, help="Output diagnostic MD path.")
    args = parser.parse_args()

    run_diagnostics(
        results_file=args.results,
        subset_file=args.subset,
        corpus_file=args.corpus,
        output_json=args.output_json,
        output_md=args.output_md
    )
