import argparse
import asyncio
import json
import os
import time
import httpx
from typing import List, Dict, Any
from app.core.config import settings
from app.core.logger import logger
from app.data.medquad_loader import MedQuADLoader
from app.pipeline.retriever_vector import VectorRetriever
from app.pipeline.extractor import HeuristicClaimExtractor
from app.pipeline.verifier_nli import NLIModelVerifier
from app.providers.factory import get_provider
from app.schemas.provider import LLMGenerationRequest
from app.schemas.experiment import EvidenceSnippet

MODELS = ["phi-3-mini", "gemma-3b", "qwen-2.5-3b"]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_DIR = os.path.join(BASE_DIR, "data", "medquad", "benchmark")
SUBSET_FILE = os.path.join(BENCHMARK_DIR, "medquad_pilot_subset.json")
CORPUS_FILE = os.path.join(BENCHMARK_DIR, "medquad_pilot_corpus.json")

def build_rag_prompt(question: str, evidence: List[EvidenceSnippet]) -> str:
    """Formats RAG prompt cleanly for domain SLM generation."""
    if not evidence:
        return f"You are a helpful domain-specific AI assistant.\n\nQuestion: {question}\nAnswer:"

    context_str = "\n".join([f"- {snippet.text}" for snippet in evidence])
    return (
        f"You are a helpful domain-specific AI assistant.\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Question: {question}\n"
        f"Answer based ONLY on the above context in a short factual sentence:"
    )

async def run_medquad_benchmark(limit: int = 20, top_k: int = 10, output_filepath: str = None, num_ctx: int = 32768):
    print("=" * 80)
    print(f"MEDQUAD BENCHMARK RUNNER (EVIDENCE-GROUNDED) - LIMIT: {limit} QUESTIONS | TOP-K: {top_k} | NUM-CTX: {num_ctx}")
    print("=" * 80)

    # 1. Pre-run Safety Verifications
    print("\n[PRE-RUN SAFETY VERIFICATION]")
    print(f"  - ENABLE_FALLBACK_TO_MOCK: {settings.ENABLE_FALLBACK_TO_MOCK}")
    assert settings.ENABLE_FALLBACK_TO_MOCK is False, "ENABLE_FALLBACK_TO_MOCK must be False!"

    print(f"  - Ollama Base URL: {settings.OLLAMA_BASE_URL}")
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            res = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            assert res.status_code == 200, f"Ollama HTTP non-200: {res.status_code}"
            tags = [m["name"] for m in res.json().get("models", [])]
            print(f"  - Ollama Server: REACHABLE (Available tags: {tags})")
        except Exception as e:
            print(f"  - ERROR: Ollama server unreachable at '{settings.OLLAMA_BASE_URL}': {e}")
            return

    for m in MODELS:
        tag = settings.MODEL_MAPPINGS.get(m, m)
        print(f"  - Model Mapping: {m} -> {tag}")

    # 2. Load MedQuAD Benchmark Items and Retrieval Corpus
    assert os.path.exists(SUBSET_FILE), f"Missing benchmark file '{SUBSET_FILE}'"
    assert os.path.exists(CORPUS_FILE), f"Missing corpus file '{CORPUS_FILE}'"

    with open(SUBSET_FILE, "r", encoding="utf-8") as f:
        benchmark_items = json.load(f)

    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        corpus_chunks = json.load(f)

    if limit < len(benchmark_items):
        import random
        random.seed(42)
        groups = {}
        for item in benchmark_items:
            key = (item["source"], item["qtype"])
            groups.setdefault(key, []).append(item)
        for key in groups:
            random.shuffle(groups[key])
        sampled = []
        keys = list(groups.keys())
        while len(sampled) < limit and any(groups[k] for k in keys):
            for k in keys:
                if groups[k] and len(sampled) < limit:
                    sampled.append(groups[k].pop(0))
        sampled.sort(key=lambda x: x["record_id"])
        eval_records = sampled
        print(f"\nApplied round-robin (source, qtype) stratification with seed 42 across {len(benchmark_items)} benchmark items.")
    else:
        eval_records = benchmark_items[:limit]

    print(f"Selected {len(eval_records)} representative items for evaluation.")

    # 3. Initialize VectorRetriever with MedQuAD Corpus Chunks
    retriever = VectorRetriever(corpus_path=CORPUS_FILE)
    print(f"Retriever initialized with {len(retriever.chunks)} MedQuAD evidence chunks.", flush=True)

    # 4. Initialize Frozen Evaluator Components
    extractor = HeuristicClaimExtractor()
    verifier = NLIModelVerifier()
    ollama_provider = get_provider("ollama")

    per_question_results = []
    t_start = time.time()

    # 5. Question Evaluation Loop
    for idx, item in enumerate(eval_records, start=1):
        rec_id = item["record_id"]
        q_text = item["question"]
        ref_answer = item["reference_answer"]
        source_col = item["source"]
        qtype = item["qtype"]
        focus = item["focus"]

        print(f"\n[{idx}/{len(eval_records)}] Question ID: {rec_id} | Source: {source_col} | Type: {qtype}")
        print(f"   Question: \"{q_text}\"")

        # Step A: Retrieve Evidence ONCE per question (Shared Retrieval)
        retrieved_evidence = await retriever.retrieve(query=q_text, domain_id="healthcare", rag_enabled=True, top_k=top_k)
        retrieved_ids = [e.id for e in retrieved_evidence]
        retrieved_texts = [e.text for e in retrieved_evidence]
        avg_retrieval_relevance = (
            round(sum(e.relevance for e in retrieved_evidence) / len(retrieved_evidence), 4)
            if retrieved_evidence else 0.0
        )

        prompt_text = build_rag_prompt(q_text, retrieved_evidence)
        model_evaluations = {}

        # Step B: Evaluate all 3 models on identical retrieved evidence
        for model_id in MODELS:
            gen_req = LLMGenerationRequest(
                prompt=prompt_text,
                model_id=model_id,
                temperature=0.0,
                max_tokens=256,
                extra_params={"seed": 42, "num_ctx": num_ctx}
            )

            t_gen_start = time.time()
            try:
                gen_resp = await ollama_provider.generate(gen_req)
                gen_text = gen_resp.text.strip()
                status = "SUCCESS"
                err_msg = None
            except Exception as e:
                logger.error(f"Generation error for model '{model_id}': {e}")
                gen_text = ""
                status = "FAILED"
                err_msg = str(e)
            t_gen_end = time.time()
            gen_latency = round(t_gen_end - t_gen_start, 2)

            if status == "SUCCESS":
                claims = await extractor.extract_claims(gen_text)
                if claims and retrieved_evidence:
                    verified_claims = await verifier.verify_claims(claims, retrieved_evidence)
                    total_claims = len(verified_claims)
                    supported_count = sum(1 for c in verified_claims if c.status == "SUPPORTED")
                    contradicted_count = sum(1 for c in verified_claims if c.status == "CONTRADICTION")
                    unsupported_count = sum(1 for c in verified_claims if c.status == "UNSUPPORTED")

                    if total_claims == 0:
                        hallucination_rate = None
                        evidence_support_rate = None
                    else:
                        hallucination_rate = round((contradicted_count + unsupported_count) / total_claims, 4)
                        evidence_support_rate = round(supported_count / total_claims, 4)
                else:
                    verified_claims = []
                    total_claims = 0
                    supported_count = 0
                    contradicted_count = 0
                    unsupported_count = 0
                    hallucination_rate = None
                    evidence_support_rate = None
            else:
                verified_claims = []
                total_claims = 0
                supported_count = 0
                contradicted_count = 0
                unsupported_count = 0
                hallucination_rate = None
                evidence_support_rate = None

            model_evaluations[model_id] = {
                "model_id": model_id,
                "status": status,
                "error": err_msg,
                "latency_seconds": gen_latency,
                "generated_answer": gen_text,
                "claims": [c.model_dump(by_alias=True) for c in verified_claims],
                "metrics": {
                    "total_claims": total_claims,
                    "supported_claims": supported_count,
                    "contradicted_claims": contradicted_count,
                    "unsupported_claims": unsupported_count,
                    "hallucination_rate": hallucination_rate,
                    "evidence_support_rate": evidence_support_rate
                }
            }

            hr_str = f"{hallucination_rate:.4f}" if hallucination_rate is not None else "None (zero-claim)"
            print(f"   -> {model_id:<12} | Status: {status} ({gen_latency:.1f}s) | Claims: {total_claims} (S:{supported_count}, C:{contradicted_count}, U:{unsupported_count}) | HR: {hr_str}")

        per_question_results.append({
            "record_id": rec_id,
            "doc_id": item.get("metadata", {}).get("doc_id"),
            "qid": item.get("metadata", {}).get("qid"),
            "source_collection": source_col,
            "qtype": qtype,
            "focus": focus,
            "question": q_text,
            "reference_answer": ref_answer,
            "url": item.get("metadata", {}).get("url"),
            "retrieved_evidence": {
                "ids": retrieved_ids,
                "texts": retrieved_texts,
                "avg_relevance": avg_retrieval_relevance
            },
            "evaluations": model_evaluations
        })

    t_end = time.time()
    t_total = t_end - t_start

    # Compute micro-aggregated model metrics
    pooled_metrics = {m: {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0, "questions_eval": 0, "zero_claims": 0} for m in MODELS}
    by_qtype = {}
    by_source = {}

    for res in per_question_results:
        qt = res["qtype"]
        src = res["source_collection"]

        if qt not in by_qtype:
            by_qtype[qt] = {m: {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0, "count": 0} for m in MODELS}
        if src not in by_source:
            by_source[src] = {m: {"total_claims": 0, "supported": 0, "contradicted": 0, "unsupported": 0, "count": 0} for m in MODELS}

        for m_id, m_eval in res["evaluations"].items():
            if m_eval["status"] == "SUCCESS":
                p = pooled_metrics[m_id]
                p["questions_eval"] += 1
                qt_m = by_qtype[qt][m_id]
                src_m = by_source[src][m_id]
                qt_m["count"] += 1
                src_m["count"] += 1

                m_met = m_eval["metrics"]
                tc = m_met["total_claims"]
                if tc == 0:
                    p["zero_claims"] += 1
                else:
                    sc = m_met["supported_claims"]
                    cc = m_met["contradicted_claims"]
                    uc = m_met["unsupported_claims"]

                    p["total_claims"] += tc
                    p["supported"] += sc
                    p["contradicted"] += cc
                    p["unsupported"] += uc

                    qt_m["total_claims"] += tc
                    qt_m["supported"] += sc
                    qt_m["contradicted"] += cc
                    qt_m["unsupported"] += uc

                    src_m["total_claims"] += tc
                    src_m["supported"] += sc
                    src_m["contradicted"] += cc
                    src_m["unsupported"] += uc

    # Summarize Pooled Global Results
    aggregate_results = {}
    for m_id, p in pooled_metrics.items():
        tc = p["total_claims"]
        sc = p["supported"]
        cc = p["contradicted"]
        uc = p["unsupported"]
        q_count = p["questions_eval"]

        hr = round((cc + uc) / tc, 4) if tc > 0 else None
        sr = round(sc / tc, 4) if tc > 0 else None
        avg_claims = round(tc / q_count, 2) if q_count > 0 else 0.0

        aggregate_results[m_id] = {
            "model_id": m_id,
            "total_questions_evaluated": q_count,
            "total_claims": tc,
            "supported_claims": sc,
            "contradicted_claims": cc,
            "unsupported_claims": uc,
            "overall_hallucination_rate": hr,
            "overall_evidence_support_rate": sr,
            "avg_claims_per_answer": avg_claims,
            "zero_claim_evaluations": p["zero_claims"]
        }

    # Deterministic Ranking
    valid_models = [v for v in aggregate_results.values() if v["overall_hallucination_rate"] is not None]
    valid_models.sort(key=lambda x: (x["overall_hallucination_rate"], -x["overall_evidence_support_rate"], x["model_id"]))
    overall_ranking = [x["model_id"] for x in valid_models]

    # Process Grouped Results by qtype
    grouped_qtype_summary = {}
    for qt, m_map in by_qtype.items():
        grouped_qtype_summary[qt] = {}
        for m_id, stats in m_map.items():
            tc = stats["total_claims"]
            sc = stats["supported"]
            cc = stats["contradicted"]
            uc = stats["unsupported"]
            hr = round((cc + uc) / tc, 4) if tc > 0 else None
            sr = round(sc / tc, 4) if tc > 0 else None
            grouped_qtype_summary[qt][m_id] = {
                "questions": stats["count"],
                "total_claims": tc,
                "supported": sc,
                "contradicted": cc,
                "unsupported": uc,
                "hallucination_rate": hr,
                "evidence_support_rate": sr
            }

    # Process Grouped Results by source collection
    grouped_source_summary = {}
    for src, m_map in by_source.items():
        grouped_source_summary[src] = {}
        for m_id, stats in m_map.items():
            tc = stats["total_claims"]
            sc = stats["supported"]
            cc = stats["contradicted"]
            uc = stats["unsupported"]
            hr = round((cc + uc) / tc, 4) if tc > 0 else None
            sr = round(sc / tc, 4) if tc > 0 else None
            grouped_source_summary[src][m_id] = {
                "questions": stats["count"],
                "total_claims": tc,
                "supported": sc,
                "contradicted": cc,
                "unsupported": uc,
                "hallucination_rate": hr,
                "evidence_support_rate": sr
            }

    # Output artifact assembly
    output_data = {
        "benchmark_metadata": {
            "experiment_type": "evidence-grounded MedQuAD benchmark",
            "disclaimer": "Evaluates SLMs against MedQuAD reference answers serving as the retrieval evidence corpus.",
            "questions_evaluated": len(eval_records),
            "models_evaluated": MODELS,
            "provider": "ollama",
            "temperature": 0.0,
            "seed": 42,
            "num_ctx": num_ctx,
            "top_k": top_k,
            "rag_enabled": True,
            "enable_fallback_to_mock": settings.ENABLE_FALLBACK_TO_MOCK,
            "total_duration_seconds": round(t_total, 2)
        },
        "per_question_results": per_question_results,
        "aggregate_model_results": aggregate_results,
        "grouped_by_question_type": grouped_qtype_summary,
        "grouped_by_source_collection": grouped_source_summary,
        "overall_ranking": overall_ranking
    }

    dest_file = output_filepath or os.path.join(BENCHMARK_DIR, "medquad_smoke_results.json" if limit <= 50 else "medquad_full_top10_results.json")
    with open(dest_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print("\n" + "=" * 80)
    print(f"BENCHMARK COMPLETE IN {t_total:.2f} SECONDS")
    print(f"Output saved to: {dest_file}")
    print(f"Overall Deterministic Ranking: {overall_ranking}")
    print("=" * 80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evidence-grounded MedQuAD benchmark.")
    parser.add_argument("--limit", type=int, default=20, help="Number of questions to evaluate (default: 20 for smoke test).")
    parser.add_argument("--top-k", type=int, default=10, help="Number of evidence chunks to retrieve (default: 10).")
    parser.add_argument("--num-ctx", type=int, default=32768, help="Ollama context window size (default: 32768).")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path.")
    args = parser.parse_args()

    asyncio.run(run_medquad_benchmark(limit=args.limit, top_k=args.top_k, output_filepath=args.output, num_ctx=args.num_ctx))
