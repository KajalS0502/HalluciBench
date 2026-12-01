import argparse
import asyncio
import json
import os
import time
import httpx
from typing import List, Dict, Any

from app.core.config import settings
from app.core.logger import logger
from app.pipeline.retriever_vector import VectorRetriever
from app.pipeline.extractor import HeuristicClaimExtractor
from app.pipeline.verifier_nli import NLIModelVerifier
from app.providers.factory import get_provider
from app.schemas.provider import LLMGenerationRequest
from app.schemas.experiment import EvidenceSnippet

MODELS = ["gemma-3b", "qwen-2.5-3b", "phi-3-mini"]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_DIR = os.path.join(BASE_DIR, "data", "medquad", "benchmark")
SUBSET_FILE = os.path.join(BENCHMARK_DIR, "medquad_pilot_subset.json")
CORPUS_FILE = os.path.join(BENCHMARK_DIR, "medquad_pilot_corpus.json")

CHECKPOINT_FILE = os.path.join(BENCHMARK_DIR, "full_800_checkpoint.json")
RAG_OFF_OUTPUT = os.path.join(BENCHMARK_DIR, "full_800_rag_off_results.json")
RAG_ON_OUTPUT = os.path.join(BENCHMARK_DIR, "full_800_rag_on_results.json")
RETRIEVAL_OUTPUT = os.path.join(BENCHMARK_DIR, "full_800_retrieval_results.json")
FAILURES_OUTPUT = os.path.join(BENCHMARK_DIR, "full_800_failures.json")


def save_checkpoint_atomic(checkpoint: Dict[str, Any], filepath: str) -> None:
    """Atomically saves checkpoint JSON via temporary file + os.replace()."""
    tmp_path = f"{filepath}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, filepath)

def build_rag_prompt(question: str, evidence: List[EvidenceSnippet]) -> str:
    """Formats RAG-ON prompt cleanly for domain SLM generation."""
    context_str = "\n".join([f"- {snippet.text}" for snippet in evidence])
    return (
        f"You are a helpful domain-specific AI assistant.\n\n"
        f"Retrieved Context:\n{context_str}\n\n"
        f"Question: {question}\n"
        f"Answer based ONLY on the above context in a short factual sentence:"
    )

def build_rag_off_prompt(question: str) -> str:
    """Formats RAG-OFF prompt with zero external context."""
    return f"You are a helpful domain-specific AI assistant.\n\nQuestion: {question}\nAnswer:"

async def run_full_800_benchmark(num_ctx: int = 32768, top_k: int = 10):
    print("=" * 80)
    print("HALLUCIBENCH FULL 800-QUESTION BENCHMARK RUNNER")
    print(f"Configurations: 800 Questions x 3 Models x 2 Conditions = 4,800 Total Evaluations")
    print("=" * 80)

    # 1. Pre-Run Safety Verifications
    print("\n[PRE-RUN SAFETY & ENVIRONMENT VERIFICATION]")
    print(f"  1. ENABLE_FALLBACK_TO_MOCK: {settings.ENABLE_FALLBACK_TO_MOCK}")
    assert settings.ENABLE_FALLBACK_TO_MOCK is False, "CRITICAL: ENABLE_FALLBACK_TO_MOCK must be False!"

    print(f"  2. Ollama Base URL: {settings.OLLAMA_BASE_URL}")
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            res = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            assert res.status_code == 200, f"Ollama non-200: {res.status_code}"
            tags = [m["name"] for m in res.json().get("models", [])]
            print(f"     Ollama Server: REACHABLE (Available tags: {tags})")
        except Exception as e:
            print(f"  CRITICAL ERROR: Ollama server unreachable at '{settings.OLLAMA_BASE_URL}': {e}")
            return

    for m in MODELS:
        tag = settings.MODEL_MAPPINGS.get(m, m)
        assert any(tag in t for t in tags), f"CRITICAL: Tag '{tag}' for model '{m}' not found in Ollama!"
        print(f"     Required Model '{m}' -> Tag '{tag}': VERIFIED")

    # 3. Load & Audit Dataset Files
    assert os.path.exists(SUBSET_FILE), f"Missing dataset file '{SUBSET_FILE}'"
    assert os.path.exists(CORPUS_FILE), f"Missing corpus file '{CORPUS_FILE}'"

    with open(SUBSET_FILE, "r", encoding="utf-8") as f:
        benchmark_items = json.load(f)

    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        corpus_chunks = json.load(f)

    print(f"\n[DATASET VERIFICATION]")
    print(f"  - Total Benchmark Questions Loaded: {len(benchmark_items)}")
    assert len(benchmark_items) == 800, f"Expected 800 questions, got {len(benchmark_items)}"
    rec_ids = set(r["record_id"] for r in benchmark_items)
    assert len(rec_ids) == 800, "Duplicate record_ids detected in benchmark subset!"
    print(f"  - Unique Question Record IDs: {len(rec_ids)} (VERIFIED)")
    print(f"  - Total Corpus Evidence Chunks Loaded: {len(corpus_chunks)}")
    assert len(corpus_chunks) == 800, f"Expected 800 corpus chunks, got {len(corpus_chunks)}"

    # 4. Load or Initialize Checkpoint State
    checkpoint = {}
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                checkpoint = json.load(f)
            print(f"\n[CHECKPOINT RESUMABILITY] Loaded existing checkpoint with {len(checkpoint)} completed evaluations.")
        except Exception as e:
            print(f"\n[CHECKPOINT] Warning: Failed to load checkpoint file ({e}). Starting fresh.")
            checkpoint = {}
    else:
        print("\n[CHECKPOINT] No existing checkpoint found. Starting fresh run.")

    # 5. Initialize Core Pipeline Engines
    print("\n[INITIALIZING PIPELINE ENGINES]")
    retriever = VectorRetriever(corpus_path=CORPUS_FILE)
    extractor = HeuristicClaimExtractor()
    verifier = NLIModelVerifier()
    ollama_provider = get_provider("ollama")

    t_start = time.time()
    save_counter = 0
    unsaved_changes = False
    interrupted = False
    retrieval_cache: Dict[str, Dict[str, Any]] = {}

    # 6. Main Evaluation Loop: Model-by-Model across all 800 questions and both conditions
    try:
        for m_idx, model_id in enumerate(MODELS, start=1):
            print("\n" + "-" * 80)
            print(f"[MODEL {m_idx}/{len(MODELS)}] Starting evaluations for '{model_id}' (Ollama tag: '{settings.MODEL_MAPPINGS.get(model_id, model_id)}')")
            print("-" * 80, flush=True)

            for idx, item in enumerate(benchmark_items, start=1):
                rec_id = item["record_id"]
                q_text = item["question"]
                ref_answer = item["reference_answer"]
                source_col = item["source"]
                qtype = item["qtype"]
                focus = item["focus"]
                gold_chunk_id = f"ev-{rec_id}"

                # Skip questions where both RAG-OFF and RAG-ON are already SUCCESS for this model
                off_key = f"{rec_id}|{model_id}|RAG-OFF"
                on_key = f"{rec_id}|{model_id}|RAG-ON"
                need_off = not (off_key in checkpoint and checkpoint[off_key].get("status") == "SUCCESS")
                need_on = not (on_key in checkpoint and checkpoint[on_key].get("status") == "SUCCESS")
                if not need_off and not need_on:
                    continue

                # Shared RAG-ON Retrieval (Computed once per question and cached across models)
                retrieved_evidence = []
                retrieved_ids = []
                retrieved_texts = []
                avg_retrieval_relevance = 0.0
                retrieval_diag = None

                if need_on:
                    if rec_id not in retrieval_cache:
                        ev_list = await retriever.retrieve(query=q_text, domain_id="healthcare", rag_enabled=True, top_k=top_k)
                        ev_ids = [e.id for e in ev_list]
                        ev_texts = [e.text for e in ev_list]
                        avg_rel = (
                            round(sum(e.relevance for e in ev_list) / len(ev_list), 4)
                            if ev_list else 0.0
                        )

                        gold_rank = None
                        for r_idx, e_id in enumerate(ev_ids, start=1):
                            if e_id == gold_chunk_id:
                                gold_rank = r_idx
                                break

                        diag_obj = {
                            "record_id": rec_id,
                            "gold_chunk_id": gold_chunk_id,
                            "gold_rank": gold_rank,
                            "gold_in_top1": (gold_rank == 1),
                            "gold_in_top3": (gold_rank is not None and gold_rank <= 3),
                            "gold_in_top10": (gold_rank is not None and gold_rank <= 10),
                            "top1_chunk_id": ev_ids[0] if ev_ids else None,
                            "top1_similarity": ev_list[0].relevance if ev_list else 0.0,
                            "top3_chunks": [{"id": e.id, "relevance": e.relevance} for e in ev_list[:3]],
                            "top10_chunks": [{"id": e.id, "relevance": e.relevance} for e in ev_list[:10]],
                            "avg_similarity": avg_rel
                        }
                        retrieval_cache[rec_id] = {
                            "evidence": ev_list,
                            "ids": ev_ids,
                            "texts": ev_texts,
                            "avg_relevance": avg_rel,
                            "diag": diag_obj
                        }

                    cached_ret = retrieval_cache[rec_id]
                    retrieved_evidence = cached_ret["evidence"]
                    retrieved_ids = cached_ret["ids"]
                    retrieved_texts = cached_ret["texts"]
                    avg_retrieval_relevance = cached_ret["avg_relevance"]
                    retrieval_diag = cached_ret["diag"]

                # Ground-truth Evidence for RAG-OFF NLI verification
                gt_evidence = [
                    EvidenceSnippet(
                        id=f"gt-{rec_id}",
                        source="MedQuAD Ground-Truth Reference Answer",
                        text=ref_answer,
                        relevance=1.0
                    )
                ]

                # Evaluate BOTH Conditions for this model: RAG-OFF and RAG-ON
                for condition in ["RAG-OFF", "RAG-ON"]:
                    is_rag_on = (condition == "RAG-ON")
                    ckey = f"{rec_id}|{model_id}|{condition}"

                    # Resumability check
                    if ckey in checkpoint and checkpoint[ckey].get("status") == "SUCCESS":
                        continue

                    eval_evidence = retrieved_evidence if is_rag_on else gt_evidence
                    prompt_text = build_rag_prompt(q_text, retrieved_evidence) if is_rag_on else build_rag_off_prompt(q_text)

                    t_gen_start = time.time()
                    try:
                        gen_req = LLMGenerationRequest(
                            prompt=prompt_text,
                            model_id=model_id,
                            temperature=0.0,
                            max_tokens=256,
                            extra_params={"seed": 42, "num_ctx": num_ctx}
                        )
                        gen_resp = await ollama_provider.generate(gen_req)
                        gen_text = gen_resp.text.strip()
                        status = "SUCCESS"
                        err_msg = None
                    except Exception as e:
                        logger.error(f"Generation failure for {ckey}: {e}")
                        gen_text = ""
                        status = "FAILED"
                        err_msg = str(e)

                    t_gen_end = time.time()
                    gen_latency = round(t_gen_end - t_gen_start, 2)

                    if status == "SUCCESS":
                        claims = await extractor.extract_claims(gen_text)
                        if claims and eval_evidence:
                            verified_claims = await verifier.verify_claims(claims, eval_evidence)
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

                    checkpoint[ckey] = {
                        "question_id": rec_id,
                        "doc_id": item.get("metadata", {}).get("doc_id"),
                        "qid": item.get("metadata", {}).get("qid"),
                        "source_collection": source_col,
                        "qtype": qtype,
                        "focus": focus,
                        "question": q_text,
                        "reference_answer": ref_answer,
                        "model_id": model_id,
                        "condition": condition,
                        "status": status,
                        "error": err_msg,
                        "latency_seconds": gen_latency,
                        "generated_answer": gen_text,
                        "retrieved_evidence": {
                            "ids": retrieved_ids,
                            "texts": retrieved_texts,
                            "avg_relevance": avg_retrieval_relevance
                        } if is_rag_on else None,
                        "retrieval_diagnostics": retrieval_diag if is_rag_on else None,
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
                    save_counter += 1
                    unsaved_changes = True

                    # Frequent Atomic Checkpoint Flush (Every 10 evaluations)
                    if save_counter % 10 == 0:
                        save_checkpoint_atomic(checkpoint, CHECKPOINT_FILE)
                        unsaved_changes = False

                # Print progress per question processed for active model
                completed_count = sum(1 for v in checkpoint.values() if v.get("status") == "SUCCESS")
                print(
                    f"[{model_id} | {idx}/800] QID: {rec_id} | SUCCESS Evaluations: {completed_count}/4800 "
                    f"({(completed_count/4800)*100:.1f}%) | Total Keys: {len(checkpoint)}",
                    flush=True
                )
    except (KeyboardInterrupt, asyncio.CancelledError):
        interrupted = True
        print("\n[INTERRUPT] Benchmark paused via Ctrl+C. Flushing pending completed evaluations safely...", flush=True)
    finally:
        if unsaved_changes:
            save_checkpoint_atomic(checkpoint, CHECKPOINT_FILE)
            unsaved_changes = False
            print(f"[CHECKPOINT] Atomic flush completed ({len(checkpoint)} total keys saved).", flush=True)

    if interrupted:
        print("[INTERRUPT] Checkpoint saved cleanly. Re-run the same command to resume.", flush=True)
        return

    # Save Final Checkpoint
    save_checkpoint_atomic(checkpoint, CHECKPOINT_FILE)

    t_total = round(time.time() - t_start, 2)
    print("\n" + "=" * 80)
    print(f"ALL 4,800 EVALUATIONS PROCESSED IN {t_total} SECONDS.")
    print("=" * 80)

    # 7. Assemble and Partition Final Output Artifact Files
    print("\n[PARTITIONING & SAVING FINAL OUTPUT ARTIFACTS]")
    rag_off_results = []
    rag_on_results = []
    retrieval_results = {}
    failures = []

    seen_retrieval = set()

    for ckey, eval_item in checkpoint.items():
        cond = eval_item["condition"]
        rec_id = eval_item["question_id"]

        if eval_item["status"] == "FAILED":
            failures.append({
                "question_id": rec_id,
                "model_id": eval_item["model_id"],
                "condition": cond,
                "error": eval_item["error"],
                "latency_seconds": eval_item["latency_seconds"]
            })

        if cond == "RAG-OFF":
            rag_off_results.append(eval_item)
        else:
            rag_on_results.append(eval_item)
            if rec_id not in seen_retrieval and eval_item.get("retrieval_diagnostics"):
                seen_retrieval.add(rec_id)
                retrieval_results[rec_id] = eval_item["retrieval_diagnostics"]

    with open(RAG_OFF_OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"total_evaluations": len(rag_off_results), "results": rag_off_results}, f, indent=2)
    print(f"  - Saved RAG-OFF Results ({len(rag_off_results)} records) -> {RAG_OFF_OUTPUT}")

    with open(RAG_ON_OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"total_evaluations": len(rag_on_results), "results": rag_on_results}, f, indent=2)
    print(f"  - Saved RAG-ON Results ({len(rag_on_results)} records) -> {RAG_ON_OUTPUT}")

    with open(RETRIEVAL_OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"total_questions": len(retrieval_results), "diagnostics": retrieval_results}, f, indent=2)
    print(f"  - Saved Retrieval Diagnostics ({len(retrieval_results)} questions) -> {RETRIEVAL_OUTPUT}")

    with open(FAILURES_OUTPUT, "w", encoding="utf-8") as f:
        json.dump({"total_failures": len(failures), "failures": failures}, f, indent=2)
    print(f"  - Saved Failure Records ({len(failures)} failures) -> {FAILURES_OUTPUT}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Full 800-Question MedQuAD Benchmark (RAG-OFF & RAG-ON).")
    parser.add_argument("--num-ctx", type=int, default=32768, help="Ollama context window size.")
    parser.add_argument("--top-k", type=int, default=10, help="Retrieval Top-K.")
    args = parser.parse_args()

    asyncio.run(run_full_800_benchmark(num_ctx=args.num_ctx, top_k=args.top_k))
