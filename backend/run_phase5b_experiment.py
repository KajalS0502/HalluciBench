import asyncio
import json
import time
from app.schemas.experiment import ComparativeBenchmarkRequest
from app.pipeline.comparative import ComparativeBenchmarkEngine

async def main():
    print("=" * 80)
    print("RUNNING PHASE 5B EXPERIMENT WITH MULTI-SNIPPET PREMISE CONCATENATION")
    print("=" * 80)
    
    engine = ComparativeBenchmarkEngine()
    req = ComparativeBenchmarkRequest(
        question="What are the contraindications of Metformin with iodinated contrast? Give a short factual answer.",
        domain_id="healthcare",
        model_ids=["phi-3-mini", "gemma-3b", "qwen-2.5-3b"],
        rag_enabled=True,
        provider_override="ollama"
    )

    t0 = time.time()
    result = await engine.run_comparison(req)
    elapsed = time.time() - t0

    print("\n" + "=" * 80)
    print(f"EXPERIMENT COMPLETED IN {elapsed:.2f} SECONDS")
    print("=" * 80)

    print(f"\nQUESTION: {result.question}")
    print(f"DOMAIN:   {result.domain_id}")
    print(f"EVALUATION METHOD: {result.evaluation_method}")
    print(f"RETRIEVED EVIDENCE ({len(result.evidence)} snippets):")
    for ev in result.evidence:
        print(f"  - [{ev.id}] ({ev.source}): {ev.text}")

    print("\n" + "=" * 80)
    print("MODEL EVALUATION DETAILS")
    print("=" * 80)

    for eval_rec in result.evaluations:
        print(f"\n--------------------------------------------------")
        print(f"MODEL: {eval_rec.model_id} (Status: {eval_rec.status}, Provider: {eval_rec.provider})")
        print(f"--------------------------------------------------")
        if eval_rec.status == "SUCCESS":
            print(f"ACTUAL RESPONSE:\n{eval_rec.response_text}\n")
            print(f"EXTRACTED CLAIMS ({len(eval_rec.claims)}):")
            for c in eval_rec.claims:
                print(f"  Claim {c.id}: \"{c.text}\"")
                print(f"    Status:      {c.status}")
                print(f"    Matched Ev:  {c.matched_evidence_id} ({c.matched_evidence})")
                print(f"    Scores:      Entailment={c.entailment_score:.4f} | Contradiction={c.contradiction_score:.4f} | Neutral={c.neutral_score:.4f}")
                print(f"    Source Text: {c.source_text}")
            
            m = eval_rec.metrics
            print(f"\nMETRICS:")
            print(f"  Total Claims:          {m.total_claims}")
            print(f"  Supported Claims:      {m.supported_claims}")
            print(f"  Contradicted Claims:   {m.contradicted_claims}")
            print(f"  Unsupported Claims:    {m.unsupported_claims}")
            print(f"  Hallucination Rate:    {m.hallucination_rate:.4f} ({m.hallucination_rate * 100:.1f}%)")
            print(f"  Evidence Support Rate: {m.evidence_support_rate:.4f} ({m.evidence_support_rate * 100:.1f}%)")
        else:
            print(f"ERROR: {eval_rec.error}")

    print("\n" + "=" * 80)
    print(f"FINAL RANKING: {result.ranking}")
    print("=" * 80)

    # Save output to JSON file for audit
    with open("phase5b_experiment_result.json", "w", encoding="utf-8") as f:
        json.dump(result.model_dump(by_alias=True), f, indent=2)
    print("\nResult saved to phase5b_experiment_result.json")

if __name__ == "__main__":
    asyncio.run(main())
