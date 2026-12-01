import asyncio
import time
from app.providers.ollama import OllamaProvider
from app.schemas.provider import LLMGenerationRequest

async def test_model(provider: OllamaProvider, model_id: str):
    print(f"\n==================================================")
    print(f"Testing model_id: '{model_id}'")
    print(f"==================================================")
    request = LLMGenerationRequest(
        model_id=model_id,
        prompt="What is the role of insulin in regulating blood glucose? Answer in 1-2 sentences.",
        system_prompt="Answer briefly and factually.",
        temperature=0.2,
        max_tokens=100,
    )

    t0 = time.time()
    try:
        response = await provider.generate(request)
        elapsed = time.time() - t0
        print(f"SUCCESS!")
        print(f"Returned model_id: {response.model_id}")
        print(f"Latency: {response.latency_ms} ms (Total elapsed: {elapsed:.2f} s)")
        print(f"Tokens: {response.completion_tokens}")
        print(f"Response text: {response.text}")
        assert "Simulated execution" not in response.text, "ERR: Response contains simulated fallback text!"
        return True
    except Exception as e:
        print(f"FAILED for model '{model_id}': {e}")
        return False

async def main():
    provider = OllamaProvider()
    models = ["phi-3-mini", "gemma-3b", "qwen-2.5-3b"]
    results = {}

    for m in models:
        results[m] = await test_model(provider, m)

    print("\n" + "=" * 50)
    print("DIRECT OLLAMA GENERATION SUMMARY:")
    print("=" * 50)
    for m, status in results.items():
        print(f"  - {m}: {'SUCCESS' if status else 'FAILED'}")
    print("=" * 50)

if __name__ == "__main__":
    asyncio.run(main())
