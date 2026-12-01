import asyncio

from app.providers.ollama import OllamaProvider
from app.schemas.provider import LLMGenerationRequest


async def main():
    provider = OllamaProvider()

    request = LLMGenerationRequest(
        model_id="phi-3-mini",
        prompt="What is cancer? Give a short factual answer.",
        system_prompt="Answer briefly and factually.",
        temperature=0.2,
        max_tokens=100,
    )

    response = await provider.generate(request)

    print("\nMODEL:", response.model_id)
    print("RESPONSE:", response.text)
    print("TOKENS:", response.completion_tokens)
    print("LATENCY:", response.latency_ms)


if __name__ == "__main__":
    asyncio.run(main())