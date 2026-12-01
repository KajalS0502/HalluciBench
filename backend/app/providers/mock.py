import time
import asyncio
from typing import AsyncGenerator
from app.providers.base import BaseLLMProvider
from app.schemas.provider import LLMGenerationRequest, LLMGenerationResponse

class MockProvider(BaseLLMProvider):
    @property
    def provider_name(self) -> str:
        return "mock"

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        start_time = time.time()
        await asyncio.sleep(0.3)
        sample_response = f"Simulated execution for {request.model_id}: Iodinated contrast media can affect renal function. Metformin should be held for 48 hours post-procedure."
        latency = int((time.time() - start_time) * 1000)
        return LLMGenerationResponse(
            model_id=request.model_id,
            text=sample_response,
            prompt_tokens=45,
            completion_tokens=32,
            latency_ms=latency
        )

    async def stream_generate(self, request: LLMGenerationRequest) -> AsyncGenerator[str, None]:
        text = f"Simulated response stream for model {request.model_id} on query."
        words = text.split()
        for word in words:
            await asyncio.sleep(0.05)
            yield word + " "
