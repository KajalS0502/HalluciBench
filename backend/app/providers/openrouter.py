import time
import httpx
from typing import AsyncGenerator
from app.core.config import settings
from app.providers.base import BaseLLMProvider
from app.schemas.provider import LLMGenerationRequest, LLMGenerationResponse

class OpenRouterProvider(BaseLLMProvider):
    def __init__(self, api_key: str = settings.OPENROUTER_API_KEY, base_url: str = settings.OPENROUTER_BASE_URL):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    @property
    def provider_name(self) -> str:
        return "openrouter"

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        start_time = time.time()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key or ''}",
            "Content-Type": "application/json"
        }
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": request.model_id,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        latency = int((time.time() - start_time) * 1000)
        choice = data["choices"][0]
        usage = data.get("usage", {})

        return LLMGenerationResponse(
            model_id=request.model_id,
            text=choice["message"]["content"],
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency
        )

    async def stream_generate(self, request: LLMGenerationRequest) -> AsyncGenerator[str, None]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key or ''}",
            "Content-Type": "application/json"
        }
        messages = []
        if request.system_prompt:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        payload = {
            "model": request.model_id,
            "messages": messages,
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "stream": True
        }

        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        content = line[6:]
                        if content.strip() == "[DONE]":
                            break
                        import json
                        chunk = json.loads(content)
                        delta = chunk["choices"][0]["delta"].get("content", "")
                        if delta:
                            yield delta
