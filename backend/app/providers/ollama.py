import time
import httpx
from typing import AsyncGenerator
from app.core.config import settings
from app.core.logger import logger
from app.providers.base import BaseLLMProvider
from app.providers.mock import MockProvider
from app.schemas.provider import LLMGenerationRequest, LLMGenerationResponse

class OllamaProvider(BaseLLMProvider):
    def __init__(self, base_url: str = settings.OLLAMA_BASE_URL, timeout: float = settings.OLLAMA_TIMEOUT_SECONDS):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._fallback_provider = MockProvider()

    @property
    def provider_name(self) -> str:
        return "ollama"

    def _resolve_model_tag(self, model_id: str) -> str:
        """
        Resolves input model_id (e.g., 'phi-3-mini') to actual Ollama model tag (e.g., 'phi3:mini').
        Falls back to model_id directly if not explicitly mapped.
        """
        tag = settings.MODEL_MAPPINGS.get(model_id, model_id)
        logger.info(f"[OllamaProvider] Mapped model_id '{model_id}' -> Ollama tag '{tag}'")
        return tag

    async def is_available(self) -> bool:
        """Check if local Ollama server is running and responsive."""
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception as e:
            logger.warning(f"[OllamaProvider] Ollama health check failed at {self.base_url}: {e}")
            return False

    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        ollama_tag = self._resolve_model_tag(request.model_id)
        start_time = time.time()
        url = f"{self.base_url}/api/generate"
        
        seed = request.extra_params.get("seed") if request.extra_params else None
        options = {
            "temperature": request.temperature,
            "num_predict": request.max_tokens,
            "num_ctx": getattr(settings, "OLLAMA_NUM_CTX", 32768)
        }
        if request.extra_params:
            for k, v in request.extra_params.items():
                options[k] = v

        payload = {
            "model": ollama_tag,
            "prompt": request.prompt,
            "system": request.system_prompt,
            "stream": False,
            "options": options
        }

        seed_log = f" | Seed: {seed}" if seed is not None else ""
        logger.info(
            f"[OllamaProvider] Actual Ollama generation started for model '{ollama_tag}' | "
            f"Temp: {request.temperature}{seed_log} | Prompt: '{request.prompt[:80]}...'"
        )

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()

            latency_ms = int((time.time() - start_time) * 1000)
            response_text = data.get("response", "")
            prompt_tokens = data.get("prompt_eval_count", len(request.prompt) // 4)
            completion_tokens = data.get("eval_count", len(response_text) // 4)

            logger.info(
                f"[OllamaProvider] Actual Ollama generation completed for model '{ollama_tag}' | "
                f"Latency: {latency_ms}ms | Prompt Length: {len(request.prompt)} chars | "
                f"Response Length: {len(response_text)} chars ({completion_tokens} tokens)"
            )

            return LLMGenerationResponse(
                model_id=request.model_id,
                text=response_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms
            )

        except Exception as err:
            logger.error(
                f"[OllamaProvider] Generation failed for model '{ollama_tag}' at {self.base_url}: {err}."
            )
            if settings.ENABLE_FALLBACK_TO_MOCK:
                logger.warning(f"[OllamaProvider] Falling back to MockProvider for model '{ollama_tag}'.")
                return await self._fallback_provider.generate(request)
            raise err

    async def stream_generate(self, request: LLMGenerationRequest) -> AsyncGenerator[str, None]:
        ollama_tag = self._resolve_model_tag(request.model_id)
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": ollama_tag,
            "prompt": request.prompt,
            "system": request.system_prompt,
            "stream": True
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if line:
                            import json
                            chunk = json.loads(line)
                            yield chunk.get("response", "")
        except Exception as err:
            logger.error(f"[OllamaProvider] Stream failed for model '{ollama_tag}': {err}. Streaming mock fallback.")
            async for chunk in self._fallback_provider.stream_generate(request):
                yield chunk
