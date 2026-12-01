from abc import ABC, abstractmethod
from typing import AsyncGenerator
from app.schemas.provider import LLMGenerationRequest, LLMGenerationResponse

class BaseLLMProvider(ABC):
    """
    Abstract interface for LLM / SLM execution providers.
    Supports local runtimes (Ollama, vLLM) and cloud APIs (OpenRouter, Hugging Face).
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name identifier of the provider."""
        pass

    @abstractmethod
    async def generate(self, request: LLMGenerationRequest) -> LLMGenerationResponse:
        """Synchronously generate complete response."""
        pass

    @abstractmethod
    async def stream_generate(self, request: LLMGenerationRequest) -> AsyncGenerator[str, None]:
        """Stream response tokens standard token-by-token."""
        pass
