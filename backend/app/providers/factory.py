from app.providers.base import BaseLLMProvider
from app.providers.mock import MockProvider
from app.providers.ollama import OllamaProvider
from app.providers.openrouter import OpenRouterProvider
from app.core.config import settings
from app.core.logger import logger

def get_provider(provider_type: str = None) -> BaseLLMProvider:
    """
    Factory to return the configured LLM execution provider adapter.
    """
    target = provider_type or settings.DEFAULT_PROVIDER
    target = target.lower()

    logger.info(f"[ProviderFactory] Requested provider: '{target}'")

    if target == "ollama":
        return OllamaProvider()
    elif target == "openrouter":
        return OpenRouterProvider()
    elif target == "mock":
        return MockProvider()
    else:
        logger.warning(f"[ProviderFactory] Unknown provider '{target}'. Defaulting to MockProvider.")
        return MockProvider()
