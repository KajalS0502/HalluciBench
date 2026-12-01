import asyncio
import pytest
from app.providers.ollama import OllamaProvider
from app.schemas.provider import LLMGenerationRequest
from app.core.config import settings

def test_model_tag_resolution():
    provider = OllamaProvider()
    assert provider._resolve_model_tag("phi-3-mini") == "phi3:mini"
    assert provider._resolve_model_tag("gemma-3b") == "gemma2:2b"
    assert provider._resolve_model_tag("qwen-2.5-3b") == "qwen2.5:3b"
    assert provider._resolve_model_tag("unknown-model") == "unknown-model"

def test_ollama_raises_exception_when_offline_without_fallback():
    async def _test():
        # Point provider to invalid URL to simulate offline/missing server
        provider = OllamaProvider(base_url="http://localhost:99999")
        req = LLMGenerationRequest(model_id="phi-3-mini", prompt="What are the contraindications of Metformin?")
        
        # When ENABLE_FALLBACK_TO_MOCK is False, offline generation must propagate Exception
        with pytest.raises(Exception):
            await provider.generate(req)

    asyncio.run(_test())

def test_generation_request_temperature_and_seed_scoping():
    """Verifies that LLMGenerationRequest defaults to temperature=0.2 and optional seed."""
    general_req = LLMGenerationRequest(model_id="phi-3-mini", prompt="Test general prompt")
    assert general_req.temperature == 0.2
    assert "seed" not in general_req.extra_params

    phase5b_req = LLMGenerationRequest(
        model_id="phi-3-mini",
        prompt="Test Phase 5B prompt",
        temperature=0.0,
        extra_params={"seed": 42}
    )
    assert phase5b_req.temperature == 0.0
    assert phase5b_req.extra_params.get("seed") == 42
