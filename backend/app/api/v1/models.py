from fastapi import APIRouter
from typing import List
from app.schemas.provider import ModelSpec

router = APIRouter()

SUPPORTED_MODELS_CATALOG: List[ModelSpec] = [
    ModelSpec(
        id="phi-3-mini",
        name="Phi-3 Mini (3.8B)",
        provider="Microsoft / Ollama",
        contextLength=128000,
        quantization="Q4_K_M",
        parameters="3.8B",
        description="High-capacity lightweight model optimized for structured clinical & legal reasoning."
    ),
    ModelSpec(
        id="gemma-3b",
        name="Gemma 2 (2.6B)",
        provider="Google / Ollama",
        contextLength=8192,
        quantization="Q4_K_M",
        parameters="2.6B",
        description="Efficient architecture designed for fast factual generation on consumer edge hardware."
    ),
    ModelSpec(
        id="qwen-2.5-3b",
        name="Qwen 2.5 (3B)",
        provider="Alibaba Cloud / Ollama",
        contextLength=32768,
        quantization="Q4_K_M",
        parameters="3.0B",
        description="Leading benchmark performance on domain precision, multilingual, and mathematical reasoning."
    ),
    ModelSpec(
        id="llama-3.2-3b",
        name="Llama 3.2 (3B)",
        provider="Meta / Ollama",
        contextLength=131072,
        quantization="Q4_K_M",
        parameters="3.2B",
        description="Meta's edge-optimized model for instruction following and factual context grounding."
    ),
    ModelSpec(
        id="mistral-7b",
        name="Mistral Instruct (7B)",
        provider="Mistral AI / OpenRouter",
        contextLength=32768,
        quantization="FP16",
        parameters="7.2B",
        description="Strong baseline 7B model used for hallucination rate comparative evaluation."
    )
]

@router.get("/models", response_model=List[ModelSpec])
async def list_models():
    return SUPPORTED_MODELS_CATALOG
