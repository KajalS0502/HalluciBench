from typing import List, Dict, Any, Optional
from app.pipeline.base import BaseGenerator
from app.schemas.experiment import ExperimentConfig, EvidenceSnippet
from app.schemas.provider import LLMGenerationRequest, LLMGenerationResponse
from app.providers.factory import get_provider
from app.core.logger import logger

class SLMGenerator(BaseGenerator):
    """
    Modular generation stage handling SLM prompt construction and response generation.
    Supports switching providers dynamically without modifying the pipeline.
    """

    async def generate_response(
        self, 
        model_id: str, 
        prompt: str, 
        evidence: List[EvidenceSnippet], 
        config: ExperimentConfig,
        temperature: float = 0.2,
        extra_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        
        provider = get_provider(config.provider_override)
        
        # Build prompt with retrieved context if RAG is enabled
        if config.rag_enabled and evidence:
            context_str = "\n".join([f"- {e.text} (Source: {e.source})" for e in evidence])
            full_prompt = (
                f"You are a helpful domain-specific AI assistant.\n\n"
                f"Retrieved Context:\n{context_str}\n\n"
                f"Question: {prompt}\n\n"
                f"Provide a direct, factual answer based on the context above."
            )
        else:
            full_prompt = (
                f"You are a helpful domain-specific AI assistant.\n\n"
                f"Question: {prompt}\n\n"
                f"Provide a direct, clear answer."
            )

        system_prompt = f"Executing benchmarking strategy: {config.prompt_strategy}."
        
        req = LLMGenerationRequest(
            model_id=model_id,
            prompt=full_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=1024,
            extra_params=extra_params or {}
        )

        logger.info(f"[SLMGenerator] Executing generation for model '{model_id}' via provider '{provider.provider_name}'...")
        
        gen_resp: LLMGenerationResponse = await provider.generate(req)

        return {
            "model_id": gen_resp.model_id,
            "response_text": gen_resp.text,
            "prompt_tokens": gen_resp.prompt_tokens,
            "completion_tokens": gen_resp.completion_tokens,
            "latency_ms": gen_resp.latency_ms,
            "provider": provider.provider_name
        }
