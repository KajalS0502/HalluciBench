from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class ModelSpec(BaseModel):
    id: str
    name: str
    provider: str
    context_length: int = Field(..., alias="contextLength")
    quantization: str
    parameters: str
    description: str

    class Config:
        populate_by_name = True

class LLMGenerationRequest(BaseModel):
    model_id: str
    prompt: str
    system_prompt: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 1024
    extra_params: Dict[str, Any] = {}

class LLMGenerationResponse(BaseModel):
    model_id: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
