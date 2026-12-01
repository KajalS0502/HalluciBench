from pydantic_settings import BaseSettings
from typing import List, Optional

class Settings(BaseSettings):
    PROJECT_NAME: str = "HalluciBench AI Backend"
    VERSION: str = "0.1.0"
    API_V1_STR: str = "/api/v1"
    
    # CORS Origins (Allows local development origins and wildcards)
    CORS_ORIGINS: List[str] = [
        "*",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    
    # Storage settings
    STORAGE_DIR: str = "data"
    EXPERIMENTS_FILE: str = "data/experiments.json"
    
    # LLM Providers Configuration
    DEFAULT_PROVIDER: str = "ollama"
    ENABLE_FALLBACK_TO_MOCK: bool = False
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TIMEOUT_SECONDS: float = 600.0
    OLLAMA_NUM_CTX: int = 32768
    OPENROUTER_API_KEY: Optional[str] = None
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    HUGGINGFACE_API_KEY: Optional[str] = None

    # Configurable Model ID -> Ollama Tag Mapping
    MODEL_MAPPINGS: dict[str, str] = {
        "phi-3-mini": "phi3:mini",
        "gemma-3b": "gemma2:2b",
        "qwen-2.5-3b": "qwen2.5:3b",
        "llama-3.2-3b": "llama3.2:3b",
        "mistral-7b": "mistral:7b"
    }

    # Verification Engine Configuration (Phase 3A & 5A)
    VERIFIER_TYPE: str = "nli"  # Default to Cross-Encoder NLI Engine
    SEMANTIC_MODEL_NAME: str = "all-MiniLM-L6-v2"
    SEMANTIC_WEIGHT: float = 0.7
    LEXICAL_WEIGHT: float = 0.3
    SEMANTIC_THRESHOLD: float = 0.65
    LEXICAL_THRESHOLD: float = 0.60
    FINAL_SUPPORT_THRESHOLD: float = 0.60
    FINAL_CONTRADICTION_THRESHOLD: float = 0.40

    # Cross-Encoder NLI Verifier Configuration (Phase 5A)
    NLI_MODEL_NAME: str = "cross-encoder/nli-deberta-v3-base"
    NLI_BATCH_SIZE: int = 8
    NLI_DEVICE: str = "cpu"  # Auto-upgraded to cuda if torch.cuda.is_available()
    NLI_ENTAILMENT_THRESHOLD: float = 0.65
    NLI_CONTRADICTION_THRESHOLD: float = 0.65
    NLI_MAX_WINDOW_CHARS: int = 1200
    NLI_WINDOW_OVERLAP_CHARS: int = 200

    # Retrieval Engine Configuration (Phase 4A & 4B)
    RETRIEVER_TYPE: str = "vector"  # Default to semantic vector retrieval engine
    KNOWLEDGE_BASE_PATH: str = "knowledge"
    MEDQUAD_CORPUS_PATH: str = "data/medquad/benchmark/medquad_pilot_corpus.json"
    TOP_K: int = 10
    CHUNK_SIZE: int = 300
    CHUNK_OVERLAP: int = 50
    EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
    VECTOR_TOP_K: int = 10
    VECTOR_SIMILARITY_THRESHOLD: float = 0.45
    VECTOR_BATCH_SIZE: int = 32

    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
