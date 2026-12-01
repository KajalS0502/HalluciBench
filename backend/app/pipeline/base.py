from abc import ABC, abstractmethod
from typing import List, Dict, Any
from app.schemas.experiment import ExperimentConfig, EvidenceSnippet, FeedbackClaim, MetricsBreakdown

class BaseRetriever(ABC):
    @abstractmethod
    async def retrieve(
        self, 
        query: str, 
        domain_id: str = "general", 
        rag_enabled: bool = True,
        top_k: int = 3
    ) -> List[EvidenceSnippet]:
        """Retrieve relevant context evidence snippets."""
        pass

class BaseGenerator(ABC):
    @abstractmethod
    async def generate_response(self, model_id: str, prompt: str, evidence: List[EvidenceSnippet], config: ExperimentConfig) -> Dict[str, Any]:
        """Generate model response text for a target model."""
        pass

class BaseClaimExtractor(ABC):
    @abstractmethod
    async def extract_claims(self, response_text: str) -> List[str]:
        """Decompose generated response text into atomic claims."""
        pass

class BaseNLIVerifier(ABC):
    @abstractmethod
    async def verify_claims(self, claims: List[str], evidence: List[EvidenceSnippet]) -> List[FeedbackClaim]:
        """Verify atomic claims against evidence premises via NLI."""
        pass

class BaseMetricsCalculator(ABC):
    @abstractmethod
    async def compute_metrics(
        self, 
        response_text: str, 
        claims: List[FeedbackClaim], 
        evidence: List[EvidenceSnippet], 
        latency_ms: int,
        prompt_tokens: int,
        completion_tokens: int
    ) -> MetricsBreakdown:
        """Compute evaluation metrics suite."""
        pass
