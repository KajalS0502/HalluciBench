import pytest
from app.core.config import settings
from app.schemas.experiment import EvidenceSnippet
from scripts.run_medquad_benchmark import build_rag_prompt

def test_prerun_safety_settings():
    """Confirms MockProvider fallback is disabled."""
    assert settings.ENABLE_FALLBACK_TO_MOCK is False

def test_rag_prompt_formatting():
    snippets = [
        EvidenceSnippet(id="ev-1", source="Source A", text="Diabetes is a metabolic disorder.", relevance=0.8),
        EvidenceSnippet(id="ev-2", source="Source B", text="Insulin lowers blood glucose.", relevance=0.7)
    ]
    prompt = build_rag_prompt("What is diabetes?", snippets)

    assert "Retrieved Context:" in prompt
    assert "Diabetes is a metabolic disorder." in prompt
    assert "Insulin lowers blood glucose." in prompt
    assert "Question: What is diabetes?" in prompt
