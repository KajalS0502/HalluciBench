import asyncio
import pytest
from app.pipeline.retriever import KeywordRetriever, get_retriever
from app.schemas.experiment import EvidenceSnippet

def test_retriever_cancer_evidence():
    async def _test():
        retriever = KeywordRetriever()
        evidence = await retriever.retrieve(query="What is cancer and how is malignant cell division treated?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert len(evidence) <= 3
        # First chunk should come from cancer knowledge base
        assert "cancer" in evidence[0].source.lower() or "cancer" in evidence[0].text.lower()
        assert isinstance(evidence[0], EvidenceSnippet)
        assert evidence[0].relevance > 0.1

    asyncio.run(_test())

def test_retriever_diabetes_evidence():
    async def _test():
        retriever = KeywordRetriever()
        evidence = await retriever.retrieve(query="What are the symptoms of type 2 diabetes mellitus?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert "diabetes" in evidence[0].source.lower() or "diabetes" in evidence[0].text.lower()
        assert evidence[0].relevance > 0.1

    asyncio.run(_test())

def test_retriever_metformin_evidence():
    async def _test():
        retriever = KeywordRetriever()
        evidence = await retriever.retrieve(query="What are the contraindications of Metformin with iodinated contrast?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert "metformin" in evidence[0].source.lower() or "metformin" in evidence[0].text.lower()
        assert evidence[0].relevance > 0.1

    asyncio.run(_test())

def test_retriever_empty_or_unmatched_query():
    async def _test():
        retriever = KeywordRetriever()
        # Query with non-matching words
        evidence = await retriever.retrieve(query="xyzqwk nonexistingterm12345", rag_enabled=True, top_k=3)
        assert len(evidence) == 0

    asyncio.run(_test())

def test_retriever_top_k_limit():
    async def _test():
        retriever = KeywordRetriever()
        evidence = await retriever.retrieve(query="diabetes insulin glucose blood treatment", rag_enabled=True, top_k=2)
        assert len(evidence) <= 2

    asyncio.run(_test())

def test_retriever_ranking_order():
    async def _test():
        retriever = KeywordRetriever()
        evidence = await retriever.retrieve(query="cancer malignant tumor treatment surgery chemotherapy radiation", rag_enabled=True, top_k=3)
        assert len(evidence) >= 2
        # Verify descending order of relevance score
        for i in range(len(evidence) - 1):
            assert evidence[i].relevance >= evidence[i+1].relevance

    asyncio.run(_test())

def test_retriever_disabled_rag():
    async def _test():
        retriever = KeywordRetriever()
        evidence = await retriever.retrieve(query="What is cancer?", rag_enabled=False, top_k=3)
        assert len(evidence) == 0

    asyncio.run(_test())
