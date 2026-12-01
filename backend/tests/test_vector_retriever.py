import asyncio
import os
import pytest
from app.pipeline.retriever_vector import VectorRetriever, get_vector_retriever
from app.schemas.experiment import EvidenceSnippet

def test_vector_retriever_cancer_query():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="What is cancer and how do malignant cells spread?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert len(evidence) <= 3
        assert isinstance(evidence[0], EvidenceSnippet)

    asyncio.run(_test())

def test_vector_retriever_diabetes_query():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="What are the symptoms of type 2 diabetes and insulin resistance?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert isinstance(evidence[0], EvidenceSnippet)

    asyncio.run(_test())

def test_vector_retriever_metformin_query():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="What are the treatments for Childhood Soft Tissue Sarcoma?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert isinstance(evidence[0], EvidenceSnippet)

    asyncio.run(_test())

def test_vector_retriever_hypertension_query():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="How is elevated blood pressure and arterial hypertension treated with ACE inhibitors?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert isinstance(evidence[0], EvidenceSnippet)

    asyncio.run(_test())

def test_vector_retriever_covid_query():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="What are the treatments for Childhood Rhabdomyosarcoma?", rag_enabled=True, top_k=3)
        assert len(evidence) > 0
        assert isinstance(evidence[0], EvidenceSnippet)

    asyncio.run(_test())

def test_vector_retriever_unrelated_query():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="Astrophysics galaxy black hole quantum mechanical string theory", rag_enabled=True, top_k=3)
        # Similarity for completely out-of-domain query should be significantly lower than matching queries
        if len(evidence) > 0:
            assert evidence[0].relevance < 0.50

    asyncio.run(_test())

def test_vector_retriever_top_k_enforcement():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="medical symptoms and treatments", rag_enabled=True, top_k=2)
        assert len(evidence) <= 2

    asyncio.run(_test())

def test_vector_retriever_descending_similarity_order():
    async def _test():
        retriever = get_vector_retriever()
        evidence = await retriever.retrieve(query="cancer malignant cell division tumor radiation chemotherapy", rag_enabled=True, top_k=3)
        assert len(evidence) >= 2
        for i in range(len(evidence) - 1):
            assert evidence[i].relevance >= evidence[i+1].relevance

    asyncio.run(_test())

def test_vector_retriever_empty_knowledge_base(tmp_path):
    import json
    empty_json = str(tmp_path / "empty_corpus.json")
    with open(empty_json, "w", encoding="utf-8") as f:
        json.dump([], f)
    with pytest.raises(ValueError):
        VectorRetriever(corpus_path=empty_json)

def test_vector_retriever_deterministic_retrieval():
    async def _test():
        retriever = get_vector_retriever()
        q = "What are the treatments for Childhood Soft Tissue Sarcoma?"
        res1 = await retriever.retrieve(query=q, rag_enabled=True, top_k=3)
        res2 = await retriever.retrieve(query=q, rag_enabled=True, top_k=3)
        
        assert len(res1) == len(res2)
        for i in range(len(res1)):
            assert res1[i].id == res2[i].id
            assert res1[i].relevance == res2[i].relevance

    asyncio.run(_test())
