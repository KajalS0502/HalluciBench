import os
import re
import math
from typing import List, Dict, Tuple
from app.pipeline.base import BaseRetriever
from app.schemas.experiment import EvidenceSnippet
from app.core.config import settings
from app.core.logger import logger

class KeywordRetriever(BaseRetriever):
    """
    Phase 4A Modular Keyword & TF-IDF Retrieval Engine.
    Dynamically loads documents from the knowledge repository, chunks them,
    ranks them by query relevance, and returns Top-K EvidenceSnippets.
    """

    def __init__(self, knowledge_dir: str = None, top_k: int = None):
        self.knowledge_dir = knowledge_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), settings.KNOWLEDGE_BASE_PATH)
        self.top_k = top_k or settings.TOP_K
        self.chunks: List[Dict[str, str]] = []
        self._load_and_chunk_documents()

    def _load_and_chunk_documents(self):
        """Loads text files dynamically from knowledge repository and splits into chunks."""
        self.chunks = []
        if not os.path.exists(self.knowledge_dir):
            logger.warning(f"[Retriever] Knowledge repository directory '{self.knowledge_dir}' does not exist.")
            return

        doc_count = 0
        for filename in sorted(os.listdir(self.knowledge_dir)):
            if filename.endswith(".txt"):
                doc_count += 1
                filepath = os.path.join(self.knowledge_dir, filename)
                doc_slug = os.path.splitext(filename)[0]
                
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()

                # Split document into paragraphs
                paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
                
                for idx, para in enumerate(paragraphs, start=1):
                    chunk_id = f"ev-{doc_slug}-{idx}"
                    source_title = f"{doc_slug.capitalize()} Knowledge Base ({filename})"
                    self.chunks.append({
                        "id": chunk_id,
                        "doc_slug": doc_slug,
                        "source": source_title,
                        "text": para
                    })

        logger.info(f"[Retriever] Loaded {doc_count} documents from '{self.knowledge_dir}'. Split into {len(self.chunks)} chunks.")

    def _score_chunk(self, query_terms: List[str], doc_slug: str, text: str) -> float:
        """Computes TF-IDF & keyword overlap relevance score normalized to [0.0, 1.0]."""
        if not query_terms or not text.strip():
            return 0.0

        text_lower = text.lower()
        text_words = re.findall(r'\w+', text_lower)
        total_words = max(1, len(text_words))

        matched_count = 0
        tf_sum = 0.0

        for term in query_terms:
            term_freq = text_lower.count(term)
            if term_freq > 0:
                matched_count += 1
                tf_sum += (term_freq / total_words)

        if matched_count == 0:
            return 0.0

        # Term coverage ratio
        coverage = matched_count / len(query_terms)
        
        # Document title match boost
        title_boost = 1.3 if any(term in doc_slug for term in query_terms) else 1.0
        
        raw_score = (0.5 * coverage + 0.5 * min(1.0, tf_sum * 10)) * title_boost
        return round(min(1.0, raw_score), 4)

    async def retrieve(
        self, 
        query: str, 
        domain_id: str = "general", 
        rag_enabled: bool = True,
        top_k: int = None
    ) -> List[EvidenceSnippet]:
        """
        Retrieves Top-K relevant evidence snippets for the given query.
        """
        if not rag_enabled:
            logger.info("[Retriever] RAG disabled for query. Returning empty evidence.")
            return []

        k = top_k or self.top_k
        query_clean = query.lower()
        query_words = [w for w in re.findall(r'\b[a-zA-Z]{3,}\b', query_clean) if w not in {"what", "where", "how", "why", "which", "is", "are", "the", "and", "for", "with"}]

        if not query_words:
            logger.warning(f"[Retriever] Query '{query}' yielded no content keywords.")
            return []

        scored_chunks: List[Tuple[float, Dict[str, str]]] = []

        for chunk in self.chunks:
            score = self._score_chunk(query_words, chunk["doc_slug"], chunk["text"])
            if score > 0.05:
                scored_chunks.append((score, chunk))

        # Rank chunks descending by score
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        top_results = scored_chunks[:k]

        logger.info(f"[Retriever] Query: \"{query}\" | Selected Top-{len(top_results)} evidence snippets:")

        evidence_snippets: List[EvidenceSnippet] = []
        for score, chunk in top_results:
            logger.info(f"[Retriever]   Chunk '{chunk['id']}' ({chunk['source']}) | Score: {score:.2f}")
            evidence_snippets.append(
                EvidenceSnippet(
                    id=chunk["id"],
                    source=chunk["source"],
                    text=chunk["text"],
                    relevance=score
                )
            )

        return evidence_snippets


def get_retriever() -> BaseRetriever:
    """
    Factory function returning the configured active retrieval engine.
    Supports KeywordRetriever and VectorRetriever.
    """
    retriever_type = settings.RETRIEVER_TYPE.lower() if settings.RETRIEVER_TYPE else "vector"

    if retriever_type == "keyword":
        return KeywordRetriever()
    elif retriever_type == "vector":
        from app.pipeline.retriever_vector import get_vector_retriever
        return get_vector_retriever()
    else:
        logger.warning(f"[RetrieverFactory] Unknown RETRIEVER_TYPE '{retriever_type}'. Defaulting to VectorRetriever.")
        from app.pipeline.retriever_vector import get_vector_retriever
        return get_vector_retriever()
