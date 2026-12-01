import os
import json
import re
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
from app.pipeline.base import BaseRetriever
from app.schemas.experiment import EvidenceSnippet
from app.core.config import settings
from app.core.logger import logger

_vector_retriever_instance: Optional["VectorRetriever"] = None

class VectorRetriever(BaseRetriever):
    """
    Phase 4B Semantic Vector Retrieval Engine using Sentence Transformers and In-Memory Cosine Search.
    Loads MedQuAD corpus JSON, pre-computes and caches document chunk embeddings in memory for fast execution.
    """

    def __init__(self, corpus_path: str = None, top_k: int = None):
        backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        configured_path = corpus_path or getattr(settings, "MEDQUAD_CORPUS_PATH", "data/medquad/benchmark/medquad_pilot_corpus.json")
        
        if not os.path.isabs(configured_path):
            self.corpus_path = os.path.join(backend_dir, configured_path)
        else:
            self.corpus_path = configured_path

        self.top_k = top_k or settings.VECTOR_TOP_K
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.model = None

        self._load_and_index_documents()

    def _load_and_index_documents(self):
        """Loads MedQuAD JSON corpus and pre-computes normalized vector embeddings."""
        self.chunks = []

        if not os.path.exists(self.corpus_path):
            error_msg = f"[VectorRetriever] CRITICAL: MedQuAD corpus file not found at '{self.corpus_path}'. Synthetic .txt fallback is disabled."
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        try:
            with open(self.corpus_path, "r", encoding="utf-8") as f:
                corpus_data = json.load(f)
        except Exception as e:
            error_msg = f"[VectorRetriever] CRITICAL: Failed to parse MedQuAD corpus JSON at '{self.corpus_path}': {e}"
            logger.error(error_msg)
            raise ValueError(error_msg) from e

        if not isinstance(corpus_data, list) or len(corpus_data) == 0:
            error_msg = f"[VectorRetriever] CRITICAL: MedQuAD corpus at '{self.corpus_path}' is empty or invalid JSON array."
            logger.error(error_msg)
            raise ValueError(error_msg)

        for item in corpus_data:
            chunk_id = item.get("id", "")
            source = item.get("source", "MedQuAD")
            text = item.get("text", "")
            metadata = item.get("metadata", {})
            focus = metadata.get("focus", "MedQuAD") if isinstance(metadata, dict) else "MedQuAD"

            self.chunks.append({
                "id": chunk_id,
                "doc_slug": focus,
                "source": source,
                "text": text,
                "metadata": metadata
            })

        logger.info(f"[Retriever] Loaded {len(self.chunks)} MedQuAD corpus chunks from '{self.corpus_path}'.")

        # Load Sentence Transformer model
        logger.info(f"[Retriever] Loading Sentence Transformer model '{settings.EMBEDDING_MODEL_NAME}'...")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)
        logger.info(f"[Retriever] Sentence Transformer model '{settings.EMBEDDING_MODEL_NAME}' loaded.")

        # Compute and cache embeddings in memory
        texts = [chunk["text"] for chunk in self.chunks]
        logger.info(f"[Retriever] Computing vector embeddings for {len(texts)} MedQuAD document chunks...")
        self.embeddings = self.model.encode(texts, batch_size=settings.VECTOR_BATCH_SIZE, normalize_embeddings=True)
        logger.info(f"[Retriever] Indexed {len(self.chunks)} MedQuAD document chunks. Computed and cached embeddings in memory.")

    async def retrieve(
        self, 
        query: str, 
        domain_id: str = "general", 
        rag_enabled: bool = True,
        top_k: int = None
    ) -> List[EvidenceSnippet]:
        """
        Computes query embedding and performs cosine similarity search over cached chunk embeddings.
        Returns Top-K EvidenceSnippet objects ranked by semantic similarity.
        """
        if not rag_enabled:
            logger.info("[Retriever] RAG disabled for query. Returning empty evidence.")
            return []

        if not query or not query.strip():
            logger.warning("[Retriever] Empty query provided. Returning empty evidence.")
            return []

        if not self.chunks or self.embeddings is None or len(self.embeddings) == 0:
            logger.warning("[Retriever] Vector index is empty. Returning empty evidence.")
            return []

        k = top_k or self.top_k
        logger.info(f"[Retriever] Embedding query: \"{query}\"")

        # Encode query to unit vector
        query_vec = self.model.encode(query, normalize_embeddings=True)

        # Cosine similarity over normalized unit vectors = dot product
        cosine_sims = np.dot(self.embeddings, query_vec)

        # Rank indices descending by similarity score
        ranked_indices = np.argsort(cosine_sims)[::-1]

        results: List[EvidenceSnippet] = []
        logger.info(f"[Retriever] Retrieved Top-{k} semantic matches from MedQuAD corpus:")

        for idx in ranked_indices:
            similarity = float(cosine_sims[idx])
            
            # Enforce top_k limit
            if len(results) >= k:
                break

            chunk = self.chunks[idx]
            relevance_score = round(max(0.0, min(1.0, similarity)), 4)

            logger.info(
                f"[Retriever]   Chunk '{chunk['id']}' ({chunk['source']}) | "
                f"Similarity: {relevance_score:.4f}"
            )

            results.append(
                EvidenceSnippet(
                    id=chunk["id"],
                    source=chunk["source"],
                    text=chunk["text"],
                    relevance=relevance_score
                )
            )

        return results


def get_vector_retriever() -> VectorRetriever:
    """
    Factory helper returning singleton instance of VectorRetriever.
    Ensures document embedding indexing occurs only once upon startup.
    """
    global _vector_retriever_instance
    if _vector_retriever_instance is None:
        _vector_retriever_instance = VectorRetriever()
    return _vector_retriever_instance
