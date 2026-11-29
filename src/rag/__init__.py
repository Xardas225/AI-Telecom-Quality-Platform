# RAG Shared Layer — Retrieval Augmented Generation
"""
Общий слой RAG для Eval и Observability графов.

Компоненты:
    - DocumentLoader: загрузка документов (MD, PDF, TXT)
    - Chunker: разбиение на чанки
    - Embedder: текст → вектор (sentence-transformers)
    - VectorStore: FAISS индекс для поиска
    - Retriever: гибридный поиск (semantic + BM25)
"""

from .knowledge_base import KnowledgeBase
from .retriever import HybridRetriever
from .embeddings import LocalEmbedder

__all__ = ["KnowledgeBase", "HybridRetriever", "LocalEmbedder"]
