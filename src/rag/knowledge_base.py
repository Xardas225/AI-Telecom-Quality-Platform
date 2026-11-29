"""
📚 Knowledge Base — база знаний с FAISS индексом
================================================

Главный класс RAG слоя. Управляет:
- Загрузкой документов из data/knowledge_base/
- Чанкингом (разбиением на куски)
- Индексацией в FAISS
- Поиском (semantic + hybrid)

Использование:
    kb = KnowledgeBase()
    kb.load_from_directory("data/knowledge_base/")
    results = kb.search("Подключи тариф Безлимит", top_k=5)
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Результат поиска по базе знаний."""
    text: str                    # Найденный текст (чанк)
    source: str                  # Имя исходного документа
    chunk_id: int = 0            # Номер чанка в документе
    score: float = 0.0           # Релевантность (0-1)
    metadata: dict = field(default_factory=dict)


class DocumentChunker:
    """Разбивает документы на чанки фиксированного размера с перекрытием."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, source: str = "") -> List[dict]:
        if not text or not text.strip():
            return []
        sentences = self._split_sentences(text)
        return self._merge_sentences_to_chunks(sentences, source)

    def _split_sentences(self, text: str) -> List[str]:
        pattern = r'(?<=[.!?])\s+'
        return [s.strip() for s in re.split(pattern, text) if s.strip() and len(s.strip()) > 10]

    def _merge_sentences_to_chunks(self, sentences: List[str], source: str) -> List[dict]:
        chunks = []
        current_chunk = []
        current_length = 0

        for sent in sentences:
            sent_len = len(sent)
            if current_length + sent_len > self.chunk_size and current_chunk:
                chunks.append({"text": " ".join(current_chunk), "source": source, "chunk_id": len(chunks)})
                # Перекрытие: последние предложения переходят в новый чанк
                overlap_texts, overlap_len = [], 0
                for s in reversed(current_chunk):
                    if overlap_len + len(s) <= self.chunk_overlap:
                        overlap_texts.insert(0, s); overlap_len += len(s)
                    else:
                        break
                current_chunk, current_length = list(overlap_texts), overlap_len
            current_chunk.append(sent); current_length += sent_len

        if current_chunk and len(current_chunk) > 1:
            chunks.append({"text": " ".join(current_chunk), "source": source, "chunk_id": len(chunks)})
        return chunks


class KnowledgeBase:
    """
    База знаний — главный класс RAG слоя.
    
    Lifecycle: Load → Chunk → Embed → Index → Search
    """

    def __init__(self, knowledge_dir: str | Path = None, chunk_size: int = 512, chunk_overlap: int = 50):
        self.knowledge_dir = Path(knowledge_dir) if knowledge_dir else None
        self.chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.embedder = None
        self.index = None
        self.chunks: List[dict] = []
        self._embeddings_matrix = None
        self._is_indexed = False

    def _get_embedder(self):
        if self.embedder is None:
            from .embeddings import LocalEmbedder
            self.embedder = LocalEmbedder()
        return self.embedder

    def load_documents(self, directory: str | Path) -> int:
        """Загружает документы из директории (.md, .txt, .json)."""
        directory = Path(directory)
        if not directory.exists():
            logger.warning(f"Директория не найдена: {directory}")
            return 0

        total_docs = 0
        for filepath in sorted(directory.rglob("*")):
            if filepath.suffix in {".md", ".txt", ".json"}:
                docs = self._load_single_file(filepath)
                self.chunks.extend(docs); total_docs += 1
                logger.info(f"Загружен {filepath.name}: {len(docs)} чанков")

        logger.info(f"Всего: {total_docs} документов, {len(self.chunks)} чанков")
        return total_docs

    def _load_single_file(self, filepath: Path) -> List[dict]:
        content = filepath.read_text(encoding="utf-8").strip()
        if filepath.suffix == ".json":
            try:
                data = json.loads(content)
                if isinstance(data, list):
                    chunks = []
                    for item in data:
                        text = item.get("text", item.get("content", str(item)))
                        chunks.extend(self.chunker.chunk_text(text, source=filepath.name))
                    return chunks
                elif isinstance(data, dict):
                    text = data.get("text", data.get("content", json.dumps(data, ensure_ascii=False)))
                    return self.chunker.chunk_text(text, source=filepath.name)
            except json.JSONDecodeError:
                pass
        return self.chunker.chunk_text(content, source=filepath.name)

    def build_index(self) -> None:
        """Строит FAISS индекс из загруженных чанков."""
        if not self.chunks:
            raise ValueError("Нет загруженных чанков. Сначала вызовите load_documents().")
        
        embedder = self._get_embedder()
        texts = [c["text"] for c in self.chunks]
        logger.info(f"Эмбдинг {len(texts)} чанков...")
        embeddings = embedder.encode(texts)

        import numpy as np; import faiss
        dim = embedder.dimension
        emb_np = np.array(embeddings).astype("float32")
        self.index = faiss.IndexFlatIP(dim)  # Inner Product = cosine для нормализованных
        self.index.add(emb_np)
        self._is_indexed = True
        logger.info(f"FAISS индекс: {self.index.ntotal} векторов, {dim} dims")

    def search(self, query: str, top_k: int = 5, min_score: float = 0.1) -> List[RetrievalResult]:
        """Ищет релевантные чанки по запросу."""
        if not self._is_indexed:
            self.build_index()

        embedder = self._get_embedder()
        q_vec = embedder.encode(query).reshape(1, -1).astype("float32")

        search_k = min(top_k * 2, self.index.ntotal)
        scores, indices = self.index.search(q_vec, search_k)

        results = []; seen = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks): continue
            if float(score) < min_score: continue
            chunk = self.chunks[idx]
            key = chunk["text"][:100]
            if key in seen: continue
            seen.add(key)
            results.append(RetrievalResult(
                text=chunk["text"], source=chunk["source"],
                chunk_id=chunk["chunk_id"], score=float(score),
                metadata={"index": int(idx)},
            ))
            if len(results) >= top_k: break
        return results

    def load_and_index(self, directory: str | Path = None) -> "KnowledgeBase":
        """Загрузка + индексация за один вызов."""
        d = directory or self.knowledge_dir
        if d: self.load_documents(d)
        if self.chunks: self.build_index()
        return self

    @property
    def stats(self) -> dict:
        return {
            "documents": len(set(c["source"] for c in self.chunks)),
            "chunks": len(self.chunks), "indexed": self._is_indexed,
            "index_size": self.index.ntotal if self.index else 0,
            "embedder": self.embedder.model_name if self.embedder else None,
        }