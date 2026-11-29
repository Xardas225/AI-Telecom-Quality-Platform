"""
🔍 Hybrid Retriever — гибридный поиск (Semantic + BM25)
========================================================

Комбинирует:
1. **Semantic Search** (FAISS) — по смыслу
2. **BM25** — по ключевым словам

Fusion через Reciprocal Rank Fusion (RRF).
"""

import math
import re
import logging
from collections import Counter, defaultdict
from typing import List

from .knowledge_base import KnowledgeBase, RetrievalResult

logger = logging.getLogger(__name__)


class BM25Retriever:
    """Простой BM25 retriever на чистом Python."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1; self.b = b
        self.doc_freqs = Counter()
        self.doc_lens = []
        self.avg_dl = 0
        self.inverted_index = defaultdict(list)
        self.documents = []
        self._built = False

    def index_documents(self, texts: List[str]) -> None:
        self.documents = texts; n = len(texts)
        for doc_id, text in enumerate(texts):
            tokens = self._tokenize(text); self.doc_lens.append(len(tokens))
            tc = Counter(tokens)
            for token, tf in tc.items():
                self.inverted_index[token].append((doc_id, tf))
                self.doc_freqs[token] += 1
        self.avg_dl = sum(self.doc_lens) / n if n else 1
        self._built = True
        logger.info(f"BM25 индекс: {n} документов")

    def _tokenize(self, text: str) -> List[str]:
        tokens = re.findall(r'[a-zа-яё0-9]+', text.lower())
        stop = {"и","в","на","не","что","с","по","из","за","это","он","она","они","мы","вы",
               "для","от","или","но","если","же","так","как","его","ее","их","к","у","о",
               "об","а","до","при","the","is","are","was","were","be","been","being",
               "have","has","had","do","does","did","will","would","could","should",
               "of","in","to","for","with","at","from","into","during","including",
               "until","against","throughout","despite","towards","upon","concerning"}
        return [t for t in tokens if t not in stop and len(t) > 1]

    def search(self, query: str, top_k: int = 10) -> List[tuple]:
        if not self._built: raise ValueError("Сначала index_documents()")
        tokens = self._tokenize(query)
        scores = defaultdict(float)
        for t in tokens:
            if t not in self.inverted_index: continue
            df = self.doc_freqs[t]
            idf = math.log((len(self.documents) - df + 0.5) / (df + 0.5) + 1)
            for doc_id, tf in self.inverted_index[t]:
                dl = self.doc_lens[doc_id]
                tf_n = (tf * (self.k1+1)) / (tf + self.k1*(1-self.b+self.b*dl/self.avg_dl))
                scores[doc_id] += idf * tf_n
        return sorted(scores.items(), key=lambda x:x[1], reverse=True)[:top_k]


class HybridRetriever:
    """
    Гибридный retriever: Semantic (FAISS) + BM25 → RRF fusion.
    
    Использование:
        hybrid = HybridRetriever(knowledge_base)
        results = hybrid.search("Подключи Безлимит 500", top_k=5)
    """

    RRF_K = 60  # Константа для RRF

    def __init__(self, kb: KnowledgeBase, w_sem: float = 0.6, w_bm25: float = 0.4):
        self.kb = kb; self.w_sem = w_sem; self.w_bm25 = w_bm25
        self.bm25 = BM25Retriever(); self._bm25 = False

    def _ensure_bm25(self):
        if not self._bm25 and self.kb.chunks:
            self.bm25.index_documents([c["text"] for c in self.kb.chunks])
            self._bm25 = True

    def search(self, query: str, top_k: int = 5, min_score: float = 0.05) -> List[RetrievalResult]:
        if not self.kb._is_indexed: self.kb.build_index()
        self._ensure_bm25()

        # Semantic
        sem = self.kb.search(query, top_k=top_k*3, min_score=0.0)
        # BM25
        bm25_raw = self.bm25.search(query, top_k=top_k*3)

        # RRF Fusion
        rrf = defaultdict(float)
        for rank, r in enumerate(sem):
            rrf[r.chunk_id] += self.w_sem * self.RRF_K / (rank + 61)
        for rank, (did, _) in enumerate(bm25_raw):
            cid = self.kb.chunks[did]["chunk_id"]
            rrf[cid] += self.w_bm25 * self.RRF_K / (rank + 61)

        # Финальные результаты
        out = []; seen = set()
        for cid, sc in sorted(rrf.items(), key=lambda x:x[1], reverse=True):
            if cid >= len(self.kb.chunks): continue
            ch = self.kb.chunks[cid]
            pref = ch["text"][:80]
            if pref in seen: continue
            seen.add(pref)
            if sc < min_score: continue
            out.append(RetrievalResult(text=ch["text"], source=ch["source"],
                chunk_id=ch["chunk_id"], score=min(sc,1.0), metadata={"method":"hybrid"}))
            if len(out) >= top_k: break
        return out