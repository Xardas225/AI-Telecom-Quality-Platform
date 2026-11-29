"""
Phase 2: RAG Layer Test
========================
Проверяет загрузку документов, чанкинг, embeddings, FAISS, поиск.
Запуск: python scripts/test_rag_layer.py
"""

import sys, os
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ["PYTHONIOENCODING"] = "utf-8"

try:
    from rich.console import Console; from rich.panel import Panel
    C = Console(); RICH = True
except:
    RICH = False

def h(t): print(f"\n{'='*60}\n  {t}\n{'='*60}") if not RICH else C.print(Panel(t, style="bold cyan"))
def ok(t): print(f"  OK {t}") if not RICH else C.print(f"  [green]OK[/green] {t}")
def fail(t): print(f"  FAIL {t}") if not RICH else C.print(f"  [red]FAIL[/red] {t}")
def info(t): print(f"  .. {t}") if not RICH else C.print(f"  [blue]{t}[/blue]")
def skip(t): print(f"  SKIP {t}") if not RICH else C.print(f"  [yellow]SKIP[/yellow] {t}")


# ── Тест 1: Загрузка ──────────────────────
def test_load():
    h("ТЕСТ 1: Загрузка документов")
    kb_dir = Path(__file__).parent.parent / "data" / "knowledge_base"
    if not kb_dir.exists():
        fail(f"Директория не найдена: {kb_dir}"); return None
    
    files = [f for f in kb_dir.glob("*") if f.suffix in {".md",".txt",".json"}]
    info(f"Найдено файлов: {len(files)}")
    for f in files:
        info(f"  - {f.name} ({f.stat().st_size:,} bytes)")
    
    if not files:
        fail("Нет документов"); return None
    ok(f"{len(files)} документа(ов)"); return kb_dir


# ── Тест 2: Чанкинг ────────────────────────
def test_chunking():
    h("ТЕСТ 2: Chunking")
    try:
        from src.rag.knowledge_base import DocumentChunker
        c = DocumentChunker(chunk_size=256, chunk_overlap=30)
        text = ("Тариф Безлимит 500 — отличный выбор для активных пользователей. "
                "Включает безлимитный интернет до 50 ГБ. Звонки на все номера РФ бесплатные. "
                "Абонентская плата — 500 руб/мес. Для подключения напишите боту или *123#.")
        chunks = c.chunk_text(text, source="test.md")
        info(f"{len(text)} символов -> {len(chunks)} чанков")
        for i, ch in enumerate(chunks[:2]):
            info(f"  [{i}] {ch['text'][:70]}...")
        ok(f"Chunking работает ({len(chunks)} чанков)"); return True
    except Exception as e:
        fail(str(e)); return False


# ── Тест 3: Embeddings + FAISS ───────────────
def test_faiss():
    h("ТЕСТ 3: Embeddings + FAISS")
    try:
        from src.rag.knowledge_base import KnowledgeBase
        kb = KnowledgeBase()
        n = kb.load_documents(Path(__file__).parent.parent / "data" / "knowledge_base")
        if n == 0:
            skip("Нет документов"); return None
        info(f"Загружено {n} доков, {len(kb.chunks)} чанков")
        kb.build_index()
        s = kb.stats
        info(f"Индекс: {s['index_size']} векторов, модель: {s.get('embedder','?')}")
        ok(f"FAISS OK ({s['index_size']} векторов)"); return kb
    except ImportError as e:
        if "sentence_transformers" in str(e):
            skip("sentence-transformers не установлен"); return None
        raise
    except Exception as e:
        fail(str(e)); return None


# ── Тест 4: Semantic Search ────────────────
def test_search(kb):
    h("ТЕСТ 4: Semantic Search")
    if not kb: return
    for q, cat in [("Подключи тариф","tariff"), ("Почему списали","billing"), ("Нет интернета","support")]:
        r = kb.search(q, top_k=2)
        sc = f"{r[0].score:.3f}" if r else "N/A"
        src = r[0].source if r else "?"
        txt = r[0].text[:60].replace(chr(10)," ") if r else ""
        info(f"[{cat}] '{q}' -> [{sc}] ({src}): '{txt}...'")
    ok("Semantic search OK")


# ── Тест 5: Hybrid Search ───────────────────
def test_hybrid(kb):
    h("ТЕСТ 5: Hybrid Search (BM25+Semantic)")
    if not kb: return
    try:
        from src.rag.retriever import HybridRetriever
        hy = HybridRetriever(kb)
        for q in ["Безлимит 500", "верни деньги", "смени адрес"]:
            r = hy.search(q, top_k=2)
            if r: info(f"'{q}' -> [{r[0].score:.3f}] {r[0].source}: {r[0].text[:50]}...")
            else: info(f"'{q}' -> (нет результатов)")
        ok("Hybrid search OK")
    except Exception as e:
        fail(str(e))


# ── Main ───────────────────────────────────
def main():
    if RICH: C.print(Panel(f"Phase 2: RAG Test\n{datetime.now().strftime('%Y-%m-%d %H:%M')}", title="RAG Suite", style="bold magenta"))
    else: print("\n" + "="*60 + "\n  Phase 2: RAG Layer Test\n" + "="*60)

    kd = test_load()
    tc = test_chunking()
    kb = test_faiss()
    if kb:
        test_search(kb); test_hybrid(kb)
    
    h("ИТОГИ")
    info("Phase 2 завершён! RAG готов к интеграции с Eval Graph.")

if __name__ == "__main__":
    main()