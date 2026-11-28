"""
🏗️ AI Telecom Quality Platform — Architecture Dashboard
=====================================================
Визуализация архитектуры проекта через Streamlit.

Запуск:
    streamlit run src/monitoring/architecture_view.py
"""

import streamlit as st
from datetime import datetime

st.set_page_config(
    page_title="AI Telecom — Architecture",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header { font-size: 2.5rem; font-weight: bold; color: #1a73e8; text-align: center; padding: 1rem 0; }
    .component-box { border: 2px solid #e0e0e0; border-radius: 10px; padding: 15px; margin: 10px 0; background: #f8f9fa; }
    .component-box-active { border: 2px solid #4caf50; background: #e8f5e9; }
    .component-box-pending { border: 2px dashed #ff9800; background: #fff3e0; }
</style>
""", unsafe_allow_html=True)

# ============================================
# 📊 Данные
# ============================================
PHASES = [
    {"num": 0, "name": "Скелет + GLM", "status": "done", "desc": "Проектная структура, GLM API"},
    {"num": 1, "name": "PRD + Unit-Экономика", "status": "current", "desc": "Бизнес-метрики, P&L"},
    {"num": 2, "name": "RAG Shared Layer", "status": "future", "desc": "Embeddings, FAISS, hybrid search"},
    {"num": 3, "name": "Eval Graph (LangGraph #1)", "status": "future", "desc": "StateGraph для eval-пайплайна"},
    {"num": 4, "name": "LLM-as-Judge + Метрики", "status": "future", "desc": "GLM как судья, RAGAS-метрики"},
    {"num": 5, "name": "Debug Analyzer", "status": "future", "desc": "Диагностика ошибок бота"},
    {"num": 6, "name": "Red Teaming", "status": "future", "desc": "Prompt injection тесты"},
    {"num": 7, "name": "Observability (LangGraph #2)", "status": "future", "desc": "Processing pipeline live-запросов"},
    {"num": 8, "name": "Monitoring + Economics", "status": "future", "desc": "Трекинг токенов, cost calculator"},
    {"num": 9, "name": "Streamlit Dashboard", "status": "future", "desc": "Визуализация метрик"},
    {"num": 10, "name": "FastAPI + Финализация", "status": "future", "desc": "REST API, Docker"},
]

COMPONENTS = [
    {"name": "Eval & Debug Engine", "tech": "LangGraph StateGraph #1", "phase": "3-6", "status": "pending",
     "desc": "Тестирует бота, находит ошибки, объясняет почему",
     "nodes": ["Test Runner", "RAG Checker", "LLM Judge (GLM)", "Debug Analyzer", "Red Teamer"]},
    {"name": "Observability Pipeline", "tech": "LangGraph StateGraph #2", "phase": "7", "status": "pending",
     "desc": "Мониторит бота в реальном времени",
     "nodes": ["Request Collector", "Response Parser", "Context Enricher", "Anomaly Detector"]},
    {"name": "RAG Shared Layer", "tech": "FAISS + BM25 + sentence-transformers", "phase": "2", "status": "pending",
     "desc": "Поиск по базе знаний",
     "nodes": ["Embeddings", "Vector Store", "Retriever", "Re-ranker"]},
    {"name": "Economics Calculator", "tech": "Python + GLM Pricing", "phase": "8", "status": "pending",
     "desc": "Стоимость запроса, P&L",
     "nodes": ["Token Counter", "Cost Engine", "Margin Calc"]},
    {"name": "Dashboard", "tech": "Streamlit", "phase": "9", "status": "pending",
     "desc": "Визуализация метрик",
     "nodes": ["Overview", "Quality", "Economics", "Live Feed"]},
]

GLM_MODELS = [
    {"model": "glm-5.3-flash", "role": "Router / Простые задачи", "price_in": "Y0.1/M", "price_out": "Y1/M"},
    {"model": "glm-5.3", "role": "Judge / Рассуждения", "price_in": "Y1/M", "price_out": "Y2/M"},
    {"model": "embedding-3 (local)", "role": "RAG Embeddings", "price_in": "FREE", "price_out": "-"},
]

# ============================================
# 🖥️ UI
# ============================================

def phase_icon(s):
    return {"done": "✅", "current": "🔄"}.get(s, "⬜")

def comp_style(s):
    return "component-box-active" if s == "done" else "component-box-pending"


st.markdown('<div class="main-header">🏗️ AI Telecom Quality Platform</div>', unsafe_allow_html=True)
st.markdown("**Architecture & Progress Dashboard**")
st.caption(f"Updated: {datetime.now().strftime('%Y-%m-%d %H:%M')} | [GitHub](https://github.com/Xardas225/AI-Telecom-Quality-Platform)")
st.divider()

col_arch, col_prog = st.columns([2, 1])

with col_arch:
    st.subheader("📐 Architecture")
    st.code("""┌──────────────────────────────────────────────┐
│     AI TELECOM QUALITY PLATFORM           │
│                                              │
│  ┌────────────────┐  ┌───────────────────┐ │
│  │ EVAL & DEBUG   │  │ OBSERVABILITY      │ │
│  │ LangGraph #1   │  │ LangGraph #2       │ │
│  │ • Test Runner  │  │ • Req Collector    │ │
│  │ • LLM Judge    │  │ • Response Parser  │ │
│  │ • RAG Checker  │  │ • Enricher (RAG)  │ │
│  │ • Debug Analyz │  │ • Anomaly Detect  │ │
│  └───────┬────────┘ └───────┬───────────┘ │
│          └────────┬────────┘                │
│                   ▼                         │
│     ┌──────────────────────┐               │
│     │ SHARED SERVICES      │               │
│     │ RAG(FAISS) + Econ    │               │
│     └──────────┬───────────┘               │
│               ▼                           │
│     ┌──────────────────────┐               │
│     │ DASHBOARD(Streamlit) │               │
│     └──────────────────────┘               │
└──────────────────────────────────────────────┘""", language=None)

with col_prog:
    st.subheader("📋 Progress")
    done = sum(1 for p in PHASES if p["status"] == "done")
    total = len(PHASES)
    st.progress(done / total, text=f"{done}/{total} ({done*100//total}%)")
    for p in PHASES:
        i = phase_icon(p["status"])
        color = {"done": "green", "current": "orange"}.get(p["status"], "gray")
        mark = "**" if p["status"] in ("done", "current") else ""
        st.markdown(f'<span style="color:{color}">{i} Phase {p["num"]}: {mark}{p["name"]}{mark}</span>', unsafe_allow_html=True)
        if p["status"] == "current":
            st.caption(f"_{p['desc']}_")

st.divider()
st.subheader("🧩 Components")
for i in range(0, len(COMPONENTS), 3):
    cols = st.columns(3)
    for j in range(3):
        if i + j < len(COMPONENTS):
            c = COMPONENTS[i + j]
            with cols[j]:
                st.markdown(f'<div class="{comp_style(c["status"])}">', unsafe_allow_html=True)
                st.markdown(f"### {c['name']}")
                st.caption(f"`{c['tech']}` | Phase {c['phase']}")
                st.write(c['desc'])
                for n in c['nodes']:
                    st.caption(f"- {n}")
                st.markdown('</div>', unsafe_allow_html=True)

st.divider()
col_m, col_s = st.columns(2)

with col_m:
    st.subheader("🤖 GLM Models — Fallback Strategy")
    for m in GLM_MODELS:
        with st.expander(f"**{m['model']}** — {m['role']}"):
            st.write(f"| **Price in** | {m['price_in']} |")
            st.write(f"| **Price out** | {m['price_out']} |")
    st.info("**Fallback Chain:** Flash -> Primary -> Human (HITL)")

with col_s:
    st.subheader("🛠️ Tech Stack")
    for cat, tech in [
        ("Orchestration", "LangGraph StateGraph"),
        ("LLM", "GLM / ZhipuAI (OpenAI-compatible)"),
        ("Embeddings", "sentence-transformers (local)"),
        ("Vector Store", "FAISS IndexFlatIP"),
        ("Search", "BM25 + Semantic Hybrid"),
        ("API", "FastAPI async"),
        ("Dashboard", "Streamlit"),
        ("Validation", "Pydantic v2"),
        ("Evaluation", "RAGAS + LLM-as-Judge"),
    ]:
        st.markdown(f"**{cat}:** `{tech}`")

st.divider()
st.subheader("🔄 Data Flows")
col_f1, col_f2 = st.columns(2)
with col_f1:
    st.code("""Eval Flow:
Test Case -> [Bot] -> Response
                    |
      +-----------------------+
      | EVAL GRAPH (LangGraph)  |
      | RAG Check -> Judge(GLM)  |
      | Pass? -> Debug Analysis  |
      +-----------------------+
              |
        Eval Report""", language=None)
with col_f2:
    st.code("""Observability Flow:
User Query -> [Bot]
                 |
  +----------------------------+
  | OBSERVABILITY (LangGraph)   |
  | Log->Parse->Enrich(RAG)     |
  | Quality|Cost|Latency        |
  | Anomaly? -> Alert/Store     |
  +----------------------------+
              |
       Dashboard""", language=None)

st.divider()
st.caption("""
**AI Telecom Quality Platform** - Eval & Observability for telecom chatbot.
:star2: NOT another bot! Quality Lab that makes existing bot better.
GitHub: [Xardas225/AI-Telecom-Quality-Platform](https://github.com/Xardas225/AI-Telecom-Quality-Platform)
""")
