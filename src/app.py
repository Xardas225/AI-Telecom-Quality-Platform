"""
🚀 AI Telecom Quality Platform — FastAPI Application
====================================================

Entry point для REST API.

Endpoints (будут добавлены по фазам):
    Phase 7+:  /api/v1/eval/run          — Запуск eval-пайплайна
               /api/v1/eval/results      — Результаты оценки
               /api/v1/obs/events         — Observability события
               /api/v1/obs/anomalies      — Обнаруженные аномалии
               /api/v1/economics/cost     — Расчёт стоимости
               /api/v1/health             — Health check

Как запустить:
    uvicorn src.app:app --reload --port 8000

Документация (автоматическая):
    http://localhost:8000/docs        — Swagger UI
    http://localhost:8000/redoc       — ReDoc
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


# ============================================
# 📦 Создаём FastAPI приложение
# ============================================
app = FastAPI(
    title="AI Telecom Quality Platform",
    version="0.1.0",
    description=(
        "Eval & Observability System для телеком-чат-бота. "
        "Built with LangGraph + GLM."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — разрешаем запросы с фронтенда (Streamlit dashboard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В проде — конкретные домены!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# 🔌 Endpoints
# ============================================

@app.get("/")
async def root():
    """Корневой endpoint — информация о сервисе."""
    return {
        "service": "AI Telecom Quality Platform",
        "version": "0.1.0",
        "phase": "0 — Skeleton",
        "status": "🏗️ Under construction",
        "docs": "/docs",
    }


@app.get("/health")
async def health_check():
    """Health check для мониторинга."""
    return {"status": "healthy", "phase": 0}


@app.get("/api/v1/info")
async def info():
    """Информация о платформе и её компонентах."""
    return {
        "name": "AI Telecom Quality Platform",
        "components": {
            "eval_engine": {"status": "🔧 In development", "langgraph_graph": True},
            "observability": {"status": "🔧 In development", "langgraph_graph": True},
            "rag_layer": {"status": "🔧 In development", "backend": "FAISS"},
            "dashboard": {"status": "🔧 In development", "tech": "Streamlit"},
        },
        "llm": {
            "provider": "ZhipuAI (GLM)",
            "models": ["glm-5.3-flash", "glm-5.3", "embedding-3"],
        },
    }


# ============================================
# 🏃 Запуск (для разработки)
# ============================================
if __name__ == "__main__":
    import uvicorn

    print("🚀 Starting AI Telecom Quality Platform...")
    print("   Docs: http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
