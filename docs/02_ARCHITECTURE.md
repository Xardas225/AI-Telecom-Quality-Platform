# 🏗️ 02 — Техническая Архитектура

> **Версия:** 0.1 | **Стек:** LangGraph + GLM (ZhipuAI) + FAISS + Streamlit

---

## 1. Общая архитектура

```
┌─────────────────────────────────────────────────────────────┐
│                AI TELECOM QUALITY PLATFORM                 │
│                                                             │
│  ┌──────────────────────┐  ┌───────────────────────────┐   │
│  │   EVAL & DEBUG       │  │   OBSERVABILITY            │   │
│  │   ENGINE             │  │   PIPELINE (Phase 7)       │   │
│  │   LangGraph #1       │  │   LangGraph #2             │   │
│  │                      │  │                           │   │
│  │  • Test Runner       │  │  • Request Collector       │   │
│  │  • LLM Judge (GLM)   │  │  • Response Parser         │   │
│  │  • RAG Checker       │  │  • Context Enricher (RAG)  │   │
│  │  • Debug Analyzer    │  │  • Anomaly Detector        │   │
│  │  • Red Teamer (P6)   │  │                           │   │
│  └──────────┬───────────┘  └─────────────┬─────────────┘   │
│             │                            │                  │
│             └────────────┬───────────────┘                  │
│                          ▼                                  │
│  ┌────────────────────────────────────────────────────┐    │
│  │              SHARED SERVICES                       │    │
│  │                                                    │    │
│  │  📚 RAG Layer: embeddings + FAISS + hybrid search │    │
│  │  💰 Economics: cost tracking, P&L                 │    │
│  │  📦 Pydantic Models: type-safe данные              │    │
│  └───────────────────────┬────────────────────────────┘    │
│                          ▼                                  │
│  ┌────────────────────────────────────────────────────┐    │
│  │  📊 DASHBOARD (Streamlit): метрики, экономика,     │    │
│  │     live feed, debug reports                       │    │
│  └────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
```

**Ключевой принцип:** НЕ строим нового бота. Строим **систему измерения** существующего.

---

## 2. LangGraph Eval Graph (Graph #1)

### 2.1 Схема графа

```
START
  │
  ▼
[load_case] ─── Загружает TestCase из датасета
  │
  ▼
[call_bot] ──── Вызывает бота (Mock с багами / реальный API)
  │
  ▼
[check_rag] ─── RAG-проверка: expected facts в ответе?
  │
  ▼
[llm_judge] ─── GLM судья v2: rubric + few-shot + галлюцинации
  │
  ▼
[decide] ────── Вердикт: passed (≥0.7) / partial (≥0.4) / failed
  │
  ├── passed/partial ──► [record_pass] ─┐
  │                                      ├──► [report] ──► END
  └── failed ──────────► [debug_analyze]─┘
                           │
                           ▼
                    Классификация root cause:
                    • RETRIEVAL_ERROR (RAG не нашёл)
                    • REASONING_ERROR (intent mismatch)
                    • ACTION_ERROR / FORMAT_ERROR / HALLUCINATION
```

### 2.2 Почему LangGraph, а не обычный Python?

| Проблема | Обычный код | LangGraph |
|----------|-------------|-----------|
| Условные переходы | `if/else` spaghetti | `add_conditional_edges` |
| Состояние между шагами | Глобальные переменные | TypedDict state |
| Циклы (retry) | While + флаги | Edge на предыдущую ноду |
| Наблюдаемость | print'ы | Tracing через ноды |
| HITL (Phase 7+) | Сложно | `interrupt_before` |

**Главное:** conditional edge `decide → debug_analyze` — это ядро продукта.
Когда бот ошибся, мы НЕ просто пишем "FAIL" — мы идём в диагностику.

### 2.3 State (сердце графа)

```python
class EvalState(TypedDict):
    test_case: dict              # Вход: TestCase
    bot_response: Optional[dict] # Результат call_bot
    rag_check: Optional[dict]    # Результат check_rag
    judge_scores: Optional[dict] # Результат llm_judge
    debug_analysis: Optional[dict] # Только для failed
    verdict: str                 # passed/partial/failed
    final_result: Optional[dict] # Собранный EvalResult
```

**Паттерн:** каждая нода возвращает **частичное обновление**:
```python
def llm_judge(state) -> dict:
    scores = judge_response(...)
    return {"judge_scores": scores.model_dump()}  # Только этот ключ!
```
LangGraph сам мержит обновления в state. Ноды изолированы и переиспользуемы.

---

## 3. RAG Shared Layer

### 3.1 Компоненты

```
Документы KB (.md/.txt/.json)
    │
    ▼
DocumentChunker ─── Разбиение по предложениям, чанки ~512 симв.
    │                с перекрытием ~50 симв.
    ▼
LocalEmbedder ───── sentence-transformers
    │              paraphrase-multilingual-MiniLM-L12-v2
    │              384 измерения, RU/EN/CN, offline, бесплатно
    ▼
FAISS IndexFlatIP ─ Inner Product = cosine (векторы L2-нормализованы)
    │
    ▼
KnowledgeBase.search() ─── Semantic search
    +
BM25Retriever ─── Ключевые слова (чистый Python, RU/EN stopwords)
    │
    ▼
HybridRetriever ── RRF fusion: 60% semantic + 40% BM25
```

### 3.2 Почему гибридный поиск?

**Наблюдение из Phase 2 (реальные цифры):**

| Запрос | Semantic | Hybrid (RRF) |
|--------|----------|--------------|
| "верни деньги" | 0.185 ❌ (нашёл про тарифы) | **0.984** ✅ (возврат средств) |
| "Безлимит 500" | — | **0.984** ✅ |
| "смени адрес" | — | **0.984** ✅ |

**Вывод:** semantic понимает смысл, BM25 ловит точные ключевые слова.
RRF (Reciprocal Rank Fusion) объединяет ранги:

```
score(doc) = w_sem × 60/(rank_sem + 61) + w_bm25 × 60/(rank_bm25 + 61)
```

### 3.3 Почему локальные embeddings, а не GLM API?

| Критерий | Local (sentence-transformers) | API (GLM embedding) |
|----------|------------------------------|---------------------|
| Стоимость | ¥0 | ¥0.5/1M tokens |
| Latency | ~5ms (CPU) | ~100-200ms (сеть) |
| Приватность | Данные не выходят | Отправляются на сервер |
| Availability | 100% offline | Зависит от API |
| Quality | Отлично для RU | Отлично |

**Trade-off:** API embeddings консистентнее по качеству, но для
eval-платформы (тысячи запросов) локальная модель экономит
значительные деньги при равном качестве на RU-языке.

---

## 4. Модели данных (Pydantic)

```
TestCase ──────► что тестируем
   │ id, query, category
   │ expected_facts, forbidden_facts
   ▼
BotResponse ───► что ответил бот
   │ answer, intent_detected, latency_ms, cost_usd
   ▼
JudgeScores ───► как оценил судья
   │ correctness, completeness, relevance, tone, overall
   ▼
DebugAnalysis ─► почему ошибся
   │ error_type, root_cause, suggested_fix, evidence
   ▼
EvalResult ────► итог (всё вместе + verdict + cost)
```

**Enum'ы:**
- `QueryCategory`: tariff / billing / support / account / policy
- `Verdict`: passed / partial / failed / skip
- `ErrorType`: retrieval / reasoning / action / format / hallucination

**Зачем Pydantic:** validation при создании (ошибка на входе, не в рантайме),
`.model_dump()` для JSON, IDE autocomplete, документация схемы бесплатно.

---

## 5. GLM Интеграция (ZhipuAI)

### 5.1 OpenAI-совместимость

```python
client = OpenAI(
    api_key=settings.zhipuai_api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4",  # ← единственное отличие
)
response = client.chat.completions.create(model="glm-5.3", ...)
```

**Выигрыш:** вся экосистема OpenAI SDK работает из коробки.
Смена провайдера = смена `base_url` + `api_key`.

### 5.2 Стратегия моделей

| Модель | Роль | Цена (¥/1M tokens) |
|--------|------|--------------------|
| `glm-5.3-flash` | Mock Bot (имитация клиента) | in: 0.1, out: 1 |
| `glm-5.3` | LLM-as-Judge (оценка) | in: 1, out: 2 |

**Fallback chain:** flash (быстро/дёшево) → primary (качественно) → human (HITL).

### 5.3 🔥 Найденные баги GLM (важные находки!)

#### Баг #1: max_tokens + internal reasoning = пустой ответ

```
Симптом: max_tokens=400, response_format=json_object
         → ответ = "{" (1 символ!)
         → finish_reason = "length"
         → usage.completion_tokens = 400 (?!)

Причина: GLM-5.3 имеет internal reasoning (thinking tokens ПЕРЕД ответом).
         max_tokens режет ВСЁ вместе: thinking + answer.
         Токены уходят на thinking, на ответ не остаётся.

Fix: НЕ ставить max_tokens для GLM-5.3.
     + Robust JSON parsing (4 fallback уровня).
```

**Урок:** LLM API не стандартизированы до конца. Даже "OpenAI-compatible"
имеет поведенческие отличия. Тестируйте edge cases!

#### Баг #2: Rate limits (реальность production)

```
429: "已达到 5 小时限制" (5-hour token limit reached)

Наша защита:
- Bot: try/except → "[ОШИБКА БОТА]: 429" → не падает
- Judge: try/except → JudgeScores(0, "error") → не падает
- Граф: продолжает выполнение → все кейсы завершены

Урок: Rate limit — не исключение, а НОРМАЛЬНОЕ состояние.
Система должна деградировать gracefully, не падать.
```

### 5.4 Robust JSON parsing (для LLM ответов)

```python
def _parse_json_robust(raw: str) -> dict:
    # 1. json.loads напрямую
    # 2. Извлечь {...} regex'ом
    # 3. Починить обрезанный JSON (добавить "})
    # 4. Regex по ключам ("correctness": 0.8)
    # 5. Fallback: {"reasoning": "PARSE_FAILED: ..."}
```

**Принцип:** LLM — вероятностная система. JSON может быть обрезан,
загрязнён, с trailing comma. Парсинг — multi-level, никогда не throw.

---

## 6. Технологический стек (итог)

| Слой | Технология | Почему (one-liner для интервью) |
|------|-----------|--------------------------------|
| Оркестрация | LangGraph 1.2 | Циклы + состояние + conditional edges — цепочки не дают |
| LLM | GLM (ZhipuAI) | OpenAI-compatible, дёшево, доступен |
| Judge | GLM-5.3 + rubric | Строгая шкала + few-shot калибровка |
| Embeddings | sentence-transformers | Бесплатно, offline, RU-поддержка |
| Vector Store | FAISS IndexFlatIP | Локальный, IP=cosine для L2-нормализованных |
| Поиск | Hybrid (RRF) | Semantic miss 0.185 → Hybrid hit 0.984 |
| Валидация | Pydantic v2 | Type-safety + .model_dump() |
| Dashboard | Streamlit | Быстрая визуализация без фронтенда |
| API | FastAPI | Async + auto-docs (Phase 10) |

---

## 7. Статус фаз

| Phase | Компонент | Статус |
|-------|-----------|--------|
| 0 | Скелет + GLM | ✅ 5/5 тестов |
| 1 | PRD + P&L | ✅ payback 4 часа, ¥594K/мес |
| 2 | RAG Layer | ✅ hybrid search 0.984 |
| 3 | Eval Graph | ✅ 12 кейсов, баги найдены |
| 4 | Judge v2 + Metrics | ✅ rubric + robust parsing |
| 5 | Debug Analyzer v2 (LLM) | ⏳ ждёт rate limit |
| 6 | Red Teaming | ⬜ |
| 7 | Observability Graph | ⬜ |
| 8 | Monitoring + Economics | ⬜ |
| 9 | Streamlit Dashboard | ⬜ (частично: architecture_view) |
| 10 | FastAPI + Docker | ⬜ |
