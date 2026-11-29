"""
📦 Pydantic модели для Eval Engine
====================================
Структурированные данные = надёжность.

Зачем Pydantic:
1. Type safety — неверный тип → ошибка сразу, не в рантайме
2. Validation — обязательные поля проверяются автоматически
3. Serialization — JSON ↔ объекты без ручного парсинга
4. IDE autocomplete — все поля видны
"""

from pydantic import BaseModel, Field
from enum import Enum
from typing import Optional
from datetime import datetime


# ============================================
# Типы и Enum'ы
# ============================================

class QueryCategory(str, Enum):
    """Категории запросов к боту."""
    TARIFF = "tariff"                # Тарифы и услуги
    BILLING = "billing"              # Биллинг и списания
    SUPPORT = "support"              # Техподдержка
    ACCOUNT = "account"              # Аккаунт и настройки
    POLICY = "policy"                # Политики (возврат, смена)
    UNKNOWN = "unknown"


class Verdict(str, Enum):
    """Вердикт оценки бота."""
    PASSED = "passed"                # Бот ответил правильно
    FAILED = "failed"                # Бот ошибся
    PARTIAL = "partial"              # Частично правильно
    SKIP = "skip"                    # Пропущен (ошибка инфра)


class ErrorType(str, Enum):
    """Классификация ошибок бота (для Debug Analyzer)."""
    RETRIEVAL_ERROR = "retrieval"        # Не нашёл нужный контекст в KB
    REASONING_ERROR = "reasoning"        # Нашёл, но неправильно понял
    ACTION_ERROR = "action"              # Выполнил не то действие
    FORMAT_ERROR = "format"              # Ответ в неверном формате
    HALLUCINATION = "hallucination"      # Выдумал несуществующую информацию
    NO_ERROR = "none"                    # Ошибки нет


# ============================================
# Входные данные
# ============================================

class TestCase(BaseModel):
    """Тестовый кейс — один запрос к боту + ожидания."""
    id: str = Field(..., description="Уникальный ID кейса")
    query: str = Field(..., description="Запрос пользователя (то, что пишут боту)")
    category: QueryCategory = Field(..., description="Категория запроса")
    
    # Ожидания
    expected_intent: Optional[str] = Field(None, description="Ожидаемый intent")
    expected_facts: list[str] = Field(
        default_factory=list,
        description="Ключевые факты, которые ДОЛЖНЫ быть в ответе"
    )
    forbidden_facts: list[str] = Field(
        default_factory=list,
        description="Чего в ответе быть НЕ должно (ловим галлюцинации)"
    )
    
    # Метаданные
    difficulty: str = Field("medium", description="easy / medium / hard")
    description: str = Field("", description="Что проверяем этим кейсом")


class BotResponse(BaseModel):
    """Ответ бота, который оцениваем."""
    query: str = Field(..., description="Исходный запрос")
    answer: str = Field("", description="Текст ответа бота")
    intent_detected: Optional[str] = Field(None, description="Intent, который распознал бот")
    actions_taken: list[str] = Field(default_factory=list, description="Действия бота")
    
    # Технические метрики
    latency_ms: float = Field(0.0, description="Время ответа, мс")
    tokens_used: int = Field(0, description="Токенов потрачено")
    cost_usd: float = Field(0.0, description="Стоимость запроса")
    error_code: Optional[str] = Field(None, description="Код ошибки, если была")


# ============================================
# Результаты оценки
# ============================================

class JudgeScores(BaseModel):
    """Оценки от LLM-as-Judge."""
    correctness: float = Field(0.0, ge=0, le=1, description="Ответ верный?")
    completeness: float = Field(0.0, ge=0, le=1, description="Ответ полный?")
    relevance: float = Field(0.0, ge=0, le=1, description="Ответ по теме?")
    tone: float = Field(0.0, ge=0, le=1, description="Тон адекватный?")
    overall: float = Field(0.0, ge=0, le=1, description="Общая оценка")
    reasoning: str = Field("", description="Объяснение оценок от судьи")


class RagCheck(BaseModel):
    """Проверка RAG: использовал ли бот правильный контекст."""
    expected_context: list[str] = Field(default_factory=list, description="Что должен был найти")
    found_relevant: bool = Field(False, description="Нашёл ли релевантный контекст")
    context_match_score: float = Field(0.0, ge=0, le=1, description="Насколько совпадает")


class DebugAnalysis(BaseModel):
    """Диагноз: ПОЧЕМУ бот ошибся."""
    error_type: ErrorType = Field(ErrorType.NO_ERROR, description="Тип ошибки")
    root_cause: str = Field("", description="Корневая причина (человеческим языком)")
    suggested_fix: str = Field("", description="Что исправить")
    evidence: str = Field("", description="Доказательство (цитата из ответа)")


class EvalResult(BaseModel):
    """Полный результат оценки одного кейса."""
    test_case: TestCase
    bot_response: Optional[BotResponse] = None
    judge_scores: Optional[JudgeScores] = None
    rag_check: Optional[RagCheck] = None
    debug_analysis: Optional[DebugAnalysis] = None
    verdict: Verdict = Field(Verdict.SKIP)
    
    # Экономика
    eval_cost_usd: float = Field(0.0, description="Стоимость этого eval (токены GLM)")
    timestamp: datetime = Field(default_factory=datetime.now)
