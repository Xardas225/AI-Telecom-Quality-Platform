"""
🤖 Mock Bot — имитация существующего телеком-чат-бота
======================================================

ЗАЧЕМ: Нет доступа к реальному боту, но нужен "подопытный".

РЕАЛИЗМ: Повторяет архитектуру реального бота:
    query -> intent -> RAG search -> LLM generate -> answer

БАГИ (намеренные — как у реального):
- Bug #1 RETRIEVAL: находит НЕ тот контекст
- Bug #2 INTENT: неверно классифицирует запросы
- Bug #3: иногда не понимает запрос

Именно эти баги будет находить наш Eval Engine!
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.settings import settings
from src.models.eval_models import BotResponse


class MockTelecomBot:
    """
    Имитация телеком-бота с реалистичными багами.
    query -> intent -> RAG -> GLM -> answer
    """

    def __init__(self, kb=None, buggy: bool = True):
        self.kb = kb
        self.buggy = buggy
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=settings.zhipuai_api_key,
                base_url=settings.zhipuai_base_url,
            )
        return self._client

    # ─── НОДА 1: Intent Classification ─────────────
    def _classify_intent(self, query: str) -> str:
        """
        Простая классификация (как у реального бота).
        BUG #2: "медленный интернет" путается со "скоростью тарифа".
        """
        q = query.lower()

        # BUG #2: намеренная ошибка
        if self.buggy and "медленн" in q:
            return "tariff_speed_question"  # НЕВЕРНО!

        if "подключи" in q and "тариф" in q: return "connect_tariff"
        if "какой" in q and "тариф" in q: return "get_current_tariff"
        if "сменить" in q or "смени" in q:
            if "тариф" in q: return "change_tariff"
            if "пароль" in q: return "change_password"
            if "адрес" in q: return "change_address"
            return "change_unknown"
        if "списал" in q or "списание" in q: return "billing_inquiry"
        if "детализ" in q: return "get_detailed_usage"
        if "нет интернета" in q: return "internet_troubleshooting"
        if "вернуть" in q or "возврат" in q: return "refund_request"
        if "роутер" in q and ("не включ" in q or "не горит" in q): return "hardware_issue"
        if "сколько" in q or "стоит" in q or "что такое" in q: return "tariff_info"
        if "пароль" in q: return "change_password"
        return "unknown"

    # ─── НОДА 2: RAG Retrieval ─────────────────────
    def _retrieve_context(self, query: str, intent: str) -> str:
        """
        Поиск в KB.
        BUG #1: на billing запросы ищет по ТЕРИФАМ (не по биллингу)!
        """
        if self.kb is None:
            return "Контекст не найден (KB не подключена)"

        # BUG #1: намеренно ищем не то
        if self.buggy and intent == "billing_inquiry":
            results = self.kb.search("тариф цена стоимость", top_k=2)

    # ─── НОДА 3: Ответ через GLM ────────────────────
    def respond(self, query: str) -> BotResponse:
        """
        Полный цикл: intent -> retrieve -> generate.
        Возвращает BotResponse с метриками.
        """
        start_time = time.time()

        # 1. Intent
        intent = self._classify_intent(query)

        # 2. RAG
        context = self._retrieve_context(query, intent)

        # 3. Генерация через GLM
        answer = self._generate_answer(query, intent, context)

        # 4. Метрики
        latency_ms = (time.time() - start_time) * 1000
        tokens_used = len(query.split()) + len(answer.split())
        cost_usd = tokens_used * 0.000001

        return BotResponse(
            query=query,
            answer=answer,
            intent_detected=intent,
            actions_taken=[],
            latency_ms=round(latency_ms, 1),
            tokens_used=tokens_used,
            cost_usd=round(cost_usd, 6),
        )

    def _generate_answer(self, query: str, intent: str, context: str) -> str:
        """Генерирует ответ через GLM (OpenAI-compatible)."""
        client = self._get_client()

        system_prompt = f"""Ты — чат-бот телеком-оператора. Отвечай на запрос клиента.

Intent (распознан): {intent}

Контекст из базы знаний:
{context}

Правила:
- Отвечай кратко и по делу
- Используй ТОЛЬКО информацию из контекста
- Если контекста недостаточно — скажи это честно
- Предлагай конкретные действия"""

        try:
            response = client.chat.completions.create(
                model="glm-5.3-flash",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                temperature=0.7,
                # НЕ ставим max_tokens: GLM internal reasoning + answer
                # обрезаются вместе → битые ответы
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"[ОШИБКА БОТА]: {e}"
        else:
            results = self.kb.search(query, top_k=3)

        if not results:
            return "Контекст не найден"
        return "\n---\n".join([f"[{r.source}] {r.text}" for r in results])