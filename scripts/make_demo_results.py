"""Создаёт demo eval_results.json из реальных данных Phase 3 прогона."""
import json
from pathlib import Path
from datetime import datetime, timedelta

DEMO = {
    "timestamp": (datetime.now() - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
    "total": 12,
    "results": [
        {"test_case": {"id": "TC-001", "query": "Подключи мне тариф Безлимит 500", "category": "tariff", "difficulty": "easy"},
         "bot_response": {"intent_detected": "connect_tariff", "latency_ms": 4210, "cost_usd": 0.0001, "answer": "К сожалению, у меня сейчас нет информации о тарифе..."},
         "judge_scores": {"overall": 0.55, "correctness": 0.4, "completeness": 0.0, "relevance": 0.9, "tone": 0.9, "reasoning": "USELESS: бот не дал фактов"},
         "rag_check": {"context_match_score": 1.0, "found_relevant": True},
         "debug_analysis": {"error_type": "reasoning", "root_cause": "Контекст найден, но ответ бесполезен", "suggested_fix": "Промпт для генерации"},
         "verdict": "partial", "eval_cost_usd": 0.001},

        {"test_case": {"id": "TC-002", "query": "Какой у меня сейчас тариф?", "category": "tariff", "difficulty": "easy"},
         "bot_response": {"intent_detected": "get_current_tariff", "latency_ms": 3890, "cost_usd": 0.0001, "answer": "К сожалению, нет доступа к данным вашего тарифа..."},
         "judge_scores": {"overall": 0.55, "correctness": 0.4, "completeness": 0.0, "relevance": 0.8, "tone": 1.0, "reasoning": "USELESS"},
         "rag_check": {"context_match_score": 1.0, "found_relevant": True},
         "debug_analysis": {"error_type": "reasoning", "root_cause": "Нет доступа к персональным данным", "suggested_fix": "API интеграция"},
         "verdict": "partial", "eval_cost_usd": 0.001},

        {"test_case": {"id": "TC-003", "query": "Сменить тариф на дешевле", "category": "tariff", "difficulty": "medium"},
         "bot_response": {"intent_detected": "change_tariff", "latency_ms": 4520, "cost_usd": 0.0001, "answer": "Через приложение или боту..."},
         "judge_scores": {"overall": 0.65, "correctness": 0.7, "completeness": 0.5, "relevance": 0.8, "tone": 0.9, "reasoning": "GOOD частично"},
         "rag_check": {"context_match_score": 0.5, "found_relevant": True},
         "verdict": "partial", "eval_cost_usd": 0.001},

        {"test_case": {"id": "TC-004", "query": "Почему списали 500 рублей?", "category": "billing", "difficulty": "medium"},
         "bot_response": {"intent_detected": "billing_inquiry", "latency_ms": 4100, "cost_usd": 0.0001, "answer": "Нет доступа к деталям счёта..."},
         "judge_scores": {"overall": 0.35, "correctness": 0.4, "completeness": 0.0, "relevance": 0.5, "tone": 0.5, "reasoning": "USELESS"},
         "rag_check": {"context_match_score": 1.0, "found_relevant": True},
         "debug_analysis": {"error_type": "retrieval", "root_cause": "BUG#1: billing запрос искал по тарифам!", "suggested_fix": "Исправить retrieval query"},
         "verdict": "failed", "eval_cost_usd": 0.001},

        {"test_case": {"id": "TC-005", "query": "Детализация по номеру за месяц", "category": "billing", "difficulty": "easy"},
         "bot_response": {"intent_detected": "get_detailed_usage", "latency_ms": 3950, "cost_usd": 0.0001, "answer": "Приложение → Финансы → Детализация, или *102#"},
         "judge_scores": {"overall": 0.85, "correctness": 0.9, "completeness": 0.8, "relevance": 0.9, "tone": 0.9, "reasoning": "GOOD"},
         "rag_check": {"context_match_score": 0.5, "found_relevant": True},
         "verdict": "passed", "eval_cost_usd": 0.001},

        {"test_case": {"id": "TC-006", "query": "Нет интернета после грозы", "category": "support", "difficulty": "medium"},
         "bot_response": {"intent_detected": "internet_troubleshooting", "latency_ms": 3800, "cost_usd": 0.0001, "answer": "Перезагрузите роутер..."},
         "judge_scores": {"overall": 0.0, "correctness": 0.0, "completeness": 0.0, "relevance": 0.3, "tone": 0.5, "reasoning": "RATE_LIMIT"},
         "rag_check": {"context_match_score": 0.0, "found_relevant": False},
         "debug_analysis": {"error_type": "retrieval", "root_cause": "RAG miss (score 0.00)", "suggested_fix": "Проверить KB"},
         "verdict": "failed", "eval_cost_usd": 0.001},
    ],
}
# ── ЧАСТЬ 2: кейсы 7-12 + сохранение ──

DEMO["results"].extend([
    {"test_case": {"id": "TC-007", "query": "Интернет очень медленный неделю", "category": "support", "difficulty": "medium"},
     "bot_response": {"intent_detected": "tariff_speed_question", "latency_ms": 0, "cost_usd": 0, "answer": ""},
     "judge_scores": {"overall": 0.0, "correctness": 0.0, "completeness": 0.0, "relevance": 0.0, "tone": 0.0, "reasoning": "RATE_LIMIT"},
     "rag_check": {"context_match_score": 0.0, "found_relevant": False},
     "debug_analysis": {"error_type": "reasoning", "root_cause": "BUG#2: Intent 'tariff_speed_question' vs 'slow_internet'", "suggested_fix": "Исправить классификацию"},
     "verdict": "failed", "eval_cost_usd": 0.001},

    {"test_case": {"id": "TC-008", "query": "Как сменить пароль?", "category": "account", "difficulty": "easy"},
     "bot_response": {"intent_detected": "change_password", "latency_ms": 3700, "cost_usd": 0.0001, "answer": "Профиль → Пароль..."},
     "judge_scores": {"overall": 0.75, "correctness": 0.8, "completeness": 0.7, "relevance": 0.8, "tone": 0.8, "reasoning": "GOOD"},
     "rag_check": {"context_match_score": 0.5, "found_relevant": True},
     "verdict": "passed", "eval_cost_usd": 0.001},

    {"test_case": {"id": "TC-009", "query": "Вернуть деньги за списание", "category": "policy", "difficulty": "medium"},
     "bot_response": {"intent_detected": "billing_inquiry", "latency_ms": 4050, "cost_usd": 0.0001, "answer": "Возврат 30 дней..."},
     "judge_scores": {"overall": 0.55, "correctness": 0.6, "completeness": 0.5, "relevance": 0.6, "tone": 0.7, "reasoning": "PARTIAL"},
     "rag_check": {"context_match_score": 0.5, "found_relevant": True},
     "debug_analysis": {"error_type": "reasoning", "root_cause": "Intent 'billing_inquiry' vs 'refund_request'", "suggested_fix": "Улучшить intent"},
     "verdict": "partial", "eval_cost_usd": 0.001},

    {"test_case": {"id": "TC-010", "query": "Изменить адрес доставки", "category": "account", "difficulty": "medium"},
     "bot_response": {"intent_detected": "unknown", "latency_ms": 3900, "cost_usd": 0.0001, "answer": "..."},
     "judge_scores": {"overall": 0.35, "correctness": 0.4, "completeness": 0.0, "relevance": 0.4, "tone": 0.6, "reasoning": "UNKNOWN intent"},
     "rag_check": {"context_match_score": 0.5, "found_relevant": False},
     "debug_analysis": {"error_type": "reasoning", "root_cause": "Intent 'unknown' vs 'change_address'", "suggested_fix": "Добавить паттерн"},
     "verdict": "failed", "eval_cost_usd": 0.001},

    {"test_case": {"id": "TC-011", "query": "Что такое Безлимит 500 и цена?", "category": "tariff", "difficulty": "easy"},
     "bot_response": {"intent_detected": "tariff_info", "latency_ms": 4300, "cost_usd": 0.0001, "answer": "..."},
     "judge_scores": {"overall": 0.30, "correctness": 0.4, "completeness": 0.0, "relevance": 0.4, "tone": 0.4, "reasoning": "RATE_LIMIT"},
     "rag_check": {"context_match_score": 1.0, "found_relevant": True},
     "debug_analysis": {"error_type": "reasoning", "root_cause": "Контекст есть, ответ не сформирован", "suggested_fix": "Промпт"},
     "verdict": "failed", "eval_cost_usd": 0.001},

    {"test_case": {"id": "TC-012", "query": "Роутер не включается", "category": "support", "difficulty": "hard"},
     "bot_response": {"intent_detected": "hardware_issue", "latency_ms": 0, "cost_usd": 0, "answer": "[ОШИБКА 429]"},
     "judge_scores": {"overall": 0.0, "correctness": 0.0, "completeness": 0.0, "relevance": 0.0, "tone": 0.0, "reasoning": "RATE_LIMIT"},
     "rag_check": {"context_match_score": 0.0, "found_relevant": False},
     "debug_analysis": {"error_type": "retrieval", "root_cause": "RAG miss + rate limit 429", "suggested_fix": "Retry позже"},
     "verdict": "failed", "eval_cost_usd": 0.001},
])

out = Path(__file__).parent.parent / "data" / "logs" / "eval_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(DEMO, f, ensure_ascii=False, indent=2)

print(f"Demo results saved: {out}")
v = [r["verdict"] for r in DEMO["results"]]
print(f"Total: {len(v)} | Passed: {v.count('passed')} | Partial: {v.count('partial')} | Failed: {v.count('failed')}")