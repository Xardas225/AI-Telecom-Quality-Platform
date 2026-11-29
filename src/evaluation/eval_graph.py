"""
EVAL GRAPH — LangGraph StateGraph #1
=====================================

Первое настоящее применение LangGraph: оркестрация eval-пайплайна.

АРХИТЕКТУРА:
    START -> load_case -> call_bot -> check_rag -> llm_judge -> decide
              decide: passed -> record_pass -> report -> END
                      failed -> debug_analyze -> report -> END

КЛЮЧЕВЫЕ КОНЦЕПЦИИ:
1. State — TypedDict, передаётся между нодами
2. Nodes — функции: (state) -> dict (частичное обновление)
3. Conditional Edges — if/else переходы
4. invoke() — запуск графа
"""

import sys
import json
import time
from pathlib import Path
from typing import TypedDict, Optional, Literal

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from langgraph.graph import StateGraph, START, END

from src.config.settings import settings
from src.models.eval_models import (
    TestCase, BotResponse, JudgeScores, RagCheck, DebugAnalysis,
    EvalResult, Verdict, ErrorType,
)


# ============================================
# STATE — сердце графа
# ============================================

class EvalState(TypedDict):
    """Состояние eval-графа. Ноды возвращают ЧАСТИЧНОЕ обновление."""
    test_case: dict
    bot_response: Optional[dict]
    rag_check: Optional[dict]
    judge_scores: Optional[dict]
    debug_analysis: Optional[dict]
    verdict: str
    final_result: Optional[dict]
    eval_cost: float


# ============================================
# Синглтоны (KB и Bot)
# ============================================

_kb_instance = None
_bot_instance = None

def _get_kb():
    global _kb_instance
    if _kb_instance is None:
        from src.rag.knowledge_base import KnowledgeBase
        base_dir = Path(__file__).parent.parent.parent
        _kb_instance = KnowledgeBase()
        _kb_instance.load_and_index(base_dir / "data" / "knowledge_base")
    return _kb_instance

def _get_bot():
    global _bot_instance
    if _bot_instance is None:
        from src.evaluation.mock_bot import MockTelecomBot
        _bot_instance = MockTelecomBot(kb=_get_kb(), buggy=True)
    return _bot_instance


# ============================================
# НОДЫ ГРАФА
# ============================================

def load_case(state: EvalState) -> dict:
    """НОДА 1: Загружает тест-кейс."""
    tc = state["test_case"]
    print(f"  [load_case] {tc['id']}: {tc['query'][:50]}...")
    return {"verdict": "pending"}


def call_bot(state: EvalState) -> dict:
    """НОДА 2: Вызываем бота (Mock с багами)."""
    tc = state["test_case"]
    query = tc["query"]
    print(f"  [call_bot] Query: '{query}'")

    bot = _get_bot()
    response = bot.respond(query)

    print(f"  [call_bot] Intent: {response.intent_detected}")
    print(f"  [call_bot] Answer: {response.answer[:80]}...")
    return {"bot_response": response.model_dump()}


def check_rag(state: EvalState) -> dict:
    """НОДА 3: RAG-проверка — expected facts в ответе бота?"""
    tc = state["test_case"]
    bot_resp = state.get("bot_response", {})
    expected_facts = tc.get("expected_facts", [])

    kb = _get_kb()
    relevant_docs = kb.search(tc["query"], top_k=2) if kb else []
    expected_context = [r.text[:200] for r in relevant_docs]

    answer = bot_resp.get("answer", "").lower()
    facts_found = sum(1 for f in expected_facts if f.lower() in answer)
    facts_ratio = facts_found / len(expected_facts) if expected_facts else 0.0

    rag_check = RagCheck(
        expected_context=expected_context,
        found_relevant=facts_ratio > 0.3,
        context_match_score=round(facts_ratio, 2),
    )
    print(f"  [check_rag] Facts: {facts_found}/{len(expected_facts)} (score: {facts_ratio:.2f})")
    return {"rag_check": rag_check.model_dump()}


# ── ЧАСТЬ 2: Judge + Decide + Debug + Report ──


def _call_judge(prompt: str) -> JudgeScores:
    """Вызов GLM как судьи с structured output."""
    from openai import OpenAI
    client = OpenAI(api_key=settings.zhipuai_api_key, base_url=settings.zhipuai_base_url)
    try:
        response = client.chat.completions.create(
            model=settings.eval_llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=settings.judge_temperature,
            response_format={"type": "json_object"},
        )
        data = json.loads(response.choices[0].message.content)
        return JudgeScores(
            correctness=float(data.get("correctness", 0)),
            completeness=float(data.get("completeness", 0)),
            relevance=float(data.get("relevance", 0)),
            tone=float(data.get("tone", 0)),
            overall=float(data.get("overall", 0)),
            reasoning=data.get("reasoning", ""),
        )
    except Exception as e:
        print(f"  [llm_judge] ERROR: {e}")
        return JudgeScores(correctness=0, completeness=0, relevance=0, tone=0,
                           overall=0, reasoning=f"Judge error: {e}")


def llm_judge(state: EvalState) -> dict:
    """НОДА 4: LLM-as-Judge — GLM оценивает ответ бота."""
    tc = state["test_case"]
    bot_resp = state.get("bot_response", {})
    rag_check = state.get("rag_check", {})

    query = tc["query"]
    answer = bot_resp.get("answer", "")
    expected_facts = ", ".join(tc.get("expected_facts", []))
    context = "\n".join(rag_check.get("expected_context", [])[:2])

    prompt = f"""Ты — строгий оценщик качества чат-бота телеком-оператора.

ЗАПРОС ПОЛЬЗОВАТЕЛЯ: {query}

ОТВЕТ БОТА: {answer}

ОЖИДАЕМЫЕ ФАКТЫ (должны быть в ответе): {expected_facts}

КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ (правильная информация):
{context}

Оцени ответ по критериям (0.0-1.0): correctness, completeness, relevance, tone.
Ответь СТРОГО в JSON: {{"correctness": 0, "completeness": 0, "relevance": 0, "tone": 0, "overall": 0, "reasoning": "..."}}"""

    scores = _call_judge(prompt)
    print(f"  [llm_judge] Overall: {scores.overall:.2f}")
    return {"judge_scores": scores.model_dump()}


def decide(state: EvalState) -> dict:
    """НОДА 5: Вердикт — passed / partial / failed?"""
    scores = state.get("judge_scores", {})
    overall = scores.get("overall", 0.0)
    if overall >= 0.7: verdict = "passed"
    elif overall >= 0.4: verdict = "partial"
    else: verdict = "failed"
    print(f"  [decide] Verdict: {verdict} (score: {overall:.2f})")
    return {"verdict": verdict}


def record_pass(state: EvalState) -> dict:
    """НОДА 6a: Записываем успех."""
    print(f"  [record_pass] OK")
    return {}


def debug_analyze(state: EvalState) -> dict:
    """НОДА 6b: ДИАГНОЗ — ПОЧЕМУ бот ошибся? Классификация root cause."""
    tc = state["test_case"]
    bot_resp = state.get("bot_response", {})
    rag_check = state.get("rag_check", {})

    answer = bot_resp.get("answer", "")
    intent = bot_resp.get("intent_detected", "")
    expected_intent = tc.get("expected_intent", "")
    context_score = rag_check.get("context_match_score", 0.0)

    if intent != expected_intent and expected_intent:
        error_type = ErrorType.REASONING_ERROR
        root_cause = f"Intent mismatch: '{intent}' vs expected '{expected_intent}'"
        suggested_fix = "Улучшить intent-классификацию (промпт/few-shot)"
    elif context_score < 0.3:
        error_type = ErrorType.RETRIEVAL_ERROR
        root_cause = f"RAG miss (score: {context_score:.2f}) — нужный контекст не найден"
        suggested_fix = "Проверить KB индекс и embeddings"
    else:
        error_type = ErrorType.REASONING_ERROR
        root_cause = "Ответ не соответствует ожиданиям при найденном контексте"
        suggested_fix = "Улучшить промпт генерации ответа"

    debug = DebugAnalysis(
        error_type=error_type, root_cause=root_cause,
        suggested_fix=suggested_fix, evidence=answer[:150],
    )
    print(f"  [debug_analyze] {error_type.value}: {root_cause}")
    return {"debug_analysis": debug.model_dump()}


def report(state: EvalState) -> dict:
    """НОДА 7: Финальный результат."""
    result = EvalResult(
        test_case=TestCase(**state["test_case"]),
        bot_response=BotResponse(**state["bot_response"]) if state.get("bot_response") else None,
        judge_scores=JudgeScores(**state["judge_scores"]) if state.get("judge_scores") else None,
        rag_check=RagCheck(**state["rag_check"]) if state.get("rag_check") else None,
        debug_analysis=DebugAnalysis(**state["debug_analysis"]) if state.get("debug_analysis") else None,
        verdict=Verdict(state.get("verdict", "skip")),
        eval_cost_usd=0.001,
    )
    print(f"  [report] {result.verdict.value}")
    return {"final_result": result.model_dump()}


# ── ЧАСТЬ 3: Сборка графа + Запуск ──


def route_after_decide(state: EvalState) -> Literal["record_pass", "debug_analyze"]:
    """ROUTER: условный переход после decide."""
    verdict = state.get("verdict", "failed")
    if verdict in ("passed", "partial"):
        return "record_pass"
    return "debug_analyze"


def build_eval_graph():
    """
    Собирает и компилирует eval-граф.
    
    1. add_node() — регистрируем функции
    2. add_edge() — связываем
    3. add_conditional_edges() — УСЛОВНЫЕ переходы
    4. compile() — готово к invoke()
    """
    graph = StateGraph(EvalState)

    # Ноды
    graph.add_node("load_case", load_case)
    graph.add_node("call_bot", call_bot)
    graph.add_node("check_rag", check_rag)
    graph.add_node("llm_judge", llm_judge)
    graph.add_node("decide", decide)
    graph.add_node("record_pass", record_pass)
    graph.add_node("debug_analyze", debug_analyze)
    graph.add_node("report", report)

    # Рёбра (последовательность)
    graph.add_edge(START, "load_case")
    graph.add_edge("load_case", "call_bot")
    graph.add_edge("call_bot", "check_rag")
    graph.add_edge("check_rag", "llm_judge")
    graph.add_edge("llm_judge", "decide")

    # УСЛОВНОЕ ребро: decide -> (record_pass | debug_analyze)
    graph.add_conditional_edges(
        "decide", route_after_decide,
        {"record_pass": "record_pass", "debug_analyze": "debug_analyze"},
    )

    # Обе ветки -> report -> END
    graph.add_edge("record_pass", "report")
    graph.add_edge("debug_analyze", "report")
    graph.add_edge("report", END)

    return graph.compile()


def run_eval(test_cases: list[dict] | None = None, verbose: bool = True) -> list[dict]:
    """Запускает eval-граф на наборе тест-кейсов. Возвращает результаты."""
    if test_cases is None:
        base_dir = Path(__file__).parent.parent.parent
        dataset_path = base_dir / "data" / "test_cases" / "eval_dataset.json"
        with open(dataset_path, encoding="utf-8") as f:
            data = json.load(f)
        test_cases = data["test_cases"]

    app = build_eval_graph()
    results = []
    for i, tc in enumerate(test_cases):
        if verbose:
            print(f"\n{'─'*50}")
            print(f"Кейс {i+1}/{len(test_cases)}: {tc['id']}")
        final_state = app.invoke({"test_case": tc})
        results.append(final_state.get("final_result"))
    return results


if __name__ == "__main__":
    start = time.time()
    results = run_eval()
    elapsed = time.time() - start

    passed = sum(1 for r in results if r and r.get("verdict") == "passed")
    partial = sum(1 for r in results if r and r.get("verdict") == "partial")
    failed = sum(1 for r in results if r and r.get("verdict") == "failed")

    print(f"\n{'═'*50}")
    print(f"ИТОГО: {passed} passed / {partial} partial / {failed} failed")
    print(f"Прошло: {(passed+partial)*100//len(results)}% | Время: {elapsed:.0f}с")
    print(f"Стоимость eval: ~¥{len(results)*0.001:.3f}")

    # Показать диагнозы ошибок
    print(f"\n🔍 ДИАГНОЗЫ ОШИБОК:")
    for r in results:
        if r and r.get("verdict") == "failed" and r.get("debug_analysis"):
            da = r["debug_analysis"]
            print(f"  {r['test_case']['id']}: [{da['error_type']}] {da['root_cause'][:70]}")