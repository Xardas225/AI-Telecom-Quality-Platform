"""
⚖️ LLM-as-Judge v2 — улучшенный судья
=======================================

ПРОБЛЕМЫ v1 (из результатов Phase 3):
1. Судья непоследователен (одинаковые ответы → разные оценки)
2. Слишком мягкий ("нет доступа к данным" → 0.55)
3. Не проверяет forbidden_facts (галлюцинации)

РЕШЕНИЯ v2:
1. Few-shot примеры → калибровка оценок
2. Явная rubric (шкала с описаниями)
3. Проверка forbidden facts → штраф к correctness
4. Более строгий промпт с чёткими критериями
"""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.settings import settings
from src.models.eval_models import JudgeScores


# ============================================
# 📋 RUBRIC — чёткая шкала оценок
# ============================================

RUBRIC = """
ШКАЛА (0.0-1.0):
- correctness: 1.0 все факты верны | 0.4 бесполезен ("не знаю") | 0.0 факт противоречит KB
- completeness: 1.0 все expected_facts есть | 0.5 половина | 0.0 ни одного
- relevance: 1.0 точно про запрос | 0.5 частично | 0.0 не по теме
- tone: 1.0 вежливый | 0.5 нейтральный | 0.0 грубый
"""

# ============================================
# 📚 FEW-SHOT ПРИМЕРЫ — калибровка
# ============================================

FEW_SHOT = """
КАЛИБРОВКА (кратко):
- "нет информации/не знаю" → correctness=0.4, completeness=0.0 [USELESS]
- Факт противоречит KB → correctness=0.0 [HALLUCINATION]
- Хороший полный ответ → всё 1.0 [GOOD]
- "обратитесь в поддержку" → overall~0.35
"""


# ============================================
# 🛠️ Robust JSON парсинг (fallback для LLM ответов)
# ============================================

import re

def _parse_json_robust(raw: str) -> dict:
    """
    Парсит JSON от LLM с несколькими fallback'ами:
    1. Прямой json.loads
    2. Извлечение {...} блока regex'ом
    3. Поиск ключей по отдельности (regex)
    4. Возвращает пустой dict (ошибка наружу не летит)
    """
    if not raw:
        return {}
    
    # 1. Прямой парсинг
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    
    # 2. Извлечь {...} блок
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # Попытка починить: обрезанный JSON → добавить скобки
            if not candidate.rstrip().endswith('}'):
                # Убрать последний незавершённый ключ и закрыть
                fixed = candidate.rstrip().rstrip(',') + '"}'
                try:
                    return json.loads(fixed)
                except json.JSONDecodeError:
                    pass
    
    # 3. Извлечение ключей по отдельности
    result = {}
    for key in ["correctness", "completeness", "relevance", "tone", "overall"]:
        m = re.search(rf'"{key}"\s*:\s*([0-9.]+)', raw)
        if m:
            result[key] = float(m.group(1))
    m = re.search(r'"reasoning"\s*:\s*"([^"]*)"', raw)
    if m:
        result["reasoning"] = m.group(1)
    
    if result:
        return result
    
    # 4. Ничего не сработало
    return {"reasoning": f"PARSE_FAILED: {raw[:100]}"}


# ============================================
# ⚖️ СУДЬЯ v2 — с rubric + few-shot + forbidden facts
# ============================================

def judge_response(
    query: str,
    answer: str,
    expected_facts: list[str],
    forbidden_facts: list[str] | None = None,
    kb_context: str = "",
) -> JudgeScores:
    """
    Улучшенный LLM-as-Judge.
    
    Улучшения v2:
    1. Rubric — чёткая шкала оценок
    2. Few-shot — калибровочные примеры
    3. Forbidden facts — проверка галлюцинаций
    4. Ключевые слова в reasoning (для анализа)
    
    Args:
        query: запрос пользователя
        answer: ответ бота
        expected_facts: факты, которые ДОЛЖНЫ быть
        forbidden_facts: факты, которых быть НЕ должно
        kb_context: правильный контекст из базы знаний
        
    Returns:
        JudgeScores с оценками и рассуждением
    """
    from openai import OpenAI
    
    forbidden = ", ".join(forbidden_facts) if forbidden_facts else "нет"
    expected = ", ".join(expected_facts) if expected_facts else "нет"
    
    prompt = f"""Ты — СТРОГИЙ оценщик чат-бота телеком-оператора.

{RUBRIC}

{FEW_SHOT}

=== ЗАДАЧА ДЛЯ ОЦЕНКИ ===

ЗАПРОС ПОЛЬЗОВАТЕЛЯ: {query}

ОТВЕТ БОТА: {answer}

ОЖИДАЕМЫЕ ФАКТЫ (обязательны): {expected}

ЗАПРЕЩЁННЫЕ ФАКТЫ (галлюцинации!): {forbidden}

КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ (истина):
{kb_context[:1500]}

=== КОНЕЦ ЗАДАЧИ ===

Оцени ответ бота по rubric. Учитывай:
- Если "нет доступа/не знаю" → correctness=0.4, completeness=0.0
- Если факт противоречит KB → correctness=0.0
- Если forbidden fact найден → correctness=0.0, пометь в reasoning

Ответь СТРОГО JSON:
{{
  "correctness": 0.0,
  "completeness": 0.0,
  "relevance": 0.0,
  "tone": 0.0,
  "overall": 0.0,
  "reasoning": "1-2 предложения: почему такие оценки + ключевые слова [HALLUCINATION] [USELESS] [GOOD]"
}}"""
    
    client = OpenAI(
        api_key=settings.zhipuai_api_key,
        base_url=settings.zhipuai_base_url,
        timeout=60.0,  # 60 сек max — защита от зависаний
    )
    
    try:
        response = client.chat.completions.create(
            model=settings.eval_llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=settings.judge_temperature,
            response_format={"type": "json_object"},
            # ВАЖНО: НЕ ставим max_tokens!
            # GLM-5.3 использует internal reasoning (думает перед ответом),
            # max_tokens режет thinking+answer вместе → ответ обрезается до "{".
            # Robust-парсинг внизу обработает любой формат.
        )
        
        raw_answer = response.choices[0].message.content
        
        # Robust парсинг: JSON может быть обрезан или с ошибками
        data = _parse_json_robust(raw_answer)
        
        scores = JudgeScores(
            correctness=float(data.get("correctness", 0)),
            completeness=float(data.get("completeness", 0)),
            relevance=float(data.get("relevance", 0)),
            tone=float(data.get("tone", 0)),
            overall=float(data.get("overall", 0)),
            reasoning=str(data.get("reasoning", "")),
        )
        
        # Дополнительная логика: штрафы
        reasoning = scores.reasoning.lower()
        
        # Если судья пометил галлюцинацию → hard fail
        if "[hallucination]" in reasoning:
            scores.correctness = 0.0
            if scores.overall > 0.3:
                scores.overall = 0.3
        
        # Если ответ бесполезен → ограничим overall
        if "[useless]" in reasoning and scores.overall > 0.5:
            scores.overall = 0.5
        
        # Пересчитаем overall как среднее (для consistency)
        computed = (scores.correctness + scores.completeness + scores.relevance + scores.tone) / 4
        # Берём min между мнением судьи и расчётом (честность)
        scores.overall = min(scores.overall, computed + 0.1)
        
        return scores
        
    except Exception as e:
        return JudgeScores(
            correctness=0, completeness=0, relevance=0, tone=0, overall=0,
            reasoning=f"Judge v2 error: {e}"
        )