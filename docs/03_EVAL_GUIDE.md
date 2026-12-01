# 🧪 03 — Руководство по Evaluation

> Как тестировать телеком-бота и читать результаты

---

## 1. Быстрый старт

```bash
# Запуск полного eval (12 кейсов, ~5 мин)
python -u scripts/run_eval.py

# Результат в консоли + метрики в конце
```

**Что происходит:**
1. Грузится датасет `data/test_cases/eval_dataset.json` (12 кейсов)
2. LangGraph прогоняет каждый кейс через граф
3. Mock Bot отвечает (с багами — как реальный!)
4. Судья GLM-5.3 оценивает по rubric
5. Failed кейсы идут в Debug Analyzer
6. В конце — агрегированные метрики

---

## 2. Как устроен тест-кейс

```json
{
  "id": "TC-001",
  "query": "Подключи мне тариф Безлимит 500",
  "category": "tariff",
  "expected_intent": "connect_tariff",
  "expected_facts": ["Безлимит 500", "500"],
  "forbidden_facts": ["уже подключён максимальный"],
  "difficulty": "easy",
  "description": "Прямой запрос на подключение тарифа"
}
```

### Поля объяснение:

| Поле | Зачем | Пример |
|------|-------|--------|
| `query` | Что пишет пользователь боту | "Подключи тариф X" |
| `category` | Для агрегации метрик | tariff/billing/support |
| `expected_intent` | Проверка классификации | connect_tariff |
| `expected_facts` | Ключевые факты в ответе (проверка completeness) | ["500"] |
| `forbidden_facts` | Чего НЕ должно быть (ловим галлюцинации) | ["бесплатный"] |
| `difficulty` | Для приоритизации фиксов | easy/medium/hard |

### Как добавить свой кейс:

1. Открой `data/test_cases/eval_dataset.json`
2. Скопируй существующий кейс, поменяй поля
3. ID — уникальный (TC-XXX формат)
4. Запусти eval — кейс автоматически включится

**Правила хороших кейсов:**
- `expected_facts`: 1-3 конкретных факта (не абстрактные)
- `forbidden_facts`: только для известных багов
- Пиши `query` как РЕАЛЬНЫЙ пользователь (не идеально)

---

## 3. Как работает судья (LLM-as-Judge v2)

### 3.1 Rubric — шкала оценок

```
correctness (правильность):
  1.0 = все факты верны (соответствует KB)
  0.4 = бесполезен ("не знаю", "нет доступа")
  0.0 = факт противоречит KB (галлюцинация!)

completeness (полнота):
  1.0 = все expected_facts присутствуют
  0.5 = половина
  0.0 = ни одного

relevance: 1.0 точно про запрос → 0.0 не по теме
tone: 1.0 вежливый → 0.0 грубый
```

### 3.2 Пороги вердиктов

```
overall ≥ 0.7  → PASSED  (зелёный)
overall ≥ 0.4  → PARTIAL (жёлтый, бот ответил частично)
overall < 0.4  → FAILED  (красный, идём в Debug Analyzer)
```

### 3.3 Калибровка (few-shot)

Судья получает примеры "как оценивать":
- "нет информации" → 0.4/0.0 [USELESS]
- Факт противоречит KB → 0.0 [HALLUCINATION]
- Хороший полный ответ → 1.0 [GOOD]

**Зачем:** без калибровки судья непоследователен.
С примерами — стабилен между кейсами.

---

## 4. Debug Analyzer — ПОЧЕМУ бот ошибся?

Ключевая фича: не просто "FAIL", а **классификация root cause**.

### Типы ошибок:

| ErrorType | Что значит | Что фиксить |
|-----------|-----------|-------------|
| `RETRIEVAL_ERROR` | RAG не нашёл контекст (score < 0.3) | Проверить KB индекс, добавить документы |
| `REASONING_ERROR` | Intent mismatch или неверный вывод | Улучшить промпт, few-shot примеры |
| `ACTION_ERROR` | Выполнил не то действие | Проверить tool routing |
| `FORMAT_ERROR` | Ответ в неверном формате | Строгий structured output |
| `HALLUCINATION` | Выдумал информацию | Проверить forbidden_facts, температуру |

### Как диагностируется (v1, эвристики):

```
1. Intent mismatch? (intent ≠ expected_intent)
   → REASONING_ERROR: "Intent mismatch: X vs expected Y"

2. Facts не найдены? (rag_check.context_match_score < 0.3)
   → RETRIEVAL_ERROR: "RAG miss — контекст не найден"

3. Иначе:
   → REASONING_ERROR: "Ответ не соответствует ожиданиям"
```

**Phase 5 (TODO):** LLM-powered диагноз вместо эвристик.

### Пример из реального прогона:

```
TC-007: [REASONING_ERROR]
  Intent mismatch: 'tariff_speed_question' vs expected 'slow_internet'
  Fix: Улучшить intent-классификацию (промпт/few-shot)

  Бот: "медленный интернет" распознал как вопрос о скорости тарифа
  → неправильный контекст → неправильный ответ → недовольный клиент
```

---

## 5. Чтение отчёта

```
=======================================================
📊 EVAL SUMMARY
=======================================================
Total: 12 | ✅ Passed: 2 | 🟡 Partial: 2 | ❌ Failed: 8
Pass Rate: 16.7%

СРЕДНИЕ ОЦЕНКИ:
  Overall:      0.45        ← главное число
  Correctness:  0.38        ← галлюцинирует?
  Completeness: 0.42        ← все факты называет?

ПО КАТЕГОРИЯМ:              ← где болит больше всего
  🔴 billing:  0.25 avg (0✅/2🟡/2❌)  ← ФОКУС СНАЧАЛА СЮДА
  🟡 tariff:   0.55 avg
  🟢 support:  0.70 avg

ТИПЫ ОШИБОК:                ← что чинить
  • REASONING_ERROR: 6  ← intent classification
  • RETRIEVAL_ERROR: 2 ← RAG/KB

ЭКОНОМИКА:
  Eval cost:  $0.0120       ← стоимость этого прогона
  Avg latency: 3062ms       ← бот отвечает за 3 сек

ХУДШИЕ КЕЙСЫ:               ← приоритет фиксов
  TC-004: 0.00 — billing
  TC-007: 0.00 — intent mismatch
```

### Приоритизация фиксов:

```
1. Смотри категорию с худшим avg → там системная проблема
2. Смотри частые error_type → общий root cause
3. Смотри worst_cases → конкретные сценарии
4. Fix → повторный eval → compare_evaluations() → diff
```

---

## 6. Метрики — что измеряем

### 6.1 Quality KPIs (качество бота)

| Метрика | Формула | Target |
|---------|---------|--------|
| Pass Rate | passed / total | > 70% |
| Avg Overall | среднее judge.overall | > 0.7 |
| Avg Correctness | среднее judge.correctness | > 0.85 (галлюцинации < 15%) |
| Avg Completeness | среднее judge.completeness | > 0.8 |

### 6.2 Platform KPIs (сам eval)

| Метрика | Значение | Норма |
|---------|----------|-------|
| Latency eval | 289s / 12 кейсов | ~25с/кейс |
| Cost eval | $0.012 | ~$0.001/кейс |
| Rate limit resilience | ✅ | не падать при 429 |

### 6.3 A/B сравнение (до/после фикса)

```python
from src.evaluation.metrics import compare_evaluations

diff = compare_evaluations(results_before, results_after)

print(f"Pass rate: {diff['pass_rate_change']:+.1%}")
print(f"Improved: {len(diff['improved_cases'])} кейсов")
print(f"Degraded: {len(diff['degraded_cases'])} кейсов")
# Деградации важнее улучшений — регрессии ловим!
```

---

## 7. Практические уроки (получено в бою!)

### 7.1 GLM rate limits — планируйте заранее

```
Что случилось: 3 полных прогона eval (12×2 GLM вызова каждый)
              → 429 "5-hour limit reached"
              → последние кейсы получили 0.00

Правила:
- Eval НЕ бесплатный: ~24 вызова/прогон × ~700 токенов = токены капают
- Планируйте прогоны: не больше 2-3 подряд
- Всегда graceful degradation (наш граф НЕ упал!)
- Для CI/CD: отдельный API ключ или enterprise тариф
```

### 7.2 max_tokens + GLM = неожиданное поведение

```
Что случилось: max_tokens=400 → ответ "{" (1 символ)

Почему: GLM-5.3 internal reasoning съедает лимит ДО ответа

Правило: для GLM-5.3 НЕ ставьте max_tokens.
        Если нужно ограничение — сокращайте ПРОМПТ.
        + Всегда robust JSON parsing.
```

### 7.3 LLM-ответ ≠ валидный JSON

```
Что случилось: judge returns:
  "{correctness: 0.8, ..." ← одинарные кавычки!
  "{\"correctness\": 0.8" ← обрезано!
  "Вот оценка: {...}" ← мусор вокруг!

Правило: 4-level fallback парсинг (см. judge_v2.py).
        Никогда не доверяйте LLM формат напрямую.
```

### 7.4 Mock Bot с багами — осмысленный тест

```
Идея: в Mock Bot намеренно встроены баги:
  Bug #1: billing → ищет по тарифам (retrieval error)
  Bug #2: "медленный" → tariff_speed (intent error)

Зачем: eval-система должна НАХОДИТЬ известные баги.
      Если не находит — сама система сломана!
      (Это "positive control" из биологии/labs)
```

---

## 8. Troubleshooting

| Проблема | Решение |
|----------|---------|
| `429 rate limit` | Подождать 5ч / новый ключ / меньше кейсов |
| `PARSE_FAILED` в reasoning | Проверить robust parsing, посмотреть raw ответ |
| Судья всегда 0.00 | Проверить GLM API доступность |
| Все кейсы failed | Проверить mock_bot.py и KB индекс |
| Медленный eval (~30с/кейс) | GLM reasoning — норма. Rate limit важнее |

---

## 9. Что дальше (Roadmap)

| Фича | Что даст |
|------|----------|
| **Phase 5:** Debug Analyzer v2 (LLM) | Умный root cause вместо эвристик |
| **Phase 6:** Red Teaming | Prompt injection / jailbreak тесты |
| **Phase 7:** Observability Graph | Live-мониторинг реального трафика |
| **Phase 9:** Streamlit Dashboard | Визуализация метрик и трендов |
| **Phase 10:** FastAPI | REST API для интеграции |

---

*Документ обновляется по мере развития платформы.*
*Вопросы → GitHub Issues: [Xardas225/AI-Telecom-Quality-Platform](https://github.com/Xardas225/AI-Telecom-Quality-Platform)*
