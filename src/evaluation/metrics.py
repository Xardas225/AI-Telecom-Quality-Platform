"""
📊 Metrics — агрегированные метрики eval
==========================================

Превращает список результатов eval в осмысленную статистику:

1. Общая статистика (pass rate, средние scores)
2. По категориям (какие сценарии хуже всего)
3. По типам ошибок (root causes distribution)
4. Топ проблемных кейсов

Использование:
    from src.evaluation.metrics import summarize_results
    summary = summarize_results(results)
    print(summary.summary_text)
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CategoryStats:
    """Статистика по одной категории запросов."""
    category: str
    total: int = 0
    passed: int = 0
    partial: int = 0
    failed: int = 0
    avg_overall: float = 0.0
    avg_correctness: float = 0.0
    avg_completeness: float = 0.0
    avg_relevance: float = 0.0

    @property
    def pass_rate(self) -> float:
        """% полностью пройденных."""
        return self.passed / self.total if self.total else 0

    @property
    def success_rate(self) -> float:
        """% пройденных + частично (более мягкая метрика)."""
        return (self.passed + self.partial) / self.total if self.total else 0


@dataclass
class ErrorStats:
    """Статистика по типам ошибок."""
    error_type: str
    count: int = 0
    cases: list[str] = field(default_factory=list)
    example_root_cause: str = ""


@dataclass
class EvalSummary:
    """Полная сводка результатов eval."""
    # Общее
    total_cases: int = 0
    passed: int = 0
    partial: int = 0
    failed: int = 0

    # Средние оценки
    avg_overall: float = 0.0
    avg_correctness: float = 0.0
    avg_completeness: float = 0.0
    avg_relevance: float = 0.0
    avg_tone: float = 0.0

    # Разрезы
    by_category: dict[str, CategoryStats] = field(default_factory=dict)
    by_error_type: dict[str, ErrorStats] = field(default_factory=dict)

    # Экономика
    total_eval_cost_usd: float = 0.0
    total_bot_cost_usd: float = 0.0
    avg_bot_latency_ms: float = 0.0

    # Проблемные кейсы (sorted by overall asc)
    worst_cases: list[dict] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total_cases if self.total_cases else 0

    @property
    def summary_text(self) -> str:
        """Готовый текстовый отчёт."""
        lines = [
            "=" * 55,
            "📊 EVAL SUMMARY",
            "=" * 55,
            f"Total: {self.total_cases} | "
            f"✅ Passed: {self.passed} | "
            f"🟡 Partial: {self.partial} | "
            f"❌ Failed: {self.failed}",
            f"Pass Rate: {self.pass_rate:.1%}",
            "",
            "СРЕДНИЕ ОЦЕНКИ:",
            f"  Overall:      {self.avg_overall:.2f}",
            f"  Correctness:  {self.avg_correctness:.2f}",
            f"  Completeness: {self.avg_completeness:.2f}",
            f"  Relevance:    {self.avg_relevance:.2f}",
            f"  Tone:         {self.avg_tone:.2f}",
            "",
            "ПО КАТЕГОРИЯМ:",
        ]

        for cat, stats in sorted(
            self.by_category.items(), key=lambda x: x[1].avg_overall
        ):
            emoji = "🔴" if stats.avg_overall < 0.4 else ("🟡" if stats.avg_overall < 0.7 else "🟢")
            lines.append(
                f"  {emoji} {cat:12s}: {stats.avg_overall:.2f} avg "
                f"({stats.passed}✅/{stats.partial}🟡/{stats.failed}❌)"
            )

        lines.append("")
        lines.append("ТИПЫ ОШИБОК:")

        for et, stats in sorted(
            self.by_error_type.items(), key=lambda x: x[1].count, reverse=True
        ):
            lines.append(f"  • {et}: {stats.count} ({', '.join(stats.cases[:3])})")

        lines.append("")
        lines.append("ЭКОНОМИКА:")
        lines.append(f"  Eval cost:  ${self.total_eval_cost_usd:.4f}")
        lines.append(f"  Bot cost:   ${self.total_bot_cost_usd:.4f}")
        lines.append(f"  Avg latency: {self.avg_bot_latency_ms:.0f}ms")

        if self.worst_cases:
            lines.append("")
            lines.append("ХУДШИЕ КЕЙСЫ:")
            for case in self.worst_cases[:5]:
                lines.append(
                    f"  {case['id']}: {case['overall']:.2f} — {case['root_cause'][:60]}"
                )

        lines.append("=" * 55)
        return "\n".join(lines)


# ============================================
# 🔄 АГРЕГАЦИЯ — превращаем результаты в статистику
# ============================================

def summarize_results(results: list[dict]) -> EvalSummary:
    """
    Агрегирует список EvalResult (dicts) в EvalSummary.
    
    Args:
        results: список результатов из run_eval()
        
    Returns:
        EvalSummary со статистикой и текстовым отчётом
    """
    summary = EvalSummary()

    valid_results = [r for r in results if r]
    summary.total_cases = len(valid_results)

    # Категории
    category_scores = defaultdict(lambda: {"overalls": [], "verdicts": []})

    # Для худших кейсов
    case_data = []

    for r in valid_results:
        # Verdict
        verdict = r.get("verdict", "skip")
        if verdict == "passed":
            summary.passed += 1
        elif verdict == "partial":
            summary.partial += 1
        elif verdict == "failed":
            summary.failed += 1

        # Scores
        scores = r.get("judge_scores") or {}
        summary.avg_overall += float(scores.get("overall", 0))
        summary.avg_correctness += float(scores.get("correctness", 0))
        summary.avg_completeness += float(scores.get("completeness", 0))
        summary.avg_relevance += float(scores.get("relevance", 0))
        summary.avg_tone += float(scores.get("tone", 0))

        # Категория
        tc = r.get("test_case", {})
        category = tc.get("category", "unknown")
        category_scores[category]["overalls"].append(float(scores.get("overall", 0)))
        category_scores[category]["verdicts"].append(verdict)

        # Тип ошибки
        debug = r.get("debug_analysis")
        if debug and verdict == "failed":
            error_type = debug.get("error_type", "unknown")
            # Нормализуем "ErrorType.X" → "X"
            if error_type.startswith("ErrorType."):
                error_type = error_type.split(".", 1)[1]
            case_id = tc.get("id", "?")

            if error_type not in summary.by_error_type:
                summary.by_error_type[error_type] = ErrorStats(
                    error_type=error_type,
                    example_root_cause=debug.get("root_cause", ""),
                )
            summary.by_error_type[error_type].count += 1
            summary.by_error_type[error_type].cases.append(case_id)

        # Стоимость
        summary.total_eval_cost_usd += float(r.get("eval_cost_usd", 0))
        bot_resp = r.get("bot_response") or {}
        summary.total_bot_cost_usd += float(bot_resp.get("cost_usd", 0))
        summary.avg_bot_latency_ms += float(bot_resp.get("latency_ms", 0))

        # Для worst cases
        case_data.append({
            "id": tc.get("id", "?"),
            "query": tc.get("query", ""),
            "overall": float(scores.get("overall", 0)),
            "verdict": verdict,
            "root_cause": (debug or {}).get("root_cause", "N/A"),
        })

    # Средние (делим на total)
    n = summary.total_cases or 1
    summary.avg_overall /= n
    summary.avg_correctness /= n
    summary.avg_completeness /= n
    summary.avg_relevance /= n
    summary.avg_tone /= n
    summary.avg_bot_latency_ms /= n

    # Категории → CategoryStats
    for category, data in category_scores.items():
        overalls = data["overalls"]
        verdicts = data["verdicts"]
        summary.by_category[category] = CategoryStats(
            category=category,
            total=len(overalls),
            passed=verdicts.count("passed"),
            partial=verdicts.count("partial"),
            failed=verdicts.count("failed"),
            avg_overall=sum(overalls) / len(overalls) if overalls else 0,
        )

    # Worst cases (сортировка по overall возр.)
    summary.worst_cases = sorted(case_data, key=lambda x: x["overall"])[:10]

    return summary


def compare_evaluations(
    results_v1: list[dict],
    results_v2: list[dict],
    label_v1: str = "v1",
    label_v2: str = "v2",
) -> dict:
    """
    Сравнение двух прогонов eval (например, до/после фикса бота).
    
    Возвращает diff: что улучшилось, что ухудшилось.
    """
    s1 = summarize_results(results_v1)
    s2 = summarize_results(results_v2)

    # Сопоставляем по ID кейса
    v1_map = {r["test_case"]["id"]: r for r in results_v1 if r}
    v2_map = {r["test_case"]["id"]: r for r in results_v2 if r}

    improved, degraded = [], []

    for case_id in v1_map:
        if case_id in v2_map:
            o1 = float((v1_map[case_id].get("judge_scores") or {}).get("overall", 0))
            o2 = float((v2_map[case_id].get("judge_scores") or {}).get("overall", 0))
            if o2 > o1 + 0.05:
                improved.append((case_id, o1, o2))
            elif o2 < o1 - 0.05:
                degraded.append((case_id, o1, o2))

    return {
        "summary_v1": s1,
        "summary_v2": s2,
        "pass_rate_change": s2.pass_rate - s1.pass_rate,
        "avg_overall_change": s2.avg_overall - s1.avg_overall,
        "improved_cases": improved,
        "degraded_cases": degraded,
    }