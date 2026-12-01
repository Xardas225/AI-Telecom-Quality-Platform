"""
Runner для Eval Graph v2 (unbuffered output + метрики + JSON export).

Запуск:
    python -u scripts/run_eval.py
"""
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.eval_graph import run_eval
from src.evaluation.metrics import summarize_results

RESULTS_PATH = Path(__file__).parent.parent / "data" / "logs" / "eval_results.json"


def save_results(results: list[dict], summary_text: str) -> Path:
    """Сохраняет результаты в JSON (для дашборда)."""
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": len([r for r in results if r]),
        "summary_text": summary_text,
        "results": results,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    print(f"\n💾 Результаты сохранены: {RESULTS_PATH}")
    return RESULTS_PATH


if __name__ == "__main__":
    start = time.time()

    print("Running eval (judge v2)...")
    results = run_eval()

    elapsed = time.time() - start

    # Агрегированные метрики
    summary = summarize_results(results)

    # Красивый отчёт
    print()
    print(summary.summary_text)

    print(f"\nВремя: {elapsed:.0f}с | Кейсов: {summary.total_cases}")

    # Сохраняем для дашборда
    save_results(results, summary.summary_text)

