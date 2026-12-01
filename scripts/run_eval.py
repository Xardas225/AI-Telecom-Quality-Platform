"""
Runner для Eval Graph v2 (unbuffered output + метрики).

Запуск:
    python -u scripts/run_eval.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.eval_graph import run_eval
from src.evaluation.metrics import summarize_results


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
