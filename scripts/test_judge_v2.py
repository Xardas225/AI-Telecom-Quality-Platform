"""Изолированный тест judge_v2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

print("Importing judge_v2...")
from src.evaluation.judge_v2 import judge_response

print("Calling judge_response (small test)...")
scores = judge_response(
    query="Сколько стоит тариф?",
    answer="Тариф стоит 500 рублей в месяц.",
    expected_facts=["500"],
    forbidden_facts=[],
    kb_context="Тариф Безлимит 500: 500 руб/мес, безлимитный интернет.",
)

print(f"Overall: {scores.overall}")
print(f"Correctness: {scores.correctness}")
print(f"Reasoning: {scores.reasoning}")
print("SUCCESS")
