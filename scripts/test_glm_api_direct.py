"""Прямой тест GLM API с json_object + max_tokens."""
from openai import OpenAI
import json

client = OpenAI(
    api_key="c4533ed89e804745a0f45f2e7f5f2c8b.MtYzqZUJIVamHBLG",
    base_url="https://open.bigmodel.cn/api/paas/v4",
    timeout=60.0,
)

# Тест 1: простой промпт + json_object + max_tokens=400
print("Test 1: json_object + max_tokens=400")
try:
    r = client.chat.completions.create(
        model="glm-5.3",
        messages=[{"role": "user", "content": "Оцени ответ 'Тариф стоит 500 руб' на запрос 'Сколько стоит?' JSON: {correctness, completeness, relevance, tone, overall, reasoning}"}],
        temperature=0.1,
        response_format={"type": "json_object"},
        max_tokens=400,
    )
    print(f"  Answer: {r.choices[0].message.content[:200]}")
    print(f"  Finish: {r.choices[0].finish_reason}")
    print(f"  Tokens: in={r.usage.prompt_tokens}, out={r.usage.completion_tokens}")
except Exception as e:
    print(f"  ERROR: {e}")

# Тест 2: без max_tokens
print("\nTest 2: json_object, NO max_tokens")
try:
    r = client.chat.completions.create(
        model="glm-5.3",
        messages=[{"role": "user", "content": "Оцени ответ 'Тариф стоит 500 руб' JSON: {correctness: 0-1, reasoning: str}"}],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    print(f"  Answer: {r.choices[0].message.content[:200]}")
    print(f"  Finish: {r.choices[0].finish_reason}")
except Exception as e:
    print(f"  ERROR: {e}")
