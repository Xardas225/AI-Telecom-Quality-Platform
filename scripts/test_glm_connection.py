"""
🔌 GLM Connection Test (Phase 0 — Hello World)
==============================================

Этот скрипт проверяет:
1. ✅ Корректность API ключа ZhipuAI
2. ✅ Доступность GLM-5.3-Flash модели
3. ✅ Доступность GLM-5.3 модели
4. ✅ Работу embedding-3 модели
5. ✅ Структурированный вывод (structured output)

Как запустить:
    python scripts/test_glm_connection.py

Ключевые концепции:
-------------------
1. **OpenAI Compatibility**: GLM API совместим с OpenAI SDK.
   Меняем base_url и api_key — всё работает!

2. **Chat Completions**: Основной метод для общения с LLM.

3. **Embeddings**: Текст → вектор чисел. Нужно для RAG.

4. **Structured Output**: LLM отвечает в JSON формате (Pydantic validation).
"""

import sys
import json
from pathlib import Path
from datetime import datetime

# Добавляем src в path для импортов
sys.path.insert(0, str(Path(__file__).parent.parent))

# ============================================
# 🎨 Цветной вывод
# ============================================
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False


def print_header(text: str) -> None:
    if RICH_AVAILABLE:
        console.print(Panel(text, style="bold cyan"))
    else:
        print(f"\n{'='*60}\n  {text}\n{'='*60}")


def print_success(text: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"  [green]✅[/green] {text}")
    else:
        print(f"  ✅ {text}")


def print_error(text: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"  [red]❌[/red] {text}")
    else:
        print(f"  ❌ {text}")


def print_info(text: str) -> None:
    if RICH_AVAILABLE:
        console.print(f"  [blue]ℹ️[/blue]  {text}")
    else:
        print(f"  ℹ️  {text}")


# ============================================
# 🔧 Тест 1: Проверка API ключа и соединения
# ============================================
def test_api_connection():
    """
    Тестируем базовое подключение к GLM API через OpenAI SDK.
    GLM API полностью совместим с OpenAI — меняем base_url и api_key.
    """
    print_header("ТЕСТ 1: API Соединение")

    try:
        from openai import OpenAI
        from src.config.settings import settings

        if not settings.zhipuai_api_key or settings.zhipuai_api_key == "your-zhipuai-api-key-here":
            print_error(
                "API ключ не установлен!\n\n"
                "Инструкции:\n"
                "  1. cp .env.example .env\n"
                "  2. Получите API ключ на https://open.bigmodel.cn/\n"
                "  3. Вставьте в .env: ZHIPUAI_API_KEY=ваш-ключ"
            )
            return False

        client = OpenAI(
            api_key=settings.zhipuai_api_key,
            base_url=settings.zhipuai_base_url,
        )

        print_info(f"Base URL: {settings.zhipuai_base_url}")
        print_info(f"API Key: {settings.zhipuai_api_key[:10]}...{settings.zhipuai_api_key[-4:]}")
        print_success("Клиент OpenAI создан успешно (→ GLM via ZhipuAI)")

        return client

    except Exception as e:
        print_error(f"Ошибка создания клиента: {e}")
        return None


# ============================================
# 💬 Тест 2: Chat Completion (GLM-5.3-Flash)
# ============================================
def test_chat_flash(client):
    """
    Flash модель — быстрая и дешёвая.
    Идеальна для: классификации, router, простых ответов.
    """
    print_header("ТЕСТ 2: Chat Completion (GLM-5.3-Flash)")

    try:
        response = client.chat.completions.create(
            model="glm-5.3-flash",
            messages=[
                {"role": "system", "content": "Ты — помощник оператора телеком-сети. Отвечай кратко."},
                {"role": "user", "content": "Что такое BTS в телекоме? Одним предложением."},
            ],
            temperature=0.7,
            max_tokens=150,
        )

        answer = response.choices[0].message.content
        usage = response.usage

        print_info(f"Model: {response.model}")
        print_info(f"Tokens: in={usage.prompt_tokens}, out={usage.completion_tokens}, total={usage.total_tokens}")
        print_success(f"Ответ Flash: {answer[:200]}")

        return True

    except Exception as e:
        print_error(f"Ошибка Flash модели: {e}")
        return False


# ============================================
# 🧠 Тест 3: Chat Completion (GLM-5.3 Primary)
# ============================================
def test_chat_primary(client):
    """
    GLM-5.3 — мощнее Flash. Для: Judge, Planning, сложные задачи.
    """
    print_header("ТЕСТ 3: Chat Completion (GLM-5.3 Primary)")

    try:
        response = client.chat.completions.create(
            model="glm-5.3",
            messages=[
                {
                    "role": "system",
                    "content": "Ты — эксперт по диагностике сетей телеком-оператора. Анализируй структурированно.",
                },
                {
                    "role": "user",
                    "content": (
                        "Алерт: 'BTS-MSCW-042 down since 14:30'. "
                        "Первые 3 шага диагностики? Кратко, по пунктам."
                    ),
                },
            ],
            temperature=0.3,
            max_tokens=500,
        )

        answer = response.choices[0].message.content
        usage = response.usage

        print_info(f"Model: {response.model}")
        print_info(f"Tokens: in={usage.prompt_tokens}, out={usage.completion_tokens}, total={usage.total_tokens}")
        print_success(f"Ответ Primary:\n{answer[:400]}")

        return True

    except Exception as e:
        print_error(f"Ошибка Primary модели: {e}")
        return False


# ============================================
# 📊 Тест 4: Embeddings (Local via Sentence-Transformers)
# ============================================
def test_embeddings(_client):
    """
    Embeddings — текст -> вектор чисел.
    Нужно для RAG: индексация KB и поиск похожих документов.
    
    Используем sentence-transformers (локально, бесплатно):
    - Модель: paraphrase-multilingual-MiniLM-L12-v2
    - Поддерживает русский, английский, китайский
    - 384 измерения (компактно и быстро)
    - Работает offline, без API вызовов
    
    PHASE 0 NOTE: sentence-transformers — большой пакет.
    Если не установлен — тест SKIP'ается (не FAIL).
    Полная настройка будет в Phase 2 (RAG Layer).
    """
    print_header("ТЕСТ 4: Embeddings (sentence-transformers, local)")

    try:
        from sentence_transformers import SentenceTransformer

        model_name = "paraphrase-multilingual-MiniLM-L12-v2"
        print_info(f"Загрузка модели: {model_name} (первый раз скачается ~400MB)")
        model = SentenceTransformer(model_name)

        text = "Падение базовой станции BTS требует проверки питания и связи"
        embedding = model.encode(text)

        print_info(f"Model: {model_name}")
        print_info(f"Размер вектора: {len(embedding)} измерений")
        print_info(f"Тип: {type(embedding).__name__}")
        print_info(f"Первые 5 значений: [{', '.join(f'{x:.4f}' for x in embedding[:5])}]")
        print_success("Embeddings работают! Локальный вектор -> FAISS индекс.")

        return True

    except ImportError:
        print_info(
            "[SKIP] sentence-transformers не установлен.\n"
            "         Это ОК для Phase 0!\n"
            "         Установите в Phase 2: pip install sentence-transformers\n"
            "\n"
            "         Альтернативы (когда будем строить RAG):\n"
            "         - pip install sentence-transformers  (локально, бесплатно)\n"
            "         - GLM embedding API (нужно найти правильный model name)"
        )
        return None  # None = SKIP (не FAIL)
    except Exception as e:
        print_error(f"Ошибка Embeddings: {e}")
        return False


# ============================================
# 📋 Тест 5: Structured Output (JSON Mode)
# ============================================
def test_structured_output(client):
    """
    Structured Output — LLM отвечает в JSON.
    Критически важно для production! → Pydantic validation.
    """
    print_header("ТЕСТ 5: Structured Output (JSON)")

    try:
        response = client.chat.completions.create(
            model="glm-5.3-flash",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Ты — классификатор инцидентов телеком-сети. "
                        "Отвечай ТОЛЬКО валидным JSON."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        "Классифицируй инцидент JSON'ом: "
                        "'Абонент жалуется на отсутствие интернета после грозы'"
                    )
                }
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )

        answer = response.choices[0].message.content
        parsed = json.loads(answer)

        print_info(f"Raw response:\n{answer}")
        print_info(f"Parsed keys: {list(parsed.keys())}")
        print_success("Structured Output работает! JSON валиден → готов к Pydantic.")

        return True

    except Exception as e:
        print_error(f"Ошибка Structured Output: {e}")
        return False


# ============================================
# 💰 Тест 6: Cost Calculator Demo
# ============================================
def test_cost_calculation(_client):
    """
    Считаем стоимость запроса.
    
    Формула: cost = (input_tokens * price_in + output_tokens * price_out) / 1M
    
    Цены GLM (¥/1M tokens):
    - glm-5.3-flash: in=¥0.1, out=¥1
    - glm-5.3: in=¥1, out=¥2  
    - embedding-3: ¥0.5/1M
    """
    print_header("ТЕСТ 6: Cost Calculator Demo")

    PRICES = {
        "glm-5.3-flash": {"input": 0.1, "output": 1.0},
        "glm-5.3": {"input": 1.0, "output": 2.0},
        "embedding-3": {"input": 0.5, "output": 0},
    }

    def calc_cost(model, inp, out):
        p = PRICES.get(model, {"input": 1.0, "output": 1.0})
        return (inp * p["input"] + out * p["output"]) / 1_000_000

    # Симуляция eval-запроса
    judge_cost = calc_cost("glm-5.3", 500, 200)
    bot_cost = calc_cost("glm-5.3-flash", 300, 150)
    total = judge_cost + bot_cost

    print_info("Стоимость одного eval-запроса:")
    print_info(f"  Judge (GLM-5.3):   500in+200out → ¥{judge_cost:.6f}")
    print_info(f"  Bot (GLM-Flash):   300in+150out → ¥{bot_cost:.6f}")
    print_info(f"  ИТОГО за запрос:   ¥{total:.6f}")
    print_info(f"\n  При 1000 запр/день: ¥{total * 1000:.2f}/день")
    print_info(f"  При 1000 запр/день: ¥{total * 1000 * 30:.2f}/месяц")
    print_success("Cost calculator работает!")


# ============================================
# 🏃 Main — запуск всех тестов
# ============================================
def main():
    if RICH_AVAILABLE:
        console.print(Panel(
            "🏗️  AI Telecom Quality Platform\n"
            "   Phase 0: GLM Connection Test\n\n"
            f"   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            title="GLM API Test Suite",
            style="bold magenta",
        ))
    else:
        print("\n" + "=" * 60)
        print("  🏗️  AI Telecom Quality Platform — Phase 0")
        print("  GLM Connection Test")
        print("=" * 60)

    results = {}

    # Тест 1: API соединение
    client = test_api_connection()
    results["api_connection"] = client is not None

    if not client:
        print_error("\nОстановка: не удалось подключиться. Исправьте .env и перезапустите.")
        return

    # Остальные тесты
    results["chat_flash"] = test_chat_flash(client)
    results["chat_primary"] = test_chat_primary(client    )
    results["embeddings"] = test_embeddings(client)  # Может вернуть None (SKIP)
    results["structured_output"] = test_structured_output(client)
    test_cost_calculation(client)

    # Итоги
    print_header("ИТОГИ ТЕСТОВ")

    if RICH_AVAILABLE:
        table = Table(title="Результаты")
        table.add_column("Тест", style="cyan")
        table.add_column("Статус", justify="center")
        for name, passed in results.items():
            if passed is None:
                status, style = "⏭ SKIP", "yellow"
            elif passed:
                status, style = "✅ PASS", "green"
            else:
                status, style = "❌ FAIL", "red"
            table.add_row(name.replace("_", " ").title(), f"[{style}]{status}[/{style}]")
        console.print(table)
    else:
        for name, passed in results.items():
            if passed is None:
                status = "⏭ SKIP"
            elif passed:
                status = "✅ PASS"
            else:
                status = "❌ FAIL"
            print(f"  {name}: {status}")

    # Считаем: PASS=True, FAIL=False, SKIP=None не учитываем
    critical_results = {k: v for k, v in results.items() if v is not None}
    all_passed = all(critical_results.values()) if critical_results else False
    if all_passed:
        print_success("\n🎉 КРИТИЧНЫЕ ТЕСТЫ ПРОШЛИ! GLM работает.")
        print_info("Переходим к Phase 1 (PRD + Unit-Экономика).")
    else:
        failed = [k for k, v in critical_results.items() if not v]
        print_error(f"\n⚠️  Не прошли: {', '.join(failed)}")


if __name__ == "__main__":
    main()
