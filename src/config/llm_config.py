"""
🤖 LLM Configuration — GLM Models Setup
=========================================
Конфигурация GLM моделей для разных задач.

Стратегия выбора модели (Fallback Routing):
--------------------------------------------
1. **GLM-5.3-Flash** — для простых задач (router, классификация)
   - Дёшево / бесплатно
   - Быстрый response
   - Меньше качество reasoning

2. **GLM-5.3** — для сложных задач (judge, planning, response generation)
   - Дороже
   - Качественный reasoning
   - Лучше следует инструкциям

3. **embedding-3** — для RAG векторизации
   - Специализирован для эмбеддингов
   - 2048 измерений

Почему OpenAI SDK с GLM?
--------------------------
ZhipuAI предоставляет OpenAI-совместимый API!
Это значит мы можем использовать стандартный openai пакет,
просто заменив base_url и api_key.
Всё экосистема LangChain/OpenAI работает out-of-the-box.

Цены GLM (примерные, проверяйте на bigmodel.cn/pricing):
- glm-5.3-flash: input ¥0.1/M tokens, output ¥1/M tokens (условно бесплатный)
- glm-5.3: input ¥1/M tokens, output ¥2/M tokens
- embedding-3: ¥0.5/M tokens
"""

from dataclasses import dataclass
from typing import Optional

# Импортируем наши настройки
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config.settings import settings


@dataclass(frozen=True)
class ModelConfig:
    """Конфигурация одной модели."""
    name: str               # ID модели (например, "glm-5.3")
    display_name: str       # Читаемое имя (например, "GLM-5.3 Primary")
    role: str               # Роль: "primary" / "fast" / "embedding" / "judge"
    temperature: float = 0.7  # Temperature по умолчанию
    max_tokens: int = 2048   # Max tokens в ответе


# ============================================
# Реестр моделей — все модели в одном месте
# ============================================
MODEL_REGISTRY: dict[str, ModelConfig] = {
    # --- Основная модель (качественный reasoning) ---
    "primary": ModelConfig(
        name=settings.llm_primary_model,
        display_name="GLM-5.3 (Primary)",
        role="primary",
        temperature=0.3,       # Низкая temperature = более детерминированный
        max_tokens=4096,
    ),
    
    # --- Быстрая модель (простые задачи) ---
    "fast": ModelConfig(
        name=settings.llm_fast_model,
        display_name="GLM-5.3-Flash (Fast)",
        role="fast",
        temperature=0.1,       # Очень низкая для классификации
        max_tokens=1024,
    ),
    
    # --- Judge модель (оценка качества) ---
    "judge": ModelConfig(
        name=settings.eval_llm_model,
        display_name="GLM-5.3 (Judge)",
        role="judge",
        temperature=0.1,       # Минимальная для consistency
        max_tokens=2048,
    ),
    
    # --- Embedding модель ---
    "embedding": ModelConfig(
        name=settings.embedding_model,
        display_name="Embedding-3",
        role="embedding",
        temperature=0.0,       # Не имеет смысла для embeddings
       _max_tokens=0,          # Не применимо
    ),
}


def get_model_config(role: str) -> ModelConfig:
    """
    Получить конфигурацию модели по роли.
    
    Args:
        role: Роль модели ("primary", "fast", "judge", "embedding")
        
    Returns:
        ModelConfig для запрошенной роли
        
    Raises:
        ValueError: если роль неизвестна
    """
    if role not in MODEL_REGISTRY:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model role: '{role}'. Available roles: {available}"
        )
    return MODEL_REGISTRY[role]


def create_openai_client(model_role: str = "primary"):
    """
    Создать OpenAI-совместимый клиент для GLM.
    
    Это ключевой момент! Мы используем стандартный OpenAI Python SDK,
    но направляем запросы на серверы ZhipuAI.
    
    Args:
        model_role: Роль модели ("primary", "fast", "judge")
        
    Returns:
        Кортеж (openai_client, model_config)
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError(
            "Пакет 'openai' не установлен. "
            "Выполните: pip install openai"
        )
    
    config = get_model_config(model_role)
    
    client = OpenAI(
        api_key=settings.zhipuai_api_key,
        base_url=settings.zhipuai_base_url,
    )
    
    return client, config


# ============================================
# Fallback Chain — цепочка fallback'ов
# ============================================
# Если основная модель недоступна → пробуем следующую
FALLBACK_CHAIN = ["primary", "fast"]  # primary → fast (но fast может быть хуже качеством)


def create_client_with_fallback():
    """
    Создать клиент с fallback-логикой.
    
    Возвращает функцию, которая сама пробует модели по очереди.
    """
    clients = {}
    for role in FALLBACK_CHAIN:
        try:
            client, config = create_openai_client(role)
            clients[role] = (client, config)
        except Exception as e:
            print(f"[WARN] Не удалось инициализировать модель '{role}': {e}")
    
    if not clients:
        raise RuntimeError(
            "Не удалось инициализировать ни одну модель! "
            "Проверьте ZHIPUAI_API_KEY в .env"
        )
    
    return clients
