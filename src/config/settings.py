"""
📋 Application Settings (Pydantic Settings)
============================================
Читает переменные окружения из .env файла.

Почему Pydantic Settings?
--------------------------
1. Type-safe — все переменные типизированы
2. Validation — если переменная отсутствует или неверного типа → ошибка при старте, не в рантайме
3. .env support — автоматически читает .env через python-dotenv
4. IDE autocomplete — все настройки видны в IDE

Пример использования:
    from src.config.settings import settings
    print(settings.zhipuai_api_key)
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class AppSettings(BaseSettings):
    """Основные настройки приложения."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- ZhipuAI (GLM) API ---
    zhipuai_api_key: str = Field(
        default="",
        description="ZhipuAI API ключ для GLM моделей",
    )
    zhipuai_base_url: str = Field(
        default="https://open.bigmodel.cn/api/paas/v4",
        description="Базовый URL GLM API (OpenAI-совместимый)",
    )

    # --- LLM Models ---
    llm_primary_model: str = Field(
        default="glm-5.3",
        description="Основная модель для сложных задач (judge, reasoning)",
    )
    llm_fast_model: str = Field(
        default="glm-5.3-flash",
        description="Быстрая модель для простых задач (router, classification)",
    )
    embedding_model: str = Field(
        default="embedding-3",
        description="Модель эмбеддингов для RAG",
    )

    # --- Application ---
    environment: str = Field(
        default="development",
        description="Окружение: development / staging / production",
    )
    log_level: str = Field(
        default="DEBUG",
        description="Уровень логирования",
    )

    # --- RAG Configuration ---
    vector_store_path: str = Field(
        default="./data/vector_stores",
        description="Путь для хранения FAISS индексов",
    )
    chunk_size: int = Field(
        default=512,
        description="Размер чанка для разбиения документов (токены)",
    )
    chunk_overlap: int = Field(
        default=50,
        description="Перекрытие между чанками",
    )
    top_k_retrieval: int = Field(
        default=5,
        description="Количество документов для извлечения",
    )

    # --- Evaluation ---
    eval_llm_model: str = Field(
        default="glm-5.3",
        description="Модель для LLM-as-Judge",
    )
    judge_temperature: float = Field(
        default=0.1,
        description="Temperature для judge (низкая = детерминированный)",
    )

    # --- Observability ---
    observability_db_path: str = Field(
        default="./data/logs/observability.db",
        description="Путь к БД для логов наблюдаемости",
    )
    anomaly_threshold: float = Field(
        default=0.7,
        description="Порог аномалии (0-1, выше = строже)",
    )


@lru_cache
def get_settings() -> AppSettings:
    """
    Singleton для настроек (cached).
    
    Почему singleton?
    Настройки читаются один раз и кешируются. При повторных вызовах
    возвращается тот же объект — экономим время на чтение .env.
    """
    return AppSettings()


# Глобальный экземпляр для удобного импорта
settings = get_settings()
