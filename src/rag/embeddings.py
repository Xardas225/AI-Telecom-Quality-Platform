"""
🔤 Local Embedder — локальные эмбеддинги через sentence-transformers
================================================================

Почему локальная модель, а не GLM API?
1. Бесплатно — 0 затрат на каждый запрос
2. Offline — работает без интернета после первой загрузки
3. Приватность — данные не покидают компьютер
4. Скорость — нет сетевой задержки
5. Мультиязычность — отлично понимает русский!

Модель: paraphrase-multilingual-MiniLM-L12-v2
- 384 измерения (компактно)
- Поддерживает RU/EN/CN и 50+ языков
- Обучена на задаче пафраза (смысловые синонимы)
- ~420MB на диске
"""

from pathlib import Path
from typing import List
import logging

logger = logging.getLogger(__name__)

# Глобальный кэш модели (загружается один раз)
_model_cache = None
_model_name = "paraphrase-multilingual-MiniLM-L12-v2"


class LocalEmbedder:
    """
    Локальный эмбеддер на основе sentence-transformers.
    
    Использование:
        embedder = LocalEmbedder()
        vectors = embedder.encode(["текст 1", "текст 2"])
        # vectors.shape = (2, 384)
    
    Атрибуты:
        model_name: название модели sentence-transformers
        dimension: размерность вектора (384 для нашей модели)
    """
    
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or _model_name
        self._model = None
        self._dimension = 384  # известно заранее для этой модели
    
    @property
    def model(self):
        """Ленивая загрузка модели (при первом вызове)."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Загрузка модели: {self.model_name}...")
                self._model = SentenceTransformer(self.model_name)
                logger.info(f"Модель загружена: {self.model_name}")
            except ImportError:
                raise ImportError(
                    "sentence-transformers не установлен.\n"
                    "Установите: pip install sentence-transformers\n"
                    "Или используйте GLM embedding API."
                )
        return self._model
    
    @property
    def dimension(self) -> int:
        """Размерность вектора."""
        return self._dimension
    
    def encode(self, texts: List[str]) -> list:
        """
        Кодирует текст(ы) в вектор(ы).
        
        Args:
            texts: один текст или список текстов
            
        Returns:
            Список векторов (list of arrays или 2D array)
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,  # L2-нормализация для cosine similarity
            show_progress_bar=False,
        )
        
        return embeddings
    
    def encode_single(self, text: str) -> list:
        """Кодирует один текст в вектор."""
        return self.encode(text)[0].tolist()
    
    def similarity(self, vec1: list, vec2: list) -> float:
        """
        Косинусное сходство между двумя векторами.
        
        Возвращает значение от -1 до 1 (1 = идентичны).
        Для нормализованных векторов = dot product.
        """
        import numpy as np
        a, b = np.array(vec1), np.array(vec2)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
