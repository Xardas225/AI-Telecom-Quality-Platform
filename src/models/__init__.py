# Pydantic Models
"""
📦 Pydantic модели — type-safe данные для всей платформы.

eval_models: TestCase, BotResponse, JudgeScores, DebugAnalysis, EvalResult
"""

from .eval_models import (
    TestCase, BotResponse, JudgeScores, RagCheck, DebugAnalysis,
    EvalResult, Verdict, ErrorType, QueryCategory,
)

__all__ = [
    "TestCase", "BotResponse", "JudgeScores", "RagCheck", "DebugAnalysis",
    "EvalResult", "Verdict", "ErrorType", "QueryCategory",
]
