# Evaluation Engine — Eval & Debug (LangGraph Graph #1)
"""
🧪 Eval Engine — тестирование и диагностика бота.

Компоненты:
    - eval_graph: LangGraph StateGraph (оркестрация eval)
    - mock_bot: имитация существующего бота (с багами)
"""

from .eval_graph import build_eval_graph, run_eval
from .mock_bot import MockTelecomBot

__all__ = ["build_eval_graph", "run_eval", "MockTelecomBot"]
