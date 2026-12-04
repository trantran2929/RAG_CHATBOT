"""Điểm vào chung cho UI/API: chạy agent tool-calling (luồng duy nhất của chatbot)."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .agent import AgentResult, ChatAgent
from .config import AgentConfig

logger = logging.getLogger(__name__)

AGENT_ERROR_MESSAGE = (
    "Xin lỗi, hệ thống đang không kết nối được tới mô hình ngôn ngữ. "
    "Bạn thử lại sau ít phút nhé."
)

_agent: Optional[ChatAgent] = None


def get_agent() -> ChatAgent:
    global _agent
    if _agent is None:
        _agent = ChatAgent(config=AgentConfig())
    return _agent


def answer(
    user_query: str,
    session_id: str = "",
    history: Optional[List[Dict[str, Any]]] = None,
) -> AgentResult:
    """Trả lời một câu hỏi. Lỗi LLM (server tắt, vượt context...) được trả về
    thành câu trả lời có mode="error" thay vì ném exception lên UI."""
    try:
        return get_agent().run(user_query, history=history or [])
    except Exception as exc:  # noqa: BLE001
        logger.exception("Agent lỗi (session=%s): %s", session_id, exc)
        return AgentResult(answer=AGENT_ERROR_MESSAGE, mode="error")
