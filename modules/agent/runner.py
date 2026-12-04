"""Điểm vào chung cho UI: chạy agent, hoặc pipeline cũ khi CHATBOT_MODE=pipeline
hay khi agent lỗi (AGENT_FALLBACK_TO_PIPELINE=1)."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .agent import AgentResult, ChatAgent
from .config import AgentConfig, chatbot_mode

logger = logging.getLogger(__name__)

_agent: Optional[ChatAgent] = None
_pipeline = None


def get_agent() -> ChatAgent:
    global _agent
    if _agent is None:
        _agent = ChatAgent(config=AgentConfig())
    return _agent


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from modules.core.graph import build_graph

        _pipeline = build_graph()
    return _pipeline


def run_pipeline(user_query: str, session_id: str, history: List[Dict[str, Any]]) -> AgentResult:
    from modules.core.state import GlobalState

    state = GlobalState(
        user_query=user_query,
        session_id=session_id,
        messages=[],
        conversation_history=list(history or []),
    )
    out = _get_pipeline().invoke(state)
    get = out.get if isinstance(out, dict) else (lambda k, d=None: getattr(out, k, d))
    sources = [
        {
            "title": d.get("title", ""),
            "url": d.get("url", ""),
            "time": d.get("time", ""),
            "score": d.get("score"),
        }
        for d in (get("retrieved_docs", []) or [])
    ]
    return AgentResult(
        answer=get("final_answer", "") or "Xin lỗi, không có câu trả lời.",
        sources=sources,
        mode="pipeline",
    )


def answer(
    user_query: str,
    session_id: str = "",
    history: Optional[List[Dict[str, Any]]] = None,
) -> AgentResult:
    history = history or []
    if chatbot_mode() == "pipeline":
        return run_pipeline(user_query, session_id, history)

    agent = get_agent()
    try:
        return agent.run(user_query, history=history)
    except Exception as exc:
        if not agent.config.fallback_to_pipeline:
            raise
        logger.warning("Agent lỗi, chuyển sang pipeline cũ: %s", exc)
        result = run_pipeline(user_query, session_id, history)
        result.mode = "pipeline_fallback"
        return result
