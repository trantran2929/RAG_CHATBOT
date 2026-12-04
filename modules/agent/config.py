"""Cấu hình cho agent, đọc từ biến môi trường.

- CHATBOT_MODE: "agent" (mặc định) hoặc "pipeline" (luồng LangGraph cũ).
- AGENT_LLM_BASE_URL / AGENT_LLM_MODEL / AGENT_LLM_API_KEY: endpoint OpenAI-compatible
  cho agent. Nếu không đặt, dùng lại LLM_BASE_URL / LLM_MODEL_NAME / LLM_API_KEY.
- AGENT_MAX_STEPS: số vòng gọi tool tối đa trong một câu hỏi.
- AGENT_FALLBACK_TO_PIPELINE: "1" để tự chuyển về pipeline cũ khi agent lỗi.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# Model đang serve trên vLLM (RTX 3060 12GB, --max-model-len 8192, --tool-call-parser hermes).
DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct-AWQ"


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AgentConfig:
    base_url: str = field(
        default_factory=lambda: (
            os.getenv("AGENT_LLM_BASE_URL")
            or os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
        ).rstrip("/")
    )
    model_name: str = field(
        default_factory=lambda: os.getenv("AGENT_LLM_MODEL")
        or os.getenv("LLM_MODEL_NAME", DEFAULT_MODEL_NAME)
    )
    api_key: str = field(
        default_factory=lambda: os.getenv("AGENT_LLM_API_KEY")
        or os.getenv("LLM_API_KEY", "dummy")
    )
    model_provider: str = field(
        default_factory=lambda: os.getenv("AGENT_LLM_PROVIDER", "openai")
    )
    temperature: float = field(
        default_factory=lambda: float(os.getenv("AGENT_TEMPERATURE", "0.2"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("AGENT_MAX_TOKENS", "1536"))
    )
    max_steps: int = field(
        default_factory=lambda: int(os.getenv("AGENT_MAX_STEPS", "5"))
    )
    max_history_turns: int = field(
        default_factory=lambda: int(os.getenv("AGENT_MAX_HISTORY_TURNS", "6"))
    )
    # Cắt bớt từng tin nhắn cũ để không vượt context 8192 token của model.
    max_history_chars: int = field(
        default_factory=lambda: int(os.getenv("AGENT_MAX_HISTORY_CHARS", "1500"))
    )
    fallback_to_pipeline: bool = field(
        default_factory=lambda: _env_bool("AGENT_FALLBACK_TO_PIPELINE", True)
    )


def chatbot_mode() -> str:
    mode = os.getenv("CHATBOT_MODE", "agent").strip().lower()
    return mode if mode in {"agent", "pipeline"} else "agent"
