"""Vòng lặp agent (ReAct) xây bằng LangGraph.

    START -> agent --(có tool_calls)--> tools -> agent -> ... -> END
                  \\--(không có tool_calls)--> END
    Khi vượt AGENT_MAX_STEPS: agent -> finalize (LLM trả lời không kèm tool) -> END

LLM được truyền vào từ ngoài (hoặc tạo từ AgentConfig) nên có thể thay bằng
bất kỳ model nào hỗ trợ tool-calling qua API OpenAI-compatible (vLLM, OpenAI, ...).
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .config import AgentConfig
from .prompts import FINALIZE_INSTRUCTION, build_system_prompt
from .tools import ToolContext, build_tools


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    steps: int


@dataclass
class AgentResult:
    answer: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    mode: str = "agent"


def create_llm(config: AgentConfig):
    """Tạo chat model từ cấu hình (mặc định: endpoint OpenAI-compatible như vLLM)."""
    from langchain.chat_models import init_chat_model

    kwargs: Dict[str, Any] = {
        "model": config.model_name,
        "model_provider": config.model_provider,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.model_provider == "openai":
        kwargs.update(base_url=config.base_url, api_key=config.api_key)
    return init_chat_model(**kwargs)


# ---------------------------------------------------------------------------
# Hỗ trợ model nhỏ (vd. Llama 3 8B, Qwen2.5 7B) đôi khi trả tool call dạng JSON
# trong content (có thể bọc trong <tool_call>...</tool_call> kiểu Hermes/Qwen)
# thay vì trường tool_calls chuẩn.
# ---------------------------------------------------------------------------

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.S)
_HERMES_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def _recover_text_tool_calls(msg: AIMessage, tool_names: Sequence[str]) -> AIMessage:
    if msg.tool_calls or not isinstance(msg.content, str):
        return msg
    text = msg.content.strip()
    text = re.sub(r"^<\|python_tag\|>", "", text).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text).strip()
    if text.startswith("<tool_call>"):
        try:
            items = [json.loads(block) for block in _HERMES_CALL_RE.findall(text)]
        except (ValueError, TypeError):
            return msg
    else:
        match = _JSON_BLOCK_RE.search(text)
        if not match or match.start() > 0:
            return msg
        try:
            payload = json.loads(match.group(0))
        except (ValueError, TypeError):
            return msg
        items = payload if isinstance(payload, list) else [payload]

    calls = []
    for item in items:
        if not isinstance(item, dict):
            return msg
        name = item.get("name") or (item.get("function") or {}).get("name")
        args = item.get("parameters", item.get("arguments", item.get("args", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return msg
        if name not in tool_names or not isinstance(args, dict):
            return msg
        calls.append({"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:12]}"})
    if not calls:
        return msg
    return AIMessage(content="", tool_calls=calls, id=msg.id)


def _message_text(msg: BaseMessage) -> str:
    content = msg.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts).strip()
    return str(content).strip()


def _clean_answer(text: str) -> str:
    text = re.sub(
        r"^\s*\**\s*(Assistant|Trợ lý)\s*\**\s*:\s*", "", text or "", flags=re.I
    )
    return text.strip()


class ChatAgent:
    """Agent tài chính: LLM + tools + vòng lặp LangGraph."""

    def __init__(self, llm=None, config: Optional[AgentConfig] = None):
        self.config = config or AgentConfig()
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            self._llm = create_llm(self.config)
        return self._llm

    def _build_graph(self, tools: List[BaseTool]):
        tools_by_name = {t.name: t for t in tools}
        llm_with_tools = self.llm.bind_tools(tools)
        max_steps = max(1, self.config.max_steps)

        def agent_node(state: AgentState) -> Dict[str, Any]:
            response = llm_with_tools.invoke(state["messages"])
            if not isinstance(response, AIMessage):
                response = AIMessage(content=str(getattr(response, "content", response)))
            response = _recover_text_tool_calls(response, list(tools_by_name))
            return {"messages": [response]}

        def tools_node(state: AgentState) -> Dict[str, Any]:
            last = state["messages"][-1]
            results = []
            for call in last.tool_calls:
                tool_obj = tools_by_name.get(call["name"])
                if tool_obj is None:
                    content = f"LỖI: không có công cụ tên '{call['name']}'."
                else:
                    try:
                        content = str(tool_obj.invoke(call.get("args") or {}))
                    except Exception as exc:  # sai tham số, v.v.
                        content = f"LỖI khi gọi {call['name']}: {exc}"
                results.append(
                    ToolMessage(content=content, tool_call_id=call["id"], name=call["name"])
                )
            return {"messages": results, "steps": state.get("steps", 0) + 1}

        def finalize_node(state: AgentState) -> Dict[str, Any]:
            last = state["messages"][-1]
            # Model muốn gọi tiếp tool nhưng đã hết lượt: trả lời các tool call
            # bằng thông báo để lịch sử hợp lệ, rồi yêu cầu trả lời cuối.
            pending = [
                ToolMessage(
                    content="Không thực hiện: đã đạt giới hạn số lần gọi công cụ.",
                    tool_call_id=c["id"],
                    name=c["name"],
                )
                for c in getattr(last, "tool_calls", []) or []
            ]
            messages = list(state["messages"]) + pending + [HumanMessage(content=FINALIZE_INSTRUCTION)]
            response = self.llm.invoke(messages)
            text = _message_text(response) if isinstance(response, BaseMessage) else str(response)
            return {"messages": pending + [AIMessage(content=text)]}

        def route_after_agent(state: AgentState) -> str:
            last = state["messages"][-1]
            if not getattr(last, "tool_calls", None):
                return END
            if state.get("steps", 0) >= max_steps:
                return "finalize"
            return "tools"

        graph = StateGraph(AgentState)
        graph.add_node("agent", agent_node)
        graph.add_node("tools", tools_node)
        graph.add_node("finalize", finalize_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges(
            "agent", route_after_agent, {"tools": "tools", "finalize": "finalize", END: END}
        )
        graph.add_edge("tools", "agent")
        graph.add_edge("finalize", END)
        return graph.compile()

    def _history_messages(self, history: Optional[List[Dict[str, Any]]]) -> List[BaseMessage]:
        if not history:
            return []
        limit = max(0, self.config.max_history_turns) * 2
        msgs: List[BaseMessage] = []
        for item in history[-limit:] if limit else []:
            if not isinstance(item, dict):
                continue
            content = (item.get("content") or "").strip()
            if not content:
                continue
            max_chars = self.config.max_history_chars
            if max_chars > 0 and len(content) > max_chars:
                content = content[:max_chars].rstrip() + " ...(đã rút gọn)"
            role = (item.get("role") or "").lower()
            if role == "user":
                msgs.append(HumanMessage(content=content))
            elif role == "assistant":
                msgs.append(AIMessage(content=content))
        return msgs

    def run(self, user_query: str, history: Optional[List[Dict[str, Any]]] = None) -> AgentResult:
        ctx = ToolContext()
        tools = build_tools(ctx)
        app = self._build_graph(tools)

        messages: List[BaseMessage] = [SystemMessage(content=build_system_prompt())]
        messages += self._history_messages(history)
        messages.append(HumanMessage(content=user_query))

        # recursion_limit: mỗi bước tool = 2 node, cộng dư cho agent/finalize.
        final_state = app.invoke(
            {"messages": messages, "steps": 0},
            config={"recursion_limit": 2 * max(1, self.config.max_steps) + 6},
        )
        last = final_state["messages"][-1]
        answer = _clean_answer(_message_text(last))
        if not answer:
            answer = "Xin lỗi, tôi chưa tạo được câu trả lời. Bạn thử hỏi lại theo cách khác nhé."
        return AgentResult(
            answer=answer,
            sources=ctx.sources,
            tool_calls=ctx.calls,
            steps=final_state.get("steps", 0),
        )
