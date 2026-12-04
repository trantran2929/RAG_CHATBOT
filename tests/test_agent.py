import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from modules.agent import runner
from modules.agent.agent import ChatAgent, _recover_text_tool_calls
from modules.agent.config import AgentConfig
from modules.agent.tools import ToolContext, build_tools


class ScriptedLLM:
    """LLM giả: trả lần lượt các AIMessage đã định sẵn, ghi lại input."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = [t.name for t in tools]
        return self

    def invoke(self, messages, **kwargs):
        self.calls.append(list(messages))
        return self.responses.pop(0)


def tool_call(name, args, call_id="c1"):
    return {"name": name, "args": args, "id": call_id}


class AgentLoopTests(unittest.TestCase):
    def make_agent(self, responses, max_steps=5):
        llm = ScriptedLLM(responses)
        return ChatAgent(llm=llm, config=AgentConfig(max_steps=max_steps)), llm

    def test_direct_answer_without_tools(self):
        agent, llm = self.make_agent([AIMessage(content="Xin chào! Tôi giúp gì được cho bạn?")])
        result = agent.run("chào bạn")
        self.assertEqual(result.answer, "Xin chào! Tôi giúp gì được cho bạn?")
        self.assertEqual(result.steps, 0)
        self.assertEqual(result.tool_calls, [])
        self.assertIn("forecast_stock", llm.bound_tools)
        self.assertIn("search_news", llm.bound_tools)

    @patch("modules.agent.tools.forecast_impl", return_value="FPT phiên tới: tăng nhẹ")
    @patch("modules.agent.tools.stock_quote_impl", return_value="FPT: 120.000 VND (+1,2%)")
    def test_parallel_tool_calls_then_answer(self, quote, forecast):
        agent, llm = self.make_agent(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        tool_call("get_stock_quote", {"symbol": "fpt"}, "a"),
                        tool_call("forecast_stock", {"symbol": "FPT"}, "b"),
                    ],
                ),
                AIMessage(content="FPT đang ở 120.000 VND, mô hình dự báo tăng nhẹ."),
            ]
        )
        result = agent.run("nhận định FPT")
        self.assertEqual(result.steps, 1)
        self.assertEqual([c["tool"] for c in result.tool_calls], ["get_stock_quote", "forecast_stock"])
        quote.assert_called_once_with("fpt")
        forecast.assert_called_once_with("FPT", "next_session")
        tool_msgs = [m for m in llm.calls[1] if isinstance(m, ToolMessage)]
        self.assertEqual([m.content for m in tool_msgs], ["FPT: 120.000 VND (+1,2%)", "FPT phiên tới: tăng nhẹ"])
        self.assertIn("120.000", result.answer)

    @patch("modules.agent.tools.stock_quote_impl", side_effect=RuntimeError("vnstock timeout"))
    def test_tool_error_is_returned_to_llm(self, _quote):
        agent, llm = self.make_agent(
            [
                AIMessage(content="", tool_calls=[tool_call("get_stock_quote", {"symbol": "VCB"})]),
                AIMessage(content="Hiện không lấy được giá VCB, bạn thử lại sau."),
            ]
        )
        result = agent.run("giá VCB")
        self.assertFalse(result.tool_calls[0]["ok"])
        tool_msg = [m for m in llm.calls[1] if isinstance(m, ToolMessage)][0]
        self.assertIn("vnstock timeout", tool_msg.content)

    def test_unknown_tool_name(self):
        agent, llm = self.make_agent(
            [
                AIMessage(content="", tool_calls=[tool_call("does_not_exist", {})]),
                AIMessage(content="Xin lỗi."),
            ]
        )
        result = agent.run("abc")
        tool_msg = [m for m in llm.calls[1] if isinstance(m, ToolMessage)][0]
        self.assertIn("không có công cụ", tool_msg.content)
        self.assertEqual(result.answer, "Xin lỗi.")

    @patch("modules.agent.tools.market_summary_impl", return_value="VNINDEX 1.250")
    def test_max_steps_forces_final_answer(self, _summary):
        def loop_call(i):
            return AIMessage(content="", id=f"m{i}", tool_calls=[tool_call("get_market_summary", {}, f"c{i}")])

        agent, llm = self.make_agent(
            [loop_call(1), loop_call(2), loop_call(3), AIMessage(content="VNINDEX quanh 1.250 điểm.")],
            max_steps=2,
        )
        result = agent.run("thị trường thế nào")
        self.assertEqual(result.steps, 2)
        self.assertEqual(result.answer, "VNINDEX quanh 1.250 điểm.")
        self.assertEqual(len(result.tool_calls), 2)

    def test_history_is_passed_and_trimmed(self):
        agent, llm = self.make_agent([AIMessage(content="ok")])
        agent.config = AgentConfig(max_history_turns=1)
        history = [
            {"role": "user", "content": "cũ 1"},
            {"role": "assistant", "content": "trả lời cũ 1"},
            {"role": "user", "content": "cũ 2"},
            {"role": "assistant", "content": "trả lời cũ 2"},
        ]
        agent.run("mới", history=history)
        contents = [m.content for m in llm.calls[0]]
        self.assertNotIn("cũ 1", contents)
        self.assertIn("cũ 2", contents)
        self.assertEqual(contents[-1], "mới")

    @patch("modules.agent.tools.stock_quote_impl", return_value="HPG: 27.000 VND")
    def test_recovers_json_tool_call_in_content(self, _quote):
        agent, _ = self.make_agent(
            [
                AIMessage(content='{"name": "get_stock_quote", "parameters": {"symbol": "HPG"}}'),
                AIMessage(content="HPG đang ở 27.000 VND."),
            ]
        )
        result = agent.run("giá HPG")
        self.assertEqual(result.tool_calls[0]["tool"], "get_stock_quote")
        self.assertEqual(result.answer, "HPG đang ở 27.000 VND.")

    def test_recovers_hermes_tool_call_tags_in_content(self):
        msg = AIMessage(
            content=(
                '<tool_call>\n{"name": "get_stock_quote", "arguments": {"symbol": "FPT"}}\n</tool_call>\n'
                '<tool_call>\n{"name": "forecast_stock", "arguments": {"symbol": "FPT"}}\n</tool_call>'
            )
        )
        out = _recover_text_tool_calls(msg, ["get_stock_quote", "forecast_stock"])
        self.assertEqual([c["name"] for c in out.tool_calls], ["get_stock_quote", "forecast_stock"])
        self.assertEqual(out.tool_calls[0]["args"], {"symbol": "FPT"})

    def test_hermes_tag_with_unknown_tool_is_left_as_text(self):
        msg = AIMessage(content='<tool_call>{"name": "rm_rf", "arguments": {}}</tool_call>')
        self.assertIs(_recover_text_tool_calls(msg, ["get_stock_quote"]), msg)

    def test_long_history_messages_are_clipped(self):
        agent, llm = self.make_agent([AIMessage(content="ok")])
        agent.config = AgentConfig(max_history_turns=2, max_history_chars=50)
        history = [
            {"role": "user", "content": "hỏi cũ"},
            {"role": "assistant", "content": "x" * 5000},
        ]
        agent.run("mới", history=history)
        old_answer = llm.calls[0][2].content
        self.assertLess(len(old_answer), 100)
        self.assertTrue(old_answer.startswith("x" * 50))

    def test_default_model_is_qwen(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(AgentConfig().model_name, "Qwen/Qwen2.5-7B-Instruct-AWQ")
        with patch.dict(os.environ, {"LLM_MODEL_NAME": "my-model"}, clear=True):
            self.assertEqual(AgentConfig().model_name, "my-model")

    def test_plain_text_is_not_treated_as_tool_call(self):
        msg = AIMessage(content="Chỉ số tăng {mạnh} hôm nay")
        self.assertIs(_recover_text_tool_calls(msg, ["get_stock_quote"]), msg)


class ToolTests(unittest.TestCase):
    def test_invalid_symbol_returns_error_text(self):
        ctx = ToolContext()
        tools = {t.name: t for t in build_tools(ctx)}
        out = tools["get_stock_quote"].invoke({"symbol": "không hợp lệ"})
        self.assertTrue(out.startswith("LỖI"))
        self.assertFalse(ctx.calls[0]["ok"])

    def test_invalid_date_returns_error_text(self):
        tools = {t.name: t for t in build_tools(ToolContext())}
        out = tools["get_price_on_date"].invoke({"symbol": "VCB", "date": "hôm qua"})
        self.assertIn("YYYY-MM-DD", out)

    def test_sources_are_deduplicated(self):
        ctx = ToolContext()
        doc = {"title": "A", "url": "u", "time": "t", "score": 0.5}
        ctx.add_sources([doc, dict(doc)])
        self.assertEqual(len(ctx.sources), 1)

    def test_long_output_is_clipped(self):
        tools = {t.name: t for t in build_tools(ToolContext())}
        with patch("modules.agent.tools.market_summary_impl", return_value="x" * 10000):
            out = tools["get_market_summary"].invoke({})
        self.assertLess(len(out), 4100)


class RunnerTests(unittest.TestCase):
    def test_falls_back_to_pipeline_on_agent_error(self):
        class Boom:
            config = AgentConfig(fallback_to_pipeline=True)

            def run(self, *a, **k):
                raise ConnectionError("LLM down")

        fake = runner.AgentResult(answer="pipeline answer", mode="pipeline")
        with patch.dict(os.environ, {"CHATBOT_MODE": "agent"}), \
                patch.object(runner, "get_agent", return_value=Boom()), \
                patch.object(runner, "run_pipeline", return_value=fake):
            result = runner.answer("hỏi", "s1", [])
        self.assertEqual(result.answer, "pipeline answer")
        self.assertEqual(result.mode, "pipeline_fallback")

    def test_pipeline_mode_skips_agent(self):
        fake = runner.AgentResult(answer="p", mode="pipeline")
        with patch.dict(os.environ, {"CHATBOT_MODE": "pipeline"}), \
                patch.object(runner, "get_agent") as get_agent, \
                patch.object(runner, "run_pipeline", return_value=fake):
            result = runner.answer("hỏi", "s1", [])
        get_agent.assert_not_called()
        self.assertEqual(result.mode, "pipeline")


if __name__ == "__main__":
    unittest.main()
