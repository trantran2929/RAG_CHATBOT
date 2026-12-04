import unittest

from modules.core.state import GlobalState
from modules.nodes import prompt_builder


class PromptHistoryTests(unittest.TestCase):
    def test_history_is_limited_to_recent_short_messages(self):
        history = []
        for i in range(30):
            history.append({"role": "user", "content": f"câu hỏi số {i}"})
            history.append({"role": "assistant", "content": f"trả lời {i} " + "y" * 3000})
        state = GlobalState(user_query="mới", route_to="rag", conversation_history=history)
        prompt_builder.build_prompt(state)

        self.assertNotIn("câu hỏi số 0", state.prompt)
        self.assertIn("câu hỏi số 29", state.prompt)
        self.assertNotIn("y" * (prompt_builder.MAX_HISTORY_MESSAGE_CHARS + 1), state.prompt)


if __name__ == "__main__":
    unittest.main()
