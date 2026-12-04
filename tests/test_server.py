import os
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from modules.agent.agent import AgentResult
from modules.server import app as server


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value

    def delete(self, key):
        self.store.pop(key, None)


class DownRedis:
    def get(self, key):
        raise ConnectionError("down")

    set = delete = get


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.redis = FakeRedis()
        patcher = patch.object(server, "_redis", return_value=self.redis)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(server.app)

    def fake_answer(self, calls):
        def _answer(query, session_id="", history=None):
            calls.append({"query": query, "session_id": session_id, "history": list(history or [])})
            return AgentResult(
                answer=f"trả lời: {query}",
                sources=[{"title": "t", "url": "u", "time": "", "score": np.float32(0.5)}],
                tool_calls=[{"tool": "search_news", "args": {}, "ok": True}],
            )
        return _answer

    def test_health(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})

    def test_chat_keeps_history_per_session_in_redis(self):
        calls = []
        with patch("modules.agent.runner.answer", self.fake_answer(calls)):
            r1 = self.client.post("/chat", json={"message": "giá FPT?"}).json()
            sid = r1["session_id"]
            r2 = self.client.post("/chat", json={"message": "còn VCB?", "session_id": sid}).json()

        self.assertEqual(r1["answer"], "trả lời: giá FPT?")
        self.assertAlmostEqual(r1["sources"][0]["score"], 0.5)
        self.assertEqual(r2["session_id"], sid)
        self.assertEqual(calls[1]["history"][0], {"role": "user", "content": "giá FPT?"})
        self.assertEqual(len(calls[1]["history"]), 2)

    def test_chat_uses_client_history_when_given(self):
        calls = []
        history = [{"role": "user", "content": "cũ"}, {"role": "assistant", "content": "ok"}]
        with patch("modules.agent.runner.answer", self.fake_answer(calls)):
            self.client.post("/chat", json={"message": "mới", "session_id": "s", "history": history})
        self.assertEqual(calls[0]["history"], history)

    def test_chat_works_when_redis_is_down(self):
        calls = []
        with patch.object(server, "_redis", return_value=DownRedis()), \
                patch("modules.agent.runner.answer", self.fake_answer(calls)):
            r = self.client.post("/chat", json={"message": "chào"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(calls[0]["history"], [])

    def test_agent_error_is_not_saved_to_history(self):
        err = lambda *a, **k: AgentResult(answer="lỗi", mode="error")  # noqa: E731
        with patch("modules.agent.runner.answer", err):
            r = self.client.post("/chat", json={"message": "x", "session_id": "s"}).json()
        self.assertEqual(r["mode"], "error")
        self.assertNotIn("chat:s", self.redis.store)

    def test_chat_rejects_empty_message(self):
        self.assertEqual(self.client.post("/chat", json={"message": ""}).status_code, 422)

    def test_api_key_is_required_when_configured(self):
        calls = []
        with patch.dict(os.environ, {"API_KEY": "secret"}), \
                patch("modules.agent.runner.answer", self.fake_answer(calls)):
            self.assertEqual(self.client.post("/chat", json={"message": "x"}).status_code, 401)
            ok = self.client.post("/chat", json={"message": "x"}, headers={"X-API-Key": "secret"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(self.client.get("/health").status_code, 200)

    def test_clear_chat(self):
        self.redis.store["chat:s"] = "[]"
        self.assertTrue(self.client.delete("/chat/s").json()["deleted"])
        self.assertNotIn("chat:s", self.redis.store)

    def stock_module(self, **funcs):
        mod = types.ModuleType("modules.api.stock_api")
        for k, v in funcs.items():
            setattr(mod, k, v)
        return patch.dict(sys.modules, {"modules.api.stock_api": mod})

    def test_quote_converts_numpy_and_validates_symbol(self):
        quote = lambda s: {"symbol": s, "price": np.float64(95000.0), "change": float("nan")}  # noqa: E731
        with self.stock_module(get_stock_quote=quote):
            r = self.client.get("/stocks/fpt/quote")
            bad = self.client.get("/stocks/F%20PT!/quote")
        self.assertEqual(r.json(), {"symbol": "FPT", "price": 95000.0, "change": None})
        self.assertEqual(bad.status_code, 400)

    def test_upstream_error_becomes_502(self):
        with self.stock_module(get_history_prices=lambda s, days: {"error": "vnstock lỗi"}):
            r = self.client.get("/stocks/FPT/history?days=10")
        self.assertEqual(r.status_code, 502)

    def test_market_indices(self):
        with self.stock_module(get_index_detail=lambda c: {"ticker": c, "price": 1.0}):
            r = self.client.get("/market/indices?codes=VNINDEX,VN30")
        self.assertEqual([i["ticker"] for i in r.json()["indices"]], ["VNINDEX", "VN30"])

    def test_market_vn30_returns_board_with_trading_value_and_caches(self):
        import pandas as pd
        from modules.api import vci_client

        board = pd.DataFrame([{
            "symbol": "FPT", "close_price": 100.0, "reference_price": 98.0,
            "percent_change": np.float64(2.0408), "total_trades": 1000.0,
            "trading_date": pd.Timestamp("2026-12-04"),
        }])
        server._VN30_CACHE.update(at=0.0, data=None)
        with patch.object(vci_client, "symbols_by_group", return_value=["FPT"]) as group, \
                patch.object(vci_client, "live_board", return_value=board):
            first = self.client.get("/market/vn30").json()
            second = self.client.get("/market/vn30").json()
        item = first["items"][0]
        self.assertEqual(item["symbol"], "FPT")
        self.assertEqual(item["sector"], "Công nghệ")
        self.assertEqual(item["trading_value"], 100000.0)
        self.assertEqual(item["trading_date"], "2026-12-04T00:00:00")
        self.assertEqual(first, second)
        self.assertEqual(group.call_count, 1)

    def test_market_vn30_empty_board_is_502_and_not_cached(self):
        import pandas as pd
        from modules.api import vci_client

        server._VN30_CACHE.update(at=0.0, data=None)
        with patch.object(vci_client, "symbols_by_group", return_value=["FPT"]), \
                patch.object(vci_client, "live_board", return_value=pd.DataFrame()):
            r = self.client.get("/market/vn30")
        self.assertEqual(r.status_code, 502)
        self.assertIn("không trả về giá", r.json()["detail"])
        self.assertIsNone(server._VN30_CACHE["data"])

    def test_market_vn30_upstream_error_becomes_502(self):
        from modules.api import vci_client

        server._VN30_CACHE.update(at=0.0, data=None)
        with patch.object(vci_client, "symbols_by_group", side_effect=vci_client.VCIError("down")):
            r = self.client.get("/market/vn30")
        self.assertEqual(r.status_code, 502)


if __name__ == "__main__":
    unittest.main()
