import asyncio
import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from modules.server import app as server
from modules.server import explain, live


def item(symbol, pct):
    return {"symbol": symbol, "close": 1000.0, "percent_change": pct, "trading_value": 1e9}


ITEMS = [item("VCB", -3.5), item("BID", -2.0), item("CTG", -1.0), item("FPT", 1.0), item("HPG", float("nan"))]
NEWS = [{"title": "VCB tăng trích lập dự phòng", "url": "u", "time_ts": 1, "label": "neg"}]


class ContextTests(unittest.TestCase):
    def test_market_context_uses_basket_and_sector_peers(self):
        ctx = explain.market_context("VCB", ITEMS)
        self.assertEqual(ctx["sector"], "Ngân hàng")
        self.assertEqual([p["symbol"] for p in ctx["peers"]], ["BID", "CTG"])
        self.assertEqual(ctx["sector_avg_pct"], -1.5)
        self.assertEqual(ctx["vn30_avg_pct"], round((-3.5 - 2 - 1 + 1) / 4, 2))  # bỏ NaN
        self.assertEqual((ctx["advancers"], ctx["decliners"]), (1, 3))
        self.assertEqual(explain.sector_of("XYZ"), "Khác")

    def test_current_vn30_members_have_a_sector(self):
        vn30 = ["ACB", "BID", "BSR", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG", "LPB", "MBB", "MCH",
                "MSN", "MWG", "SAB", "SHB", "SSB", "SSI", "STB", "TCB", "TCX", "VCB", "VHM", "VIB",
                "VIC", "VJC", "VNM", "VPB", "VPL", "VRE"]
        self.assertEqual([s for s in vn30 if explain.sector_of(s) == "Khác"], [])

    def test_prompt_contains_data_and_llm_text_is_returned(self):
        prompts = []

        def llm(prompt, max_tokens):
            prompts.append(prompt)
            return "  VCB giảm cùng nhóm ngân hàng.  "

        out = explain.explain_move("VCB", ITEMS, news_fn=lambda s: NEWS, llm=llm)
        self.assertEqual((out["text"], out["by"]), ("VCB giảm cùng nhóm ngân hàng.", "llm"))
        self.assertIn("giảm -3.50%", prompts[0])
        self.assertIn("BID -2.00%", prompts[0])
        self.assertIn("[neg] VCB tăng trích lập dự phòng", prompts[0])
        self.assertIn("không khuyến nghị mua/bán", prompts[0])

    def test_template_when_llm_down(self):
        out = explain.explain_move("VCB", ITEMS, news_fn=lambda s: NEWS, llm=lambda p, n: None)
        self.assertEqual(out["by"], "template")
        self.assertIn("VCB thay đổi -3.50%", out["text"])
        self.assertIn("cùng chiều", out["text"])
        self.assertIn("VCB tăng trích lập dự phòng", out["text"])
        no_news = explain.explain_move("FPT", ITEMS, news_fn=lambda s: [], llm=lambda p, n: None)
        self.assertIn("Chưa thấy tin", no_news["text"])


class WatcherTests(unittest.TestCase):
    def test_explains_once_per_symbol_day_and_threshold_step(self):
        calls = []
        w = explain.MoveWatcher(explain=lambda s, items: calls.append(s) or {"symbol": s},
                                threshold=3, max_per_check=2)
        w.check(ITEMS, day="2026-12-04")
        w.check(ITEMS, day="2026-12-04")
        self.assertEqual(calls, ["VCB"])
        w.check([item("VCB", -6.2)], day="2026-12-04")  # vượt thêm một bậc
        w.check(ITEMS, day="2026-12-05")                # ngày mới
        self.assertEqual(calls, ["VCB", "VCB", "VCB"])
        self.assertEqual([m["id"] for m in w.since(1)], [2, 3])

    def test_limits_explanations_per_check(self):
        calls = []
        w = explain.MoveWatcher(explain=lambda s, items: calls.append(s) or {}, threshold=1, max_per_check=2)
        w.check(ITEMS, day="d")
        self.assertEqual(calls, ["VCB", "BID"])  # lớn nhất trước


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        server._VN30_CACHE.update(at=0.0, data=None)
        self.addCleanup(server._VN30_CACHE.update, at=0.0, data=None)

    def test_explain_endpoint(self):
        snap = {"group": "VN30", "items": ITEMS}
        with patch.object(live, "vn30_snapshot", return_value=snap), \
                patch.object(explain, "recent_news", return_value=NEWS), \
                patch.object(live, "llm_chat", return_value="VCB giảm cùng nhóm ngân hàng."):
            ok = self.client.get("/stocks/vcb/explain-move")
            missing = self.client.get("/stocks/AAA/explain-move")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["context"]["sector"], "Ngân hàng")
        self.assertEqual((ok.json()["by"], ok.json()["news"]), ("llm", NEWS))
        self.assertEqual(missing.status_code, 404)

    def test_stream_emits_move_events(self):
        watcher = explain.MoveWatcher(explain=lambda s, items: {"symbol": s, "text": "x"}, threshold=3)
        feed = live.NewsAlertFeed(fetch=lambda after: [], scorer=lambda a: {}, clock=lambda: 0.0)

        async def run():
            async def never():
                return False
            out = []
            async for chunk in server.live_events(never, max_ticks=3):
                out.append(chunk)
            return out

        with patch.object(explain, "WATCHER", watcher), patch.object(live, "FEED", feed), \
                patch.object(live, "vn30_snapshot", return_value={"items": ITEMS}), \
                patch.object(live, "is_trading_hours", return_value=True), \
                patch.object(server, "LIVE_TICK_SEC", 0.05), patch.object(server, "LIVE_PRICE_SEC", 0):
            chunks = asyncio.run(run())
        moves = [json.loads(c.split("data: ", 1)[1]) for c in chunks if c.startswith("event: move")]
        self.assertEqual(moves, [{"id": 1, "symbol": "VCB", "text": "x"}])


if __name__ == "__main__":
    unittest.main()
