import asyncio
import json
import os
import unittest
from datetime import datetime
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from modules.api import vci_client
from modules.server import app as server
from modules.server import live


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def _article(url, symbols, collected, label="pos", sentiment=0.7):
    return {"url": url, "title": f"tin {url}", "summary": "", "symbols": symbols,
            "time_ts": collected - 60, "collected_at_ts": collected,
            "sentiment": sentiment, "label": label}


class LiveBoardTests(unittest.TestCase):
    def test_reads_getlist_match_price_and_reference(self):
        payload = [{
            "listingInfo": {"symbol": "FPT", "refPrice": 100000},
            "matchPrice": {"matchPrice": 102000, "accumulatedVolume": 5000,
                           "highest": 103000, "lowest": 99000},
        }]
        with patch("modules.api.vci_client.requests.request",
                   return_value=FakeResponse(payload)) as req:
            board = vci_client.live_board(["fpt"])
        self.assertTrue(req.call_args.args[1].endswith("/price/symbols/getList"))
        self.assertEqual(req.call_args.kwargs["json"], {"symbols": ["FPT"]})
        row = board.iloc[0]
        self.assertEqual(row["close_price"], 102000)
        self.assertAlmostEqual(row["percent_change"], 2.0)
        self.assertEqual(row["total_trades"], 5000)
        self.assertEqual(row["source"], "live")

    def test_no_match_yet_uses_reference_price(self):
        payload = [{"listingInfo": {"symbol": "VCB", "refPrice": 60000}, "matchPrice": {"matchPrice": 0}}]
        with patch("modules.api.vci_client.requests.request", return_value=FakeResponse(payload)):
            board = vci_client.live_board(["VCB"])
        self.assertEqual(board.iloc[0]["close_price"], 60000)
        self.assertEqual(board.iloc[0]["percent_change"], 0.0)

    def test_falls_back_to_daily_board_when_getlist_unusable(self):
        daily = pd.DataFrame([{"symbol": "FPT", "close_price": 1.0}])
        with patch.object(vci_client, "_request", side_effect=vci_client.VCIError("down")), \
                patch.object(vci_client, "price_board", return_value=daily):
            board = vci_client.live_board(["FPT"])
        self.assertEqual(board.iloc[0]["source"], "daily")
        with patch.object(vci_client, "_request", return_value={"weird": 1}), \
                patch.object(vci_client, "price_board", return_value=daily):
            self.assertEqual(vci_client.live_board(["FPT"]).iloc[0]["source"], "daily")


class TradingHoursTests(unittest.TestCase):
    def at(self, *args):
        return live.VN_TZ.localize(datetime(*args))

    def test_sessions(self):
        self.assertTrue(live.is_trading_hours(self.at(2026, 12, 4, 10, 0)))   # thứ 6
        self.assertFalse(live.is_trading_hours(self.at(2026, 12, 4, 12, 0)))  # nghỉ trưa
        self.assertTrue(live.is_trading_hours(self.at(2026, 12, 4, 14, 45)))  # ATC
        self.assertFalse(live.is_trading_hours(self.at(2026, 12, 4, 15, 0)))
        self.assertFalse(live.is_trading_hours(self.at(2026, 12, 5, 10, 0)))  # thứ 7


class ImpactTests(unittest.TestCase):
    def test_parse_llm_json(self):
        out = live._parse_impact('Kết quả: {"direction": "tiêu cực", "strength": "mạnh", "reason": "lỗ"}')
        self.assertEqual(out, {"direction": "tiêu cực", "strength": "mạnh", "reason": "lỗ", "by": "llm"})
        self.assertIsNone(live._parse_impact('{"direction": "mua", "strength": "mạnh"}'))
        self.assertIsNone(live._parse_impact("không có json"))

    def test_sentiment_fallback(self):
        self.assertEqual(live.impact_from_sentiment("pos", 0.8)["strength"], "mạnh")
        self.assertEqual(live.impact_from_sentiment("neg", -0.4)["direction"], "tiêu cực")
        self.assertEqual(live.impact_from_sentiment("neu", 0.0),
                         {"direction": "trung tính", "strength": "yếu", "reason": "", "by": "sentiment"})

    def test_score_uses_sentiment_when_llm_fails(self):
        with patch.object(live, "llm_impact", return_value=None):
            out = live.score_impact(_article("u", ["FPT"], 100, label="neg", sentiment=-0.7))
        self.assertEqual((out["direction"], out["strength"], out["by"]), ("tiêu cực", "mạnh", "sentiment"))

    def test_llm_impact_calls_openai_compatible_endpoint(self):
        reply = {"choices": [{"message": {"content": '{"direction":"tích cực","strength":"vừa","reason":"lãi tăng"}'}}]}
        with patch("requests.post", return_value=FakeResponse(reply)) as post:
            out = live.llm_impact("FPT lãi lớn", "", ["FPT"])
        self.assertTrue(post.call_args.args[0].endswith("/chat/completions"))
        self.assertIn("FPT", post.call_args.kwargs["json"]["messages"][0]["content"])
        self.assertEqual(out["strength"], "vừa")


class FeedTests(unittest.TestCase):
    def make_feed(self, batches, clock):
        calls = []

        def fetch(after):
            calls.append(after)
            return batches.pop(0) if batches else []

        feed = live.NewsAlertFeed(fetch=fetch, scorer=lambda a: {"direction": "tích cực"},
                                  poll_sec=60, lookback_sec=3600, max_per_poll=10, clock=lambda: clock[0])
        return feed, calls

    def test_group_articles_merges_chunks_by_url(self):
        arts = live.group_articles([
            {"url": "a", "title": "A", "symbols": ["FPT"], "collected_at_ts": 5, "time_ts": 1},
            {"url": "a", "title": "A", "symbols": ["FPT", "VCB"], "collected_at_ts": 6, "time_ts": 1},
            {"url": "b", "title": "B", "symbols": [], "collected_at_ts": 4, "time_ts": 1},
        ])
        self.assertEqual([a["url"] for a in arts], ["b", "a"])
        self.assertEqual(arts[1]["symbols"], ["FPT", "VCB"])
        self.assertEqual(arts[1]["collected_at_ts"], 6)

    def test_poll_emits_only_new_articles_with_symbols_and_throttles(self):
        clock = [10_000.0]
        batches = [
            [_article("a", ["FPT"], 9_990), _article("b", [], 9_995)],
            [_article("a", ["FPT"], 9_990), _article("c", ["HPG"], 10_050)],
        ]
        feed, calls = self.make_feed(batches, clock)
        feed.poll()
        feed.poll()  # chưa hết poll_sec: không gọi Qdrant
        self.assertEqual(calls, [10_000 - 3600])
        self.assertEqual([a["url"] for a in feed.since(0)], ["a"])

        clock[0] += 61
        feed.poll()
        self.assertEqual(calls[1], 9_995)
        alerts = feed.since(0)
        self.assertEqual([(a["id"], a["url"]) for a in alerts], [(1, "a"), (2, "c")])
        self.assertEqual(feed.since(1)[0]["impact"], {"direction": "tích cực"})

    def test_poll_survives_qdrant_error(self):
        feed = live.NewsAlertFeed(fetch=lambda after: (_ for _ in ()).throw(ConnectionError("x")),
                                  scorer=lambda a: {}, clock=lambda: 1.0)
        feed.poll()
        self.assertEqual(feed.since(0), [])


class LiveEndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        clock = [0.0]
        self.feed = live.NewsAlertFeed(
            fetch=lambda after: [_article("a", ["FPT"], 100)],
            scorer=lambda a: {"direction": "tích cực", "strength": "mạnh", "reason": "", "by": "llm"},
            clock=lambda: clock[0],
        )
        patcher = patch.object(live, "FEED", self.feed)
        patcher.start()
        self.addCleanup(patcher.stop)
        from modules.server import explain
        watcher = patch.object(explain, "WATCHER", explain.MoveWatcher(explain=lambda s, items: {}))
        watcher.start()
        self.addCleanup(watcher.stop)

    def snapshot(self):
        return {"group": "VN30", "source": "live", "updated_at": "x",
                "items": [{"symbol": "FPT", "close": 1.0, "percent_change": float("nan")}]}

    def collect(self, ticks):
        async def run():
            async def never():
                return False
            out = []
            with patch.object(server, "LIVE_TICK_SEC", 0):
                async for chunk in server.live_events(never, max_ticks=ticks):
                    out.append(chunk)
            return out
        return asyncio.run(run())

    def test_stream_sends_vn30_then_alerts(self):
        with patch.object(live, "vn30_snapshot", side_effect=self.snapshot), \
                patch.object(live, "is_trading_hours", return_value=True), \
                patch.object(server, "LIVE_PRICE_SEC", 0):
            chunks = self.collect(3)
        events = [c.split("\n")[0] for c in chunks]
        # Giá không đổi giữa các tick thì không gửi lại; tin chỉ gửi một lần.
        self.assertEqual(events, ["event: vn30", "event: alert"])
        vn30 = json.loads(chunks[0].split("data: ", 1)[1])
        self.assertIsNone(vn30["items"][0]["percent_change"])
        self.assertTrue(vn30["trading"])
        alert = json.loads(chunks[1].split("data: ", 1)[1])
        self.assertEqual((alert["id"], alert["symbols"]), (1, ["FPT"]))

    def test_stream_reports_price_error_as_status(self):
        with patch.object(live, "vn30_snapshot", side_effect=RuntimeError("down")), \
                patch.object(live, "is_trading_hours", return_value=False):
            chunks = self.collect(1)
        self.assertTrue(chunks[0].startswith("event: status"))

    def test_alerts_endpoint_and_api_key_via_query(self):
        with patch.dict(os.environ, {"API_KEY": "secret"}):
            self.assertEqual(self.client.get("/news/alerts").status_code, 401)
            r = self.client.get("/news/alerts?api_key=secret")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["alerts"][0]["impact"]["strength"], "mạnh")
        self.assertEqual(self.client.get("/news/alerts?since=1").json()["alerts"], [])


class IntradayTests(unittest.TestCase):
    @staticmethod
    def _frame(start, n, base):
        idx = pd.date_range(start, periods=n, freq="1min")
        return pd.DataFrame({"open": base, "high": base, "low": base,
                             "close": [base + i for i in range(n)], "volume": 1.0}, index=idx)

    def test_keeps_last_day_samples_every_step_and_ends_at_latest(self):
        two_days = pd.concat([self._frame("2026-12-22 14:00", 5, 900.0),
                              self._frame("2026-12-23 09:00", 12, 1000.0)])
        with patch.object(vci_client, "symbols_by_group", return_value=["FPT"]), \
                patch.object(vci_client, "intraday_board", return_value={"FPT": two_days}):
            out = live.vn30_intraday(step_min=5)
        pts = out["series"]["FPT"]
        self.assertEqual(out["session_date"], "2026-12-23")
        self.assertEqual([p[1] for p in pts], [1000.0, 1005.0, 1010.0, 1011.0])
        first = datetime.fromtimestamp(pts[0][0], live.VN_TZ)
        self.assertEqual((first.hour, first.minute), (9, 0))

    def test_empty_upstream_raises(self):
        with patch.object(vci_client, "symbols_by_group", return_value=["FPT"]), \
                patch.object(vci_client, "intraday_board", return_value={}):
            with self.assertRaises(RuntimeError):
                live.vn30_intraday()

    def test_endpoint_caches_and_maps_errors_to_502(self):
        client = TestClient(server.app)
        server._INTRADAY_CACHE.update(at=0.0, data=None)
        with patch.object(live, "vn30_intraday", side_effect=RuntimeError("down")):
            self.assertEqual(client.get("/market/vn30/intraday").status_code, 502)
        payload = {"group": "VN30", "series": {"FPT": [[1, 2.0]]}}
        with patch.object(live, "vn30_intraday", return_value=payload) as fn:
            a = client.get("/market/vn30/intraday").json()
            b = client.get("/market/vn30/intraday").json()
        self.assertEqual(a, b)
        self.assertEqual(fn.call_count, 1)


if __name__ == "__main__":
    unittest.main()
