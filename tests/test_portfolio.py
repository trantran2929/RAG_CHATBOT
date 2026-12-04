import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from modules.api import vci_client
from modules.server import app as server
from modules.server import live, portfolio

QUOTES = {
    "VCB": {"close": 60000.0, "reference": 62000.0},
    "BID": {"close": 40000.0, "reference": 40000.0},
    "FPT": {"close": 110000.0, "reference": 100000.0},
}


class AnalyzeTests(unittest.TestCase):
    def test_pnl_weights_and_day_change(self):
        a = portfolio.analyze([
            {"symbol": "VCB", "quantity": 100, "avg_cost": 50},  # nhập theo nghìn đồng
            {"symbol": "FPT", "quantity": 100, "avg_cost": 120000},
        ], QUOTES)
        vcb, fpt = a["holdings"]
        self.assertEqual(vcb["avg_cost"], 50000)
        self.assertEqual(vcb["pnl"], 1_000_000)
        self.assertAlmostEqual(vcb["pnl_pct"], 20.0)
        self.assertEqual(vcb["day_pnl"], -200_000)
        self.assertEqual(fpt["day_pnl"], 1_000_000)
        self.assertEqual(a["total_value"], 17_000_000)
        self.assertEqual(a["total_pnl"], 0)
        self.assertEqual(a["day_pnl"], 800_000)
        self.assertAlmostEqual(a["day_pct"], 800_000 / 16_200_000 * 100)
        self.assertAlmostEqual(vcb["weight"] + fpt["weight"], 1.0)

    def test_concentration_warnings(self):
        a = portfolio.analyze([
            {"symbol": "VCB", "quantity": 100, "avg_cost": 60000},
            {"symbol": "BID", "quantity": 100, "avg_cost": 40000},
            {"symbol": "FPT", "quantity": 10, "avg_cost": 110000},
        ], QUOTES)
        text = " ".join(a["warnings"])
        self.assertIn("VCB chiếm", text)
        self.assertIn("BID chiếm", text)
        self.assertIn("Nhóm ngân hàng chiếm", text)
        self.assertNotIn("FPT chiếm", text)
        self.assertNotIn("chỉ có", text)

    def test_missing_price_and_small_portfolio(self):
        a = portfolio.analyze([{"symbol": "AAA", "quantity": 10, "avg_cost": 10000}], {})
        self.assertIsNone(a["holdings"][0]["pnl"])
        self.assertEqual(a["total_value"], 0)
        self.assertTrue(any("Chưa lấy được giá: AAA" in w for w in a["warnings"]))
        self.assertTrue(any("chỉ có 1 mã" in w for w in a["warnings"]))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.a = portfolio.analyze([
            {"symbol": "VCB", "quantity": 100, "avg_cost": 50000},
            {"symbol": "FPT", "quantity": 100, "avg_cost": 120000},
        ], QUOTES)

    def test_llm_prompt_has_numbers_and_no_advice(self):
        prompts = []
        out = portfolio.summarize(self.a, llm=lambda p, n: prompts.append(p) or " Phiên tốt. ")
        self.assertEqual(out, {"text": "Phiên tốt.", "by": "llm"})
        self.assertIn("FPT: 11.0 triệu đồng, +10.00%, 65%", prompts[0])
        self.assertIn("không khuyến nghị mua/bán", prompts[0])

    def test_template_when_llm_down(self):
        out = portfolio.summarize(self.a, llm=lambda p, n: None)
        self.assertEqual(out["by"], "template")
        self.assertIn("tăng nhiều nhất là FPT", out["text"])
        self.assertIn("Kéo giảm nhiều nhất là VCB", out["text"])


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)
        portfolio._QUOTE_CACHE.clear()
        self.addCleanup(portfolio._QUOTE_CACHE.clear)

    def board(self):
        return pd.DataFrame([{"symbol": "FPT", "close_price": 110000.0, "reference_price": 100000.0}])

    def test_analyze_endpoint_with_summary_and_quote_cache(self):
        body = {"holdings": [{"symbol": "fpt", "quantity": 100, "avg_cost": 100}], "summary": True}
        with patch.object(vci_client, "live_board", return_value=self.board()) as board, \
                patch.object(live, "llm_chat", return_value="Tóm tắt."):
            r = self.client.post("/portfolio/analyze", json=body)
            self.client.post("/portfolio/analyze", json={**body, "summary": False})
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["holdings"][0]["symbol"], "FPT")
        self.assertEqual(data["total_pnl"], 1_000_000)
        self.assertEqual(data["summary"], {"text": "Tóm tắt.", "by": "llm"})
        self.assertEqual(board.call_count, 1)

    def test_validation_and_upstream_error(self):
        bad = self.client.post("/portfolio/analyze", json={"holdings": [{"symbol": "FPT", "quantity": 0, "avg_cost": 1}]})
        self.assertEqual(bad.status_code, 422)
        with patch.object(vci_client, "live_board", side_effect=vci_client.VCIError("down")):
            r = self.client.post("/portfolio/analyze", json={"holdings": [{"symbol": "FPT", "quantity": 1, "avg_cost": 1}]})
        self.assertEqual(r.status_code, 502)


if __name__ == "__main__":
    unittest.main()
