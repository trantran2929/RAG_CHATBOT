import unittest
from unittest.mock import patch

import pandas as pd

from modules.api import vci_client


def _block(closes, start_ts=1764547200):  # 2025-12-01 07:00 ICT
    t = [start_ts + i * 86400 for i in range(len(closes))]
    return {"t": t, "o": closes, "h": [c * 1.01 for c in closes],
            "l": [c * 0.99 for c in closes], "c": closes, "v": [1000] * len(closes)}


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


class VCIClientTests(unittest.TestCase):
    def test_history_parses_gap_chart_and_filters_dates(self):
        calls = []

        def fake_request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            return FakeResponse([_block([10_000.0, 10_500.0, 11_000.0, 12_000.0])])

        with patch("modules.api.vci_client.requests.request", side_effect=fake_request):
            frame = vci_client.history("fpt", start="2025-12-02", end="2025-12-03")
        method, url, kwargs = calls[0]
        self.assertEqual(method, "POST")
        self.assertTrue(url.endswith("/chart/OHLCChart/gap-chart"))
        self.assertEqual(kwargs["json"]["symbols"], ["FPT"])
        self.assertEqual(kwargs["json"]["timeFrame"], "ONE_DAY")
        self.assertEqual(list(frame.columns), ["open", "high", "low", "close", "volume"])
        self.assertEqual(list(frame.index.date.astype(str)), ["2025-12-02", "2025-12-03"])
        self.assertEqual(frame["close"].tolist(), [10.5, 11.0])  # API trả VNĐ, history giữ quy ước nghìn đồng
        self.assertIsNone(frame.index.tz)

    def test_index_history_keeps_points(self):
        with patch("modules.api.vci_client.requests.request",
                   return_value=FakeResponse([_block([1200.0, 1210.0])])):
            frame = vci_client.history("VNINDEX", start="2025-12-01", end="2025-12-02")
        self.assertEqual(frame["close"].tolist(), [1200.0, 1210.0])

    def test_price_board_keeps_vnd_for_stocks_and_points_for_indices(self):
        data = [_block([100_000.0, 110_000.0]), _block([1200.0, 1188.0])]
        with patch("modules.api.vci_client.requests.request", return_value=FakeResponse(data)):
            board = vci_client.price_board(["FPT", "VNINDEX"]).set_index("symbol")
        self.assertEqual(board.loc["FPT", "close_price"], 110_000.0)
        self.assertEqual(board.loc["FPT", "reference_price"], 100_000.0)
        self.assertAlmostEqual(board.loc["FPT", "percent_change"], 10.0)
        self.assertEqual(board.loc["VNINDEX", "close_price"], 1188.0)
        self.assertAlmostEqual(board.loc["VNINDEX", "percent_change"], -1.0)

    def test_price_board_falls_back_to_per_symbol_requests(self):
        responses = iter([
            FakeResponse([]),
            FakeResponse([_block([100_000.0, 110_000.0])]),
            FakeResponse([_block([1200.0, 1188.0])]),
        ])
        with patch("modules.api.vci_client.requests.request", side_effect=lambda *a, **k: next(responses)):
            board = vci_client.price_board(["FPT", "VNINDEX"]).set_index("symbol")
        self.assertEqual(board.loc["FPT", "close_price"], 110_000.0)
        self.assertEqual(board.loc["VNINDEX", "close_price"], 1188.0)

    def test_price_board_maps_blocks_by_symbol_key(self):
        data = [dict(_block([1200.0, 1188.0]), symbol="VNINDEX"),
                dict(_block([100_000.0, 110_000.0]), symbol="FPT")]
        with patch("modules.api.vci_client.requests.request", return_value=FakeResponse(data)):
            board = vci_client.price_board(["FPT", "VNINDEX"]).set_index("symbol")
        self.assertEqual(board.loc["FPT", "close_price"], 110_000.0)

    def test_symbols_by_group_and_all_symbols(self):
        with patch("modules.api.vci_client.requests.request",
                   return_value=FakeResponse([{"symbol": "fpt"}, {"symbol": "VCB"}, {"symbol": "FPT"}])):
            self.assertEqual(vci_client.symbols_by_group("vn30"), ["FPT", "VCB"])
        listing = [{"symbol": "vnm", "board": "HSX", "organName": "Vinamilk", "type": "STOCK"}]
        with patch("modules.api.vci_client.requests.request", return_value=FakeResponse(listing)):
            frame = vci_client.all_symbols()
        self.assertEqual(frame.loc[0, "symbol"], "VNM")
        self.assertEqual(frame.loc[0, "exchange"], "HSX")
        self.assertEqual(frame.loc[0, "organ_name"], "Vinamilk")

    def test_network_error_raises_vci_error(self):
        import requests
        with patch("modules.api.vci_client.time.sleep"), patch(
            "modules.api.vci_client.requests.request", side_effect=requests.ConnectionError("down")
        ):
            with self.assertRaises(vci_client.VCIError):
                vci_client.all_symbols()

    def test_stock_api_imports_without_vnstock(self):
        import importlib
        import sys
        with patch.dict(sys.modules, {"vnstock": None}):  # import vnstock sẽ lỗi
            for name in ("modules.api.stock_api", "modules.ingestion.preprocess"):
                sys.modules.pop(name, None)
                importlib.import_module(name)


if __name__ == "__main__":
    unittest.main()
