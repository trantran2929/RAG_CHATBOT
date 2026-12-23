import unittest
from unittest.mock import patch

import pandas as pd

from modules.api.forecast_api import (
    _format_next_session_verbose,
    format_forecast_text,
    get_full_forecast_answer,
    get_intraday_step_forecast_answer,
)


def am_pack():
    return {
        "mode": "next_session",
        "next_session": "AM",
        "target_day": "2026-07-22",
        "open_band": {"px_mean": 67100, "px_lo": 65000, "px_hi": 69000},
        "open_direction": "tăng",
        "open_gap_pct": 0.15,
        "open_confidence": "uncertain",
        "gap": {"model_trained_through": "2026-07-21"},
    }


class ForecastApiTests(unittest.TestCase):
    def test_am_output_uses_vnd_and_model_freshness(self):
        text = _format_next_session_verbose("FPT", am_pack())
        self.assertIn("67,100.00 VNĐ", text)
        self.assertIn("Giá đóng cửa", text)
        self.assertNotIn("Giá mở cửa", text)
        self.assertIn("chưa chắc chắn", text)
        self.assertIn("model học tới phiên 2026-07-21", text)

    def test_next_close_pack_displays_forecast_direction(self):
        pack = {
            "mode": "next_session",
            "next_session": "AM",
            "target_day": "2026-07-27",
            "close_band": {"px_mean": 68000, "px_lo": 66000, "px_hi": 70000},
            "close_direction": "tăng",
            "close_return_pct": 1.2,
            "close_confidence": "uncertain",
            "trade_signal": "BUY",
        }
        text = _format_next_session_verbose("FPT", pack)
        self.assertIn("Giá đóng cửa", text)
        self.assertIn("Hướng dự báo: **tăng**", text)
        self.assertNotIn("BUY", text)
        self.assertNotIn("Tín hiệu", text)

    def test_no_trade_shows_unclear_direction(self):
        pack = {
            "mode": "out_of_session",
            "target_day": "2026-07-27",
            "bands": {"NEXT_CLOSE": {"px_mean": 68000, "px_lo": 66000, "px_hi": 70000}},
            "trade_signal": "NO_TRADE",
        }
        text = _format_next_session_verbose("FPT", pack)
        self.assertIn("Hướng dự báo: chưa rõ", text)
        self.assertNotIn("NO_TRADE", text)

    def test_zero_mean_forecast_shows_range_not_direction(self):
        from modules.api.forecast_api import _format_next_session_brief
        pack = {
            "mode": "next_session",
            "next_session": "AM",
            "target_day": "2026-12-23",
            "close_band": {"px_mean": 100000, "px_lo": 97000, "px_hi": 103000},
            "close_direction": "không thay đổi",
            "close_return_pct": 0.0,
            "close_confidence": "uncertain",
            "trade_signal": "NO_TRADE",
            "gap": {"last_close": 100000},
        }
        brief = _format_next_session_brief("FPT", pack)
        self.assertIn("-3.00% ~ +3.00%", brief)
        self.assertNotIn("Gợi ý", brief)
        verbose = _format_next_session_verbose("FPT", pack)
        self.assertIn("không dự báo mức giá", verbose)
        self.assertNotIn("Gợi ý hướng", verbose)
        pack["gap"].update({"direction_hint": "tăng", "direction_hint_accuracy": 0.526})
        self.assertIn("Gợi ý hướng yếu: **tăng** (đúng ~53%", _format_next_session_brief("FPT", pack))
        verbose = _format_next_session_verbose("FPT", pack)
        self.assertIn("Gợi ý hướng: **tăng**", verbose)
        self.assertIn("52.6%", verbose)
        self.assertIn("phí giao dịch", verbose)
        self.assertNotIn("không thay đổi khoảng", verbose)

    def test_missing_band_does_not_crash(self):
        pack = {"mode": "next_session", "next_session": "AM"}
        self.assertEqual(_format_next_session_verbose("FPT", pack), "")
        self.assertIn("thiếu dải giá", format_forecast_text("FPT", {"mode": "broken"}))

    def test_pm_output_discloses_daily_fallback(self):
        pack = {
            "mode": "next_session",
            "next_session": "PM",
            "target_day": "2026-07-21",
            "pm_band": {"px_mean": 67500, "px_lo": 66000, "px_hi": 68500},
            "pm_direction": "tăng",
            "pm_gap_pct": 0.3,
            "pm_confidence": "low",
            "model": "AutoReg",
            "base_from": "last_close_daily",
        }
        text = _format_next_session_verbose("FPT", pack)
        self.assertIn("AutoReg", text)
        self.assertIn("thiếu intraday", text)
        self.assertIn("thấp", text)

    def test_intraday_fallback_is_not_presented_as_live_intraday(self):
        pack = {
            "mode": "in_session",
            "session": "AM",
            "next_step_dir": "giảm",
            "step_confidence": "low",
            "last_px": 67100,
            "path_pred": pd.Series([67000, 66900, 66800]),
            "source_used": "daily_fallback",
            "model": "AutoReg",
            "error": "Fallback daily (thiếu intraday).",
        }
        with patch("modules.api.forecast_api.smart_predict", return_value=pack):
            text = get_intraday_step_forecast_answer("FPT")
        self.assertIn("fallback dữ liệu ngày", text)
        self.assertIn("Lưu ý dữ liệu", text)

    def test_reversal_packs_explain_accuracy_and_limits(self):
        from modules.api.forecast_api import _format_intraday_pack
        pack = {
            "mode": "in_session",
            "session": "AM",
            "next_step_dir": "chưa rõ",
            "step_confidence": "low",
            "last_px": 50100,
            "step_band": [50000, 50200],
            "path_pred": pd.Series(dtype=float),
            "direction_note": "không nêu hướng phút kế tiếp",
            "model": "dải theo độ lệch chuẩn return 1 phút trong ngày",
        }
        text = _format_intraday_pack("FPT", pack)
        self.assertIn("**chưa rõ**", text)
        self.assertIn("50,000 ~ 50,200", text)
        self.assertIn("không nêu hướng phút kế tiếp", text)
        self.assertNotIn("Quỹ đạo", text)
        pm = {
            "mode": "next_session",
            "next_session": "PM",
            "target_day": "2026-12-18",
            "pm_band": {"px_mean": 50000, "px_lo": 49800, "px_hi": 50200},
            "pm_direction": "tăng",
            "pm_gap_pct": 0.0,
            "pm_confidence": "medium",
            "direction_accuracy": 0.656,
            "direction_note": "không phải xu hướng",
            "pm_band_coverage": 0.81,
            "base_from": "AM_close",
        }
        pm_text = _format_next_session_verbose("FPT", pm)
        self.assertIn("Nến đầu phiên chiều có khả năng **tăng**", pm_text)
        self.assertIn("66%", pm_text)
        self.assertIn("81%", pm_text)
        self.assertNotIn("+0.00%", pm_text)
        from modules.api.forecast_api import _format_next_session_brief
        brief = _format_next_session_brief("FPT", pm)
        self.assertIn("không phải xu hướng", brief)
        self.assertNotIn("+0.00%", brief)

    def test_intraday_error_pack_returns_clear_error(self):
        pack = {
            "mode": "in_session",
            "next_step_dir": None,
            "error": "Không đủ dữ liệu cả intraday lẫn daily.",
        }
        with patch("modules.api.forecast_api.smart_predict", return_value=pack):
            text = get_intraday_step_forecast_answer("FPT")
        self.assertIn("Chưa thể dự báo nội phiên", text)
        self.assertIn("Không đủ dữ liệu", text)

    def test_full_answer_does_not_call_next_session_twice(self):
        with patch("modules.api.forecast_api.smart_predict", return_value=am_pack()), patch(
            "modules.api.forecast_api.predict_next_session"
        ) as next_mock:
            text = get_full_forecast_answer("FPT")
        next_mock.assert_not_called()
        self.assertIn("67,100.00 VNĐ", text)


if __name__ == "__main__":
    unittest.main()
