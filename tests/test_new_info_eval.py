import unittest

import numpy as np
import pandas as pd

from modules.ML.research.forecast_eval import new_info as ni


def _day_bars(day, closes_cont, atc_close, vol=100):
    idx = pd.date_range(f"{day} 13:55", periods=len(closes_cont), freq="min")
    bars = pd.DataFrame({"open": closes_cont, "high": closes_cont, "low": closes_cont,
                         "close": closes_cont, "volume": vol}, index=idx)
    atc = pd.DataFrame({"open": [atc_close], "high": [atc_close], "low": [atc_close],
                        "close": [atc_close], "volume": [vol]}, index=[pd.Timestamp(f"{day} 14:45")])
    return pd.concat([bars, atc])


class NewInfoEvalTest(unittest.TestCase):
    def test_eod_features(self):
        bars = _day_bars("2026-12-17", list(np.linspace(10, 11, 35)), 10.5)
        f = ni.eod_features(bars).iloc[0]
        self.assertEqual(f["last30"], 1.0)      # 14:00 → 14:29 tăng
        self.assertEqual(f["atc_move"], -1.0)   # ATC thấp hơn giá 14:29

    def test_predictions_use_previous_session_only(self):
        dates = pd.bdate_range("2026-11-02", periods=12)
        close = pd.Series(np.linspace(10, 12, 12), index=dates)
        foreign = pd.Series(np.arange(12) - 5.5, index=dates)
        eod = pd.DataFrame({"close_vs_vwap": 1.0, "last30": -1.0, "atc_move": 1.0}, index=dates)
        p = ni.new_info_predictions(close, foreign, eod)
        self.assertTrue((p["info_date"] < p["date"]).all())
        row = p[p["date"] == dates[7]].iloc[0]
        self.assertEqual(row["foreign_1d"], np.sign(foreign.iloc[6]))
        self.assertEqual(row["foreign_5d"], np.sign(foreign.iloc[2:7].sum()))
        self.assertEqual(row["atc_reversal"], -1.0)
        # Đổi dữ liệu của chính phiên t không làm đổi dự báo cho phiên t.
        foreign2 = foreign.copy()
        foreign2.iloc[7] = 1e9
        p2 = ni.new_info_predictions(close, foreign2, eod)
        self.assertEqual(p2[p2["date"] == dates[7]].iloc[0]["foreign_1d"], row["foreign_1d"])


if __name__ == "__main__":
    unittest.main()
