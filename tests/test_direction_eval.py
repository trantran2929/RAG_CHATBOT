import unittest

import numpy as np
import pandas as pd

from modules.ML.research.forecast_eval import direction as dr


def _returns(n=320, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 0.02, n), index=pd.bdate_range("2024-01-01", periods=n))


class DirectionEvalTest(unittest.TestCase):
    def test_daily_rules_use_only_past_returns(self):
        r = _returns()
        m = _returns(seed=1)
        p = dr.daily_direction_predictions(r, m, test_sessions=20)
        self.assertTrue((p["train_end"] < p["date"]).all())
        r2 = r.copy()
        r2.iloc[-1] = -r2.iloc[-1] + 0.3
        m2 = m.copy()
        m2.iloc[-1] = 0.3
        p2 = dr.daily_direction_predictions(r2, m2, test_sessions=20)
        cols = ["majority", "hist_mean", "momentum_1d", "reversal_1d", "momentum_5d", "market_1d"]
        pd.testing.assert_frame_equal(p[cols], p2[cols])
        row = p.iloc[-1]
        self.assertEqual(row["momentum_1d"], np.sign(r.iloc[-2]))
        self.assertEqual(row["reversal_1d"], -np.sign(r.iloc[-2]))

    def test_direction_accuracy_skips_flat_and_abstain(self):
        out = dr.direction_accuracy(np.array([1, -1, 0, 1, 1]), np.array([1, 1, 1, 0, 1]))
        self.assertEqual(out["n"], 3)
        self.assertEqual(out["hits"], 2)

    def test_decide_requires_all_conditions(self):
        scores = pd.DataFrame({
            "accuracy": [0.56, 0.53, 0.52],
            "p_value": [0.001, 0.001, 0.2],
            "share_symbols_above_50": [0.5, 0.7, 0.9],
        }, index=["a", "b", "majority"])
        d = dr.decide_direction(scores, ["a", "b"])
        self.assertEqual(d["chosen"], "b")  # a thua điều kiện số mã
        scores.loc["majority", "accuracy"] = 0.54
        self.assertIsNone(dr.decide_direction(scores, ["a", "b"])["chosen"])

    def test_intraday_predictions_use_bars_before_target(self):
        idx = pd.date_range("2026-12-18 09:15", periods=60, freq="min")
        rng = np.random.default_rng(2)
        close = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.001, 60))), index=idx)
        p = dr.intraday_day_predictions(close)
        self.assertTrue((p["info_time"] < p["time"]).all())
        close2 = close.copy()
        close2.iloc[-1] *= 1.05
        p2 = dr.intraday_day_predictions(close2)
        pd.testing.assert_series_equal(p["autoreg_mean"], p2["autoreg_mean"])

    def test_pm_prediction_targets_first_afternoon_bar(self):
        am = pd.date_range("2026-12-18 09:15", "2026-12-18 11:29", freq="min")
        pm = pd.date_range("2026-12-18 13:00", periods=10, freq="min")
        close = pd.Series(np.linspace(50, 51, len(am) + len(pm)), index=am.append(pm))
        out = dr.pm_day_prediction(close)
        self.assertEqual(out["time"], pm[0])
        self.assertEqual(out["info_time"], am[-1])


    def test_reversal_lag_uses_older_information(self):
        # Giá dao động đều lên-xuống: lag 0 luôn đúng, lag 1 luôn sai.
        idx = pd.date_range("2026-12-18 09:15", periods=40, freq="min")
        close = pd.Series([50.0, 50.1] * 20, index=idx)
        out = dr.reversal_hits_by_lag(close, lags=(0, 1))
        self.assertEqual(out[0][0], out[0][1])
        self.assertEqual(out[1][0], 0)

if __name__ == "__main__":
    unittest.main()
