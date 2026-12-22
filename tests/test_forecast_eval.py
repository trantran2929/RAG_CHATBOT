import unittest

import numpy as np
import pandas as pd

from modules.ML.research.forecast_eval import evaluate as ev


def _returns(n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(rng.normal(0, 0.02, n), index=idx)


class ForecastEvalTest(unittest.TestCase):
    def test_train_window_ends_before_target_and_respects_lookback(self):
        r = _returns(400)
        w = ev._train_window(r, 300)
        self.assertEqual(w.index[-1], r.index[299])
        self.assertLess(w.index[-1], r.index[300])
        self.assertLessEqual((w.index[-1] - w.index[0]).days, ev.LOOKBACK_DAYS)

    def test_walk_forward_uses_only_past_data(self):
        r = _returns(160)
        pred = ev.walk_forward(r, test_sessions=8, refit_every=4)
        self.assertEqual(len(pred), 8)
        self.assertTrue((pred["train_end"] < pred["date"]).all())
        # Sửa return tương lai không được đổi dự báo của phiên trước đó.
        r2 = r.copy()
        r2.iloc[-1] = 0.5
        pred2 = ev.walk_forward(r2, test_sessions=8, refit_every=4)
        cols = ["mean_hist_mean", "mean_sarimax", "half_std60", "half_ewma"]
        pd.testing.assert_frame_equal(pred[cols].iloc[:-1], pred2[cols].iloc[:-1])

    def test_interval_score_penalises_misses(self):
        lo, hi = np.array([-0.01]), np.array([0.01])
        self.assertAlmostEqual(ev.interval_score(lo, hi, np.array([0.0]))[0], 0.02)
        self.assertAlmostEqual(ev.interval_score(lo, hi, np.array([0.02]), alpha=0.1)[0], 0.02 + 20 * 0.01)

    def test_ewma_weights_recent_returns_more(self):
        calm_then_wild = np.r_[np.full(50, 0.001), np.full(5, 0.05)]
        wild_then_calm = calm_then_wild[::-1]
        self.assertGreater(ev.ewma_sigma(calm_then_wild), ev.ewma_sigma(wild_then_calm))

    def test_decide_falls_back_to_zero_without_skill(self):
        per_symbol = pd.DataFrame({
            "sarimax_rmse_skill": [-0.01, 0.02, -0.03],
            "hist_mean_rmse_skill": [-0.01, -0.02, -0.01],
        })
        pooled = {
            "sarimax_rmse_skill": 0.001, "hist_mean_rmse_skill": -0.01,
            "sarimax_ci_interval_score": 0.10, "sarimax_ci_coverage": 0.80,
            "std60_interval_score": 0.11, "std60_coverage": 0.89,
            "ewma_interval_score": 0.12, "ewma_coverage": 0.90,
        }
        d = ev.decide(per_symbol, pooled)
        self.assertEqual(d["mean_method"], "zero")  # skill gộp > 0 nhưng chỉ thắng 1/3 mã
        self.assertEqual(d["interval_method"], "std60")  # sarimax_ci tốt hơn nhưng coverage 80%
        self.assertTrue(d["interval_coverage_ok"])


if __name__ == "__main__":
    unittest.main()
