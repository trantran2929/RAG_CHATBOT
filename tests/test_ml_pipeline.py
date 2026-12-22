import datetime as dt
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from modules.ML.forecast.pipeline import (
    MODEL_SCHEMA_VERSION,
    _build_exog_row_for_forecast,
    _fit_autoreg_returns,
    _holdout_metrics,
    _model_is_stale,
    is_vn_holiday,
    signal_from_return,
)
from modules.ML.research.phase1.backtest import backtest_gap_model
from modules.ML.research.phase1.backtest_config import BacktestConfig
from modules.api.stock_api import _stock_prices_to_vnd


class MLPipelineTests(unittest.TestCase):
    def test_legacy_and_old_models_are_stale(self):
        latest = dt.date(2026, 7, 17)
        self.assertTrue(_model_is_stale({}, latest))
        self.assertTrue(
            _model_is_stale(
                {"schema_version": MODEL_SCHEMA_VERSION, "last_train_date": "2025-10-22"},
                latest,
            )
        )
        self.assertFalse(
            _model_is_stale(
                {"schema_version": MODEL_SCHEMA_VERSION, "last_train_date": "2026-07-17"},
                latest,
            )
        )

    def test_autoreg_is_a_fitted_model_not_fixed_zero(self):
        idx = pd.bdate_range("2026-01-01", periods=80)
        returns = 0.001 + 0.004 * np.sin(np.arange(80) / 5)
        prices = pd.Series(50_000 * np.exp(np.cumsum(returns)), index=idx)
        result = _fit_autoreg_returns(prices, steps=3)
        self.assertEqual(len(result["returns"]), 3)
        self.assertGreater(result["sigma"], 0)
        self.assertGreaterEqual(result["lags"], 1)

    def test_autoreg_handles_irregular_minute_bars(self):
        # Nến phút có khoảng nghỉ trưa và phút không khớp lệnh: index không có tần suất đều.
        idx = pd.date_range("2026-12-18 09:15", periods=40, freq="min").append(
            pd.date_range("2026-12-18 13:00", periods=40, freq="min")).delete([5, 17])
        rng = np.random.default_rng(3)
        prices = pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.001, len(idx)))), index=idx)
        result = _fit_autoreg_returns(prices, steps=1)
        self.assertTrue(np.isfinite(result["returns"][0]))

    def test_holdout_reports_zero_forecast_baseline(self):
        idx = pd.bdate_range("2026-01-01", periods=60)
        rng = np.random.default_rng(0)
        returns = rng.normal(0, 0.01, 60)
        returns[-3:] = 0.0  # phiên đứng giá
        prices = pd.Series(50_000 * np.exp(np.cumsum(returns)), index=idx)
        with patch.dict("os.environ", {"SARIMAX_MAX_P": "1", "SARIMAX_MAX_Q": "1"}):
            metrics = _holdout_metrics(prices, test_size=10)
        actual = np.log(prices / prices.shift(1)).dropna().to_numpy()[-metrics["test_size"]:]
        self.assertAlmostEqual(metrics["zero_forecast_rmse"], float(np.sqrt(np.mean(actual ** 2))))
        self.assertAlmostEqual(
            metrics["rmse_skill_vs_zero"], 1.0 - metrics["rmse"] / metrics["zero_forecast_rmse"]
        )
        # 3 phiên đứng giá bị loại: accuracy được tính trên đúng 7 phiên có biến động.
        nonzero_hits = metrics["nonzero_directional_accuracy"] * 7
        self.assertAlmostEqual(nonzero_hits, round(nonzero_hits))

    def test_fixed_vietnam_holiday_fallback(self):
        self.assertTrue(is_vn_holiday(dt.date(2026, 9, 2)))

    def test_stock_history_prices_are_exposed_as_vnd(self):
        raw = pd.DataFrame({"open": [67.0], "high": [68.0], "low": [66.0], "close": [67.1]})
        result = _stock_prices_to_vnd(raw)
        self.assertEqual(result.iloc[0]["close"], 67_100)

    def test_backtest_uses_only_prices_before_target(self):
        idx = pd.bdate_range("2025-01-01", periods=180)
        returns = 0.0005 + 0.005 * np.sin(np.arange(180) / 7)
        close = pd.Series(40_000 * np.exp(np.cumsum(returns)), index=idx)
        with patch("modules.ML.research.phase1.backtest.get_close_series", return_value=close), patch(
            "modules.ML.research.phase1.backtest._fit_predict_fold", return_value=0.001
        ):
            result = backtest_gap_model("FPT", test_days=10, use_exog=False)
        self.assertEqual(len(result), 10)
        self.assertTrue((pd.to_datetime(result["train_end"]) < result.index).all())
        self.assertIn("directional_accuracy", result.attrs["metrics"])
        self.assertEqual(
            result.attrs["metrics"]["target"],
            "next_session_close_to_close_log_return",
        )
        self.assertIn("baselines", result.attrs["metrics"])

    def test_validation_and_final_test_do_not_overlap(self):
        idx = pd.bdate_range("2024-01-01", periods=400)
        synthetic_returns = 0.0005 + 0.004 * np.sin(np.arange(400) / 9)
        close = pd.Series(
            40_000 * np.exp(np.cumsum(synthetic_returns)),
            index=idx,
        )
        config = BacktestConfig(validation_days=60, final_test_days=40)
        with patch("modules.ML.research.phase1.backtest.get_close_series", return_value=close), patch(
            "modules.ML.research.phase1.backtest._fit_predict_fold", return_value=0.001
        ):
            validation = backtest_gap_model(
                "FPT",
                segment="validation",
                config=config,
                use_exog=False,
            )
            final_test = backtest_gap_model(
                "FPT",
                segment="final_test",
                config=config,
                use_exog=False,
            )

        self.assertEqual(len(validation), 60)
        self.assertEqual(len(final_test), 40)
        self.assertLess(validation.index.max(), final_test.index.min())
        self.assertEqual(
            validation.attrs["metrics"]["evaluation_segment"],
            "validation",
        )
        self.assertEqual(
            final_test.attrs["metrics"]["evaluation_segment"],
            "final_test",
        )

    def test_explicit_date_range_is_inclusive(self):
        idx = pd.bdate_range("2025-01-01", periods=180)
        close = pd.Series(
            50_000 * np.exp(np.cumsum(np.full(len(idx), 0.001))),
            index=idx,
        )
        start_date = idx[-10].date().isoformat()
        end_date = idx[-6].date().isoformat()
        with patch("modules.ML.research.phase1.backtest.get_close_series", return_value=close), patch(
            "modules.ML.research.phase1.backtest._fit_predict_fold", return_value=0.001
        ):
            result = backtest_gap_model(
                "FPT",
                start_date=start_date,
                end_date=end_date,
                use_exog=False,
            )

        self.assertEqual(len(result), 5)
        self.assertEqual(result.index[0].date().isoformat(), start_date)
        self.assertEqual(result.index[-1].date().isoformat(), end_date)

    def test_named_segment_cannot_be_combined_with_dates(self):
        idx = pd.bdate_range("2025-01-01", periods=300)
        close = pd.Series(
            50_000 * np.exp(np.cumsum(np.full(len(idx), 0.001))),
            index=idx,
        )
        with patch("modules.ML.research.phase1.backtest.get_close_series", return_value=close):
            with self.assertRaises(ValueError):
                backtest_gap_model(
                    "FPT",
                    segment="validation",
                    start_date=idx[-20].date().isoformat(),
                    use_exog=False,
                )

    def test_risk_filter_preserves_raw_signal_and_blocks_bear_buy(self):
        idx = pd.bdate_range("2024-01-01", periods=400)
        close = pd.Series(50_000 * np.exp(np.arange(400) * 0.001), index=idx)
        risk = pd.DataFrame(
            {
                "ret_1": 0.001,
                "ret_5": -0.01,
                "distance_ma20": -0.02,
                "volatility_5": 0.01,
                "volatility_20": 0.02,
                "previous_shock": 0.0,
                "vnindex_ret_5": -0.01,
                "vnindex_ret_60": -0.10,
                "vnindex_distance_ma200": -0.05,
                "vnindex_volatility_20": 0.02,
            },
            index=idx,
        )
        labeled = risk.copy()
        labeled["market_regime"] = "BEAR"
        labeled["high_volatility"] = False
        config = BacktestConfig(validation_days=10, final_test_days=10)
        with patch(
            "modules.ML.research.phase1.backtest.get_close_series", side_effect=[close, close]
        ), patch(
            "modules.ML.research.phase1.backtest._fit_predict_fold", return_value=0.01
        ), patch(
            "modules.ML.research.phase1.backtest.build_risk_features", return_value=risk
        ), patch(
            "modules.ML.research.phase1.backtest.fit_volatility_threshold", return_value=0.03
        ), patch(
            "modules.ML.research.phase1.backtest.label_market_regime", return_value=labeled
        ):
            result = backtest_gap_model(
                "FPT",
                segment="validation",
                config=config,
                use_exog=False,
                apply_risk_filtering=True,
            )

        self.assertTrue(result["raw_signal"].eq("BUY").all())
        self.assertTrue(result["final_signal"].eq("NO_TRADE").all())
        self.assertTrue(result["filter_reason"].str.contains("bear_regime").all())
        metrics = result.attrs["metrics"]
        self.assertEqual(metrics["raw_strategy"]["trade_count"], 10)
        self.assertEqual(metrics["filtered_strategy"]["trade_count"], 0)
        self.assertEqual(metrics["filter_report"]["blocked_count"], 10)
        self.assertIn("momentum_report", metrics)

    def test_filtered_final_test_requires_locked_volatility_threshold(self):
        idx = pd.bdate_range("2024-01-01", periods=400)
        close = pd.Series(50_000 * np.exp(np.arange(400) * 0.001), index=idx)
        risk = pd.DataFrame(index=idx)
        with patch(
            "modules.ML.research.phase1.backtest.get_close_series", side_effect=[close, close]
        ), patch("modules.ML.research.phase1.backtest.build_risk_features", return_value=risk):
            with self.assertRaises(ValueError):
                backtest_gap_model(
                    "FPT",
                    segment="final_test",
                    config=BacktestConfig(validation_days=10, final_test_days=10),
                    use_exog=False,
                    apply_risk_filtering=True,
                )

    def test_signal_respects_cost_and_no_trade_zone(self):
        self.assertEqual(
            signal_from_return(0.004, round_trip_cost_bps=20, signal_buffer_bps=10),
            "BUY",
        )
        self.assertEqual(
            signal_from_return(-0.004, round_trip_cost_bps=20, signal_buffer_bps=10),
            "SELL",
        )
        self.assertEqual(
            signal_from_return(0.002, round_trip_cost_bps=20, signal_buffer_bps=10),
            "NO_TRADE",
        )

    def test_forecast_price_lag_uses_latest_observed_return(self):
        idx = pd.bdate_range("2026-01-01", periods=40)
        returns = np.linspace(0.001, 0.004, len(idx))
        close = pd.Series(50_000 * np.exp(np.cumsum(returns)), index=idx)
        last_idx = idx[-1]
        target_idx = pd.bdate_range(last_idx, periods=2)[-1]
        expected_latest = float(np.log(close.iloc[-1] / close.iloc[-2]))

        with patch("modules.ML.forecast.pipeline.build_news_features", return_value=pd.DataFrame()), patch(
            "modules.ML.forecast.pipeline.get_close_series", return_value=close
        ):
            row = _build_exog_row_for_forecast(
                "FPT",
                last_idx,
                ["ret_lag1"],
                [],
                {},
                target_idx=target_idx,
            )

        self.assertEqual(pd.Timestamp(row.index[0]), pd.Timestamp(target_idx))
        self.assertAlmostEqual(float(row.iloc[0]["ret_lag1"]), expected_latest)


class RandomWalkEwmaForecastTest(unittest.TestCase):
    def _close(self, n=300, seed=1):
        rng = np.random.default_rng(seed)
        idx = pd.bdate_range("2025-01-01", periods=n)
        return pd.Series(20000 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)

    def test_forecast_gap_is_zero_mean_with_ewma_band(self):
        from modules.ML.forecast import pipeline
        from modules.ML.forecast.metrics import ewma_sigma
        close = self._close()
        with patch.object(pipeline, "get_close_series", return_value=close), \
                patch.object(pipeline, "_atc_reversal_hint", return_value=None):
            out = pipeline.forecast_gap("fpt", alpha=0.10)
        sigma = ewma_sigma(np.log(close / close.shift(1)).dropna(), 0.94)
        self.assertEqual(out["gap_ret_mean"], 0.0)
        self.assertAlmostEqual(out["gap_ret_ci"][1], 1.6448536 * sigma, places=6)
        self.assertAlmostEqual(out["gap_ret_ci"][0], -out["gap_ret_ci"][1])
        self.assertEqual(out["trade_signal"], "NO_TRADE")
        self.assertEqual(out["last_close"], float(close.iloc[-1]))
        self.assertEqual(out["model_trained_through"], close.index[-1].date().isoformat())
        self.assertEqual(out["model"], "random_walk_ewma")

    def test_forecast_gap_band_widens_after_volatile_sessions(self):
        from modules.ML.forecast import pipeline
        calm = self._close()
        wild = calm.copy()
        wild.iloc[-5:] = wild.iloc[-6] * np.exp(np.cumsum([0.06, -0.06, 0.06, -0.06, 0.06]))
        with patch.object(pipeline, "get_close_series", return_value=calm), \
                patch.object(pipeline, "_atc_reversal_hint", return_value=None):
            calm_ci = pipeline.forecast_gap("FPT")["gap_ret_ci"]
        with patch.object(pipeline, "get_close_series", return_value=wild), \
                patch.object(pipeline, "_atc_reversal_hint", return_value=None):
            wild_ci = pipeline.forecast_gap("FPT")["gap_ret_ci"]
        self.assertGreater(wild_ci[1], calm_ci[1])

    def test_unfinished_session_bar_is_dropped_before_close(self):
        from modules.ML.forecast.pipeline import ICT, _drop_unfinished_session
        close = self._close(40)
        today = close.index[-1].date()
        during = ICT.localize(dt.datetime.combine(today, dt.time(13, 30)))
        after = ICT.localize(dt.datetime.combine(today, dt.time(15, 5)))
        self.assertEqual(len(_drop_unfinished_session(close, during)), 39)
        self.assertEqual(len(_drop_unfinished_session(close, after)), 40)

    def test_forecast_gap_rejects_short_history(self):
        from modules.ML.forecast import pipeline
        with patch.object(pipeline, "get_close_series", return_value=self._close(10)):
            with self.assertRaises(ValueError):
                pipeline.forecast_gap("FPT")


class MinuteReversalTest(unittest.TestCase):
    def _bars(self, closes, start="2026-12-18 09:15"):
        idx = pd.date_range(start, periods=len(closes), freq="min")
        return pd.DataFrame({"close": closes}, index=idx)

    def test_direction_is_opposite_of_last_nonzero_minute(self):
        from modules.ML.forecast.pipeline import _minute_reversal
        up_then_flat = pd.Series([10.0, 10.0, 10.05, 10.05, 10.05])
        self.assertEqual(_minute_reversal(up_then_flat)[0], "giảm")
        down = pd.Series([10.05, 10.0, 10.0])
        self.assertEqual(_minute_reversal(down)[0], "tăng")
        self.assertIsNone(_minute_reversal(pd.Series([10.0] * 5))[0])

    def test_in_session_gives_band_but_no_direction(self):
        from modules.ML.forecast import pipeline
        closes = [50.0, 50.1] * 10 + [50.1]
        bars = self._bars(closes)
        yesterday = pd.DataFrame({"close": [40.0] * 5},
                                 index=pd.date_range("2026-12-17 14:00", periods=5, freq="min"))
        now = pipeline.ICT.localize(dt.datetime(2026, 12, 18, 9, 40))
        with patch.object(pipeline, "get_now", return_value=now), \
                patch.object(pipeline, "_get_intraday_best", return_value=pd.concat([yesterday, bars])):
            out = pipeline.predict_next_step_in_session("FPT")
        self.assertEqual(out["next_step_dir"], "chưa rõ")
        self.assertNotIn("direction_accuracy", out)
        lo, hi = out["step_band"]
        self.assertLess(lo, 50.1)
        self.assertGreater(hi, 50.1)
        self.assertLess(hi, 51)  # σ chỉ tính từ nến hôm nay, không lẫn bước nhảy từ 40 lên 50

    def test_morning_pm_pack_has_no_direction(self):
        from modules.ML.forecast import pipeline
        bars = self._bars([50.0, 50.1] * 10 + [50.0], start="2026-12-18 09:15")
        now = pipeline.ICT.localize(dt.datetime(2026, 12, 18, 9, 40))
        with patch.object(pipeline, "get_now", return_value=now), \
                patch.object(pipeline, "get_intraday_df", return_value=bars):
            out = pipeline.predict_next_session("FPT")
        self.assertEqual(out["next_session"], "PM")
        self.assertEqual(out["pm_direction"], "chưa rõ")
        self.assertNotIn("direction_accuracy", out)

    def test_lunch_break_pm_uses_reversal_of_morning_bars(self):
        from modules.ML.forecast import pipeline
        closes = [50.0, 50.1] * 10 + [50.0]  # phút cuối buổi sáng giảm
        bars = self._bars(closes, start="2026-12-18 11:09")
        now = pipeline.ICT.localize(dt.datetime(2026, 12, 18, 12, 0))
        with patch.object(pipeline, "get_now", return_value=now), \
                patch.object(pipeline, "get_intraday_df", return_value=bars):
            out = pipeline.predict_next_session("FPT")
        self.assertEqual(out["next_session"], "PM")
        self.assertEqual(out["pm_direction"], "tăng")
        self.assertEqual(out["pm_band"]["px_mean"], 50.0)
        self.assertEqual(out["base_from"], "AM_close")
        self.assertAlmostEqual(out["direction_accuracy"], 0.656)


class AtcReversalHintTest(unittest.TestCase):
    def _bars(self, last_cont, atc):
        idx = list(pd.date_range("2026-12-18 14:20", periods=10, freq="min")) + [pd.Timestamp("2026-12-18 14:45")]
        closes = [last_cont] * 10 + [atc]
        return pd.DataFrame({"close": closes}, index=pd.DatetimeIndex(idx))

    def setUp(self):
        from modules.ML.forecast import pipeline
        p = patch.object(pipeline, "pick_target_trading_day", return_value=dt.date(2026, 12, 21))
        p.start()
        self.addCleanup(p.stop)

    def test_hint_is_opposite_of_atc_move(self):
        from modules.ML.forecast import pipeline
        day = dt.date(2026, 12, 18)
        with patch("modules.api.vci_client.intraday", return_value=self._bars(50.0, 50.3)):
            self.assertEqual(pipeline._atc_reversal_hint("FPT", day), "giảm")
        with patch("modules.api.vci_client.intraday", return_value=self._bars(50.0, 49.8)):
            self.assertEqual(pipeline._atc_reversal_hint("FPT", day), "tăng")
        with patch("modules.api.vci_client.intraday", return_value=self._bars(50.0, 50.0)):
            self.assertIsNone(pipeline._atc_reversal_hint("FPT", day))
        # Không có nến của đúng phiên đó (vd. dữ liệu cũ) thì không gợi ý.
        with patch("modules.api.vci_client.intraday", return_value=self._bars(50.0, 50.3)):
            self.assertIsNone(pipeline._atc_reversal_hint("FPT", dt.date(2026, 12, 19)))

    def test_hint_only_for_evaluated_symbols_and_fresh_data(self):
        from modules.ML.forecast import pipeline
        bars = self._bars(50.0, 50.3)
        with patch("modules.api.vci_client.intraday", return_value=bars) as intraday:
            self.assertIsNone(pipeline._atc_reversal_hint("SHS", dt.date(2026, 12, 18)))  # HNX
            # Dữ liệu ngày trễ: phiên gần nhất là 17/12 nhưng phiên được dự báo là 21/12.
            self.assertIsNone(pipeline._atc_reversal_hint("FPT", dt.date(2026, 12, 17)))
            intraday.assert_not_called()

    def test_forecast_gap_exposes_hint_without_changing_mean(self):
        from modules.ML.forecast import pipeline
        rng = np.random.default_rng(4)
        close = pd.Series(20000 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))),
                          index=pd.bdate_range("2025-01-01", periods=300))
        with patch.object(pipeline, "get_close_series", return_value=close), \
                patch.object(pipeline, "_atc_reversal_hint", return_value="tăng") as hint:
            out = pipeline.forecast_gap("FPT")
        hint.assert_called_once_with("FPT", close.index[-1].date())
        self.assertEqual(out["direction_hint"], "tăng")
        self.assertAlmostEqual(out["direction_hint_accuracy"], 0.526)
        self.assertEqual(out["gap_ret_mean"], 0.0)
        self.assertEqual(out["trade_signal"], "NO_TRADE")


if __name__ == "__main__":
    unittest.main()
