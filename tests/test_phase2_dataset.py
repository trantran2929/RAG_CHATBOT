import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.ML.research.dataset.config import Phase2DatasetConfig
from modules.ML.research.dataset.builder import (
    assign_time_split,
    audit_ohlcv,
    build_phase2_dataset,
    build_symbol_dataset,
)
from modules.ML.research.dataset.features import (
    build_market_features,
    build_stock_features,
    make_target,
)


def _ohlcv(periods=520, start="2024-01-01", slope=0.001):
    index = pd.bdate_range(start, periods=periods)
    close = 50_000.0 * np.exp(np.arange(periods) * slope)
    return pd.DataFrame(
        {
            "open": close * 0.999,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1_000_000.0 + np.arange(periods) * 100.0,
        },
        index=index,
    )


class Phase2DatasetTests(unittest.TestCase):
    def setUp(self):
        self.config = Phase2DatasetConfig(
            symbols=("FPT",), lookback_days=520,
            validation_days=125, final_test_days=125,
            min_train_rows=60,
        )

    def test_target_uses_configured_after_cost_threshold(self):
        close = pd.Series([100.0, 100.6, 100.7, 100.0])
        target = make_target(close, 0.005)
        self.assertEqual(target.loc[1, "target"], "UP")
        self.assertEqual(target.loc[2, "target"], "NO_TRADE")
        self.assertEqual(target.loc[3, "target"], "DOWN")

    def test_target_day_change_does_not_change_its_features(self):
        source = _ohlcv()
        target_date = source.index[300]
        before = build_stock_features(source).loc[target_date].copy()
        changed = source.copy()
        changed.loc[target_date:, "close"] *= 1.5
        after = build_stock_features(changed).loc[target_date]
        pd.testing.assert_series_equal(before, after)

    def test_future_market_observation_is_never_backfilled(self):
        stock = _ohlcv()
        market = _ohlcv(slope=0.0005)
        target_date = stock.index[300]
        before = build_market_features(stock, market).loc[target_date].copy()
        changed = market.copy()
        changed.loc[target_date:, "close"] *= 2.0
        after = build_market_features(stock, changed).loc[target_date]
        pd.testing.assert_series_equal(before, after)

    def test_splits_are_disjoint_and_have_locked_lengths(self):
        index = pd.bdate_range("2024-01-01", periods=320)
        split = assign_time_split(index, self.config)
        self.assertEqual(int(split.eq("validation").sum()), 125)
        self.assertEqual(int(split.eq("final_test").sum()), 125)
        self.assertEqual(int(split.eq("train").sum()), 70)

    def test_final_targets_are_masked_by_default(self):
        dataset = build_symbol_dataset("FPT", _ohlcv(), _ohlcv(slope=0.0005), self.config)
        final = dataset[dataset["split"] == "final_test"]
        validation = dataset[dataset["split"] == "validation"]
        self.assertEqual(len(final), 125)
        self.assertTrue(final["target"].isna().all())
        self.assertTrue(final["future_return"].isna().all())
        self.assertTrue(validation["target"].notna().all())

    def test_audit_reports_duplicate_and_suspicious_return(self):
        frame = _ohlcv(20)
        frame.iloc[10, frame.columns.get_loc("close")] *= 1.2
        duplicated = pd.concat([frame, frame.iloc[[0]]])
        report = audit_ohlcv("FPT", duplicated)
        self.assertGreater(report["duplicate_dates"], 0)
        self.assertGreater(report["absolute_return_over_10pct"], 0)

    def test_builder_is_reproducible(self):
        stock = _ohlcv()
        market = _ohlcv(slope=0.0005)

        def provider(symbol, days):
            return market.copy() if symbol == "VNINDEX" else stock.copy()

        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            d1, _, m1 = build_phase2_dataset(self.config, Path(first), provider=provider)
            d2, _, m2 = build_phase2_dataset(self.config, Path(second), provider=provider)
            pd.testing.assert_frame_equal(d1, d2)
            self.assertEqual(m1["dataset_sha256"], m2["dataset_sha256"])
            self.assertEqual(
                (Path(first) / "phase2_dataset.csv").read_bytes(),
                (Path(second) / "phase2_dataset.csv").read_bytes(),
            )

    def test_short_history_symbol_is_skipped_and_recorded(self):
        config = Phase2DatasetConfig(
            symbols=("FPT", "NEW"), lookback_days=520,
            validation_days=125, final_test_days=125, min_train_rows=60,
        )
        frames = {"VNINDEX": _ohlcv(), "FPT": _ohlcv(), "NEW": _ohlcv(periods=200)}
        provider = lambda symbol, days: frames[symbol]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                build_phase2_dataset(config, Path(folder), provider=provider)
            dataset, _, metadata = build_phase2_dataset(
                config, Path(folder), provider=provider, skip_short_history=True,
            )
        self.assertEqual(set(dataset["symbol"]), {"FPT"})
        self.assertEqual(metadata["included_symbols"], ["FPT"])
        self.assertIn("NEW", metadata["skipped_symbols"])

    def test_market_date_split_uses_one_cutoff_for_all_symbols(self):
        config = Phase2DatasetConfig(
            symbols=("FPT", "HPG"), lookback_days=520,
            validation_days=125, final_test_days=125, min_train_rows=60,
            split_mode="market_dates",
        )
        market = _ohlcv()
        suspended = _ohlcv().drop(_ohlcv().index[450:460])  # HPG nghỉ 10 phiên gần cuối
        frames = {"VNINDEX": market, "FPT": _ohlcv(), "HPG": suspended}
        with tempfile.TemporaryDirectory() as folder:
            dataset, _, metadata = build_phase2_dataset(
                config, Path(folder), provider=lambda symbol, days: frames[symbol],
                extra_metadata={"universe": "TEST"},
            )
        self.assertTrue(dataset.groupby("date")["split"].nunique().eq(1).all())
        starts = dataset[dataset["split"].eq("final_test")].groupby("symbol")["date"].min()
        self.assertEqual(starts.nunique(), 1)
        self.assertEqual(pd.Timestamp(starts.iloc[0]), market.index[-125])
        self.assertEqual(metadata["universe"], "TEST")
        self.assertEqual((dataset["symbol"].eq("HPG") & dataset["split"].eq("final_test")).sum(), 115)

    def test_multi_session_target_and_embargo_between_splits(self):
        close = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        target = make_target(close, 0.005, horizon=3)
        # Hàng t=1: close[t-1]=100 → close[t+2]=103.
        self.assertAlmostEqual(target.loc[1, "future_return"], np.log(103.0 / 100.0))
        self.assertTrue(target.loc[3:, "future_return"].isna().all())
        pd.testing.assert_frame_equal(make_target(close, 0.005), make_target(close, 0.005, horizon=1))

        config = Phase2DatasetConfig(
            symbols=("FPT",), lookback_days=520, validation_days=125, final_test_days=125,
            min_train_rows=60, split_mode="market_dates", target_horizon=5,
        )
        market = _ohlcv()
        frame = build_symbol_dataset("FPT", _ohlcv(), market, config, include_final_targets=True)
        dates = list(market.index)
        position = {d: i for i, d in enumerate(dates)}
        for _, row in frame.iterrows():
            end = dates[position[row["date"]] + 4]
            end_split = "final_test" if end >= dates[-125] else "validation" if end >= dates[-250] else "train"
            self.assertEqual(end_split, row["split"])
        self.assertIn("label_end_date", frame.columns)
        # Mỗi ranh giới bỏ đúng 4 hàng; 4 hàng cuối không có nhãn.
        self.assertEqual((frame["split"] == "validation").sum(), 125 - 4)
        self.assertEqual((frame["split"] == "final_test").sum(), 125 - 4)

    def test_multi_session_target_requires_market_date_split(self):
        config = Phase2DatasetConfig(
            symbols=("FPT",), lookback_days=520, validation_days=125, final_test_days=125,
            min_train_rows=60, target_horizon=5,
        )
        with self.assertRaises(ValueError):
            build_symbol_dataset("FPT", _ohlcv(), _ohlcv(), config)


if __name__ == "__main__":
    unittest.main()
