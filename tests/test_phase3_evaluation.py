import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from modules.ML.research.classifiers.config import Phase3Config
from modules.ML.research.classifiers.evaluation import (
    baseline_comparison, expanding_date_folds, load_phase3_dataset, symbol_prior_probabilities,
    train_cv_gate,
)
from modules.ML.research.classifiers.models import build_logistic, feature_columns


class Phase3EvaluationTests(unittest.TestCase):
    def _frame(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        rows = []
        labels = ("DOWN", "NO_TRADE", "UP")
        for index, date in enumerate(dates):
            split = "train" if index < 40 else "validation" if index < 50 else "final_test"
            rows.append({
                "symbol": "FPT", "date": date, "ret_1": index / 100,
                "market_regime": "bull", "future_return": np.nan if split == "final_test" else 0.01,
                "target": np.nan if split == "final_test" else labels[index % 3], "split": split,
            })
        return pd.DataFrame(rows)

    def test_loader_keeps_only_train_and_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            self._frame().to_csv(path, index=False)
            loaded = load_phase3_dataset(path)
        self.assertEqual(set(loaded["split"]), {"train", "validation"})
        self.assertEqual(len(loaded), 50)

    def test_loader_rejects_exposed_final_target(self):
        frame = self._frame()
        frame.loc[frame["split"].eq("final_test"), "target"] = "UP"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "final-test target"):
                load_phase3_dataset(path)

    def test_expanding_folds_never_train_on_future_dates(self):
        frame = self._frame().query("split == 'train'").reset_index(drop=True)
        config = Phase3Config(cv_folds=2, min_train_dates=30)
        folds = list(expanding_date_folds(frame, config))
        self.assertEqual(len(folds), 2)
        for _, train_index, validation_index in folds:
            self.assertLess(frame.loc[train_index, "date"].max(), frame.loc[validation_index, "date"].min())

    def test_csv_loaded_string_regime_is_one_hot_not_imputed_as_number(self):
        # pandas 3 đọc chuỗi từ CSV thành dtype "str"; preprocessor phải coi là categorical.
        frame = self._frame()
        frame.loc[::2, "market_regime"] = "BEAR"
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            frame.to_csv(path, index=False)
            loaded = load_phase3_dataset(path)
        train = loaded[loaded["split"].eq("train")]
        model = build_logistic(train, ["ret_1", "market_regime"], c=1.0, random_state=0)
        model.fit(train[["ret_1", "market_regime"]], train["target"])
        names = list(model.named_steps["preprocess"].get_feature_names_out())
        self.assertIn("categorical__market_regime_BEAR", names)

    def test_symbol_prior_uses_only_train_frequencies_per_symbol(self):
        train = pd.DataFrame({
            "symbol": ["AAA"] * 4 + ["BBB"] * 4,
            "target": ["UP", "UP", "UP", "DOWN", "NO_TRADE", "NO_TRADE", "NO_TRADE", "UP"],
        })
        evaluate = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "target": ["DOWN", "DOWN", "DOWN"]})
        probabilities = symbol_prior_probabilities(train, evaluate)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
        # Thứ tự LABELS = DOWN, NO_TRADE, UP; Laplace smoothing +1.
        np.testing.assert_allclose(probabilities[0], [2 / 7, 1 / 7, 4 / 7])
        np.testing.assert_allclose(probabilities[1], [1 / 7, 4 / 7, 2 / 7])
        # Mã chưa có trong train dùng tần suất toàn bộ train.
        np.testing.assert_allclose(probabilities[2], [2 / 11, 4 / 11, 5 / 11])
        # Target của tập đánh giá không ảnh hưởng baseline.
        evaluate["target"] = "UP"
        np.testing.assert_allclose(symbol_prior_probabilities(train, evaluate), probabilities)

    def test_baseline_skill_sign(self):
        train = pd.DataFrame({"symbol": ["AAA"] * 6, "target": ["UP", "DOWN", "NO_TRADE"] * 2})
        evaluate = pd.DataFrame({"symbol": ["AAA"] * 3, "target": ["UP", "DOWN", "NO_TRADE"]})
        better = baseline_comparison(train, evaluate, {"log_loss": 0.5})
        worse = baseline_comparison(train, evaluate, {"log_loss": 2.0})
        self.assertGreater(better["log_loss_skill_vs_symbol_prior"], 0)
        self.assertLess(worse["log_loss_skill_vs_symbol_prior"], 0)

    def test_folds_embargo_rows_whose_label_ends_in_fold(self):
        frame = self._frame().query("split == 'train'").reset_index(drop=True)
        # Nhãn 5 phiên; một mã bị ngừng giao dịch nên nhãn kéo dài thêm 3 ngày.
        frame["label_end_date"] = frame["date"] + pd.Timedelta(days=4)
        frame.loc[25:27, "label_end_date"] += pd.Timedelta(days=3)
        config = Phase3Config(cv_folds=2, min_train_dates=30)
        for _, train_index, validation_index in expanding_date_folds(frame, config):
            first_eval = frame.loc[validation_index, "date"].min()
            self.assertLess(frame.loc[train_index, "label_end_date"].max(), first_eval)
            self.assertNotIn("label_end_date", feature_columns(frame))

    def test_train_cv_gate_never_reads_validation_targets(self):
        frame = self._frame()
        config = Phase3Config(cv_folds=2, min_train_dates=30)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dataset.csv"
            frame.to_csv(path, index=False)
            first = train_cv_gate(path, Path(folder), "logistic", config=config)
            changed = frame.copy()
            changed.loc[changed["split"].eq("validation"), "target"] = "UP"
            changed.to_csv(path, index=False)
            second = train_cv_gate(path, Path(folder), "logistic", config=config)
            self.assertTrue((Path(folder) / "logistic_train_cv_gate.json").exists())
        self.assertEqual(first["cv_folds"], second["cv_folds"])
        self.assertFalse(first["validation_read"])
        self.assertEqual(len(first["cv_folds"]), 2)


if __name__ == "__main__":
    unittest.main()
