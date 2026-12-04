"""Validation-only evaluation for Phase 3; final-test rows are never consumed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

from modules.ML.research.classifiers.config import Phase3Config
from modules.ML.research.classifiers.models import LABELS, build_logistic, build_xgboost, feature_columns


def load_phase3_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    required = {"symbol", "date", "target", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"dataset thiếu cột: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame.duplicated(["symbol", "date"]).any():
        raise ValueError("dataset trùng khóa symbol/date")
    allowed = {"train", "validation", "final_test"}
    if not set(frame["split"].unique()).issubset(allowed):
        raise ValueError("dataset có split không hợp lệ")
    final = frame[frame["split"].eq("final_test")]
    if final["target"].notna().any():
        raise ValueError("final-test target đã bị lộ; từ chối chạy Pha 3")
    visible = frame[frame["split"].isin(["train", "validation"])].copy()
    if visible["target"].isna().any():
        raise ValueError("train/validation có target trống")
    if not set(visible["target"]).issubset(set(LABELS)):
        raise ValueError("target có nhãn không hợp lệ")
    return visible.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)


def expanding_date_folds(train: pd.DataFrame, config: Phase3Config):
    dates = np.array(sorted(train["date"].unique()))
    remaining = len(dates) - config.min_train_dates
    if remaining < config.cv_folds:
        raise ValueError("không đủ ngày train cho time-series cross-validation")
    blocks = np.array_split(dates[config.min_train_dates:], config.cv_folds)
    for fold, validation_dates in enumerate(blocks, start=1):
        cutoff = validation_dates[0]
        keep = train["date"] < cutoff
        if "label_end_date" in train.columns:
            # Embargo cho nhãn nhiều phiên: cả cửa sổ nhãn phải kết thúc trước fold đánh giá.
            keep &= pd.to_datetime(train["label_end_date"]) < cutoff
        train_index = train.index[keep]
        validation_index = train.index[train["date"].isin(validation_dates)]
        yield fold, train_index, validation_index


def _fit_predict(model_name, train, evaluate, columns, config):
    if model_name == "logistic":
        model = build_logistic(train, columns, c=config.logistic_c, random_state=config.random_state)
        y_train = train["target"]
    elif model_name == "xgboost":
        model = build_xgboost(train, columns, config)
        mapping = model.phase3_label_to_int
        y_train = train["target"].map(mapping)
    else:
        raise ValueError(f"model không hỗ trợ: {model_name}")
    model.fit(train[columns], y_train)
    probabilities = model.predict_proba(evaluate[columns])
    if model_name == "xgboost":
        predictions = np.array(LABELS)[probabilities.argmax(axis=1)]
    else:
        classes = model.named_steps["model"].classes_
        predictions = classes[probabilities.argmax(axis=1)]
        aligned = np.zeros((len(evaluate), len(LABELS)))
        for index, label in enumerate(classes):
            aligned[:, LABELS.index(label)] = probabilities[:, index]
        probabilities = aligned
    return model, predictions, probabilities


def classification_metrics(actual, predicted, probabilities):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=LABELS, average="macro", zero_division=0)),
        "log_loss": float(log_loss(actual, probabilities, labels=LABELS)),
        "rows": int(len(actual)),
    }


def symbol_prior_probabilities(train: pd.DataFrame, evaluate: pd.DataFrame, smoothing: float = 1.0):
    """Baseline không dùng feature: tần suất nhãn của từng mã trong train (Laplace smoothing).

    Chỉ đọc target của ``train``; mã chưa có trong train dùng tần suất toàn bộ train.
    """
    counts = (
        train.groupby("symbol")["target"].value_counts().unstack(fill_value=0)
        .reindex(columns=list(LABELS), fill_value=0)
    )
    pooled = train["target"].value_counts().reindex(list(LABELS), fill_value=0)
    pooled = (pooled + smoothing) / (pooled.sum() + smoothing * len(LABELS))
    priors = (counts + smoothing).div(counts.sum(axis=1) + smoothing * len(LABELS), axis=0)
    rows = priors.reindex(evaluate["symbol"].to_numpy())
    rows = rows.fillna(pooled)
    return rows.to_numpy(dtype=float)


def baseline_comparison(train, evaluate, model_metrics):
    """So model với baseline tần suất nhãn theo mã; skill > 0 nghĩa là tốt hơn baseline."""
    probabilities = symbol_prior_probabilities(train, evaluate)
    predicted = np.asarray(LABELS)[probabilities.argmax(axis=1)]
    prior = classification_metrics(evaluate["target"], predicted, probabilities)
    return {
        "symbol_prior_log_loss": prior["log_loss"],
        "symbol_prior_balanced_accuracy": prior["balanced_accuracy"],
        "log_loss_skill_vs_symbol_prior": float(1.0 - model_metrics["log_loss"] / prior["log_loss"]),
    }


TRAIN_CV_GATE = {
    # Khóa trước khi xem dataset v2: model phải thắng baseline tần suất nhãn theo mã
    # trên train CV trước khi được phép đọc validation.
    "min_mean_log_loss_skill": 0.0,
    "min_positive_skill_fold_share": 0.75,
    "balanced_accuracy_must_beat_prior": True,
}


def train_cv_gate(dataset_path: Path, output_dir: Path, model_name: str, columns=None, config=None):
    """Chỉ chạy expanding CV trên train; không đọc validation hay final test."""
    config = config or Phase3Config()
    data = load_phase3_dataset(dataset_path)
    train = data[data["split"].eq("train")].copy()
    columns = list(columns) if columns else feature_columns(data)
    folds = []
    for fold, train_index, validation_index in expanding_date_folds(train, config):
        fold_train, fold_validation = train.loc[train_index], train.loc[validation_index]
        _, predicted, probabilities = _fit_predict(
            model_name, fold_train, fold_validation, columns, config
        )
        metrics = classification_metrics(fold_validation["target"], predicted, probabilities)
        metrics.update(baseline_comparison(fold_train, fold_validation, metrics))
        folds.append({"fold": fold, **metrics})
    table = pd.DataFrame(folds)
    mean_skill = float(table["log_loss_skill_vs_symbol_prior"].mean())
    positive_share = float((table["log_loss_skill_vs_symbol_prior"] > 0).mean())
    bacc_gap = float(
        (table["balanced_accuracy"] - table["symbol_prior_balanced_accuracy"]).mean()
    )
    reasons = []
    if mean_skill <= TRAIN_CV_GATE["min_mean_log_loss_skill"]:
        reasons.append("mean_log_loss_skill_not_positive")
    if positive_share < TRAIN_CV_GATE["min_positive_skill_fold_share"]:
        reasons.append("too_few_folds_beat_symbol_prior")
    if TRAIN_CV_GATE["balanced_accuracy_must_beat_prior"] and bacc_gap <= 0:
        reasons.append("balanced_accuracy_not_above_symbol_prior")
    payload = {
        "model": model_name, "config": config.to_dict(), "feature_columns": columns,
        "cv_folds": folds, "mean_log_loss_skill_vs_symbol_prior": mean_skill,
        "positive_skill_fold_share": positive_share,
        "mean_balanced_accuracy_gap_vs_symbol_prior": bacc_gap,
        "gate": TRAIN_CV_GATE, "gate_passed": not reasons, "rejection_reasons": reasons,
        "validation_read": False, "final_test_read": False,
        "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{model_name}_train_cv_gate.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def evaluate_phase3(dataset_path: Path, output_dir: Path, model_name: str, config=None):
    config = config or Phase3Config()
    data = load_phase3_dataset(dataset_path)
    train = data[data["split"].eq("train")].copy()
    validation = data[data["split"].eq("validation")].copy()
    columns = feature_columns(data)
    folds = []
    for fold, train_index, validation_index in expanding_date_folds(train, config):
        fold_train, fold_validation = train.loc[train_index], train.loc[validation_index]
        _, predicted, probabilities = _fit_predict(
            model_name, fold_train, fold_validation, columns, config
        )
        metrics = classification_metrics(fold_validation["target"], predicted, probabilities)
        metrics.update(baseline_comparison(fold_train, fold_validation, metrics))
        folds.append({"fold": fold, **metrics})
    model, predicted, probabilities = _fit_predict(model_name, train, validation, columns, config)
    validation_metrics = classification_metrics(validation["target"], predicted, probabilities)
    majority = train["target"].mode().iloc[0]
    validation_metrics["majority_accuracy"] = float((validation["target"] == majority).mean())
    validation_metrics.update(baseline_comparison(train, validation, validation_metrics))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    predictions = validation[["symbol", "date", "target"]].copy()
    predictions["prediction"] = predicted
    for index, label in enumerate(LABELS):
        predictions[f"prob_{label.lower()}"] = probabilities[:, index]
    predictions.to_csv(output / f"{model_name}_validation_predictions.csv", index=False)
    payload = {
        "model": model_name, "config": config.to_dict(),
        "feature_columns": columns, "cv_folds": folds,
        "validation": validation_metrics,
        "final_test_read": False,
        "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
    }
    (output / f"{model_name}_validation_report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload, model


__all__ = [
    "load_phase3_dataset", "expanding_date_folds", "symbol_prior_probabilities",
    "baseline_comparison", "TRAIN_CV_GATE", "train_cv_gate", "evaluate_phase3",
]
