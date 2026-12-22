# -*- coding: utf-8 -*-
"""So sánh walk-forward dự báo log-return phiên kế tiếp của chatbot.

Đặc tả khóa trước khi chạy: docs/ml/forecast-eval.md.

Mỗi phiên test t chỉ dùng return tới phiên t-1, trong cửa sổ 365 ngày lịch như
production (`train_gap_model(lookback_days=365)`).
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from modules.ML.forecast.metrics import ewma_sigma
from modules.ML.forecast.sarimax import arima_select_fit

ALPHA = 0.10
LOOKBACK_DAYS = 365
TEST_SESSIONS = 250
REFIT_EVERY = 20
STD_WINDOW = 60
EWMA_LAMBDA = 0.94
MIN_TRAIN = 60

MEAN_METHODS = ("zero", "hist_mean", "sarimax")
INTERVAL_METHODS = ("sarimax_ci", "std60", "ewma")


def log_returns(close: pd.Series) -> pd.Series:
    close = pd.to_numeric(close, errors="coerce").dropna().astype("float64")
    close = close[close > 0]
    return np.log(close / close.shift(1)).dropna()


def interval_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Interval score (Gneiting & Raftery 2007): độ rộng + phạt khi y nằm ngoài. Càng thấp càng tốt."""
    return (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)


def _train_window(returns: pd.Series, i: int) -> pd.Series:
    """Return trước vị trí i, trong LOOKBACK_DAYS ngày lịch tính tới phiên i-1."""
    past = returns.iloc[:i]
    cutoff = past.index[-1] - pd.Timedelta(days=LOOKBACK_DAYS)
    return past[past.index > cutoff]


def walk_forward(
    returns: pd.Series,
    test_sessions: int = TEST_SESSIONS,
    refit_every: int = REFIT_EVERY,
    alpha: float = ALPHA,
    max_p: int = 2,
    max_q: int = 2,
) -> pd.DataFrame:
    """Dự báo 1 bước cho test_sessions phiên cuối. Trả về một dòng cho mỗi phiên test."""
    z = float(norm.ppf(1.0 - alpha / 2.0))
    start = max(len(returns) - test_sessions, 1)
    rows: List[Dict] = []
    fitted = None
    fitted_at: Optional[int] = None
    for i in range(start, len(returns)):
        window = _train_window(returns, i)
        if len(window) < MIN_TRAIN:
            continue
        values = window.to_numpy(dtype="float64")
        y_model = pd.Series(values, index=pd.RangeIndex(len(values)))
        if fitted is None or fitted_at is None or i - fitted_at >= refit_every:
            fitted, _, _ = arima_select_fit(
                y_model, d=0, max_p=max_p, max_q=max_q, trends=("n", "c"))
            fitted_at = i
            current = fitted
        else:
            # Giữ tham số lần fit gần nhất, chỉ lọc lại trên cửa sổ mới (không ước lượng lại).
            current = fitted.apply(y_model)
        fc = current.get_forecast(steps=1)
        sar_mean = float(np.asarray(fc.predicted_mean, dtype=float).reshape(-1)[0])
        ci = np.asarray(fc.conf_int(alpha=alpha), dtype=float).reshape(-1)

        std60 = float(np.std(values[-STD_WINDOW:], ddof=1))
        ew = ewma_sigma(values, EWMA_LAMBDA)
        rows.append({
            "date": returns.index[i],
            "actual": float(returns.iloc[i]),
            "train_end": window.index[-1],
            "train_len": len(values),
            "mean_zero": 0.0,
            "mean_hist_mean": float(values.mean()),
            "mean_sarimax": sar_mean,
            "half_sarimax_ci": float((ci[-1] - ci[0]) / 2.0),
            "half_std60": z * std60,
            "half_ewma": z * ew,
        })
    return pd.DataFrame(rows)


def score_predictions(pred: pd.DataFrame, alpha: float = ALPHA) -> Dict[str, float]:
    """Metric cho mọi cặp mean × interval. Khoảng của sarimax_ci quanh mean SARIMAX,
    còn std60/ewma đặt quanh mean được chọn (tách riêng việc chọn mean và chọn khoảng)."""
    y = pred["actual"].to_numpy(dtype=float)
    out: Dict[str, float] = {"n": int(len(y))}
    zero_rmse = float(np.sqrt(np.mean(y ** 2)))
    moved = y != 0.0
    for m in MEAN_METHODS:
        mu = pred[f"mean_{m}"].to_numpy(dtype=float)
        rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
        out[f"{m}_rmse"] = rmse
        out[f"{m}_mae"] = float(np.mean(np.abs(y - mu)))
        out[f"{m}_rmse_skill"] = float(1.0 - rmse / zero_rmse) if zero_rmse > 0 else float("nan")
        hit = (np.sign(mu) == np.sign(y))[moved & (mu != 0.0)]
        out[f"{m}_dir_acc_nonzero"] = float(hit.mean()) if hit.size else float("nan")
    for k in INTERVAL_METHODS:
        center = pred["mean_sarimax"] if k == "sarimax_ci" else pred["mean_zero"]
        half = pred[f"half_{k}"].to_numpy(dtype=float)
        lo = center.to_numpy(dtype=float) - half
        hi = center.to_numpy(dtype=float) + half
        out[f"{k}_coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        out[f"{k}_width"] = float(np.mean(hi - lo))
        out[f"{k}_interval_score"] = float(np.mean(interval_score(lo, hi, y, alpha)))
    return out


def decide(per_symbol: pd.DataFrame, pooled: Dict[str, float]) -> Dict[str, object]:
    """Quy tắc chọn đã khóa trong docs/ml/forecast-eval.md."""
    mean_choice = "zero"
    mean_reason = "không model nào vượt dự báo return = 0"
    best_skill = 0.0
    for m in ("sarimax", "hist_mean"):
        skill = pooled[f"{m}_rmse_skill"]
        share = float((per_symbol[f"{m}_rmse_skill"] > 0).mean())
        if skill > best_skill and share >= 0.60:
            mean_choice, best_skill = m, skill
            mean_reason = f"skill gộp {skill:+.2%}, thắng ở {share:.0%} mã"
    candidates = sorted(INTERVAL_METHODS, key=lambda k: pooled[f"{k}_interval_score"])
    interval_choice = None
    for k in candidates:
        if 0.85 <= pooled[f"{k}_coverage"] <= 0.95:
            interval_choice = k
            break
    return {
        "mean_method": mean_choice,
        "mean_reason": mean_reason,
        "interval_method": interval_choice or candidates[0],
        "interval_coverage_ok": interval_choice is not None,
    }
