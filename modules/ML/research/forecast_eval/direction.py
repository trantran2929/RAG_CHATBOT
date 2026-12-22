# -*- coding: utf-8 -*-
"""Đoán hướng phiên kế tiếp và dự báo trong phiên. Đặc tả: docs/ml/direction-intraday-eval.md."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from modules.ML.forecast.pipeline import _fit_autoreg_returns
from modules.ML.research.forecast_eval.evaluate import (
    ALPHA, TEST_SESSIONS, _train_window, interval_score,
)

DAILY_RULES = ("sarimax", "hist_mean", "momentum_1d", "reversal_1d", "momentum_5d", "market_1d")
INTRADAY_RULES = ("autoreg", "reversal")
MIN_INTRADAY_BARS = 13
INTRADAY_STEP = 5
Z90 = 1.6448536269514722


# ---------- A. Hướng phiên kế tiếp ----------
def daily_direction_predictions(
    returns: pd.Series,
    market_returns: pd.Series,
    sarimax_mean: Optional[pd.Series] = None,
    test_sessions: int = TEST_SESSIONS,
) -> pd.DataFrame:
    """Một dòng mỗi phiên test, giá trị là dấu dự báo (-1, 0, 1). Chỉ dùng dữ liệu tới t-1."""
    market = market_returns.sort_index()
    rows: List[Dict] = []
    for i in range(max(len(returns) - test_sessions, 6), len(returns)):
        date = returns.index[i]
        window = _train_window(returns, i)
        prev = returns.iloc[:i]
        past_market = market[market.index < date]
        ups, downs = int((window > 0).sum()), int((window < 0).sum())
        rows.append({
            "date": date,
            "actual": float(np.sign(returns.iloc[i])),
            "train_end": prev.index[-1],
            "majority": float(np.sign(ups - downs)),
            "sarimax": float(np.sign(sarimax_mean.get(date, np.nan))) if sarimax_mean is not None else np.nan,
            "hist_mean": float(np.sign(window.mean())),
            "momentum_1d": float(np.sign(prev.iloc[-1])),
            "reversal_1d": float(-np.sign(prev.iloc[-1])),
            "momentum_5d": float(np.sign(prev.iloc[-5:].sum())),
            "market_1d": float(np.sign(past_market.iloc[-1])) if len(past_market) else 0.0,
        })
    return pd.DataFrame(rows)


def direction_accuracy(actual: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Accuracy trên phiên giá có đổi và quy tắc có đoán; p-value nhị thức một phía so với 50%."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(pred) & (pred != 0) & (actual != 0)
    n = int(mask.sum())
    hits = int((pred[mask] == actual[mask]).sum())
    if n == 0:
        return {"n": 0, "hits": 0, "accuracy": float("nan"), "p_value": float("nan")}
    p = binomtest(hits, n, 0.5, alternative="greater").pvalue
    return {"n": n, "hits": hits, "accuracy": hits / n, "p_value": float(p)}


def score_directions(pred: pd.DataFrame, rules, baseline: Optional[str] = "majority") -> pd.DataFrame:
    """Metric gộp và tỷ lệ mã có accuracy > 50% cho từng quy tắc."""
    out = []
    for rule in list(rules) + ([baseline] if baseline else []):
        pooled = direction_accuracy(pred["actual"], pred[rule])
        per_symbol = pred.groupby("symbol").apply(
            lambda g: direction_accuracy(g["actual"], g[rule])["accuracy"], include_groups=False)
        out.append({"rule": rule, **pooled, "share_symbols_above_50": float((per_symbol > 0.5).mean())})
    return pd.DataFrame(out).set_index("rule")


def decide_direction(scores: pd.DataFrame, rules, baseline: Optional[str] = "majority") -> Dict:
    """Quy tắc chấp nhận đã khóa: Bonferroni, thắng baseline, ≥60% số mã."""
    threshold = 0.05 / len(rules)
    base_acc = float(scores.loc[baseline, "accuracy"]) if baseline else 0.5
    passed = []
    for rule in rules:
        s = scores.loc[rule]
        if s["p_value"] < threshold and s["accuracy"] > base_acc and s["share_symbols_above_50"] >= 0.60:
            passed.append((float(s["accuracy"]), rule))
    chosen = max(passed)[1] if passed else None
    return {"chosen": chosen, "p_threshold": threshold, "baseline_accuracy": base_acc,
            "passed": [r for _, r in sorted(passed, reverse=True)]}


# ---------- B. Trong phiên ----------
def intraday_day_predictions(close: pd.Series, step: int = INTRADAY_STEP) -> pd.DataFrame:
    """Dự báo return 1 phút kế tiếp trong một ngày, chỉ dùng nến tới thời điểm dự báo."""
    c = pd.to_numeric(close, errors="coerce").dropna().astype("float64").sort_index()
    r_all = np.log(c / c.shift(1))
    rows = []
    for k in range(MIN_INTRADAY_BARS, len(c), step):
        past = c.iloc[:k]
        past_r = r_all.iloc[1:k].to_numpy()
        try:
            fit = _fit_autoreg_returns(past, steps=1)
        except Exception:
            continue
        nonzero = past_r[past_r != 0]
        rows.append({
            "time": c.index[k],
            "info_time": past.index[-1],
            "actual": float(r_all.iloc[k]),
            "autoreg_mean": float(fit["returns"][0]),
            "autoreg_sigma": float(fit["sigma"]),
            "intraday_std": float(np.std(past_r, ddof=1)) if len(past_r) > 1 else np.nan,
            "reversal": float(-np.sign(nonzero[-1])) if len(nonzero) else 0.0,
        })
    return pd.DataFrame(rows)


def pm_day_prediction(close: pd.Series) -> Optional[Dict]:
    """Phiên chiều: AutoReg trên nến buổi sáng, dự báo nến đầu phiên chiều."""
    c = pd.to_numeric(close, errors="coerce").dropna().astype("float64").sort_index()
    t = c.index.time
    import datetime as dt
    am = c[t <= dt.time(11, 30)]
    pm = c[t >= dt.time(13, 0)]
    if len(am) < MIN_INTRADAY_BARS or pm.empty:
        return None
    try:
        fit = _fit_autoreg_returns(am, steps=1)
    except Exception:
        return None
    am_r = np.log(am / am.shift(1)).dropna().to_numpy()
    nonzero = am_r[am_r != 0]
    return {
        "time": pm.index[0],
        "info_time": am.index[-1],
        "actual": float(np.log(pm.iloc[0] / am.iloc[-1])),
        "autoreg_mean": float(fit["returns"][0]),
        "autoreg_sigma": float(fit["sigma"]),
        "intraday_std": float(np.std(am_r, ddof=1)),
        "reversal": float(-np.sign(nonzero[-1])) if len(nonzero) else 0.0,
    }


def score_intraday(pred: pd.DataFrame, alpha: float = ALPHA) -> Dict[str, float]:
    y = pred["actual"].to_numpy(dtype=float)
    mu = pred["autoreg_mean"].to_numpy(dtype=float)
    zero_rmse = float(np.sqrt(np.mean(y ** 2)))
    ar_rmse = float(np.sqrt(np.mean((y - mu) ** 2)))
    out = {"n": int(len(y)), "share_zero_moves": float(np.mean(y == 0)),
           "zero_rmse": zero_rmse, "autoreg_rmse": ar_rmse,
           "autoreg_rmse_skill": 1.0 - ar_rmse / zero_rmse if zero_rmse > 0 else float("nan")}
    for name, lo, hi in (
        ("autoreg", mu - Z90 * pred["autoreg_sigma"].to_numpy(), mu + Z90 * pred["autoreg_sigma"].to_numpy()),
        ("intraday_std", -Z90 * pred["intraday_std"].to_numpy(), Z90 * pred["intraday_std"].to_numpy()),
    ):
        out[f"{name}_coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        out[f"{name}_width"] = float(np.mean(hi - lo))
        out[f"{name}_interval_score"] = float(np.mean(interval_score(lo, hi, y, alpha)))
    return out


def reversal_hits_by_lag(close: pd.Series, lags=(0, 1, 2), min_bars: int = MIN_INTRADAY_BARS) -> Dict[int, List[int]]:
    """Kiểm tra bổ sung (sau khi xem kết quả): quy tắc đảo chiều khi thông tin trễ `lag` nến.
    lag = 0: dùng nến ngay trước nến cần đoán (như đánh giá chính). Trả về {lag: [đúng, tổng]}."""
    c = pd.to_numeric(close, errors="coerce").dropna().astype("float64").sort_index()
    sign = np.sign(np.log(c / c.shift(1)).iloc[1:])
    last_nonzero = sign.replace(0, np.nan).ffill()
    out = {}
    for lag in lags:
        pred = -last_nonzero.shift(1 + lag)
        mask = (sign != 0) & pred.notna()
        mask.iloc[: min_bars - 1] = False
        out[lag] = [int((pred[mask] == sign[mask]).sum()), int(mask.sum())]
    return out
