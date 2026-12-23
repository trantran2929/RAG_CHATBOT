# -*- coding: utf-8 -*-
"""Đoán hướng phiên kế tiếp từ khối ngoại (CafeF) và giá cuối phiên (nến phút).

Đặc tả: docs/ml/new-info-direction-eval.md.
"""
from __future__ import annotations

import datetime as dt
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import requests

CAFEF_FOREIGN_URL = "https://cafef.vn/du-lieu/Ajax/PageNew/DataHistory/GDKhoiNgoai.ashx"
NEW_INFO_RULES = ("foreign_1d", "foreign_5d", "close_vs_vwap", "last30", "atc_reversal")
MAJORITY_WINDOW = 250


def fetch_foreign_flow(symbol: str, page_size: int = 30, max_pages: int = 20, pause: float = 0.3) -> pd.Series:
    """Giá trị mua ròng khối ngoại theo ngày (VNĐ), index là ngày giao dịch."""
    rows: List[Dict] = []
    for page in range(1, max_pages + 1):
        resp = requests.get(
            CAFEF_FOREIGN_URL,
            params={"Symbol": symbol, "StartDate": "", "EndDate": "", "PageIndex": page, "PageSize": page_size},
            headers={"User-Agent": "Mozilla/5.0 (research script)"},
            timeout=20,
        )
        resp.raise_for_status()
        data = (resp.json().get("Data") or {}).get("Data") or []
        rows.extend(data)
        if len(data) < page_size:
            break
        time.sleep(pause)
    if not rows:
        return pd.Series(dtype=float)
    frame = pd.DataFrame(rows)
    idx = pd.to_datetime(frame["Ngay"], format="%d/%m/%Y")
    out = pd.Series(pd.to_numeric(frame["GTDGRong"], errors="coerce").to_numpy(), index=idx, name="foreign_net")
    return out[~out.index.duplicated()].sort_index()


def eod_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng cuối phiên mỗi ngày từ nến 1 phút: close_vs_vwap, last30, atc_move."""
    rows = []
    for day, g in bars.groupby(bars.index.normalize()):
        g = g.sort_index()
        t = g.index.time
        cont = g[t < dt.time(14, 30)]
        if cont.empty or g["volume"].sum() <= 0:
            continue
        close = float(g["close"].iloc[-1])
        typical = (g["high"] + g["low"] + g["close"]) / 3.0
        vwap = float((typical * g["volume"]).sum() / g["volume"].sum())
        before_1400 = cont[cont.index.time <= dt.time(14, 0)]
        last_cont = float(cont["close"].iloc[-1])
        has_atc = bool((t >= dt.time(14, 45)).any())
        rows.append({
            "date": day,
            "close_vs_vwap": float(np.sign(close - vwap)),
            "last30": float(np.sign(np.log(last_cont / before_1400["close"].iloc[-1]))) if len(before_1400) else np.nan,
            "atc_move": float(np.sign(np.log(close / last_cont))) if has_atc else np.nan,
        })
    return pd.DataFrame(rows).set_index("date")


def new_info_predictions(daily_close: pd.Series, foreign: pd.Series, eod: pd.DataFrame) -> pd.DataFrame:
    """Một dòng mỗi phiên t; mọi quy tắc chỉ dùng thông tin của phiên t-1 trở về trước."""
    close = daily_close.copy()
    close.index = pd.DatetimeIndex(close.index).normalize()
    r = np.log(close / close.shift(1)).dropna()
    foreign = foreign.reindex(r.index)
    eod = eod.reindex(r.index)
    rows = []
    for i in range(1, len(r)):
        date, prev = r.index[i], r.index[i - 1]
        past = r.iloc[max(0, i - MAJORITY_WINDOW):i]
        f_prev = foreign.loc[prev]
        f5 = foreign.iloc[max(0, i - 5):i]
        rows.append({
            "date": date,
            "info_date": prev,
            "actual": float(np.sign(r.iloc[i])),
            "majority": float(np.sign((past > 0).sum() - (past < 0).sum())),
            "foreign_1d": float(np.sign(f_prev)) if pd.notna(f_prev) else np.nan,
            "foreign_5d": float(np.sign(f5.sum())) if len(f5) == 5 and f5.notna().all() else np.nan,
            "close_vs_vwap": eod.loc[prev, "close_vs_vwap"],
            "last30": eod.loc[prev, "last30"],
            "atc_reversal": -eod.loc[prev, "atc_move"],
        })
    out = pd.DataFrame(rows)
    # Chỉ giữ phiên có đủ cả hai nguồn để so sánh công bằng.
    return out.dropna(subset=list(NEW_INFO_RULES)).reset_index(drop=True)
