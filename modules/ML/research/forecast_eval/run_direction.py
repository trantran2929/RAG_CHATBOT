# -*- coding: utf-8 -*-
"""Chạy đánh giá đoán hướng phiên kế tiếp và dự báo trong phiên.

    python -m modules.ML.research.forecast_eval.run_direction --end 2026-12-18 --output-dir models/direction_eval
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from modules.api import vci_client
from modules.ML.research.forecast_eval import direction as dr
from modules.ML.research.forecast_eval import evaluate as ev

INTRADAY_BARS = 60000


def _intraday_one(args):
    symbol, end, days = args
    bars = vci_client.intraday(symbol, INTRADAY_BARS)
    bars = bars[bars.index.normalize() <= pd.Timestamp(end)]
    day_list = sorted(set(bars.index.normalize()))[-days:]
    steps, pms = [], []
    for day in day_list:
        close = bars.loc[bars.index.normalize() == day, "close"]
        p = dr.intraday_day_predictions(close)
        if not p.empty:
            p.insert(0, "symbol", symbol)
            steps.append(p)
        pm = dr.pm_day_prediction(close)
        if pm:
            pms.append({"symbol": symbol, **pm})
    return symbol, (pd.concat(steps, ignore_index=True) if steps else pd.DataFrame()), pd.DataFrame(pms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", required=True)
    parser.add_argument("--forecast-eval-dir", default="models/forecast_eval")
    parser.add_argument("--history-days", type=int, default=800)
    parser.add_argument("--intraday-days", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="models/direction_eval")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.forecast_eval_dir, "report.json"), encoding="utf-8") as f:
        symbols = json.load(f)["symbols"]
    sar = pd.read_csv(os.path.join(args.forecast_eval_dir, "predictions.csv"), parse_dates=["date"])
    start = (pd.Timestamp(args.end) - pd.Timedelta(days=args.history_days)).strftime("%Y-%m-%d")

    # A. Hướng phiên kế tiếp
    market = ev.log_returns(vci_client.history("VNINDEX", start, args.end)["close"])
    daily = []
    for s in symbols:
        r = ev.log_returns(vci_client.history(s, start, args.end)["close"])
        sm = sar[sar["symbol"] == s].set_index("date")["mean_sarimax"]
        p = dr.daily_direction_predictions(r, market, sarimax_mean=sm)
        p.insert(0, "symbol", s)
        daily.append(p)
    daily = pd.concat(daily, ignore_index=True)
    daily.to_csv(os.path.join(args.output_dir, "daily_directions.csv"), index=False)
    daily_scores = dr.score_directions(daily, dr.DAILY_RULES)
    daily_decision = dr.decide_direction(daily_scores, dr.DAILY_RULES)
    daily_scores.to_csv(os.path.join(args.output_dir, "daily_scores.csv"))

    # B. Trong phiên
    steps, pms = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for s, st, pm in pool.map(_intraday_one, [(s, args.end, args.intraday_days) for s in symbols]):
            print(f"[intraday] {s}: {len(st)} điểm, {len(pm)} ngày PM")
            steps.append(st)
            pms.append(pm)
    report = {"end": args.end, "symbols": symbols,
              "daily": {"scores": daily_scores.reset_index().to_dict("records"), "decision": daily_decision}}
    for name, frames in (("intraday", steps), ("pm", pms)):
        pred = pd.concat(frames, ignore_index=True)
        pred.to_csv(os.path.join(args.output_dir, f"{name}_predictions.csv"), index=False)
        pred["actual_sign"] = pred["actual"].apply(lambda x: (x > 0) - (x < 0))
        pred["autoreg"] = pred["autoreg_mean"].apply(lambda x: (x > 0) - (x < 0))
        scores = dr.score_directions(pred.assign(actual=pred["actual_sign"]), dr.INTRADAY_RULES, baseline=None)
        report[name] = {
            "continuous": dr.score_intraday(pred),
            "direction_scores": scores.reset_index().to_dict("records"),
            "direction_decision": dr.decide_direction(scores, dr.INTRADAY_RULES, baseline=None),
            "days": int(pred["time"].astype(str).str[:10].nunique()),
        }
    with open(os.path.join(args.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps(report, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
