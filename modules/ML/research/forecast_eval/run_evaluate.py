# -*- coding: utf-8 -*-
"""Chạy so sánh walk-forward trên rổ VN30.

    python -m modules.ML.research.forecast_eval.run_evaluate --output-dir models/forecast_eval
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from modules.api import vci_client
from modules.ML.research.forecast_eval import evaluate as ev


def _one(args):
    symbol, start, end = args
    close = vci_client.history(symbol, start, end)["close"]
    returns = ev.log_returns(close)
    if len(returns) < ev.TEST_SESSIONS + ev.MIN_TRAIN:
        return symbol, None, f"chỉ có {len(returns)} phiên"
    pred = ev.walk_forward(returns)
    pred.insert(0, "symbol", symbol)
    return symbol, pred, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", default="VN30")
    parser.add_argument("--end", required=True, help="ngày cuối dữ liệu YYYY-MM-DD (khóa để tái lập)")
    parser.add_argument("--history-days", type=int, default=800)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="models/forecast_eval")
    args = parser.parse_args()

    end = pd.Timestamp(args.end)
    start = (end - pd.Timedelta(days=args.history_days)).strftime("%Y-%m-%d")
    symbols = vci_client.symbols_by_group(args.universe)
    os.makedirs(args.output_dir, exist_ok=True)

    preds, skipped = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for symbol, pred, err in pool.map(_one, [(s, start, args.end) for s in symbols]):
            if err:
                skipped[symbol] = err
                print(f"[skip] {symbol}: {err}")
            else:
                preds.append(pred)
                print(f"[ok] {symbol}: {len(pred)} phiên test")

    all_pred = pd.concat(preds, ignore_index=True)
    all_pred.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)
    per_symbol = pd.DataFrame(
        [{"symbol": s, **ev.score_predictions(g)} for s, g in all_pred.groupby("symbol")])
    per_symbol.to_csv(os.path.join(args.output_dir, "per_symbol.csv"), index=False)
    pooled = ev.score_predictions(all_pred)
    decision = ev.decide(per_symbol, pooled)
    report = {
        "universe": args.universe,
        "end": args.end,
        "symbols": sorted(per_symbol["symbol"]),
        "skipped": skipped,
        "spec": {
            "alpha": ev.ALPHA, "lookback_days": ev.LOOKBACK_DAYS, "test_sessions": ev.TEST_SESSIONS,
            "refit_every": ev.REFIT_EVERY, "std_window": ev.STD_WINDOW, "ewma_lambda": ev.EWMA_LAMBDA,
        },
        "pooled": pooled,
        "decision": decision,
    }
    with open(os.path.join(args.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(json.dumps({"pooled": pooled, "decision": decision}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
