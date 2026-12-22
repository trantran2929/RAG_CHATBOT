# -*- coding: utf-8 -*-
"""python -m modules.ML.research.forecast_eval.run_new_info --end 2026-12-18 --output-dir models/new_info_eval"""
import argparse
import json
import os

import pandas as pd

from modules.api import vci_client
from modules.ML.research.forecast_eval import direction as dr
from modules.ML.research.forecast_eval import new_info as ni


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--end", required=True)
    parser.add_argument("--forecast-eval-dir", default="models/forecast_eval")
    parser.add_argument("--output-dir", default="models/new_info_eval")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.forecast_eval_dir, "report.json"), encoding="utf-8") as f:
        symbols = json.load(f)["symbols"]
    end = pd.Timestamp(args.end)
    start = (end - pd.Timedelta(days=800)).strftime("%Y-%m-%d")

    preds = []
    for s in symbols:
        close = vci_client.history(s, start, args.end)["close"]
        foreign = ni.fetch_foreign_flow(s)
        foreign = foreign[foreign.index <= end]
        bars = vci_client.intraday(s, 60000)
        bars = bars[bars.index.normalize() <= end]
        p = ni.new_info_predictions(close, foreign, ni.eod_features(bars))
        p.insert(0, "symbol", s)
        print(f"[ok] {s}: {len(p)} phiên ({p['date'].min().date()} → {p['date'].max().date()})")
        preds.append(p)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_csv(os.path.join(args.output_dir, "predictions.csv"), index=False)
    scores = dr.score_directions(pred, ni.NEW_INFO_RULES)
    decision = dr.decide_direction(scores, ni.NEW_INFO_RULES)
    scores.to_csv(os.path.join(args.output_dir, "scores.csv"))
    report = {"end": args.end, "symbols": symbols, "n_rows": int(len(pred)),
              "scores": scores.reset_index().to_dict("records"), "decision": decision}
    with open(os.path.join(args.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    print(scores.round(4).to_string())
    print(decision)


if __name__ == "__main__":
    main()
