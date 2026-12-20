"""Compare a pre-trained time-series foundation model (Chronos-2) with our models.

Recent studies found that zero-shot foundation models (no training on our data)
are very strong for agricultural prices. This script checks that claim on
our rice data, using exactly the same 2025 test rows as the main backtest.

Setup (large download: PyTorch + about 500 MB of model weights):

    pip install "chronos-forecasting>=2.2" torch
    python -m agriforecast.train          # creates reports/backtest_predictions.csv
    python scripts/foundation_benchmark.py

Writes reports/foundation_model.md and adds rows to reports/foundation_predictions.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agriforecast import config  # noqa: E402
from agriforecast.evaluate import metrics_table  # noqa: E402


def contexts_for_month(monthly: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Price history up to each row's feature month, gaps filled forward.

    Chronos-2 needs regular monthly timestamps, so missing months are filled
    with the last known price (only past values are used).
    """
    parts = []
    for r in rows.itertuples(index=False):
        hist = monthly[(monthly["series_id"] == r.series_id)
                       & (monthly["month"] <= r.feature_month)]
        idx = pd.period_range(hist["month"].min(), r.feature_month, freq="M")
        s = hist.set_index("month")["price"].reindex(idx).ffill()
        parts.append(pd.DataFrame({
            "item_id": r.series_id,
            "timestamp": idx.to_timestamp(),
            "target": s.to_numpy(),
        }))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="amazon/chronos-2",
                        help="Hugging Face model id (e.g. amazon/chronos-2, autogluon/chronos-2-small)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from chronos import BaseChronosPipeline  # imported here: optional dependency

    monthly = pd.read_csv(config.DATA_PROCESSED / "monthly_prices.csv")
    monthly["month"] = pd.PeriodIndex(monthly["month"], freq="M")
    bt = pd.read_csv(config.REPORTS_DIR / "backtest_predictions.csv")
    for col in ("feature_month", "target_month"):
        bt[col] = pd.PeriodIndex(bt[col], freq="M")

    test = bt[(bt["target_month"] >= pd.Period(config.TEST_START, "M")) & (bt["model"] == "naive")]
    pipeline = BaseChronosPipeline.from_pretrained(args.model, device_map=args.device)

    preds = []
    for m, rows in test.groupby("target_month"):
        ctx = contexts_for_month(monthly, rows)
        out = pipeline.predict_df(
            ctx, prediction_length=1, quantile_levels=[0.1, 0.5, 0.9], freq="MS",
        )
        med = out.set_index("item_id")["0.5"]
        preds.append(rows.assign(model=f"foundation:{args.model}",
                                 prediction=rows["series_id"].map(med).to_numpy()))
        print(f"{m}: {len(rows)} series")
    fm = pd.concat(preds, ignore_index=True)
    fm.to_csv(config.REPORTS_DIR / "foundation_predictions.csv", index=False)

    compare = pd.concat([bt[bt["target_month"] >= pd.Period(config.TEST_START, "M")], fm])
    table = metrics_table(compare, "test")
    cols = ["model", "MAE", "RMSE", "MAPE_%", "MAE_vs_naive", "direction_hit_rate",
            "MAE_on_big_moves"]
    md = ["# Foundation model vs trained models (2025 test period)", "",
          f"Zero-shot model: `{args.model}` (no training on this data).", "",
          "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in table[cols].round(3).itertuples(index=False):
        md.append("| " + " | ".join(str(v) for v in r) + " |")
    (config.REPORTS_DIR / "foundation_model.md").write_text("\n".join(md) + "\n")
    print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
