"""End-to-end pipeline: clean data -> features -> backtest -> pick model -> forecast.

Run from the project root:

    python -m agriforecast.train

Outputs (all small, committed so the app works without retraining):
    data/processed/monthly_prices.csv   cleaned monthly prices per series
    reports/metrics.csv / metrics.md    backtest metrics for every model
    reports/backtest_predictions.csv    every out-of-sample prediction
    reports/figures/*.png               charts used in the README
    models/forecasts.csv                next-month forecast with 80% range
    models/model_card.json              what was trained, on what, how well
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .data import clean, load_raw, summary, to_monthly  # noqa: E402
from .evaluate import (  # noqa: E402
    ACTIVE_MAX_GAP,
    add_rolling_intervals,
    conformal_quantile,
    interval_coverage,
    metrics_table,
    rolling_backtest,
    usable,
)
from .features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    PRICE_FEATURES,
    build_features,
    feature_columns,
    monthly_weather,
)
from .models import lightgbm_shap, make_models  # noqa: E402

COVERAGE = 0.8


def _period_label(month: pd.Period) -> str:
    return "test" if month >= pd.Period(config.TEST_START, "M") else "validation"


def run(weather_path=None, quick: bool = False) -> dict:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # 1. Data -----------------------------------------------------------------
    daily = clean(load_raw())
    monthly = to_monthly(daily)
    monthly.assign(month=monthly["month"].astype(str)).to_csv(
        config.DATA_PROCESSED / "monthly_prices.csv", index=False
    )
    print(f"[data] {summary(daily)}")

    weather = None
    weather_path = weather_path or (config.WEATHER_FILE if config.WEATHER_FILE.exists() else None)
    if weather_path:
        weather = monthly_weather(pd.read_csv(weather_path))
        print(f"[data] weather loaded from {weather_path}: {len(weather)} district-months")

    # 2. Features -----------------------------------------------------------------
    table = build_features(monthly, weather)
    features = feature_columns(table)
    categories = {c: sorted(table[c].unique()) for c in CATEGORICAL_FEATURES}
    print(f"[features] {len(usable(table))} usable rows, {len(features)} features")

    # 3. Backtest every model --------------------------------------------------------
    models = make_models(features, categories)
    if quick:  # used by tests: skip the slow ones
        models = {k: models[k] for k in ("naive", "seasonal_naive", "ridge", "lightgbm_l1")}
    preds = []
    for name, model in models.items():
        print(f"[backtest] {name} ...")
        preds.append(rolling_backtest(model, table, start=config.VALIDATION_START))
    preds = pd.concat(preds, ignore_index=True)
    preds["period"] = preds["target_month"].map(_period_label)

    table_metrics = pd.concat(
        [metrics_table(preds[preds["period"] == p], p) for p in ("validation", "test")],
        ignore_index=True,
    )

    # 4. Pick the model with the lowest validation MAE (test year stays untouched)
    val = table_metrics[table_metrics["period"] == "validation"]
    selected = val.sort_values("MAE").iloc[0]["model"]
    print(f"[select] best on validation: {selected}")

    best_preds = add_rolling_intervals(preds[preds["model"] == selected], COVERAGE)
    test_cov = interval_coverage(best_preds[best_preds["period"] == "test"])

    # Optional ablation: does weather help? (only if weather was used)
    ablation = None
    if weather is not None and not quick:
        price_only = [c for c in PRICE_FEATURES if c in table.columns]
        abl_model = make_models(price_only, categories)[selected]
        abl_model.name = f"{selected} (price only)"
        abl = rolling_backtest(abl_model, table, start=config.TEST_START)
        ablation = pd.concat(
            [metrics_table(abl, "test"),
             table_metrics[(table_metrics["period"] == "test") & (table_metrics["model"] == selected)]
             .assign(model=f"{selected} (price + weather)")],
            ignore_index=True,
        )

    # 5. Save reports ------------------------------------------------------------------
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table_metrics.round(4).to_csv(config.REPORTS_DIR / "metrics.csv", index=False)
    _write_metrics_md(table_metrics, selected, test_cov, ablation)
    out_preds = preds.merge(
        best_preds[["series_id", "target_month", "model", "lower", "upper"]],
        on=["series_id", "target_month", "model"], how="left",
    )
    out_preds.assign(
        feature_month=out_preds["feature_month"].astype(str),
        target_month=out_preds["target_month"].astype(str),
    ).round(2).to_csv(config.REPORTS_DIR / "backtest_predictions.csv", index=False)

    # 6. Final model on all data -> next-month forecast ----------------------------------
    final_model = make_models(features, categories)[selected]
    final_model.fit(usable(table))
    last_month = monthly["month"].max()
    live = build_features(monthly, weather, extend_to=last_month)
    live = live[(live["feature_month"] == last_month) & (live["months_since_obs"] <= ACTIVE_MAX_GAP)]
    q = conformal_quantile(best_preds["log_abs_err"].to_numpy(), COVERAGE)
    forecast = live[["series_id", "district", "market", "variety", "last_price",
                     "months_since_obs"]].copy()
    forecast["forecast_month"] = str(last_month + 1)
    forecast["forecast"] = final_model.predict_price(live)
    forecast["lower"] = forecast["forecast"] * np.exp(-q)
    forecast["upper"] = forecast["forecast"] * np.exp(q)
    forecast["change_pct"] = 100 * (forecast["forecast"] / forecast["last_price"] - 1)
    forecast = forecast.sort_values(["variety", "forecast"], ascending=[True, False])
    forecast.round(2).to_csv(config.MODELS_DIR / "forecasts.csv", index=False)

    # 7. Explainability: SHAP values of a LightGBM model on the test period --------------
    shap = None
    if "lightgbm_l1" in models:
        explainer = make_models(features, categories)["lightgbm_l1"]
        data = usable(table)
        explainer.fit(data[data["target_month"] < pd.Period(config.TEST_START, "M")])
        test_rows = data[data["target_month"] >= pd.Period(config.TEST_START, "M")]
        shap = lightgbm_shap(explainer, test_rows)

    _make_figures(table_metrics, best_preds, monthly, shap, selected)

    card = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": summary(daily),
        "data_last_month": str(last_month),
        "forecast_month": str(last_month + 1),
        "target": "average modal price next month (Rs/quintal) per district | market | variety",
        "selected_model": selected,
        "selection_rule": "lowest MAE on the 2024 validation backtest",
        "features": features + CATEGORICAL_FEATURES,
        "weather_used": weather is not None,
        "arrivals_used": "arrivals_m" in features,
        "interval_coverage_target": COVERAGE,
        "interval_log_halfwidth": q,
        "test_interval": test_cov,
        "metrics": table_metrics.round(4).to_dict(orient="records"),
        "shap_lightgbm_l1": None if shap is None else shap.round(5).to_dict(),
    }
    with open(config.MODELS_DIR / "model_card.json", "w") as f:
        json.dump(card, f, indent=2)

    print(table_metrics.round(3).to_string(index=False))
    print(f"[done] selected={selected}, test interval coverage={test_cov}")
    return card


def _write_metrics_md(tm: pd.DataFrame, selected: str, cov: dict, ablation) -> None:
    cols = ["model", "MAE", "RMSE", "MAPE_%", "MAE_vs_naive", "direction_hit_rate",
            "MAE_on_big_moves"]
    lines = [
        "# Backtest results",
        "",
        "Rolling-origin backtest: for every month, each model is retrained on all",
        "earlier months only and forecasts the next month's average modal price.",
        "",
        f"Selected model (lowest validation MAE): **{selected}**",
        "",
        "- `MAE_vs_naive` < 1 means better than \"same price as last month\".",
        "- `direction_hit_rate`: share of months with a >5% move where the model "
        "got the direction (up/down) right.",
        "- `MAE_on_big_moves`: error in months where the price moved more than 10%.",
        "",
    ]
    for period in ("validation", "test"):
        part = tm[tm["period"] == period][cols].round(3)
        lines += [f"## {period.title()} ({'2024' if period == 'validation' else '2025'})", "",
                  _md_table(part), ""]
    lines += [
        f"## {int(COVERAGE * 100)}% prediction range ({selected}, test period)",
        "",
        f"- Actual price inside the range: **{cov['coverage']:.1%}** of {cov['n']} forecasts",
        f"- Average width: {cov['mean_relative_width']:.1%} of the forecast",
        "",
    ]
    if ablation is not None:
        lines += ["## Does weather help? (test period)", "",
                  _md_table(ablation[cols].round(3)), ""]
    (config.REPORTS_DIR / "metrics.md").write_text("\n".join(lines))


def _md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _make_figures(tm, best_preds, monthly, shap, selected) -> None:
    fig_dir = config.FIGURES_DIR

    # Model comparison
    test = tm[tm["period"] == "test"].sort_values("MAE_vs_naive")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#2a9d8f" if m == selected else ("#9aa5b1" if "naive" in m else "#457b9d")
              for m in test["model"]]
    ax.barh(test["model"], test["MAE_vs_naive"], color=colors)
    ax.axvline(1.0, color="#e63946", ls="--", lw=1)
    ax.set_xlabel("Error relative to 'same as last month' (lower is better)")
    ax.set_title("2025 test period: average error vs naive baseline")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # Big-move error
    fig, ax = plt.subplots(figsize=(7, 4))
    test_b = test.sort_values("MAE_on_big_moves")
    ax.barh(test_b["model"], test_b["MAE_on_big_moves"],
            color=["#2a9d8f" if m == selected else "#457b9d" for m in test_b["model"]])
    ax.set_xlabel("MAE (Rs/quintal) in months where price moved >10%")
    ax.set_title("2025 test period: error on big price moves")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(fig_dir / "big_moves.png", dpi=150)
    plt.close(fig)

    # Example series: the four with the most backtest points
    top = best_preds["series_id"].value_counts().head(4).index
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=False)
    for ax, sid in zip(axes.ravel(), top):
        hist = monthly[monthly["series_id"] == sid]
        bp = best_preds[best_preds["series_id"] == sid].sort_values("target_month")
        hx = hist["month"].dt.to_timestamp()
        ax.plot(hx, hist["price"], color="#1d3557", lw=1.5, label="actual")
        bx = bp["target_month"].dt.to_timestamp()
        ax.plot(bx, bp["prediction"], "o--", color="#2a9d8f", ms=3, label="forecast")
        ax.fill_between(bx, bp["lower"], bp["upper"], color="#2a9d8f", alpha=0.15,
                        label=f"{int(COVERAGE * 100)}% range")
        ax.set_title(sid, fontsize=9)
        ax.tick_params(labelsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"One-month-ahead forecasts from the rolling backtest ({selected})")
    fig.tight_layout()
    fig.savefig(fig_dir / "example_forecasts.png", dpi=150)
    plt.close(fig)

    if shap is not None:
        top_shap = shap.head(12)[::-1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(top_shap.index, top_shap.values, color="#457b9d")
        ax.set_xlabel("Mean |SHAP value| (impact on predicted log change)")
        ax.set_title("What drives the forecast (LightGBM, 2025 test rows)")
        fig.tight_layout()
        fig.savefig(fig_dir / "shap_importance.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate rice price forecasters.")
    parser.add_argument("--weather", help="Path to daily weather CSV (default: data/external/weather_daily.csv if present)")
    parser.add_argument("--quick", action="store_true", help="Only fast models (for testing)")
    args = parser.parse_args()
    run(weather_path=args.weather, quick=args.quick)


if __name__ == "__main__":
    main()
