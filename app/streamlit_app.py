"""Karnataka rice price forecast: Streamlit app.

Run from the project root:
    streamlit run app/streamlit_app.py

The app only reads files produced by `python -m agriforecast.train`
(no model training happens here), so it starts instantly.
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MONTHLY = ROOT / "data" / "processed" / "monthly_prices.csv"
FORECASTS = ROOT / "models" / "forecasts.csv"
CARD = ROOT / "models" / "model_card.json"
METRICS = ROOT / "reports" / "metrics.csv"
FIGURES = ROOT / "reports" / "figures"

st.set_page_config(page_title="Karnataka Rice Price Forecast", page_icon="🌾", layout="wide")


@st.cache_data
def load():
    monthly = pd.read_csv(MONTHLY)
    monthly["date"] = pd.to_datetime(monthly["month"])
    forecasts = pd.read_csv(FORECASTS)
    card = json.loads(CARD.read_text())
    metrics = pd.read_csv(METRICS)
    return monthly, forecasts, card, metrics


def rupees(x: float) -> str:
    return f"₹{x:,.0f}"


def signal(row: pd.Series) -> tuple[str, str]:
    """Plain-language reading of the forecast range."""
    if row["lower"] > row["last_price"]:
        return "📈 Likely to rise", "The whole 80% range is above the latest price."
    if row["upper"] < row["last_price"]:
        return "📉 Likely to fall", "The whole 80% range is below the latest price."
    return "➖ No clear direction", "The latest price is inside the normal range for next month."


if not (MONTHLY.exists() and FORECASTS.exists() and CARD.exists()):
    st.error("Model outputs not found. Run `python -m agriforecast.train` from the project root first.")
    st.stop()

monthly, forecasts, card, metrics = load()
fmonth = pd.Period(card["forecast_month"], "M").strftime("%B %Y")

st.title("🌾 Karnataka Rice Price Forecast")
st.caption(
    f"Next-month average modal price (₹/quintal) for each APMC market and rice variety. "
    f"Data up to {pd.Period(card['data_last_month'], 'M').strftime('%B %Y')} · "
    f"forecast for **{fmonth}** · model: `{card['selected_model']}`"
)

tab_fc, tab_perf, tab_about = st.tabs(["📍 Forecast", "📊 How accurate is it?", "ℹ️ About"])

# --------------------------------------------------------------------------- forecast tab
with tab_fc:
    with st.sidebar:
        st.header("Choose a market")
        only_active = st.toggle("Only markets with a forecast", value=True,
                                help="Forecasts are made only for markets that reported a price "
                                     "in the last 3 months.")
        pool = monthly[monthly["series_id"].isin(forecasts["series_id"])] if only_active else monthly

        # Start on the market + variety with the longest price history
        busiest = pool.groupby("series_id").size().idxmax()
        d0, m0, v0 = busiest.split(" | ")

        def pick(label, options, preferred):
            options = sorted(options)
            idx = options.index(preferred) if preferred in options else 0
            return st.selectbox(label, options, index=idx)

        district = pick("District", pool["district"].unique(), d0)
        market = pick("Market (APMC)", pool[pool["district"] == district]["market"].unique(), m0)
        variety = pick(
            "Variety",
            pool[(pool["district"] == district) & (pool["market"] == market)]["variety"].unique(),
            v0,
        )

    sid = f"{district} | {market} | {variety}"
    hist = monthly[monthly["series_id"] == sid].sort_values("date")
    fc = forecasts[forecasts["series_id"] == sid]

    st.subheader(f"Rice · {variety} · {market} ({district})")

    if fc.empty:
        last = hist.iloc[-1]
        st.info(f"No forecast: the last reported price was {rupees(last['price'])} in "
                f"{last['date']:%B %Y}, which is too old to forecast from.")
    else:
        row = fc.iloc[0]
        label, why = signal(row)
        c1, c2, c3 = st.columns(3)
        c1.metric("Latest monthly price", rupees(row["last_price"]))
        c2.metric(f"Forecast for {fmonth}", rupees(row["forecast"]), f"{row['change_pct']:+.1f}%")
        c3.metric("80% likely range", f"{row['lower']:,.0f}–{row['upper']:,.0f}")
        st.markdown(f"**{label}**: {why} *Forecasts are estimates, not guarantees.*")

    # History + forecast chart
    chart_hist = hist[["date", "price"]].assign(kind="Actual")
    layers = [
        alt.Chart(chart_hist).mark_line(point=alt.OverlayMarkDef(size=20), color="#1d3557").encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%b %Y")),
            y=alt.Y("price:Q", title="₹ per quintal", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("date:T", format="%b %Y"), alt.Tooltip("price:Q", format=",.0f")],
        )
    ]
    if not fc.empty:
        fdate = pd.Period(card["forecast_month"], "M").to_timestamp()
        fpt = pd.DataFrame({"date": [fdate], "price": [row["forecast"]],
                            "lower": [row["lower"]], "upper": [row["upper"]]})
        link = pd.DataFrame({"date": [hist["date"].iloc[-1], fdate],
                             "price": [hist["price"].iloc[-1], row["forecast"]]})
        layers += [
            alt.Chart(link).mark_line(strokeDash=[4, 4], color="#2a9d8f").encode(x="date:T", y="price:Q"),
            alt.Chart(fpt).mark_rule(color="#2a9d8f", strokeWidth=6, opacity=0.35).encode(
                x="date:T", y="lower:Q", y2="upper:Q"),
            alt.Chart(fpt).mark_point(color="#2a9d8f", size=120, filled=True).encode(
                x="date:T", y="price:Q",
                tooltip=[alt.Tooltip("price:Q", title="forecast", format=",.0f"),
                         alt.Tooltip("lower:Q", format=",.0f"), alt.Tooltip("upper:Q", format=",.0f")]),
        ]
    st.altair_chart(alt.layer(*layers).properties(height=340), width="stretch")

    st.markdown(f"#### Where is **{variety}** expected to fetch the best price in {fmonth}?")
    same = forecasts[forecasts["variety"] == variety].sort_values("forecast", ascending=False)
    if len(same) <= 1:
        st.caption("No other market currently reports this variety.")
    else:
        show = same[["market", "district", "last_price", "forecast", "lower", "upper", "change_pct"]].rename(
            columns={"market": "Market", "district": "District", "last_price": "Latest ₹",
                     "forecast": "Forecast ₹", "lower": "Low ₹", "upper": "High ₹",
                     "change_pct": "Change %"})
        st.dataframe(
            show.style.format({"Latest ₹": "{:,.0f}", "Forecast ₹": "{:,.0f}", "Low ₹": "{:,.0f}",
                               "High ₹": "{:,.0f}", "Change %": "{:+.1f}"}),
            hide_index=True, width="stretch",
        )
        st.caption("Transport and handling costs are not included. Compare against your cost of "
                   "reaching each market before deciding.")

# ---------------------------------------------------------------------- performance tab
with tab_perf:
    test = metrics[metrics["period"] == "test"].sort_values("MAE")
    naive = test[test["model"] == "naive"].iloc[0]
    sel = test[test["model"] == card["selected_model"]].iloc[0]
    cov = card["test_interval"]

    st.markdown(
        f"""
All numbers come from a **rolling backtest on 2025**, a year the models never saw during
model selection. Every month, each model is retrained on earlier months only and forecasts
the next month, exactly as it would be used in practice.

- Typical error of the selected model: **{rupees(sel['MAE'])}/quintal** ({sel['MAPE_%']:.1f}% of the price).
- Simply assuming *"same price as last month"* gives {rupees(naive['MAE'])} ({naive['MAPE_%']:.1f}%).
  Rice prices are anchored by the government's Minimum Support Price, so this baseline is hard to beat.
- Where the models clearly help is **big moves** (months where the price changed more than 10%):
  error {rupees(sel['MAE_on_big_moves'])} vs {rupees(naive['MAE_on_big_moves'])} for the baseline,
  and the direction of large moves is right {sel['direction_hit_rate']:.0%} of the time.
- The **80% range** contained the actual price in **{cov['coverage']:.0%}** of 2025 forecasts.
"""
    )
    st.dataframe(
        test[["model", "MAE", "RMSE", "MAPE_%", "MAE_vs_naive", "direction_hit_rate",
              "MAE_on_big_moves"]].style.format(precision=2),
        hide_index=True, width="stretch",
    )
    c1, c2 = st.columns(2)
    for col, name, cap in [
        (c1, "model_comparison.png", "Average error relative to the naive baseline"),
        (c2, "big_moves.png", "Error in months with large price moves"),
        (c1, "example_forecasts.png", "Backtest forecasts for four busy markets"),
        (c2, "shap_importance.png", "What the model relies on (SHAP values)"),
    ]:
        path = FIGURES / name
        if path.exists():
            col.image(str(path), caption=cap, width="stretch")

# ---------------------------------------------------------------------------- about tab
with tab_about:
    d = card["data"]
    st.markdown(
        f"""
**Data.** Daily rice prices from Karnataka APMC markets (Agmarknet): {d['rows']:,} records,
{d['markets']} markets in {d['districts']} districts, {d['varieties']} varieties,
{d['start']} to {d['end']}. Prices are averaged to one value per market, variety and month.

**Cleaning.** District names are mapped to official names (e.g. *Shimoga → Shivamogga*) so no
district is lost. Impossible rows and obvious typos (e.g. ₹61,899/quintal for coarse rice) are removed.

**Model.** One global model learns from all markets at once. It uses only information available
before the forecast month: recent prices and trends, how volatile the market has been, seasonality,
and price movements across the district and the state.
Weather features used: **{'yes' if card['weather_used'] else 'no'}**.

**Not financial advice.** Forecasts can be wrong, especially after sudden supply or policy changes.
"""
    )
