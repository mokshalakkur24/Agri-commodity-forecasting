# 🌾 Agri Commodity Forecasting: Karnataka Rice Prices

Forecasts **next month's average rice price** (₹/quintal) for each APMC market and rice variety in Karnataka, with an **80% likely range**, honest backtested accuracy and a Streamlit app.

**🔗 Live demo:** https://karnataka-rice-forecast.streamlit.app

> **Version 2.** This is a rebuild of our original college team project (Moksha L S, Kavya Arunkumar, Kusuma L A). The first version reported R² = 1.000, but that number came from data leakage (explained [below](#why-the-original-100-accuracy-was-wrong)). Version 2 fixes the evaluation, makes the model a real forecaster, and adds the methods recommended in recent research.

![Backtest forecasts](reports/figures/example_forecasts.png)

---

## Results (2025 test year, never used for model selection)

Every month, each model is **retrained on earlier months only** and forecasts the next month (a rolling-origin backtest). The model was chosen on 2024 data. 2025 was held out until the end.

| Model | Avg error (₹/q) | Avg error (%) | RMSE (₹/q) | Error on big moves (₹/q) | Direction right on >5% moves |
|---|---|---|---|---|---|
| "Same as last month" (naive) | 400 | 10.7% | 718 | 921 | n/a |
| "Same month last year" | 703 | 17.2% | 1,259 | 970 | 30% |
| **Ensemble (selected)** | **402** | **10.8%** | **661** | **790** | **59%** |
| LightGBM (L1 loss) | 389 | 10.6% | 641 | 817 | 59% |

What this means:

- **Rice is hard to beat with a "same as last month" forecast.** Paddy prices are anchored by the government's Minimum Support Price, so they usually move slowly. On *average* error, the best models only tie with this baseline.
- **The models earn their keep on big moves.** In months where the price moved by more than 10%, the ensemble's error is **14% lower** (₹790 vs ₹921), RMSE is **8% lower**, and it gets the direction of large moves right **59%** of the time.
- **The 80% range is well calibrated.** The actual 2025 price fell inside it **80.2%** of the time (313 forecasts).
- Full tables (validation and test, all 9 models): [`reports/metrics.md`](reports/metrics.md)

| | |
|---|---|
| ![](reports/figures/model_comparison.png) | ![](reports/figures/big_moves.png) |

**What drives the forecast** (SHAP values from LightGBM): recent momentum (3-month change) and the latest price matter most. Then come the market itself, the variety, and the price trend across the district.

<img src="reports/figures/shap_importance.png" width="520">

---

## Why the original 100% accuracy was wrong

The original notebooks (kept in [`notebooks/legacy/`](notebooks/legacy)) reported R² = 1.000 for Random Forest and 0.998 for XGBoost. Three problems caused this:

1. **Row explosion + random split = leakage.** Prices were joined to weather by **district + year only**. Each price row was copied about 365 times (once for each day's weather that year), turning 24,246 rows into 2.1 million. A random train/test split then put copies of the *same* price row in both sets, so the model was tested on rows it had already seen.
2. **It wasn't forecasting.** The model received the **same day's min and max price** to predict that day's modal price. Just averaging min and max gives R² = 0.83 with no model. Nobody knows tomorrow's min and max today.
3. **73% of the data was silently dropped.** District names didn't match between the price data ("Bangalore", "Shimoga") and the weather table ("Bengaluru Urban", "Shivamogga"). Only 10 of 24 districts survived, and they lost the two biggest markets.

Version 2 fixes all three: official district names (no data lost), features that use only the past (checked by an automated test), and a time-based backtest.

---

## How it works

```mermaid
flowchart LR
    A[Agmarknet daily prices<br/>24,240 rows] --> B[Clean<br/>district names, typos]
    B --> C[Monthly average<br/>per market + variety]
    W[Open-Meteo weather<br/>optional] -.-> D
    C --> D[Leak-free features<br/>lags, momentum, seasonality]
    D --> E[Rolling backtest<br/>9 models]
    E --> F[Pick best on 2024<br/>report on 2025]
    F --> G[Conformal 80% range]
    G --> H[forecasts.csv → Streamlit app]
```

- **Target:** average modal price next month for each `district | market | variety` (228 series, 90 markets, 37 varieties). Monthly, because markets report on irregular days.
- **Features** (all from month *t* or earlier): latest price and how old it is, lags, 3/6/12-month averages, volatility, 3-month change, min-max spread, reporting days, **momentum across the state and the district**, and the month of the year. Weather (rainfall, temperature, humidity) is added when downloaded.
- **Models:** two baselines, Ridge, Random Forest, XGBoost, LightGBM, L1-loss versions of XGBoost and LightGBM, and an **ensemble** that averages four of them. Each is **one global model trained on all markets**, which lets small markets learn from big ones.
- **Prediction range:** conformal prediction on past out-of-sample errors, so the 80% range is calibrated on data the model didn't train on.
- **No-leakage guarantee:** `tests/test_features.py` triples every future price and checks that no past feature changes.

### Research behind the design

| Idea | Source |
|---|---|
| Score against a naive "last value" forecast (MASE). Rice/paddy prices are MSP-anchored | [IISc benchmark on Agmarknet data, 2026](https://arxiv.org/abs/2612.05503) · [MSP and mandi price forecasting](https://arccjournals.com/journal/agricultural-science-digest/D-6567) |
| One global gradient-boosting model across many series | [M5 competition results](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf) · [Local vs global models](https://arxiv.org/abs/2411.06394) |
| Pre-trained foundation models (Chronos, TimesFM) for agricultural prices | [Wang & Zhang 2026](https://arxiv.org/abs/2601.06371) · [IISc benchmark 2026](https://arxiv.org/abs/2612.05503) |
| Prediction intervals with conformal prediction | [Conformal prediction for price forecasting](https://arxiv.org/abs/2502.04935) |
| Weather and arrivals as drivers of Indian vegetable prices | [Exogenous DL models for TOP crops (Sci. Reports 2024)](https://doaj.org/article/3c3f82bed9ae413d868a2b0d8830f1de) · [RBI working paper on TOP prices](https://rbi.org.in/scripts/PublicationsView.aspx?id=22723) |

---

## Quick start

```bash
git clone https://github.com/<your-username>/Agri-commodity-forecasting.git
cd Agri-commodity-forecasting
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py      # app (uses the committed forecasts)
pytest -q                               # 21 tests
python -m agriforecast.train            # retrain everything (~2 minutes)
```

`requirements.txt` also installs this project's own code (`-e .`), so the commands work from the project folder on Windows, macOS and Linux.

### Add weather (optional)

```bash
python scripts/download_weather.py      # free Open-Meteo archive, no API key, ~1 minute
python -m agriforecast.train            # weather features are picked up automatically
```

The training report then includes a **"Does weather help?"** table comparing the same model with and without weather.

### Compare with a foundation model (optional)

```bash
pip install "chronos-forecasting>=2.2" torch   # large download
python scripts/foundation_benchmark.py          # Chronos-2, zero-shot, same 2025 rows
```

Results are written to `reports/foundation_model.md`.

### Add arrivals (optional)

If you export prices from Agmarknet **with the `Arrivals (Tonnes)` column**, replace `data/raw/rice_prices.csv` and retrain. Arrival features are added automatically.

---

## Project structure

```
├── app/streamlit_app.py          # the app (reads model outputs only)
├── data/
│   ├── raw/rice_prices.csv       # Agmarknet export (was rice.xls, actually a CSV)
│   ├── processed/                # monthly prices (generated)
│   └── external/                 # downloaded weather (not committed)
├── src/agriforecast/
│   ├── config.py                 # paths, district name map, coordinates
│   ├── data.py                   # load, clean, monthly aggregation
│   ├── features.py               # leak-free features
│   ├── models.py                 # baselines, ML models, ensemble, SHAP
│   ├── evaluate.py               # rolling backtest, metrics, conformal ranges
│   └── train.py                  # end-to-end pipeline
├── scripts/
│   ├── download_weather.py       # Open-Meteo weather
│   └── foundation_benchmark.py   # Chronos-2 comparison
├── models/                       # forecasts.csv + model_card.json
├── reports/                      # metrics + figures
├── notebooks/legacy/             # original v1 notebooks and app, for reference
└── tests/                        # 21 tests incl. no-leakage + app tests
```

---

## Limitations and next steps

- **Rice only, price-only by default.** Weather and arrivals are supported but need to be downloaded. Sudden shocks (policy changes, export bans) can't be seen in past prices.
- **Short, gappy series.** Many market + variety pairs report only a few months, so forecasts are made only for markets that reported in the last 3 months.
- **No transport costs.** The "best market" table compares prices only.
- **Next:** more crops (tomato, onion, where forecasting adds more value), arrivals data, Chronos-2 with covariates, and an automated monthly data refresh.

---

## Team

Version 1 was built as a college team project by:

- **Moksha L S**: [mokshalakkur24](https://github.com/mokshalakkur24)
- **Kavya Arunkumar**: [kavyaarunkumar006](https://github.com/kavyaarunkumar006)
- **Kusuma L A**

**Version 2** (fixed evaluation, real forecasting pipeline, research-based models, new app and tests) was rebuilt by **Moksha L S**.

Data: [Agmarknet](https://agmarknet.gov.in) (Government of India) · Weather: [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
Forecasts are estimates, not financial advice.
