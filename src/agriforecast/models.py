"""Forecasting models.

Every model predicts ``y = log(next_month_price / last_price)``, the log
change from the latest known price. Predicting the change (not the raw price)
lets one global model learn from cheap and expensive varieties together.

Baselines (no learning):
    naive            next month = last observed price
    seasonal_naive   next month = same month last year (falls back to naive)

Learned models (one *global* model trained on all series at once):
    ridge, random_forest, xgboost, lightgbm
    xgboost_l1, lightgbm_l1   same, but trained with absolute-error loss, which
                              is less thrown off by the occasional wild price
    ensemble                  average of lightgbm_l1, xgboost_l1, ridge and
                              random_forest (averaging diverse models usually
                              beats any single one, as in the M4/M5 competitions)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .features import CATEGORICAL_FEATURES

SEED = 42


@dataclass
class Forecaster:
    """Common interface: fit on a feature table, predict next-month price."""

    name: str
    features: list[str] = field(default_factory=list)

    def fit(self, table: pd.DataFrame) -> "Forecaster":
        return self

    def predict_log_change(self, table: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def predict_price(self, table: pd.DataFrame) -> np.ndarray:
        return table["last_price"].to_numpy() * np.exp(self.predict_log_change(table))


class NaiveForecaster(Forecaster):
    def predict_log_change(self, table: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(table))


class SeasonalNaiveForecaster(Forecaster):
    def predict_log_change(self, table: pd.DataFrame) -> np.ndarray:
        seasonal = table["lag_same_month_last_year"]
        change = np.log(seasonal / table["last_price"])
        return change.fillna(0.0).to_numpy()


class _CategoryCodes:
    """Turn district/market/variety into stable integer codes.

    Categories are fixed from the full table up front (they are just labels,
    not future information), so unseen markets in a later month still get a code.
    """

    def __init__(self, categories: dict[str, list[str]]):
        self.categories = categories

    def transform(self, table: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=table.index)
        for col, cats in self.categories.items():
            out[col] = pd.Categorical(table[col], categories=cats).codes.astype("int32")
        return out


class SklearnLikeForecaster(Forecaster):
    """Wraps any regressor that has fit(X, y) / predict(X)."""

    def __init__(self, name, features, make_model, categories, cat_mode="codes"):
        super().__init__(name=name, features=features)
        self.make_model = make_model
        self.codes = _CategoryCodes(categories)
        self.cat_mode = cat_mode
        self.model = None

    def _X(self, table: pd.DataFrame) -> pd.DataFrame:
        X = table[self.features].astype("float64").copy()
        cats = self.codes.transform(table)
        if self.cat_mode == "lightgbm":
            for col in cats:
                cats[col] = pd.Categorical(
                    cats[col], categories=range(len(self.codes.categories[col]))
                )
        return pd.concat([X, cats], axis=1)

    def fit(self, table: pd.DataFrame) -> "SklearnLikeForecaster":
        self.model = self.make_model()
        self.model.fit(self._X(table), table["y"].to_numpy())
        return self

    def predict_log_change(self, table: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model.predict(self._X(table)), dtype=float)


class EnsembleForecaster(Forecaster):
    """Average of several models' predicted log changes (a geometric mean of prices)."""

    def __init__(self, name: str, members: list[Forecaster]):
        super().__init__(name=name, features=members[0].features)
        self.members = members

    def fit(self, table: pd.DataFrame) -> "EnsembleForecaster":
        for m in self.members:
            m.fit(table)
        return self

    def predict_log_change(self, table: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict_log_change(table) for m in self.members], axis=0)


ENSEMBLE_MEMBERS = ["lightgbm_l1", "xgboost_l1", "ridge", "random_forest"]


def make_models(features: list[str], categories: dict[str, list[str]]) -> dict[str, Forecaster]:
    """All models compared in the backtest, keyed by name."""
    n_num = len(features)
    cat_idx = list(range(n_num, n_num + len(CATEGORICAL_FEATURES)))

    def ridge():
        pre = ColumnTransformer(
            [
                ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler()), list(range(n_num))),
                ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5), cat_idx),
            ]
        )
        return make_pipeline(pre, Ridge(alpha=10.0))

    def random_forest():
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            RandomForestRegressor(
                n_estimators=300, min_samples_leaf=5, max_features=0.5,
                n_jobs=-1, random_state=SEED,
            ),
        )

    def xgboost():
        return XGBRegressor(
            n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
            random_state=SEED, n_jobs=-1,
        )

    def xgboost_l1():
        return XGBRegressor(
            objective="reg:absoluteerror", n_estimators=400, learning_rate=0.03,
            max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            random_state=SEED, n_jobs=-1,
        )

    def lightgbm(objective="regression"):
        return lgb.LGBMRegressor(
            objective=objective, n_estimators=400, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=SEED, verbose=-1,
        )

    def build(name, factory, cat_mode="codes"):
        return SklearnLikeForecaster(name, features, factory, categories, cat_mode=cat_mode)

    models: dict[str, Forecaster] = {
        "naive": NaiveForecaster("naive"),
        "seasonal_naive": SeasonalNaiveForecaster("seasonal_naive"),
        "ridge": build("ridge", ridge),
        "random_forest": build("random_forest", random_forest),
        "xgboost": build("xgboost", xgboost),
        "xgboost_l1": build("xgboost_l1", xgboost_l1),
        "lightgbm": build("lightgbm", lightgbm, "lightgbm"),
        "lightgbm_l1": build("lightgbm_l1", lambda: lightgbm("l1"), "lightgbm"),
    }
    # The ensemble gets its own fresh copies of the member models
    fresh = make_members(features, categories, models)
    models["ensemble"] = EnsembleForecaster("ensemble", fresh)
    return models


def make_members(features, categories, models) -> list[Forecaster]:
    import copy

    return [copy.deepcopy(models[name]) for name in ENSEMBLE_MEMBERS]


def lightgbm_shap(model: SklearnLikeForecaster, table: pd.DataFrame) -> pd.Series:
    """Mean |SHAP value| per feature for a fitted LightGBM forecaster.

    LightGBM computes exact TreeSHAP values itself (``pred_contrib=True``),
    so no extra library is needed.
    """
    X = model._X(table)
    contrib = model.model.predict(X, pred_contrib=True)
    values = np.abs(np.asarray(contrib)[:, :-1]).mean(axis=0)  # last column = bias
    return pd.Series(values, index=X.columns).sort_values(ascending=False)
