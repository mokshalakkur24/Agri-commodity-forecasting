import numpy as np
import pandas as pd

from agriforecast.evaluate import usable
from agriforecast.features import CATEGORICAL_FEATURES, build_features, feature_columns
from agriforecast.models import lightgbm_shap, make_models


def test_all_models_fit_and_predict_positive_prices(monthly):
    table = build_features(monthly)
    data = usable(table)
    train = data[data["target_month"] < pd.Period("2025-01", "M")]
    test = data[data["target_month"] >= pd.Period("2025-01", "M")].head(50)
    cats = {c: sorted(table[c].unique()) for c in CATEGORICAL_FEATURES}
    for name, model in make_models(feature_columns(table), cats).items():
        pred = model.fit(train).predict_price(test)
        assert pred.shape == (len(test),), name
        assert np.isfinite(pred).all() and (pred > 0).all(), name


def test_shap_values_cover_all_features(monthly):
    table = build_features(monthly)
    data = usable(table)
    cats = {c: sorted(table[c].unique()) for c in CATEGORICAL_FEATURES}
    model = make_models(feature_columns(table), cats)["lightgbm_l1"].fit(data)
    shap = lightgbm_shap(model, data.head(100))
    assert set(feature_columns(table)) <= set(shap.index)
    assert (shap >= 0).all()
