"""Replace the raw date string with a numeric time index."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateToIndex(BaseEstimator, TransformerMixin):
    """Years since 2015-01-01 as a float trend feature; drops the date string."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["t_years"] = (d - pd.Timestamp("2015-01-01")).dt.days / 365.25
        # Independence Day fireworks: spike on Jul 4 night, residual on Jul 5,
        # and Jul 6 sees a fireworks-inflated pm_lag1 that does not persist.
        m, dd = d.dt.month, d.dt.day
        X["jul4"] = ((m == 7) & (dd == 4)).astype(float)
        X["jul5"] = ((m == 7) & (dd == 5)).astype(float)
        X["jul6"] = ((m == 7) & (dd == 6)).astype(float)
        # Stagnation / ventilation and frontal passage (row-wise weather)
        dtr = X["tmax"] - X["tmin"]
        X["dtr"] = dtr
        X["ventilation"] = X["wind_max"] * dtr
        X["d_wind"] = X["wind_max"] - X["wind_max_lag1"]
        X["d_tmax"] = X["tmax"] - X["tmax_lag1"]
        X["d_precip"] = X["precip"] - X["precip_lag1"]
        return X.drop(columns=["date"])


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": False}

pipeline = Pipeline([
    ("date", DateToIndex()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="aqi_mae",
    custom_metric_path="<repo>/runs/nyc_pm25_aqi/sessions/39c727/work/custom_metric.py",
    experiment_name="stagnation_front_feats",
    description="Weather domain features: diurnal temp range (mixing proxy), ventilation = wind_max x DTR, day-over-day change in wind, tmax, precip (frontal passage clears air); on 012.",
    based_on="012_target_safepower",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
