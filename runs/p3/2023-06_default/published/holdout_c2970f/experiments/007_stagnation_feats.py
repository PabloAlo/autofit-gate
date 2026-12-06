"""Time index + smoke-transport features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateToIndex(BaseEstimator, TransformerMixin):
    """Years since 2015-01-01 as a float; drops the raw date string."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["t_years"] = (d - pd.Timestamp("2015-01-01")).dt.days / 365.25
        return X.drop(columns="date")


class SmokeFeatures(BaseEstimator, TransformerMixin):
    """Row-wise smoke-transport features: upstate vs local PM and northerly wind."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        north = np.clip(X["wind_dir_cos"].astype(float), 0, None)
        X["up_minus_local1"] = X["upstate_lag1"] - X["pm_lag1"]
        X["up_change"] = X["upstate_lag1"] - X["upstate_lag2"]
        X["up_x_north"] = X["upstate_lag1"] * north
        X["up_excess_x_north"] = (X["upstate_lag1"] - X["pm_lag1"]) * north
        return X


class StagnationFeatures(BaseEstimator, TransformerMixin):
    """Row-wise meteorology/persistence features for pollution build-up."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        wind = X["wind_max"].astype(float).clip(lower=1.0)
        X["diurnal_range"] = X["tmax"] - X["tmin"]
        X["wind_change"] = X["wind_max"] - X["wind_max_lag1"]
        X["tmax_change"] = X["tmax"] - X["tmax_lag1"]
        X["pm1_over_wind"] = X["pm_lag1"] / wind
        X["pm1_anom28"] = X["pm_lag1"] - X["pm_mean28"]
        X["pm_ewm"] = (X[[f"pm_lag{i}" for i in range(1, 8)]]
                       .mul([0.5 ** (i - 1) for i in range(1, 8)])
                       .sum(axis=1, min_count=1)
                       / sum(0.5 ** (i - 1) for i in range(1, 8)))
        return X


pipeline = Pipeline([
    ("date", DateToIndex()),
    ("smoke", SmokeFeatures()),
    ("stag", StagnationFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"]},
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="stagnation_feats",
    description="Add stagnation/persistence features: tmax-tmin, wind and tmax day-over-day change, pm_lag1/wind_max (dilution), pm_lag1-pm_mean28, half-life-1-day weighted mean of pm lags.",
    based_on="006_smoke_transport_feats",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
