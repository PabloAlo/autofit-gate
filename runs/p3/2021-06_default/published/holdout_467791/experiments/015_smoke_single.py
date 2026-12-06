"""Replace the string date with a numeric time index."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateToIndex(BaseEstimator, TransformerMixin):
    """Drop the raw date string; season is in doy_sin/doy_cos."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        pass
        pass
        return X.drop(columns=["date"])


class SmokeNorth(BaseEstimator, TransformerMixin):
    """One feature: upstate PM excess over the local monitor, carried by a northerly wind."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        north = pd.to_numeric(X["wind_dir_cos"], errors="coerce").clip(lower=0)
        excess = pd.to_numeric(X["upstate_lag1"], errors="coerce") - pd.to_numeric(X["pm_lag1"], errors="coerce")
        X["upexcess_x_north"] = excess * north
        return X


pipeline = Pipeline([
    ("date", DateToIndex()),
    ("smoke", SmokeNorth()),
    ("model", get_model("tabpfn-regressor", softmax_temperature=0.8, inference_config={"REGRESSION_TARGET_SIGN_FLIP": False})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="smoke_single",
    description="On temp_0p8: add a single smoke-transport feature (upstate_lag1 - pm_lag1) * northerly wind component",
    based_on="013_temp_0p8",
    single_fold=False,
    timeout=1800,
)
