"""Drop date; no target flip; add day-over-day weather change / stability features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DropDate(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


class WeatherChange(BaseEstimator, TransformerMixin):
    """Front passages (temperature drop, wind jump, rain) flush pollution; calm clear days trap it."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        f = lambda c: X[c].astype(float)
        X["d_tmax"] = f("tmax") - f("tmax_lag1")
        X["d_wind"] = f("wind_max") - f("wind_max_lag1")
        X["dtr"] = f("tmax") - f("tmin")
        X["precip_2d"] = f("precip") + f("precip_lag1")
        X["vent"] = f("wind_max") * (f("precip") < 1.0).astype(float)
        return X


pipeline = Pipeline([
    ("date", DropDate()),
    ("wx", WeatherChange()),
    ("model", get_model("tabpfn-regressor", inference_config={"REGRESSION_TARGET_SIGN_FLIP": False})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="weather_change",
    description="On no_target_flip: add d_tmax, d_wind (front passage), diurnal range (stability), 2-day precip, ventilation wind*dry",
    based_on="008_no_target_flip",
    single_fold=False,
    timeout=1800,
)
