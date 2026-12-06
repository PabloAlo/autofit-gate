"""Drop date; add upstate smoke-transport features."""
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


class SmokeTransport(BaseEstimator, TransformerMixin):
    """Upstate monitors see northern smoke first; with northerly wind it reaches NYC."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        up1 = X["upstate_lag1"].astype(float)
        up2 = X["upstate_lag2"].astype(float)
        north = X["wind_dir_cos"].astype(float).clip(lower=0)  # wind from the north
        X["up_minus_local"] = up1 - X["pm_lag1"].astype(float)
        X["up_trend"] = up1 - up2
        X["up_x_north"] = up1 * north
        X["upexcess_x_north"] = (up1 - X["pm_lag1"].astype(float)) * north
        return X


pipeline = Pipeline([
    ("date", DropDate()),
    ("smoke", SmokeTransport()),
    ("model", get_model("tabpfn-regressor")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="smoke_transport",
    description="On drop_date: add upstate-minus-local, upstate trend, upstate*northerly wind and excess*northerly wind (smoke arrives from the north)",
    based_on="006_drop_date",
    single_fold=False,
    timeout=1800,
)
