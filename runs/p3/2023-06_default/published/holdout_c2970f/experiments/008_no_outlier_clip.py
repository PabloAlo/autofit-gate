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


pipeline = Pipeline([
    ("date", DateToIndex()),
    ("smoke", SmokeFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
                          "OUTLIER_REMOVAL_STD": None},
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="no_outlier_clip",
    description="OUTLIER_REMOVAL_STD=None: smoke spikes (upstate/pm lags far above 12 std) are real signal, not data errors; clipping would hide them.",
    based_on="006_smoke_transport_feats",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
