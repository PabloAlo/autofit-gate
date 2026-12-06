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
        up_max = X[["upstate_lag1", "upstate_lag2"]].max(axis=1)
        X["up_max2"] = up_max
        X["up_minus_base28"] = up_max - X["pm_mean28"]
        X["north_wind_speed"] = X["wind_dir_cos"].astype(float) * X["wind_max"]
        X["up_x_north_speed"] = up_max * north * X["wind_max"] / 20.0
        return X


pipeline = Pipeline([
    ("date", DateToIndex()),
    ("smoke", SmokeFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={"REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
                          "REGRESSION_TARGET_SIGN_FLIP": False},
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="smoke_feats_v2",
    description="More smoke-transport features: max of upstate lags, upstate max minus local 28-day mean (excess over local baseline), signed north wind speed (cos*wind_max), upstate max * northerly speed.",
    based_on="009_no_target_signflip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
