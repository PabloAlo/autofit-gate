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
                          "REGRESSION_TARGET_SIGN_FLIP": False},
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="drop_date_no_trend",
    description="Drop date entirely without the years-since-2015 trend feature, to test whether the trend helps or only removing the date string did (a trend extrapolates past the training range at deployment).",
    based_on="009_no_target_signflip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
