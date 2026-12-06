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
        return X.drop(columns=["date", "pm_lag4", "pm_lag5", "pm_lag6", "pm_lag7", "tmean"], errors="ignore")


pipeline = Pipeline([
    ("date", DateToIndex()),
    ("model", get_model("tabpfn-regressor", inference_config={"REGRESSION_TARGET_SIGN_FLIP": False})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="drop_redundant",
    description="On no_target_flip: also drop pm_lag4-7 (summarised by pm_mean7/pm_max7) and tmean (~ mean of tmax/tmin) to reduce noisy redundant inputs",
    based_on="008_no_target_flip",
    single_fold=False,
    timeout=1800,
)
