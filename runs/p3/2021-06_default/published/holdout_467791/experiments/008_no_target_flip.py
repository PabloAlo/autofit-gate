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
    experiment_name="no_target_flip",
    description="On drop_date: REGRESSION_TARGET_SIGN_FLIP=False (PM2.5 is right-skewed with a floor near 0, mirrored target looks unlike real one)",
    based_on="006_drop_date",
    single_fold=False,
    timeout=1800,
)
