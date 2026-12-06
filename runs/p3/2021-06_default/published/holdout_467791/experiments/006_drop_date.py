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
    ("model", get_model("tabpfn-regressor")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="drop_date",
    description="Drop the date column entirely (season already in doy_sin/cos; trend index did not help)",
    based_on="005_date_numeric",
    single_fold=False,
    timeout=1800,
)
