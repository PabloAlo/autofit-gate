"""Replace the string date with a numeric time index."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateToIndex(BaseEstimator, TransformerMixin):
    """Days since 2015-01-01 as a numeric trend feature; drops the raw string."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["t_days"] = (d - pd.Timestamp("2015-01-01")).dt.days.astype(float)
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
    experiment_name="date_numeric",
    description="Replace string date (read as text/ordinal, unseen in validation) with numeric days-since-2015 trend index",
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
