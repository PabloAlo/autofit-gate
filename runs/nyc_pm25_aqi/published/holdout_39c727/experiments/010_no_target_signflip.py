"""Replace the raw date string with a numeric time index."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateToIndex(BaseEstimator, TransformerMixin):
    """Years since 2015-01-01 as a float trend feature; drops the date string."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["t_years"] = (d - pd.Timestamp("2015-01-01")).dt.days / 365.25
        # Independence Day fireworks: spike on Jul 4 night, residual on Jul 5,
        # and Jul 6 sees a fireworks-inflated pm_lag1 that does not persist.
        m, dd = d.dt.month, d.dt.day
        X["jul4"] = ((m == 7) & (dd == 4)).astype(float)
        X["jul5"] = ((m == 7) & (dd == 5)).astype(float)
        X["jul6"] = ((m == 7) & (dd == 6)).astype(float)
        return X.drop(columns=["date"])


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}

pipeline = Pipeline([
    ("date", DateToIndex()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="aqi_mae",
    custom_metric_path="<repo>/runs/nyc_pm25_aqi/sessions/39c727/work/custom_metric.py",
    experiment_name="no_target_signflip",
    description="REGRESSION_TARGET_SIGN_FLIP=False: PM2.5 target has a floor near 0 and long right tail, mirrored target is unlike the real one; on 009.",
    based_on="009_fireworks_flags",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
