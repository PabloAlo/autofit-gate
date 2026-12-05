"""Experiment: upstate/local smoke-arrival features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}


class DateFlagsDropDate(BaseEstimator, TransformerMixin):
    """Fireworks flags from `date` (July 4, day after, Jan 1), then drop `date`."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        dt = pd.to_datetime(X["date"], errors="coerce")
        m, d = dt.dt.month, dt.dt.day
        X["is_july4"] = ((m == 7) & (d == 4)).astype(float)
        X["after_july4"] = ((m == 7) & (d == 5)).astype(float)
        X["is_jan1"] = ((m == 1) & (d == 1)).astype(float)
        return X.drop(columns=["date"], errors="ignore")


class SmokeFeatures(BaseEstimator, TransformerMixin):
    """Row-wise features: upstate trend and excess over local levels."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        up1 = X["upstate_lag1"].astype(float)
        up2 = X["upstate_lag2"].astype(float)
        p1 = X["pm_lag1"].astype(float)
        p2 = X["pm_lag2"].astype(float)
        base = X["pm_mean28"].astype(float).clip(lower=1.0)
        X["upstate_trend"] = up1 - up2
        X["upstate_excess"] = up1 - p1
        X["upstate_anom_ratio"] = up1 / base
        X["pm_trend"] = p1 - p2
        X["pm_anom"] = p1 - base
        X["max_recent"] = np.fmax(p1, up1)
        return X


pipeline = Pipeline([
    ("date_flags", DateFlagsDropDate()),
    ("smoke", SmokeFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "OUTLIER_REMOVAL_STD": None,
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="fireworks_flags",
    description="007 + fireworks flags from date before dropping it: is_july4, after_july4 (pm_lag1 inflated), is_jan1. July 4 is under-predicted every year (e.g. 2021: 19.0 vs 5.5).",
    based_on="007_smoke_feats",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
