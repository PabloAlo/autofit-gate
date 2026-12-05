"""Replace raw date string with numeric time features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateNumeric(BaseEstimator, TransformerMixin):
    """Days since 2015-01-01 and fractional year; raw date dropped."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["t_days"] = (d - pd.Timestamp("2015-01-01")).dt.days.astype(float)
        X["year_frac"] = d.dt.year + (d.dt.dayofyear - 1) / 365.25
        return X.drop(columns=["date"])


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}

pipeline = Pipeline([
    ("date", DateNumeric()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="no_target_signflip",
    description="REGRESSION_TARGET_SIGN_FLIP=False: target has a hard floor at 0 and a long right tail (smoke), the negated target looks unlike the real one.",
    based_on="007_no_outlier_clip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
