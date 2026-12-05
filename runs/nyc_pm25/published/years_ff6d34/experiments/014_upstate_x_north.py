"""Experiment: combo + no outlier clipping."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

class DateToYear(BaseEstimator, TransformerMixin):
    """Replace the date string (read as text) with a numeric fractional year."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["year_frac"] = (d.dt.year + (d.dt.dayofyear - 1) / 365.25).astype(float)
        m, day = d.dt.month, d.dt.day
        # NYC fireworks: Independence Day (evening of Jul 4, carry-over to Jul 5) and New Year's
        fw = ((m == 7) & day.isin([4, 5])) | ((m == 1) & (day == 1))
        X["fireworks"] = fw.astype(float).where(d.notna(), np.nan)
        # Smoke from the north: upstate PM2.5 of D-1 carried by wind from the north on D
        north = pd.to_numeric(X["wind_dir_cos"], errors="coerce").clip(lower=0)
        X["upstate_x_north"] = pd.to_numeric(X["upstate_lag1"], errors="coerce") * north
        return X.drop(columns=["date"])


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": False}

pipeline = Pipeline([
    ("date", DateToYear()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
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
    experiment_name="upstate_x_north",
    description="fireworks_flag + one transport feature upstate_lag1 x max(wind_dir_cos, 0): smoke arrives from the north and upstate sees it first.",
    based_on="012_fireworks_flag",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
