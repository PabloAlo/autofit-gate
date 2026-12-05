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


class SmokeFeatures(BaseEstimator, TransformerMixin):
    """Upstate vs city contrast, upstate trend, northerly-wind transport."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        up1 = X["upstate_lag1"].astype(float)
        up2 = X["upstate_lag2"].astype(float)
        pm1 = X["pm_lag1"].astype(float)
        X["up_minus_city"] = up1 - pm1
        X["up_trend"] = up1 - up2
        X["up_city_max"] = np.fmax(up1, pm1)
        north = np.clip(X["wind_dir_cos"].astype(float), 0, None)
        X["north_up"] = up1 * north
        X["pm_trend"] = pm1 - X["pm_lag2"].astype(float)
        return X


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}

pipeline = Pipeline([
    ("date", DateNumeric()),
    ("smoke", SmokeFeatures()),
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
    experiment_name="smoke_features_noclip",
    description="Smoke-transport features (upstate-city, upstate trend, max(upstate,city), upstate x northerly wind, pm trend) retried now that extreme lags are unclipped.",
    based_on="009_no_target_signflip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
