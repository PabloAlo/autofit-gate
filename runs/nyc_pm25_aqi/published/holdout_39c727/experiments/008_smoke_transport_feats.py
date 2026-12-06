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
        return X.drop(columns=["date"])


class SmokeFeatures(BaseEstimator, TransformerMixin):
    """Row-wise smoke-transport features from upstate monitors and wind."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        up1, up2 = X["upstate_lag1"], X["upstate_lag2"]
        north = np.clip(X["wind_dir_cos"], 0, None)
        X["up_trend"] = up1 - up2
        X["up_minus_local"] = up1 - X["pm_lag1"]
        X["up_anom"] = up1 / X["pm_mean28"].clip(lower=0.5)
        X["up_north"] = up1 * north
        X["up_north_trend"] = (up1 - up2) * north
        return X


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}

pipeline = Pipeline([
    ("date", DateToIndex()),
    ("smoke", SmokeFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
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
    experiment_name="smoke_transport_feats",
    description="Smoke-transport features: upstate trend (lag1-lag2), upstate minus local lag1, upstate/local 28d mean, upstate x northerly wind component and its trend; on 007.",
    based_on="007_no_outlier_clip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
