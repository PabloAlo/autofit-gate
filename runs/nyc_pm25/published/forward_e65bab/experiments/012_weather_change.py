"""Experiment: upstate/local smoke-arrival features."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}


class DropDate(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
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
        # weather change D-1 -> D: frontal passages flush PM, stagnation builds it
        X["dtmax"] = X["tmax"].astype(float) - X["tmax_lag1"].astype(float)
        X["dwind"] = X["wind_max"].astype(float) - X["wind_max_lag1"].astype(float)
        X["precip_2d"] = X["precip"].astype(float) + X["precip_lag1"].astype(float)
        X["diurnal_range"] = X["tmax"].astype(float) - X["tmin"].astype(float)
        return X


pipeline = Pipeline([
    ("drop_date", DropDate()),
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
    experiment_name="weather_change",
    description="007 + weather-change features: tmax-tmax_lag1, wind_max-wind_max_lag1, 2-day precip, diurnal range tmax-tmin (frontal flush vs stagnation/inversion).",
    based_on="007_smoke_feats",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
