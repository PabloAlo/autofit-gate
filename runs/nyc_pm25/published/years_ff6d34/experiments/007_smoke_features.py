"""Experiment: smoke-transport features on top of no_outlier_clip."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class SmokeFeatures(BaseEstimator, TransformerMixin):
    """Row-wise features: upstate smoke carried by northerly wind, trends, anomalies."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        up1 = X["upstate_lag1"].astype(float)
        up2 = X["upstate_lag2"].astype(float)
        pm1 = X["pm_lag1"].astype(float)
        pm2 = X["pm_lag2"].astype(float)
        north = X["wind_dir_cos"].astype(float).clip(lower=0)  # wind from the north
        X["upstate_diff"] = up1 - up2
        X["upstate_minus_pm"] = up1 - pm1
        X["upstate_x_north"] = up1 * north
        X["upstate_max_pm"] = np.fmax(up1, pm1)
        X["pm_diff1"] = pm1 - pm2
        X["pm_anom28"] = pm1 / X["pm_mean28"].astype(float).clip(lower=0.5)
        return X


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": True}

pipeline = Pipeline([
    ("smoke", SmokeFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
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
    experiment_name="smoke_features",
    description="no_outlier_clip + smoke-transport features: upstate_lag1 x northerly wind, upstate trend, upstate-local gap, max(upstate,local), local 1-day change, local anomaly vs 28-day mean.",
    based_on="006_no_outlier_clip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
