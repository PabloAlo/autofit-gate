"""Experiment template."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


class SmokeFeatures(BaseEstimator, TransformerMixin):
    """Row-wise features for smoke transport: upstate signal, trends, northerly wind."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        f = lambda c: pd.to_numeric(X[c], errors="coerce")
        north = np.clip(f("wind_dir_cos"), 0, None)
        X["up_trend"] = f("upstate_lag1") - f("upstate_lag2")
        X["up_minus_city"] = f("upstate_lag1") - f("pm_lag1")
        X["up_north"] = f("upstate_lag1") * north
        X["city_trend"] = f("pm_lag1") - f("pm_lag2")
        X["city_anom"] = f("pm_lag1") - f("pm_mean28")
        X["up_max_city"] = np.fmax(f("upstate_lag1"), f("pm_lag1"))
        return X


from autofit.core import evaluate, get_model

pipeline = Pipeline([
    ("smoke", SmokeFeatures()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
            "PREPROCESS_TRANSFORMS": [
                {
                    "name": "none",
                    "categorical_name": "ordinal",
                    "append_original": False,
                    "differentiable": False,
                    "global_transformer_name": None,
                    "max_features_per_estimator": 2048,
                    "max_onehot_cardinality": None,
                    "random_sign_flip_numericals": True,
                },
                {
                    "name": "safepower",
                    "categorical_name": "ordinal_shuffled",
                    "append_original": False,
                    "differentiable": False,
                    "global_transformer_name": None,
                    "max_features_per_estimator": 2048,
                    "max_onehot_cardinality": None,
                    "random_sign_flip_numericals": True,
                },
            ],
        },
        categorical_features=["dow"],
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="smoke_features",
    description="006 + smoke-transport features: upstate trend, upstate-minus-city, upstate*northerly wind, city trend, city anomaly vs 28d mean, max(upstate, city).",
    based_on="006_no_outlier_clip",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
