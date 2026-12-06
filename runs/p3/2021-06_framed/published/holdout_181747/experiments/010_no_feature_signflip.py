import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
geoscf = load_table("<repo>/runs/p3/2021-06_framed/sessions/181747/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}


class DropDate(BaseEstimator, TransformerMixin):
    """Forecast days all come after the training days: date is not a feature."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


class SmokeTransport(BaseEstimator, TransformerMixin):
    """Row-wise features for smoke reaching the city from the north.

    wind_dir_cos > 0 is a wind blowing from the north (direction the wind
    comes from), so upstate PM2.5 is pushed toward the city.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        up1 = pd.to_numeric(X["upstate_lag1"], errors="coerce")
        up2 = pd.to_numeric(X["upstate_lag2"], errors="coerce")
        pm1 = pd.to_numeric(X["pm_lag1"], errors="coerce")
        north = pd.to_numeric(X["wind_dir_cos"], errors="coerce").clip(lower=0)
        X["up_minus_city"] = up1 - pm1
        X["up_trend"] = up1 - up2
        X["up_ratio_city"] = up1 / (pm1.abs() + 1.0)
        X["up_excess_north"] = (up1 - pm1) * north
        X["up_north"] = up1 * north
        return X


PREPROCESS = [
    {"name": name, "categorical_name": categorical_name,
     "append_original": False, "differentiable": False,
     "global_transformer_name": None, "max_features_per_estimator": 2048,
     "max_onehot_cardinality": None, "random_sign_flip_numericals": False}
    for name, categorical_name in [
        ("none", "ordinal"),
        ("safepower", "ordinal_shuffled"),
        ("squashing_scaler_default", "ordinal_shuffled"),
        ("quantile_norm", "ordinal"),
    ]
]


pipeline = Pipeline([
    ("drop_date", DropDate()),
    ("smoke", SmokeTransport()),
    ("model", get_model("tabpfn-regressor", inference_config={"PREPROCESS_TRANSFORMS": PREPROCESS})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="no_feature_signflip",
    description="On top of upstate_wind_feats: default 4 preprocessing pipelines with random_sign_flip_numericals=False, since the signal is in a few right-skewed PM lags.",
    based_on="006_upstate_wind_feats",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
