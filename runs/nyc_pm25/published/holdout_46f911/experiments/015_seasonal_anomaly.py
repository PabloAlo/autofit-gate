"""Replace raw date string with numeric time features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class DateNumeric(BaseEstimator, TransformerMixin):
    """Drop the raw date; season stays in doy_sin/doy_cos."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        return X.drop(columns=["date"])


class SeasonalAnomaly(BaseEstimator, TransformerMixin):
    """upstate_lag1 / pm_lag1 minus the training rows' median for that calendar month."""

    cols = ("upstate_lag1", "pm_lag1")

    def _month(self, X):
        return pd.to_datetime(X["date"], errors="coerce").dt.month

    def fit(self, X, y=None):
        m = self._month(X)
        self.medians_ = {}
        self.overall_ = {}
        for c in self.cols:
            v = pd.to_numeric(X[c], errors="coerce")
            self.medians_[c] = v.groupby(m).median().to_dict()
            self.overall_[c] = float(v.median())
        return self

    def transform(self, X):
        X = X.copy()
        m = self._month(X)
        for c in self.cols:
            base = m.map(lambda k: self.medians_[c].get(k, self.overall_[c]) if pd.notna(k) else self.overall_[c])
            X[c + "_anom"] = pd.to_numeric(X[c], errors="coerce") - base.astype(float)
        return X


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
    ("anom", SeasonalAnomaly()),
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
    experiment_name="seasonal_anomaly",
    description="Add upstate_lag1 and pm_lag1 anomalies vs calendar-month medians learned in fit() from the training rows (smoke = departure from the seasonal norm).",
    based_on="013_drop_time_index",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
