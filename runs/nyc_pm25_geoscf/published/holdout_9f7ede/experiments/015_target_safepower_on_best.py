"""Experiment template (multi-table).

Extra tables are available via ExtraTablesTransformer. Subclass it
and override build_features() to engineer features from lookup tables:

    from autofit.core import ExtraTablesTransformer

    class MyFeatures(ExtraTablesTransformer):
        def build_features(self, X, extra_tables):
            table = extra_tables["geoscf"]
            agg = table.groupby("ID").size().rename("n_rows").reset_index()
            return X.merge(agg, on="ID", how="left").fillna(0)

    pipeline = Pipeline([
        ("features", MyFeatures(extra_tables=extra_tables)),
        ("model", get_model("tabpfn-regressor")),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment.
"""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table
from sklearn.base import BaseEstimator, TransformerMixin


CELLS = ["city", "north_1deg", "north_2deg", "northwest_1deg", "northwest_2deg"]
NORTH = ["north_1deg", "north_2deg", "northwest_1deg", "northwest_2deg"]


def geoscf_daily(tbl):
    """Per-date relative GEOS-CF signals, computed from the forecast table only
    (each date's features use that date's forecast and earlier forecasts)."""
    t = tbl.copy()
    t["date"] = pd.to_datetime(t["date"], errors="coerce")
    t = t.dropna(subset=["date"])
    mean = t.pivot_table(index="date", columns="cell", values="pm25_rh35_gcc", aggfunc="mean")
    mx = t.pivot_table(index="date", columns="cell", values="pm25_rh35_gcc", aggfunc="max")
    full = pd.date_range(mean.index.min(), mean.index.max(), freq="D")
    mean = mean.reindex(full).reindex(columns=CELLS)
    mx = mx.reindex(full).reindex(columns=CELLS)
    eps = 1.0
    out = pd.DataFrame(index=full)
    for c in CELLS:
        m = mean[c]
        lag1 = m.shift(1)
        med28 = m.shift(1).rolling(28, min_periods=7).median()
        mean7 = m.shift(1).rolling(7, min_periods=3).mean()
        out[f"g_{c}_lr1"] = np.log((m + eps) / (lag1 + eps))
        out[f"g_{c}_d1"] = m - lag1
        out[f"g_{c}_anom28"] = np.log((m + eps) / (med28 + eps))
        out[f"g_{c}_r7"] = (m + eps) / (mean7 + eps)
        out[f"g_{c}_maxratio"] = (mx[c] + eps) / (m + eps)
        out[f"g_{c}_rank365"] = m.rolling(365, min_periods=60).rank(pct=True)
    nm = mean[NORTH].mean(axis=1)
    out["g_north_vs_city"] = np.log((nm + eps) / (mean["city"] + eps))
    out["g_north_max_anom"] = out[[f"g_{c}_anom28" for c in NORTH]].max(axis=1)
    out["g_north_lr1_max"] = out[[f"g_{c}_lr1" for c in NORTH]].max(axis=1)
    # forecast for D-1 (issued evening of D-2), used to scale yesterday's measurement
    out["g_city_lag1"] = mean["city"].shift(1)
    out["g_city_mean7"] = mean["city"].shift(1).rolling(7, min_periods=3).mean()
    out["g_city_mean28"] = mean["city"].shift(1).rolling(28, min_periods=7).mean()
    out["g_city_ratio_lag1"] = (mean["city"] + eps) / (mean["city"].shift(1) + eps)
    out.index.name = "date"
    return out


class GeoscfFeatures(ExtraTablesTransformer):
    def build_features(self, X, extra_tables):
        daily = geoscf_daily(extra_tables["geoscf"])
        d = pd.to_datetime(X["date"], errors="coerce")
        f = daily.reindex(d.values)
        f.index = X.index
        X = X.copy()
        lag1 = f.pop("g_city_lag1")
        m7 = f.pop("g_city_mean7")
        ratio = f.pop("g_city_ratio_lag1")
        m28 = f.pop("g_city_mean28")
        gcity = ratio * (lag1 + 1.0) - 1.0
        X = pd.concat([X, f], axis=1)
        X["g_scaled_lag1"] = X["pm_lag1"] * ratio
        X["g_scaled_mean7"] = X["pm_mean7"] * (gcity + 1.0) / (m7 + 1.0)
        X["g_bias_lag1"] = (X["pm_lag1"] + 1.0) / (lag1 + 1.0)
        X["g_bias_scaled"] = X["g_bias_lag1"] * (gcity + 1.0)
        X["g_scaled_mean28"] = X["pm_mean28"] * (gcity + 1.0) / (m28 + 1.0)
        X["g_scaled_north28"] = X["pm_mean28"] * np.exp(X["g_north_max_anom"])
        X["g_scaled_city_anom28"] = X["pm_mean28"] * np.exp(X["g_city_anom28"])
        return X


class DropDate(BaseEstimator, TransformerMixin):
    """Days to forecast always come after the training days: date is not a feature."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")

# Load extra tables
geoscf = load_table("<repo>/runs/nyc_pm25_geoscf/sessions/9f7ede/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}

pipeline = Pipeline([
    ("geoscf", GeoscfFeatures(extra_tables=extra_tables, join_key="_no_filter_")),
    ("drop_date", DropDate()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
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
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="target_safepower_on_best",
    description="Target transform safepower on the leader (1_plus_log failed server-side): compresses the right tail so smoke days (~200 vs train max 59) are within reach of the output distribution; outlier clipping is now off and GEOS-CF scaled features carry the extreme signal.",
    based_on="013_scaled_mean28",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
