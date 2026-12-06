import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

geoscf = load_table("<repo>/runs/p3/2023-06_framed/sessions/3e2cec/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}

CELLS = ["city", "north_1deg", "north_2deg", "northwest_1deg", "northwest_2deg"]
EPS = 1.0


def daily_table(g):
    g = g.copy()
    g["date"] = pd.to_datetime(g["date"], errors="coerce")
    mean = g.pivot_table(index="date", columns="cell", values="pm25_rh35_gcc", aggfunc="mean")
    mx = g.pivot_table(index="date", columns="cell", values="pm25_rh35_gcc", aggfunc="max")
    mean = mean.reindex(columns=CELLS)
    mx = mx.reindex(columns=CELLS)
    full = pd.date_range(mean.index.min(), mean.index.max(), freq="D")
    mean = mean.reindex(full)
    mx = mx.reindex(full)
    prev = mean.shift(1)
    roll28 = mean.shift(1).rolling(28, min_periods=10).median()
    out = pd.DataFrame(index=full)
    north = mean[CELLS[1:]].mean(axis=1)
    north_prev = prev[CELLS[1:]].mean(axis=1)
    north_roll = roll28[CELLS[1:]].mean(axis=1)
    north_mx = mx[CELLS[1:]].mean(axis=1)
    out["gcf_dlog_city"] = np.log((mean["city"] + EPS) / (prev["city"] + EPS))
    out["gcf_anom_city"] = np.log((mean["city"] + EPS) / (roll28["city"] + EPS))
    out["gcf_peak_city"] = (mx["city"] + EPS) / (mean["city"] + EPS)
    out["gcf_north_dlog"] = np.log((north + EPS) / (north_prev + EPS))
    out["gcf_north_anom"] = np.log((north + EPS) / (north_roll + EPS))
    out["gcf_north_peak"] = (north_mx + EPS) / (north + EPS)
    out["gcf_rel_north_city"] = np.log((north + EPS) / (mean["city"] + EPS))
    out["gcf_north_anom_lag1"] = out["gcf_north_anom"].shift(1)
    out["gcf_north_dlog_lag1"] = out["gcf_north_dlog"].shift(1)
    out["_city_mean"] = mean["city"]
    out["_north_mean"] = north
    out["_city_ratio"] = (mean["city"] + EPS) / (prev["city"] + EPS)
    out["_city_anom_ratio"] = (mean["city"] + EPS) / (roll28["city"] + EPS)
    out.index.name = "date"
    return out


class GeoscfFeatures(ExtraTablesTransformer):
    def fit(self, X, y=None):
        self._daily = daily_table(self.extra_tables["geoscf"])
        d = pd.to_datetime(X["date"], errors="coerce")
        sub = self._daily.reindex(d)
        self._city_ref = np.sort(sub["_city_mean"].dropna().values)
        self._north_ref = np.sort(sub["_north_mean"].dropna().values)
        if len(self._city_ref) == 0:
            self._city_ref = np.sort(self._daily["_city_mean"].dropna().values)
            self._north_ref = np.sort(self._daily["_north_mean"].dropna().values)
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        f = self._daily.reindex(d.values)
        f.index = X.index
        city_rank = np.searchsorted(self._city_ref, f["_city_mean"].values) / max(len(self._city_ref), 1)
        north_rank = np.searchsorted(self._north_ref, f["_north_mean"].values) / max(len(self._north_ref), 1)
        f["gcf_city_rank"] = np.where(f["_city_mean"].isna(), np.nan, city_rank)
        f["gcf_north_rank"] = np.where(f["_north_mean"].isna(), np.nan, north_rank)
        lag1 = pd.to_numeric(X["pm_lag1"], errors="coerce")
        m28 = pd.to_numeric(X["pm_mean28"], errors="coerce")
        f["gcf_persist_lag1"] = lag1 * f["_city_ratio"]
        f["gcf_persist_m28"] = m28 * f["_city_anom_ratio"]
        f = f.drop(columns=[c for c in f.columns if c.startswith("_")])
        up1 = pd.to_numeric(X["upstate_lag1"], errors="coerce")
        up2 = pd.to_numeric(X["upstate_lag2"], errors="coerce")
        wcos = pd.to_numeric(X["wind_dir_cos"], errors="coerce")
        wsin = pd.to_numeric(X["wind_dir_sin"], errors="coerce")
        f["up_excess1"] = up1 - lag1
        f["up_logratio1"] = np.log((up1 + 1.0) / (lag1.clip(lower=0) + 1.0))
        f["up_dlog"] = np.log((up1 + 1.0) / (up2 + 1.0))
        f["north_wind"] = wcos.clip(lower=0)
        f["nw_wind"] = ((wcos - wsin) / np.sqrt(2)).clip(lower=0)
        f["up_excess_x_north"] = f["up_excess1"].clip(lower=0) * f["north_wind"]
        f["up_excess_x_nw"] = f["up_excess1"].clip(lower=0) * f["nw_wind"]
        X = pd.concat([X, f], axis=1)
        return X.drop(columns=["date"], errors="ignore")

    def build_features(self, X, extra_tables):
        return X


pipeline = Pipeline([
    ("features", GeoscfFeatures(extra_tables=extra_tables)),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
            "PREPROCESS_TRANSFORMS": [
                {"name": name, "categorical_name": cat,
                 "append_original": False, "differentiable": False,
                 "global_transformer_name": None, "max_features_per_estimator": 2048,
                 "max_onehot_cardinality": None, "random_sign_flip_numericals": False}
                for name, cat in [
                    ("none", "ordinal"),
                    ("safepower", "ordinal_shuffled"),
                    ("squashing_scaler_default", "ordinal_shuffled"),
                    ("quantile_norm", "ordinal"),
                ]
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
    experiment_name="north_lag_anom",
    description="Add the D-1 GEOS-CF north-cells anomaly and D-1 day-over-day change: smoke forecast upstream yesterday that may reach the city on D. Otherwise identical to 013.",
    based_on="013_no_feature_signflip",
    single_fold=False,
    timeout=1800,
)
