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
    ("geoscf", GeoscfFeatures(table=geoscf)),
        ("features", MyFeatures(extra_tables=extra_tables)),
        ("model", get_model("tabpfn-regressor")),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline


import numpy as np


class GeoscfFeatures(BaseEstimator, TransformerMixin):
    """GEOS-CF next-day PM2.5 forecast (issued the evening before D) as relative signals.

    GEOS-CF overestimates smoke, so the raw level is not used as the answer:
    features are changes vs the previous forecast, anomalies vs the forecast's
    own recent baseline, north-vs-city differences, and bias-rescaled versions
    (forecast ratio times observed PM). Per-date values come only from the
    lookup table (forecasts for D and earlier days), never from other rows of X.
    Rows before GEOS-CF coverage get NaN. Also drops the raw date column.
    """

    def __init__(self, table=None):
        self.table = table

    def _daily(self):
        g = self.table
        piv_mean = g.groupby(["date", "cell"]).pm25_rh35_gcc.mean().unstack()
        piv_max = g.groupby(["date", "cell"]).pm25_rh35_gcc.max().unstack()
        piv_mean.index = pd.to_datetime(piv_mean.index)
        piv_max.index = pd.to_datetime(piv_max.index)
        full = pd.date_range(piv_mean.index.min(), piv_mean.index.max(), freq="D")
        piv_mean = piv_mean.reindex(full)
        piv_max = piv_max.reindex(full)
        f = pd.DataFrame(index=full)
        eps = 1.0
        city = piv_mean["city"]
        north = piv_mean.drop(columns="city")
        f["gcf_city_logmean"] = np.log(city + eps)
        f["gcf_city_logmax"] = np.log(piv_max["city"] + eps)
        prev = city.shift(1)
        f["gcf_city_logratio_prev"] = np.log((city + eps) / (prev + eps))
        base28 = city.shift(1).rolling(28, min_periods=7).median()
        f["gcf_city_loganom28"] = np.log((city + eps) / (base28 + eps))
        for c in north.columns:
            f[f"gcf_{c}_minus_city_log"] = np.log((north[c] + eps) / (city + eps))
            nb = north[c].shift(1).rolling(28, min_periods=7).median()
            f[f"gcf_{c}_loganom28"] = np.log((north[c] + eps) / (nb + eps))
        nmax = north.max(axis=1)
        f["gcf_north_max_loganom28"] = np.log(
            (nmax + eps) / (nmax.shift(1).rolling(28, min_periods=7).median() + eps))
        f["gcf_north_prev_logmax"] = np.log(nmax.shift(1) + eps)
        for c in north.columns:
            f[f"gcf_{c}_logratio_prev"] = np.log((north[c] + eps) / (north[c].shift(1) + eps))
        f["gcf_north_max_logratio_prev"] = np.log((nmax + eps) / (nmax.shift(1) + eps))
        f["_gcf_north_ratio_prev"] = (nmax + eps) / (nmax.shift(1) + eps)
        # city forecast over local daytime hours (UTC 10-23, about 06-19 EDT/05-18 EST)
        day = g[(g.cell == "city") & (g.hour >= 10)].groupby("date").pm25_rh35_gcc.mean()
        day.index = pd.to_datetime(day.index)
        day = day.reindex(full)
        f["gcf_city_day_loganom28"] = np.log((day + eps) / (base28 + eps))
        f["_gcf_city_ratio_prev"] = (city + eps) / (prev + eps)
        f["_gcf_city_ratio_base"] = (city + eps) / (base28 + eps)
        f["_gcf_city_mean28"] = city.shift(1).rolling(28, min_periods=7).mean()
        f["_gcf_city"] = city
        # rank of the forecast among the previous 60 days of forecasts (past only)
        for name, ser in [("city", city), ("north_max", nmax)]:
            hist = np.column_stack([ser.shift(k).values for k in range(1, 61)])
            cnt = np.sum(~np.isnan(hist), axis=1)
            below = np.sum(hist < ser.values[:, None], axis=1)
            r = np.where(cnt >= 14, below / np.maximum(cnt, 1), np.nan)
            r[np.isnan(ser.values)] = np.nan
            f[f"gcf_{name}_rank60"] = r
        return f

    def fit(self, X, y=None):
        self.daily_ = self._daily()
        # quantile mapping learned on the training rows: GEOS-CF city forecast
        # percentile -> observed PM2.5 at the same percentile
        self.qm_x_ = None
        if y is not None:
            d = pd.to_datetime(X["date"], errors="coerce")
            g = self.daily_["_gcf_city"].reindex(d.values).values
            yy = np.asarray(y, dtype=float)
            ok = ~np.isnan(g) & ~np.isnan(yy)
            if ok.sum() >= 50:
                qs = np.linspace(0, 1, 101)
                self.qm_x_ = np.quantile(g[ok], qs)
                self.qm_y_ = np.quantile(yy[ok], qs)
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        f = self.daily_.reindex(d.values)
        f.index = X.index
        pm1 = X["pm_lag1"].astype(float)
        out = X.drop(columns=["date"])
        for c in f.columns:
            if not c.startswith("_"):
                out[c] = f[c].values
        if self.qm_x_ is not None:
            g = f["_gcf_city"].values
            qm = np.interp(g, self.qm_x_, self.qm_y_)
            out["gcf_city_qmapped"] = np.where(np.isnan(g), np.nan, qm)
        else:
            out["gcf_city_qmapped"] = np.nan
        # bias-rescaled forecasts: observed level times forecast change
        out["gcf_persist_scaled"] = pm1 * f["_gcf_city_ratio_prev"].clip(0.1, 10)
        out["gcf_mean28_scaled"] = X["pm_mean28"] * f["_gcf_city_ratio_base"].clip(0.1, 20)
        out["gcf_bias28_corrected"] = f["_gcf_city"] * X["pm_mean28"] / f["_gcf_city_mean28"]
        out["upstate_scaled_by_gcf_north"] = X["upstate_lag1"] * f["_gcf_north_ratio_prev"].clip(0.1, 10)
        out["upstate_vs_gcf_north_prev"] = np.log(
            (X["upstate_lag1"] + 1) / (np.exp(f["gcf_north_prev_logmax"]) ))
        return out


class DropDate(BaseEstimator, TransformerMixin):
    """Forecast days always come after the training days: date is not a feature."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=["date"], errors="ignore")


from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
geoscf = load_table("<repo>/runs/p3/2024-06_framed/sessions/5970d6/work/data/geoscf.csv")
extra_tables = {"geoscf": geoscf}

pipeline = Pipeline([
    ("geoscf", GeoscfFeatures(table=geoscf)),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "OUTLIER_REMOVAL_STD": None,
            "REGRESSION_TARGET_SIGN_FLIP": False,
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
    experiment_name="geoscf_north_change",
    description="geoscf_ranks + day-to-day change of the GEOS-CF north-cell forecasts (log ratio to the previous forecast per cell and for the max), upstate_lag1 rescaled by the north-max forecast change, and the city forecast anomaly over local daytime hours.",
    based_on="012_geoscf_ranks",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
