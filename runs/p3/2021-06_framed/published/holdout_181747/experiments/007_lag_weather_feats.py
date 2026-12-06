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


class LagWeather(BaseEstimator, TransformerMixin):
    """Row-wise persistence anomalies and stagnation / washout weather."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        n = lambda c: pd.to_numeric(X[c], errors="coerce")
        pm1, pm2, m7, m28 = n("pm_lag1"), n("pm_lag2"), n("pm_mean7"), n("pm_mean28")
        X["pm_d1"] = pm1 - pm2
        X["pm1_minus_m7"] = pm1 - m7
        X["pm1_minus_m28"] = pm1 - m28
        X["m7_minus_m28"] = m7 - m28
        X["pm_std7"] = X[[f"pm_lag{i}" for i in range(1, 8)]].apply(pd.to_numeric, errors="coerce").std(axis=1)
        wind = n("wind_max")
        X["dtr"] = n("tmax") - n("tmin")
        X["stagnation"] = X["dtr"] / (wind + 1.0)
        X["dtmax"] = n("tmax") - n("tmax_lag1")
        X["dwind"] = wind - n("wind_max_lag1")
        X["log_precip"] = np.log1p(n("precip").clip(lower=0))
        X["precip_2d"] = n("precip").clip(lower=0) + n("precip_lag1").clip(lower=0)
        X["pm1_over_wind"] = pm1 / (wind + 1.0)
        return X


pipeline = Pipeline([
    ("drop_date", DropDate()),
    ("smoke", SmokeTransport()),
    ("lagwx", LagWeather()),
    ("model", get_model("tabpfn-regressor")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="lag_weather_feats",
    description="On top of upstate_wind_feats: PM persistence anomalies (lag1-lag2, lag1-mean7, lag1-mean28, mean7-mean28, std of 7 lags) and stagnation/washout weather (diurnal range, range/wind, tmax and wind change vs D-1, log precip, 2-day precip, lag1/wind).",
    based_on="006_upstate_wind_feats",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
