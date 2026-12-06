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


class SeasonalAnomaly(BaseEstimator, TransformerMixin):
    """Seasonal norms learned in fit() over 12 day-of-year bins.

    The bin comes from doy_sin/doy_cos. fit() stores per-bin means of the
    target, pm_lag1 and upstate_lag1 from the training rows; transform()
    looks them up (global mean for an unseen/missing bin) and adds anomalies.
    """

    N_BINS = 12

    def _bin(self, X):
        s = pd.to_numeric(X["doy_sin"], errors="coerce").to_numpy(dtype=float)
        c = pd.to_numeric(X["doy_cos"], errors="coerce").to_numpy(dtype=float)
        ang = np.mod(np.arctan2(s, c), 2 * np.pi)
        b = np.floor(ang / (2 * np.pi) * self.N_BINS)
        b = np.where(np.isfinite(b), np.clip(b, 0, self.N_BINS - 1), -1)
        return b.astype(int)

    def fit(self, X, y=None):
        b = self._bin(X)
        frame = pd.DataFrame({
            "b": b,
            "y": np.asarray(y, dtype=float) if y is not None else np.nan,
            "pm": pd.to_numeric(X["pm_lag1"], errors="coerce").to_numpy(dtype=float),
            "up": pd.to_numeric(X["upstate_lag1"], errors="coerce").to_numpy(dtype=float),
        })
        frame = frame[frame["b"] >= 0]
        self.global_ = frame[["y", "pm", "up"]].mean().to_dict()
        self.norms_ = {k: frame.groupby("b")[k].mean().to_dict() for k in ["y", "pm", "up"]}
        return self

    def transform(self, X):
        X = X.copy()
        b = self._bin(X)
        look = lambda k: np.array([self.norms_[k].get(int(v), self.global_[k]) for v in b], dtype=float)
        y_n, pm_n, up_n = look("y"), look("pm"), look("up")
        pm1 = pd.to_numeric(X["pm_lag1"], errors="coerce").to_numpy(dtype=float)
        up1 = pd.to_numeric(X["upstate_lag1"], errors="coerce").to_numpy(dtype=float)
        X["season_pm_norm"] = y_n
        X["pm1_season_anom"] = pm1 - pm_n
        X["up1_season_anom"] = up1 - up_n
        return X


pipeline = Pipeline([
    ("drop_date", DropDate()),
    ("smoke", SmokeTransport()),
    ("season", SeasonalAnomaly()),
    ("model", get_model("tabpfn-regressor", softmax_temperature=0.9)),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="regression",
    metric="rmse",
    experiment_name="seasonal_anomaly",
    description="On top of temp09: seasonal norms learned in fit() over 12 day-of-year bins (training-row mean of PM2.5) plus pm_lag1 and upstate_lag1 anomalies vs their seasonal means (upstate far above its seasonal level flags smoke).",
    based_on="013_temp09",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
