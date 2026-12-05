"""Experiment: combo + no outlier clipping."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

class DateToYear(BaseEstimator, TransformerMixin):
    """Replace the date string (read as text) with a numeric fractional year."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        d = pd.to_datetime(X["date"], errors="coerce")
        X["year_frac"] = (d.dt.year + (d.dt.dayofyear - 1) / 365.25).astype(float)
        m, day = d.dt.month, d.dt.day
        # NYC fireworks: Independence Day (evening of Jul 4, carry-over to Jul 5) and New Year's
        fw = ((m == 7) & day.isin([4, 5])) | ((m == 1) & (day == 1))
        X["fireworks"] = fw.astype(float).where(d.notna(), np.nan)
        # Federal holidays: less traffic/commuting, behave like a Sunday
        hol = USFederalHolidayCalendar().holidays(start="1990-01-01", end="2060-12-31")
        X["holiday"] = d.dt.normalize().isin(hol).astype(float).where(d.notna(), np.nan)
        return X.drop(columns=["date"])


PIPE = {"append_original": False, "differentiable": False,
        "global_transformer_name": None, "max_features_per_estimator": 2048,
        "max_onehot_cardinality": None, "random_sign_flip_numericals": False}

pipeline = Pipeline([
    ("date", DateToYear()),
    ("model", get_model(
        "tabpfn-regressor",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {**PIPE, "name": "none", "categorical_name": "ordinal"},
                {**PIPE, "name": "safepower", "categorical_name": "ordinal_shuffled"},
            ],
            "REGRESSION_Y_PREPROCESS_TRANSFORMS": ["safepower"],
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
    experiment_name="holiday_flag",
    description="fireworks_flag + US federal holiday flag (fixed calendar): less traffic on holidays, which dow alone does not show.",
    based_on="012_fireworks_flag",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
