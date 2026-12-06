"""Autofit metric file: mean absolute error in US AQI points (the scale of the public air-quality alert)."""
import numpy as np

NAME = "aqi_mae"
GREATER_IS_BETTER = False
DESCRIPTION = ("Mean absolute error in US AQI points: PM2.5 (ug/m3) mapped to the EPA 2024 index "
               "(0-9.0 Good, to 35.4 Moderate, to 55.4 Unhealthy for Sensitive Groups, to 125.4 "
               "Unhealthy), linear within each band. Lower is better.")
OUTPUT_TYPE = "median"

_C = np.array([0.0, 9.0, 35.4, 55.4, 125.4, 225.4, 325.4])
_I = np.array([0.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0])


def _aqi(c):
    return np.interp(np.clip(np.asarray(c, dtype=float), 0.0, None), _C, _I)


def score(y_true, y_pred, y_proba, y_train=None):
    return float(np.mean(np.abs(_aqi(y_pred) - _aqi(y_true))))
