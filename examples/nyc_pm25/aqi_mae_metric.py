"""Autofit metric file: mean absolute error in US AQI points (the scale of the public air-quality alert).

The daily PM2.5 forecast is read by the public as an AQI category, so an error of 10 µg/m³ on a
smoky day (index 150 to 170) matters less than one on a clean day (index 30 to 70, Good to
Moderate). Breakpoints: EPA, February 2024 (the same table as autofit_gate/metrics.py; this file
is copied into the session, so it carries its own). Absolute error: the session predicts the
median of TabPFN's predictive distribution.
"""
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
