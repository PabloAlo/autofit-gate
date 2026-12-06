"""The loss the gate audits and decides with: RMSE (the default), MAE, or the error in AQI points.

Every metric is a per-row loss plus a way to reduce the losses to one score (lower is better), so
the gain over the baseline, the share of it that comes from a few days and its block-bootstrap
interval are computed the same way for all of them:

    rmse      squared error per day, score = its root mean
    mae       absolute error per day, score = its mean
    aqi_mae   absolute error in US AQI points per day, score = its mean

With `rmse` the gate is exactly what prereg/PREREGISTRATION.md fixed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

# The US Air Quality Index for 24-hour PM2.5 (µg/m³), as revised by the EPA in February 2024
# (fact sheet "Final Updates to the Air Quality Index for Particulate Matter"): Good 0-9.0,
# Moderate 9.1-35.4, Unhealthy for Sensitive Groups 35.5-55.4, Unhealthy 55.5-125.4,
# Very Unhealthy 125.5-225.4, Hazardous from 225.5 (index 301-500, to 325.4 in 40 CFR 58 App. G).
# Linear within each band: a continuous version of the official formula, which truncates the
# concentration to 0.1 µg/m³ and rounds the index to a whole number.
PM25_BREAKPOINTS = np.array([0.0, 9.0, 35.4, 55.4, 125.4, 225.4, 325.4])
AQI_VALUES = np.array([0.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0])


def pm25_to_aqi(c) -> np.ndarray:
    return np.interp(np.clip(np.asarray(c, dtype=float), 0.0, None), PM25_BREAKPOINTS, AQI_VALUES)


@dataclass(frozen=True)
class Metric:
    name: str
    row_loss: Callable[[np.ndarray, np.ndarray], np.ndarray]   # (y, prediction) -> loss of each row
    reduce: Callable[[np.ndarray], float]                       # losses -> score, lower is better

    def losses(self, y, pred) -> np.ndarray:
        return self.row_loss(np.asarray(y, dtype=float), np.asarray(pred, dtype=float))

    def score(self, y, pred) -> float:
        return self.reduce(self.losses(y, pred))


def _root_mean(losses: np.ndarray) -> float:
    return float(np.sqrt(np.mean(losses)))


def _mean(losses: np.ndarray) -> float:
    return float(np.mean(losses))


RMSE = Metric("rmse", lambda y, p: (p - y) ** 2, _root_mean)
MAE = Metric("mae", lambda y, p: np.abs(p - y), _mean)
AQI_MAE = Metric("aqi_mae", lambda y, p: np.abs(pm25_to_aqi(p) - pm25_to_aqi(y)), _mean)
METRICS = {m.name: m for m in (RMSE, MAE, AQI_MAE)}


def get(name: str | Metric) -> Metric:
    if isinstance(name, Metric):
        return name
    try:
        return METRICS[name]
    except KeyError:
        raise ValueError(f"unknown gate metric {name!r}; one of {sorted(METRICS)}") from None
