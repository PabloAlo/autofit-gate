"""The deployment rule, fixed in prereg/PREREGISTRATION.md before any session ran.

Deploy Autofit's final model if its lockbox gain is positive and either its CV gain is not
concentrated in a few days or the lockbox interval says the gain is real. Otherwise keep plain
TabPFN. Exit code 0 deploys, 3 keeps the baseline.

The gains are measured with the gate's metric (`autofit_gate.metrics`): RMSE unless the run says
otherwise (prereg/PREREGISTRATION_v2.md adds the error in AQI points). The rule is the same for
every metric; with RMSE it gives exactly the decisions of the first study.
"""
from __future__ import annotations

import numpy as np

from . import metrics as M

CONCENTRATION_LIMIT = 0.50     # share of the CV gain from the top 1% of validation days
TOP_SHARE = 0.01
BOOTSTRAP = 2000
BLOCK_DAYS = 7
LEVEL = 0.90
DEPLOY, KEEP_BASELINE = 0, 3


# --- any metric, from the loss of each row -------------------------------------------------

def gain_from_losses(loss_base: np.ndarray, loss_model: np.ndarray, metric=M.RMSE) -> float:
    """Relative gain over the baseline: positive when the model's score is lower (better)."""
    m = M.get(metric)
    return 1.0 - m.reduce(loss_model) / m.reduce(loss_base)


def concentration_from_losses(loss_base: np.ndarray, loss_model: np.ndarray,
                              top: float = TOP_SHARE) -> float | None:
    """Share of the total loss reduction that comes from the top `top` share of rows.

    Rows are ranked by how much the model reduced their loss. None when the model did not
    reduce the total loss (no gain to explain).
    """
    contrib = np.asarray(loss_base) - np.asarray(loss_model)
    total = contrib.sum()
    if total <= 0:
        return None
    k = max(1, int(np.ceil(top * len(contrib))))
    return float(np.sort(contrib)[::-1][:k].sum() / total)


def bootstrap_from_losses(loss_base: np.ndarray, loss_model: np.ndarray, metric=M.RMSE,
                          block: int = BLOCK_DAYS, n: int = BOOTSTRAP, level: float = LEVEL,
                          seed: int = 0) -> tuple[float, float]:
    """Interval of the gain, resampling whole weeks of consecutive days."""
    m = M.get(metric)
    rng = np.random.default_rng(seed)
    size = len(loss_base)
    starts = np.arange(0, size - block + 1)
    n_blocks = int(np.ceil(size / block))
    gains = np.empty(n)
    for i in range(n):
        idx = (rng.choice(starts, size=n_blocks)[:, None] + np.arange(block)[None, :]).ravel()[:size]
        gains[i] = 1.0 - m.reduce(loss_model[idx]) / m.reduce(loss_base[idx])
    lo, hi = np.quantile(gains, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


# --- RMSE on errors (prediction minus truth), as in the first study ---------------------------

def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


def concentration(err_base: np.ndarray, err_model: np.ndarray, top: float = TOP_SHARE) -> float | None:
    """Share of the squared-error reduction that comes from the top `top` share of rows."""
    return concentration_from_losses(err_base ** 2, err_model ** 2, top)


def lockbox_gain(err_base: np.ndarray, err_model: np.ndarray) -> float:
    """Relative RMSE gain over the baseline on the lockbox: positive when the model is better."""
    return 1.0 - rmse(err_model) / rmse(err_base)


def block_bootstrap(err_base: np.ndarray, err_model: np.ndarray, block: int = BLOCK_DAYS,
                    n: int = BOOTSTRAP, level: float = LEVEL, seed: int = 0) -> tuple[float, float]:
    """Interval of the lockbox RMSE gain, resampling whole weeks of consecutive days."""
    return bootstrap_from_losses(err_base ** 2, err_model ** 2, M.RMSE, block, n, level, seed)


# --- the rule ---------------------------------------------------------------------------------

def _losses(metric: M.Metric, err: np.ndarray, y: np.ndarray | None) -> np.ndarray:
    """Row losses from errors; any metric but RMSE and MAE needs the truth (pred = y + err)."""
    if metric is M.RMSE:
        return err ** 2
    if metric is M.MAE:
        return np.abs(err)
    if y is None:
        raise ValueError(f"the {metric.name} gate needs the true values, not only the errors")
    return metric.losses(y, y + err)


def decide(cv_err_base: np.ndarray, cv_err_model: np.ndarray,
           lock_err_base: np.ndarray, lock_err_model: np.ndarray,
           metric: str | M.Metric = "rmse", cv_y: np.ndarray | None = None,
           lock_y: np.ndarray | None = None) -> dict:
    m = M.get(metric)
    lb, lm = _losses(m, lock_err_base, lock_y), _losses(m, lock_err_model, lock_y)
    cb, cm = _losses(m, cv_err_base, cv_y), _losses(m, cv_err_model, cv_y)
    gain = gain_from_losses(lb, lm, m)
    conc = concentration_from_losses(cb, cm)
    lo, hi = bootstrap_from_losses(lb, lm, m)
    concentrated = conc is not None and conc > CONCENTRATION_LIMIT
    deploy = gain > 0 and (not concentrated or lo > 0)
    if gain <= 0:
        why = "Autofit's model is not better than plain TabPFN on the lockbox"
    elif concentrated and lo <= 0:
        why = (f"{conc:.0%} of the CV gain comes from the top 1% of validation days and the "
               f"lockbox interval [{lo:+.1%}, {hi:+.1%}] includes zero")
    elif concentrated:
        why = f"the CV gain is concentrated ({conc:.0%}) but the lockbox interval is above zero"
    else:
        why = "the lockbox gain is positive and the CV gain is spread over many days"
    if m is not M.RMSE:
        why += f" ({m.name})"
    return {
        "deploy": "autofit" if deploy else "tabpfn",
        "exit_code": DEPLOY if deploy else KEEP_BASELINE,
        "reason": why,
        "metric": m.name,
        "lockbox_gain": gain,
        "lockbox_gain_interval": [lo, hi],
        "cv_gain_concentration": conc,
        "rule": {"concentration_limit": CONCENTRATION_LIMIT, "top_share": TOP_SHARE,
                 "bootstrap": BOOTSTRAP, "block_days": BLOCK_DAYS, "level": LEVEL},
    }
