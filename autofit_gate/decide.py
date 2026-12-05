"""The deployment rule, fixed in prereg/PREREGISTRATION.md before any session ran.

Deploy Autofit's final model if its lockbox gain is positive and either its CV gain is not
concentrated in a few days or the lockbox interval says the gain is real. Otherwise keep plain
TabPFN. Exit code 0 deploys, 3 keeps the baseline.
"""
from __future__ import annotations

import numpy as np

CONCENTRATION_LIMIT = 0.50     # share of the CV gain from the top 1% of validation days
TOP_SHARE = 0.01
BOOTSTRAP = 2000
BLOCK_DAYS = 7
LEVEL = 0.90
DEPLOY, KEEP_BASELINE = 0, 3


def concentration(err_base: np.ndarray, err_model: np.ndarray, top: float = TOP_SHARE) -> float | None:
    """Share of the squared-error reduction that comes from the top `top` share of rows.

    Rows are ranked by how much the model reduced their squared error. None when the model
    did not reduce the total squared error (no gain to explain).
    """
    contrib = err_base ** 2 - err_model ** 2
    total = contrib.sum()
    if total <= 0:
        return None
    k = max(1, int(np.ceil(top * len(contrib))))
    return float(np.sort(contrib)[::-1][:k].sum() / total)


def rmse(e: np.ndarray) -> float:
    return float(np.sqrt(np.mean(e ** 2)))


def lockbox_gain(err_base: np.ndarray, err_model: np.ndarray) -> float:
    """Relative RMSE gain over the baseline on the lockbox: positive when the model is better."""
    return 1.0 - rmse(err_model) / rmse(err_base)


def block_bootstrap(err_base: np.ndarray, err_model: np.ndarray, block: int = BLOCK_DAYS,
                    n: int = BOOTSTRAP, level: float = LEVEL, seed: int = 0) -> tuple[float, float]:
    """Interval of the lockbox gain, resampling whole weeks of consecutive days."""
    rng = np.random.default_rng(seed)
    m = len(err_base)
    starts = np.arange(0, m - block + 1)
    n_blocks = int(np.ceil(m / block))
    gains = np.empty(n)
    for i in range(n):
        idx = (rng.choice(starts, size=n_blocks)[:, None] + np.arange(block)[None, :]).ravel()[:m]
        gains[i] = lockbox_gain(err_base[idx], err_model[idx])
    lo, hi = np.quantile(gains, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def decide(cv_err_base: np.ndarray, cv_err_model: np.ndarray,
           lock_err_base: np.ndarray, lock_err_model: np.ndarray) -> dict:
    gain = lockbox_gain(lock_err_base, lock_err_model)
    conc = concentration(cv_err_base, cv_err_model)
    lo, hi = block_bootstrap(lock_err_base, lock_err_model)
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
    return {
        "deploy": "autofit" if deploy else "tabpfn",
        "exit_code": DEPLOY if deploy else KEEP_BASELINE,
        "reason": why,
        "lockbox_gain": gain,
        "lockbox_gain_interval": [lo, hi],
        "cv_gain_concentration": conc,
        "rule": {"concentration_limit": CONCENTRATION_LIMIT, "top_share": TOP_SHARE,
                 "bootstrap": BOOTSTRAP, "block_days": BLOCK_DAYS, "level": LEVEL},
    }
