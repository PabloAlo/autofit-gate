"""Carve the lockbox off the latest rows and write the `fold` column of a validation design.

holdout   the latest share of the selection rows validate (fold 0), the rest only train (-1):
          Autofit's recommended setup for rows in time order
years     one fold per calendar year; Autofit trains each fold on every other year
forward   the years from `first_year` on are folds 0, 1, ...; earlier rows only train (-1);
          start Autofit with `--fold-order time` so each fold trains on earlier years only
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DESIGNS = ("holdout", "years", "forward")


def split(df: pd.DataFrame, time_col: str, lockbox_start: str, design: str,
          holdout_share: float = 0.2, first_year: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, not {design!r}")
    df = df.assign(_t=pd.to_datetime(df[time_col])).sort_values("_t", kind="stable")
    start = pd.Timestamp(lockbox_start)
    sel = df[df["_t"] < start].copy()
    lock = df[df["_t"] >= start].drop(columns="_t")
    years = sel["_t"].dt.year.to_numpy()
    if design == "holdout":
        n0 = int(round(len(sel) * holdout_share))
        fold = np.full(len(sel), -1)
        fold[len(sel) - n0:] = 0
    elif design == "years":
        fold = years - years.min()
    else:
        if first_year is None:
            raise ValueError("the forward design needs first_year (the first validated year)")
        fold = np.where(years < first_year, -1, years - first_year)
    sel["fold"] = fold.astype(int)
    return sel.drop(columns="_t"), lock


def describe(sel: pd.DataFrame, lock: pd.DataFrame, time_col: str, design: str) -> dict:
    folds = {}
    for f, g in sel.groupby("fold"):
        folds[int(f)] = {"rows": int(len(g)), "from": str(g[time_col].min()), "to": str(g[time_col].max())}
    return {
        "design": design,
        "fold_order": "time" if design == "forward" else "any",
        "selection_rows": int(len(sel)), "lockbox_rows": int(len(lock)),
        "lockbox": [str(lock[time_col].min()), str(lock[time_col].max())],
        "folds": folds,
    }


def write(df: pd.DataFrame, out_dir: Path, time_col: str, lockbox_start: str, design: str,
          **kw) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sel, lock = split(df, time_col, lockbox_start, design, **kw)
    sel.to_csv(out_dir / f"selection_{design}.csv", index=False)
    lock.to_csv(out_dir / "lockbox.csv", index=False)
    info = describe(sel, lock, time_col, design)
    (out_dir / f"split_{design}.json").write_text(json.dumps(info, indent=2))
    return info
