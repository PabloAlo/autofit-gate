"""P2's control (prereg/PREREGISTRATION_v2.md): plain TabPFN with two GEOS-CF columns, no Autofit.

    python -m examples.nyc_pm25.p2_control [--dry-run]

The city cell's forecast for day D (issued at 12z on D-1), as its daily mean and maximum, joined to
the 3,759 days given to Autofit and to the held-out year (empty where the table has no row: before
2020-04-25 and after 2025-12-31). Plain TabPFN-4 (server defaults) is fit on all the selection
rows and predicts the held-out year: one API call. A second call does the same without the two
columns (same features otherwise, no date), so the pair isolates the columns. A third fits on the
validation design's training rows (fold -1) and predicts its validation rows (fold 0), for the CV
side. Writes runs/nyc_pm25_geoscf/control/.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from autofit_gate import metrics as M

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs" / "nyc_pm25_geoscf"
OUT = RUN / "control"
TABLE = ROOT / "tables" / "geoscf_nyc.csv"


def client():
    import tabpfn_client as tc
    token = os.environ.get("TABPFN_TOKEN")
    if not token:
        token = Path(os.environ.get("TABPFN_TOKEN_FILE", "~/.config/priorlabs/token")).expanduser().read_text().strip()
    tc.set_access_token(token)
    return tc


def city_columns() -> pd.DataFrame:
    t = pd.read_csv(TABLE)
    c = t[t["cell"] == "city"].groupby("date")["pm25_rh35_gcc"].agg(["mean", "max"])
    return c.rename(columns={"mean": "geoscf_city_mean", "max": "geoscf_city_max"}).reset_index()


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    cols = city_columns()
    sel = pd.read_csv(RUN / "selection_holdout.csv").merge(cols, on="date", how="left")
    lock = pd.read_csv(RUN / "lockbox.csv").merge(cols, on="date", how="left")
    feats = [c for c in sel.columns if c not in ("pm25", "fold", "date")]
    base = [c for c in feats if not c.startswith("geoscf_")]
    tc = client()
    est = tc.estimate_cost(sel[feats], lock[feats], model_version="v4", operation="predict").estimated_cost
    print(f"{len(sel):,} selection rows ({sel['geoscf_city_mean'].notna().sum():,} with GEOS-CF), "
          f"{len(lock):,} held-out ({lock['geoscf_city_mean'].notna().sum():,} with GEOS-CF); {est:,} credits per call")
    if a.dry_run:
        return {"estimate_per_call": est}
    from tabpfn_client import TabPFNRegressor
    OUT.mkdir(parents=True, exist_ok=True)
    preds = {}
    for name, (Xa, ya, Xb) in {
        "lockbox": (sel[feats], sel["pm25"], lock[feats]),
        "lockbox_without_columns": (sel[base], sel["pm25"], lock[base]),
        "fold0": (sel.loc[sel["fold"] == -1, feats], sel.loc[sel["fold"] == -1, "pm25"],
                  sel.loc[sel["fold"] == 0, feats]),
    }.items():
        f = OUT / f"pred_{name}.npy"
        if f.exists():
            preds[name] = np.load(f)
            continue
        model = TabPFNRegressor.create_default_for_version("v4", random_state=0)
        model.fit(Xa, ya.to_numpy(float))
        preds[name] = np.asarray(model.predict(Xb), dtype=float)
        np.save(f, preds[name])
    res = {"features": feats, "credits_estimate_per_call": est,
           "lockbox_rmse": M.RMSE.score(lock["pm25"], preds["lockbox"]),
           "lockbox_rmse_without_columns": M.RMSE.score(lock["pm25"], preds["lockbox_without_columns"]),
           "fold0_rmse": M.RMSE.score(sel.loc[sel["fold"] == 0, "pm25"], preds["fold0"])}
    pd.DataFrame({"date": lock["date"], "pm25": lock["pm25"], "control": preds["lockbox"],
                  "control_without_columns": preds["lockbox_without_columns"]}).to_csv(
        OUT / "control_lockbox.csv", index=False)
    (OUT / "control.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "features"}, indent=1))
    return res


if __name__ == "__main__":
    main()
