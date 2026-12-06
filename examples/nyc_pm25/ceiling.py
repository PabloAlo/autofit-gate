"""TabPFN's ceiling on an unseen extreme, and a target relative to yesterday (pre-registration v2, issue pilot).

    TABPFN_TOKEN=... python -m examples.nyc_pm25.ceiling [--dry-run]

Plain TabPFN-4 (server defaults, median of the predictive distribution) trained on 2015-02-01 to
2022-12-31 and scored on 2023, the year of the Canadian smoke, twice: with the target as it is, and
with z = log((pm25 + 1) / (pm_lag1 + 1)), turned back with (pm_lag1 + 1) * exp(z) - 1 (a median
stays a median through that map). Three daily means of the training years are negative (instrument
noise, down to -1.45 µg/m³) and log(y + 1) fails below -1, so the transform reads negative values as
0 (a deviation from the pre-registered formula, recorded in the output).
Features: every column but the target and the date. Two API calls; each arm's forecasts are saved
as soon as they arrive. Writes runs/ceiling/ceiling.json and the 2023 forecasts.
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
OUT = ROOT / "runs" / "ceiling"
TRAIN_END, TEST_YEAR = "2022-12-31", "2023"


def client():
    import tabpfn_client as tc
    token = os.environ.get("TABPFN_TOKEN")
    if not token:
        token = Path(os.environ.get("TABPFN_TOKEN_FILE", "~/.config/priorlabs/token")).expanduser().read_text().strip()
    tc.set_access_token(token)
    return tc


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    df = pd.read_csv(ROOT / "data" / "nyc_pm25.csv")
    tr = df[df["date"] <= TRAIN_END].reset_index(drop=True)
    te = df[df["date"].str.startswith(TEST_YEAR)].reset_index(drop=True)
    feats = [c for c in df.columns if c not in ("pm25", "date")]
    tc = client()
    est = tc.estimate_cost(tr[feats], te[feats], model_version="v4", operation="predict").estimated_cost
    print(f"train {len(tr):,} rows (max pm25 {tr['pm25'].max():.1f}), test {len(te):,}; {est:,} credits per call")
    if a.dry_run:
        return {"estimate_per_call": est}
    from tabpfn_client import TabPFNRegressor
    pos = lambda v: np.clip(np.asarray(v, dtype=float), 0.0, None)
    targets = {
        "level": (tr["pm25"].to_numpy(float), lambda z: z),
        "relative": (np.log((pos(tr["pm25"]) + 1) / (pos(tr["pm_lag1"]) + 1)),
                     lambda z: (pos(te["pm_lag1"]) + 1) * np.exp(z) - 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    preds = {}
    for name, (y, back) in targets.items():
        f = OUT / f"pred_{name}.npy"
        if f.exists():                                   # paid for already: do not ask again
            preds[name] = np.load(f)
            continue
        model = TabPFNRegressor.create_default_for_version("v4", random_state=0)
        model.fit(tr[feats], y)
        preds[name] = back(np.asarray(model.predict(te[feats], output_type="median"), dtype=float))
        np.save(f, preds[name])
    y = te["pm25"].to_numpy(float)
    smoke = te["date"].between("2023-06-06", "2023-06-09").to_numpy()
    res = {"train_rows": int(len(tr)), "train_max_pm25": float(tr["pm25"].max()), "test_rows": int(len(te)),
           "credits_estimate_per_call": est, "features": feats,
           "deviation": "daily means below 0 read as 0 inside the relative transform only",
           "train_days_below_zero": int((tr["pm25"] < 0).sum())}
    for name, pr in preds.items():
        res[name] = {"rmse_2023": M.RMSE.score(y, pr), "aqi_mae_2023": M.AQI_MAE.score(y, pr),
                     "rmse_2023_without_6_to_9_june": M.RMSE.score(y[~smoke], pr[~smoke]),
                     "aqi_mae_2023_without_6_to_9_june": M.AQI_MAE.score(y[~smoke], pr[~smoke]),
                     "max_forecast_2023": float(pr.max())}
    res["smoke_days"] = [{"date": d, "measured": float(m), "day_before": float(l),
                          "level": float(pl), "relative": float(pr)}
                         for d, m, l, pl, pr in zip(te["date"][smoke], y[smoke], te["pm_lag1"][smoke],
                                                    preds["level"][smoke], preds["relative"][smoke])]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ceiling.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"date": te["date"], "pm25": y, "pm_lag1": te["pm_lag1"], **preds}).to_csv(
        OUT / "forecasts_2023.csv", index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "features"}, indent=2))
    return res


if __name__ == "__main__":
    main()
