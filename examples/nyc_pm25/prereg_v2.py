"""The outcomes of prereg/PREREGISTRATION_v2.md, from the run files (no API calls).

    python -m examples.nyc_pm25.prereg_v2          # writes runs/prereg_v2.json and prints it

P1: the session scored in AQI points (runs/nyc_pm25_aqi), against its rule. Also, labelled as a
diagnostic found after the session: the one change that separates experiment 002 from 006.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from autofit_gate import metrics as M
from autofit_gate.decide import bootstrap_from_losses, gain_from_losses

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"


def _rho(table: pd.DataFrame) -> dict:
    t = table[table["experiment"] != "001_baseline"].dropna(subset=["cv_gain", "lockbox_gain"])
    r = spearmanr(t["cv_gain"], t["lockbox_gain"])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "experiments": int(len(t))}


def p1() -> dict:
    out = RUNS / "nyc_pm25_aqi"
    sid = (out / "session_holdout.txt").read_text().strip()
    audit = out / "audit_holdout"
    table = pd.read_csv(audit / "experiments.csv")
    decision = json.loads((audit / "decision.json").read_text())
    z = np.load(audit / "final_errors.npz")
    rmse_gain = gain_from_losses(z["lock_base"] ** 2, z["lock_model"] ** 2, M.RMSE)
    rmse_ci = bootstrap_from_losses(z["lock_base"] ** 2, z["lock_model"] ** 2, M.RMSE)
    rho_aqi = _rho(table)
    rho_rmse = _rho(pd.read_csv(RUNS / "nyc_pm25" / "audit_holdout" / "experiments.csv"))
    gain = decision["lockbox_gain"]
    p1a, p1b = rho_aqi["rho"] >= 0.3, gain >= -0.02
    rule = ("AQI-MAE becomes the metric of the example, the gate and P3" if p1a and p1b else
            "AQI-MAE adopted anyway: CV and lockbox agree, and both say plain TabPFN" if p1a else
            "null result: RMSE stays, with AQI-MAE as a second column")
    final = json.loads(next((out / "published").glob("holdout_*/final_model.json")).read_text())
    pub = next((out / "published").glob("holdout_*/experiments"))
    with_trend = {name: "t_years" in (pub / f"{name}.py").read_text() for name in final["weights"]}
    e = table.set_index("experiment")
    one_change = {name: {"cv_gain": float(e.loc[name, "cv_gain"]), "lockbox_gain": float(e.loc[name, "lockbox_gain"])}
                  for name in ["002_portfolio_preprocess", "006_date_to_time_index"]}
    return {
        "session": sid, "metric": "aqi_mae",
        "P1a": {"rule": "Spearman rho(CV gain, lockbox gain) >= +0.3", **rho_aqi, "holds": bool(p1a),
                "rmse_session_46f911": rho_rmse},
        "P1b": {"rule": "final model's lockbox AQI-MAE gain >= -0.02", "gain": gain,
                "interval90": decision["lockbox_gain_interval"], "holds": bool(p1b)},
        "gate": {k: decision[k] for k in ["deploy", "exit_code", "reason", "cv_gain_concentration"]},
        "decision": rule,
        "second_column_rmse": {"gain": rmse_gain, "interval90": list(rmse_ci)},
        "diagnostic_after_the_session": {
            "note": "006 is 002 plus one column, t_years = years since 2015-01-01 (and the date string dropped)",
            "experiments": one_change,
            "final_ensemble_members_with_t_years": with_trend,
        },
    }


def main() -> dict:
    res = {"P1": p1()}
    (RUNS / "prereg_v2.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
