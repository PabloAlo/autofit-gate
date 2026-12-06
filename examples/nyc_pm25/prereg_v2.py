"""The outcomes of prereg/PREREGISTRATION_v2.md, from the run files (no API calls).

    python -m examples.nyc_pm25.prereg_v2          # writes runs/prereg_v2.json and prints it

P1: the session scored in AQI points (runs/nyc_pm25_aqi), against its rule. Also, labelled as a
diagnostic found after the session: the one change that separates experiment 002 from 006.
P2: the session with the GEOS-CF table and the steering notes (runs/nyc_pm25_geoscf), its control.
"""
from __future__ import annotations

import ast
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


def exploratory() -> dict:
    """Computed after the first study's lockbox was seen (the reason for P1): no hypothesis."""
    pr = pd.read_csv(RUNS / "nyc_pm25" / "references_preds.csv")
    y, base = pr["pm25"].to_numpy(float), pr["plain TabPFN"].to_numpy(float)
    out = {"aqi_mae_plain_tabpfn": M.AQI_MAE.score(y, base), "aqi_mae_gain_of_final_models": {}}
    for d in ["holdout", "years", "forward"]:
        out["aqi_mae_gain_of_final_models"][d] = _gain(y, base, pr[f"Autofit, design {d}"].to_numpy(float), M.AQI_MAE)
    d1 = pr["Autofit, design holdout"].to_numpy(float)
    contrib = (base - y) ** 2 - (d1 - y) ** 2
    top = np.argsort(-contrib)[:4]
    out["d1_lockbox_rmse_gain"] = {
        "share_of_squared_error_gain_from_its_4_best_days": float(contrib[top].sum() / contrib.sum()),
        "those_days": sorted(pr["date"].iloc[top].tolist()),
        "share_of_days_improved": float(np.mean(contrib > 0)),
        "mae_gain": gain_from_losses(np.abs(base - y), np.abs(d1 - y), M.MAE)}
    return out


V1_DAYS = ("2025-06-01", "2025-12-31")          # the held-out days GEOS-CF v1 forecasts cover


def uses_table(code: str, name: str = "geoscf") -> bool:
    """Whether an experiment's code feeds the lookup table to its pipeline.

    Every experiment of a session with tables starts from Autofit's template, which loads the table
    (`extra_tables = {name: ...}`) and names it in its docstring, so the word alone says nothing.
    Use means a call that hands the tables to a step (`extra_tables=...`), or the table's variable
    read anywhere but in that template line. Strings, the docstring included, are not code here.
    """
    tree = ast.parse(code)
    template = {id(n) for st in tree.body if isinstance(st, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "extra_tables" for t in st.targets)
                for n in ast.walk(st)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and any(k.arg == "extra_tables" for k in node.keywords):
            return True
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load) \
                and id(node) not in template:
            return True
    return False


def _gain(y: np.ndarray, base: np.ndarray, model: np.ndarray, metric=M.RMSE) -> dict:
    lb, lm = metric.losses(y, base), metric.losses(y, model)
    lo, hi = bootstrap_from_losses(lb, lm, metric)
    return {"gain": gain_from_losses(lb, lm, metric), "interval90": [lo, hi], "days": int(len(y))}


def p2() -> dict | None:
    out = RUNS / "nyc_pm25_geoscf"
    if not (out / "audit_holdout" / "decision.json").exists():
        return None
    sid = (out / "session_holdout.txt").read_text().strip()
    audit = out / "audit_holdout"
    lock = pd.read_csv(out / "lockbox.csv")
    y = lock["pm25"].to_numpy(float)
    z = np.load(audit / "final_errors.npz")                  # errors = prediction - truth, in git
    base, final = z["lock_base"] + y, z["lock_model"] + y
    ctrl = pd.read_csv(out / "control" / "control_lockbox.csv")
    v1 = lock["date"].between(*V1_DAYS).to_numpy()
    smoke = (lock["upstate_lag1"] >= 25).to_numpy()
    pub = next((out / "published").glob("holdout_*/experiments"))
    named = sorted(f.stem for f in pub.glob("*.py") if "geoscf" in f.read_text())
    uses = sorted(f.stem for f in pub.glob("*.py") if uses_table(f.read_text()))
    table = pd.read_csv(audit / "experiments.csv")
    decision = json.loads((audit / "decision.json").read_text())
    p2b = _gain(y[v1], base[v1], final[v1])
    p2c = _gain(y[v1], ctrl["control"].to_numpy(float)[v1], final[v1])
    cols = _gain(y[v1], ctrl["control_without_columns"].to_numpy(float)[v1], ctrl["control"].to_numpy(float)[v1])
    h2a, h2b, h2c = len(uses) >= 3, p2b["interval90"][0] > 0, p2c["gain"] > 0
    rule = ("the table goes into P3's steered arm and the headline" if h2b and h2c else
            "the value is in the data: the nightly job uses the two columns" if h2b else
            "steering changed what Autofit built, not the result" if h2a else
            "null result: neither the build nor the result changed")
    steer = out / "steering_holdout.json"
    return {
        "session": sid, "metric": "rmse",
        "P2a": {"rule": "at least 3 of 15 experiments use the table", "experiments_using_geoscf": uses,
                "holds": bool(h2a),
                "deviation": "the count written before the session matched the word 'geoscf', which every "
                             "experiment's template carries; the count used reads the code (uses_table)",
                "experiments_naming_geoscf": named},
        "P2b": {"rule": "final beats plain TabPFN without the table on 2025-06-01..2025-12-31, lower 90% bound > 0",
                **p2b, "holds": bool(h2b)},
        "P2c": {"rule": "final beats the control (plain TabPFN + the city cell's mean and max)", **p2c,
                "holds": bool(h2c)},
        "decision": rule,
        "the_two_columns_alone": cols,
        "gate_full_year": {k: decision[k] for k in ["deploy", "exit_code", "reason", "lockbox_gain",
                                                    "lockbox_gain_interval", "cv_gain_concentration"]},
        "aqi_mae_second_column_v1_days": _gain(y[v1], base[v1], final[v1], M.AQI_MAE),
        "days_upstate_lag1_at_least_25": {"days": int(smoke.sum()),
                                          "rmse_baseline": M.RMSE.score(y[smoke], base[smoke]),
                                          "rmse_final": M.RMSE.score(y[smoke], final[smoke]),
                                          "rmse_control": M.RMSE.score(y[smoke], ctrl["control"].to_numpy(float)[smoke])},
        "rho_cv_lockbox": _rho(table),
        "steering_replies": json.loads(steer.read_text()) if steer.exists() else None,
        "exploratory_after_the_audit": _p2_exploratory(lock, y, base, final, ctrl["control"].to_numpy(float)),
    }


def _p2_exploratory(lock: pd.DataFrame, y, base, final, ctrl) -> dict:
    """Not pre-registered, computed once the audit was in: where the held-out gain comes from."""
    def spread(m):
        c = (base[m] - y[m]) ** 2 - (final[m] - y[m]) ** 2
        top = np.argsort(-c)[:4]
        return {"share_of_squared_error_gain_from_its_4_best_days": float(c[top].sum() / c.sum()),
                "those_days": sorted(lock["date"][m].iloc[top].tolist()),
                "share_of_days_improved": float(np.mean(c > 0)),
                "mae_gain": gain_from_losses(np.abs(base[m] - y[m]), np.abs(final[m] - y[m]), M.MAE)}
    whole = np.ones(len(y), bool)
    v1 = lock["date"].between(*V1_DAYS).to_numpy()
    after = lock["date"].between("2026-01-01", "2026-05-31").to_numpy()
    c = (base[v1] - y[v1]) ** 2 - (final[v1] - y[v1]) ** 2
    top = np.argsort(-c)[:8]
    return {"whole_year": spread(whole), "v1_days": spread(v1),
            "jan_may_2026_no_table_rows": _gain(y[after], base[after], final[after]),
            "v1_days_with_the_largest_gain": [
                {"date": lock["date"][v1].iloc[i], "measured": round(float(y[v1][i]), 1),
                 "upstate_lag1": round(float(lock["upstate_lag1"][v1].iloc[i]), 1),
                 "plain_tabpfn": round(float(base[v1][i]), 1), "final": round(float(final[v1][i]), 1),
                 "control": round(float(ctrl[v1][i]), 1)} for i in top]}


def main() -> dict:
    res = {"exploratory_first_study": exploratory(), "P1": p1(), "P2": p2()}
    (RUNS / "prereg_v2.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
