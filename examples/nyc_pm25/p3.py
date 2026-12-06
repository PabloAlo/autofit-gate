"""P3 of prereg/PREREGISTRATION_v2.md: the gate on four held-out years (needs the owner's budget approval).

    python -m examples.nyc_pm25.p3 prepare             # data, splits, contexts and tables per origin (no API calls)
    python -m examples.nyc_pm25.p3 run                 # prints what it would run and the credit estimate
    python -m examples.nyc_pm25.p3 run --approved      # the 6 sessions with their audits and decisions, one at a time
    python -m examples.nyc_pm25.p3 report              # runs/p3/p3.json: regret (P3a), signs (P3b), Diebold-Mariano
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from autofit_gate import metrics as M
from autofit_gate.decide import bootstrap_from_losses, gain_from_losses

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "p3"
ORIGINS = ["2021-06-01", "2023-06-01", "2024-06-01"]
ARMS = ["default", "framed"]
CONTEXT = ROOT / "examples" / "nyc_pm25" / "context.md"
STEER = ROOT / "examples" / "nyc_pm25" / "steer.toml"
TABLE = ROOT / "tables" / "geoscf_nyc.csv"
SMOKE_2023 = ("In June 2023, smoke from Canadian wildfires reached the city: daily means up to about 200 µg/m³, "
              "far above any other day in these years. ")
EXISTING = {("2025-06-01", "default"): ROOT / "runs" / "nyc_pm25",          # first study, D1 (session 46f911)
            ("2025-06-01", "framed"): ROOT / "runs" / "nyc_pm25_geoscf"}    # P2 (session 9f7ede)
PER_ARM_CREDITS = 400_000          # P2 used 420,000 with its audit and its 36,000-credit control


def _end(origin: str) -> str:
    return (pd.Timestamp(origin) + pd.DateOffset(years=1)).strftime("%Y-%m-%d")


def _dir(origin: str, arm: str) -> Path:
    return EXISTING.get((origin, arm)) or OUT / f"{origin[:7]}_{arm}"


def _gate(*args: str, check: bool = True) -> int:
    exe = os.environ.get("AUTOFIT_GATE_BIN", "autofit-gate")
    return subprocess.run([exe, *args], cwd=ROOT, check=check).returncode


def prepare() -> None:
    data = pd.read_csv(ROOT / "data" / "nyc_pm25.csv")
    table = pd.read_csv(TABLE)
    context = CONTEXT.read_text()
    assert SMOKE_2023 in context, "context.md changed: update SMOKE_2023"
    for origin in ORIGINS:
        end, base = _end(origin), OUT / origin[:7]
        base.mkdir(parents=True, exist_ok=True)
        data[data["date"] < end].to_csv(base / "data.csv", index=False)
        (base / "context.md").write_text(context.replace(SMOKE_2023, "") if origin < "2023-07-01" else context)
        table[table["date"] < end].to_csv(base / "geoscf.csv", index=False)
        for arm in ARMS:
            _gate("split", str(base / "data.csv"), "--out", str(_dir(origin, arm)), "--time-column", "date",
                  "--lockbox-start", origin, "--design", "holdout", "--first-year", "2018")
        print(origin, "held out", origin, "to", end, "|", (data["date"] < origin).sum(), "rows for Autofit")


def _start_args(origin: str, arm: str) -> list[str]:
    base = OUT / origin[:7]
    args = ["start", str(_dir(origin, arm)), "--design", "holdout", "--target", "pm25",
            "--context-file", str(base / "context.md"), "--metric", "rmse", "--max-iterations", "15",
            "--model", "claude-opus-5-5", "--max-cost", "6", "--wait", "--max-hours", "3"]
    if arm == "framed":
        args += ["--table", f"geoscf={base / 'geoscf.csv'}", "--steer-file", str(STEER)]
    return args


def _keep_reports(d: Path) -> None:
    """Autofit writes its HTML reports to the working directory: move them in, without machine paths."""
    sid = (d / "session_holdout.txt").read_text().strip()
    (d / "sessions_html").mkdir(exist_ok=True)
    (d / "sessions").mkdir(exist_ok=True)
    for f in ROOT.glob(f"autofit-*-{sid}.html"):
        text = f.read_text().replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")
        (d / "sessions_html" / f.name).write_text(text)
        f.rename(d / "sessions" / f.name)                 # the original, outside git


def run(approved: bool) -> None:
    todo = [(o, a) for o in ORIGINS for a in ARMS if not (_dir(o, a) / "audit_holdout" / "decision.json").exists()]
    print(f"{len(todo)} arms to run, about {len(todo) * PER_ARM_CREDITS:,} TabPFN credits and 1 USD of agent each")
    for origin, arm in todo:
        print("autofit-gate", " ".join(_start_args(origin, arm)))
    if not approved:
        print("nothing ran: pass --approved once the budget is approved")
        return
    for origin, arm in todo:
        d = _dir(origin, arm)
        if not (d / "session_holdout.txt").exists():
            _gate(*_start_args(origin, arm))
        _gate("audit", str(d), "--design", "holdout", "--target", "pm25", "--gate-metric", "rmse")
        _gate("decide", str(d), "--design", "holdout", "--gate-metric", "rmse", check=False)   # exit 0 or 3
        subprocess.run([sys.executable, "-m", "autofit_gate.export", str(d)], cwd=ROOT, check=True)
        _keep_reports(d)                      # last: Autofit rewrites its reports until the session closes


def _dm(d: np.ndarray, lag: int = 7) -> dict:
    """Diebold-Mariano on loss differences d (baseline minus model), Newey-West variance, two-sided."""
    n, x = len(d), d - d.mean()
    var = x @ x / n + 2 * sum((1 - k / (lag + 1)) * (x[k:] @ x[:-k]) / n for k in range(1, lag + 1))
    t = d.mean() / np.sqrt(var / n)
    return {"statistic": float(t), "p_two_sided": float(2 * stats.norm.sf(abs(t))), "days": int(n), "lag": lag}


def gate_record() -> dict:
    """Every decision of the gate in both rounds: did it pick the option with the lower held-out loss?"""
    runs = [("first round, D1", ROOT / "runs/nyc_pm25/audit_holdout"), ("first round, D2", ROOT / "runs/nyc_pm25/audit_years"),
            ("first round, D3", ROOT / "runs/nyc_pm25/audit_forward"), ("P1", ROOT / "runs/nyc_pm25_aqi/audit_holdout"),
            ("P2", ROOT / "runs/nyc_pm25_geoscf/audit_holdout")]
    runs += [(f"P3 {o[:4]} {a}", _dir(o, a) / "audit_holdout") for o in ORIGINS for a in ARMS]
    rows = []
    for name, d in runs:
        dec = json.loads((d / "decision.json").read_text())
        rows.append({"run": name, "metric": dec.get("metric", "rmse"), "deploy": dec["deploy"], "lockbox_gain": dec["lockbox_gain"],
                     "right": (dec["deploy"] == "autofit") == (dec["lockbox_gain"] > 0)})
    return {"decisions": len(rows), "right": sum(r["right"] for r in rows), "rows": rows}


def report() -> dict:
    rows, diffs = [], {a: [] for a in ARMS}
    for origin in ORIGINS + ["2025-06-01"]:
        for arm in ARMS:
            d = _dir(origin, arm)
            dec_file = d / "audit_holdout" / "decision.json"
            if not dec_file.exists():
                rows.append({"origin": origin, "arm": arm, "missing": True})
                continue
            dec = json.loads(dec_file.read_text())
            y = pd.read_csv(d / "lockbox.csv")["pm25"].to_numpy(float)
            z = np.load(d / "audit_holdout" / "final_errors.npz")
            lb, lm = z["lock_base"] ** 2, z["lock_model"] ** 2
            loss_t, loss_a = M.RMSE.reduce(lb), M.RMSE.reduce(lm)
            best = min(loss_t, loss_a)
            picked = loss_a if dec["deploy"] == "autofit" else loss_t
            lo, hi = bootstrap_from_losses(lb, lm, M.RMSE)
            rows.append({"origin": origin, "arm": arm, "deploy": dec["deploy"], "rmse_plain_tabpfn": loss_t,
                         "rmse_autofit": loss_a, "gain": gain_from_losses(lb, lm, M.RMSE), "interval90": [lo, hi],
                         "regret_gate": picked - best, "regret_always_autofit": loss_a - best, "days": int(len(y))})
            diffs[arm].append(lb - lm)
    out = {"rows": rows}
    for arm in ARMS:
        r = [x for x in rows if x["arm"] == arm and not x.get("missing")]
        if len(r) == 4:
            g, a = sum(x["regret_gate"] for x in r), sum(x["regret_always_autofit"] for x in r)
            wins = sum(x["regret_gate"] <= x["regret_always_autofit"] + 1e-12 for x in r)
            out[f"P3a_{arm}"] = {"rule": "summed regret of the gate <= always Autofit, and <= in at least 3 of 4",
                                 "gate": g, "always_autofit": a, "origins_where_gate_le": wins,
                                 "holds": bool(g <= a + 1e-12 and wins >= 3)}
            out[f"diebold_mariano_{arm}"] = _dm(np.concatenate(diffs[arm]))
    out["gate_record"] = gate_record()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p3.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("--approved", action="store_true", help="spend the credits (the owner approved the budget)")
    sub.add_parser("report")
    a = p.parse_args(argv)
    {"prepare": prepare, "report": report}.get(a.cmd, lambda: run(a.approved))()


if __name__ == "__main__":
    main()
