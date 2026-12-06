"""autofit-gate: a private leaderboard and a deployment gate for scheduled Autofit retrains.

    autofit-gate split   DATA --time-column date --lockbox-start 2025-06-01 --design forward --first-year 2018
    autofit-gate start   OUT_DIR --design forward --target pm25 --context-file context.md [Autofit options]
    autofit-gate audit   OUT_DIR --design forward --session ID --target pm25
    autofit-gate decide  OUT_DIR --design forward            # exit 0: deploy Autofit, 3: keep plain TabPFN
    autofit-gate retrain CONFIG.toml                         # all of the above, for cron or CI

`start` also takes `--metric-file` (a metric of the job, such as the error in AQI points), extra
tables (`--table name=path`) and a file of steering notes (`--steer-file notes.toml`), sent to the
agent with `autofit steer` once its baseline is scored and kept with the agent's replies.
`audit` and `decide` take `--gate-metric` (rmse, mae or aqi_mae; default rmse).

Autofit runs through its own command line (`autofit`, or `AUTOFIT_BIN`), so nothing here needs
Claude Code open.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from . import autofit_cli, split as split_mod
from . import metrics as gate_metrics
from .decide import decide


def _session_root(out: Path) -> str:
    return str((out / "sessions").resolve())


def cmd_split(a) -> int:
    df = pd.read_csv(a.data)
    info = split_mod.write(df, Path(a.out), a.time_column, a.lockbox_start, a.design,
                           holdout_share=a.holdout_share, first_year=a.first_year)
    print(json.dumps(info, indent=2))
    return 0


def _steer_notes(path: str | None) -> list[str]:
    """The `[[note]]` texts of a steering file, in order."""
    if not path:
        return []
    return [n["text"].strip() for n in tomllib.loads(Path(path).read_text()).get("note", [])]


def _send_notes(sid: str, notes: list[str], out: Path, design: str, max_minutes: float = 30) -> None:
    """Wait until the session has scored its baseline, then steer with each note; keep the replies."""
    import time
    root = _session_root(out)
    deadline = time.time() + max_minutes * 60
    for _ in range(400):                                    # bounded: at most this many polls
        st = autofit_cli.status(sid, root)
        if st.get("finished") or st.get("baseline_score") is not None:
            break
        if time.time() > deadline:
            break
        time.sleep(15)
    log = []
    for text in notes:
        reply = autofit_cli.steer(sid, text, session_root=root)
        log.append({"note": text, "reply": str(reply).strip()})
    (out / f"steering_{design}.json").write_text(json.dumps(log, indent=2))


def cmd_start(a) -> int:
    out = Path(a.out)
    info = json.loads((out / f"split_{a.design}.json").read_text())
    context = Path(a.context_file).read_text() if a.context_file else None
    tables = dict(t.split("=", 1) for t in (a.table or []))
    sid = autofit_cli.start(
        out / f"selection_{a.design}.csv", a.target, context=context, metric=a.metric,
        metric_file=a.metric_file, max_iterations=a.max_iterations, model=a.model, effort=a.effort,
        max_cost=a.max_cost, fold_order="time" if info["fold_order"] == "time" else None,
        drop=a.drop or [], tables=tables, session_root=_session_root(out))
    (out / f"session_{a.design}.txt").write_text(sid + "\n")
    print(sid)
    notes = _steer_notes(a.steer_file)
    if notes:
        _send_notes(sid, notes, out, a.design)
    if a.wait:
        st = autofit_cli.wait_until_finished(sid, _session_root(out), max_hours=a.max_hours)
        print(json.dumps({k: st.get(k) for k in ("session_id", "phase", "stop_reason", "last_error")}))
    return 0


def cmd_audit(a) -> int:
    from .audit import cv_table, final_on_lockbox, lockbox_table, session_paths
    out = Path(a.out)
    sid = a.session or (out / f"session_{a.design}.txt").read_text().strip()
    root = Path(_session_root(out))
    paths = session_paths(root, sid)
    metric = gate_metrics.get(a.gate_metric)
    cv, extra = cv_table(paths, a.target, metric.name)
    lock = pd.read_csv(out / "lockbox.csv")
    audit_dir = out / f"audit_{a.design}"
    lb = lockbox_table(paths, a.target, lock, list(cv["experiment"]), audit_dir / "lockbox_preds",
                       metric.name)
    table = cv.merge(lb, on="experiment", how="left")
    table.to_csv(audit_dir / "experiments.csv", index=False)
    final = final_on_lockbox(sid, root, out / "lockbox.csv", a.target, audit_dir / "final_lockbox.csv")
    base_lock = np.load(audit_dir / "lockbox_preds" / f"{cv['experiment'].iloc[0]}.npy")
    y_lock = lock[a.target].to_numpy(float)
    common, e_ens, b_ens = extra["errors"].get("final_ensemble", (None, None, None))
    np.savez(audit_dir / "final_errors.npz", cv_model=e_ens if e_ens is not None else np.array([]),
             cv_base=b_ens if b_ens is not None else np.array([]),
             cv_y=extra["y"][common.to_numpy()] if common is not None else np.array([]),
             lock_model=final - y_lock, lock_base=base_lock - y_lock, lock_y=y_lock)
    score = autofit_cli.score(sid, out / "lockbox.csv", session_root=str(root))
    (audit_dir / "autofit_score_lockbox.json").write_text(json.dumps(score, indent=2, default=str))
    print(table[["experiment", "cv_gain", "concentration", "lockbox_gain"]].to_string(index=False))
    return 0


def cmd_decide(a) -> int:
    audit_dir = Path(a.out) / f"audit_{a.design}"
    z = np.load(audit_dir / "final_errors.npz")
    d = decide(z["cv_base"], z["cv_model"], z["lock_base"], z["lock_model"], metric=a.gate_metric,
               cv_y=z["cv_y"] if "cv_y" in z.files else None,
               lock_y=z["lock_y"] if "lock_y" in z.files else None)
    (audit_dir / "decision.json").write_text(json.dumps(d, indent=2))
    sid = (Path(a.out) / f"session_{a.design}.txt").read_text().strip()
    deploy = {"design": a.design, "session": sid, "model": d["deploy"], "reason": d["reason"]}
    (Path(a.out) / f"deploy_{a.design}.json").write_text(json.dumps(deploy, indent=2))
    print(json.dumps(d, indent=2))
    return d["exit_code"]


def cmd_retrain(a) -> int:
    """The scheduled job: prepare, split, run Autofit, audit, decide. Exit code of the decision."""
    cfg = tomllib.loads(Path(a.config).read_text())
    out = Path(cfg["out"])
    ns = argparse.Namespace
    cmd_split(ns(data=cfg["data"], out=out, time_column=cfg["time_column"],
                 lockbox_start=cfg["lockbox_start"], design=cfg["design"],
                 holdout_share=cfg.get("holdout_share", 0.2), first_year=cfg.get("first_year")))
    af = cfg.get("autofit", {})
    gate_metric = cfg.get("gate", {}).get("metric", "rmse")
    cmd_start(ns(out=out, design=cfg["design"], target=cfg["target"], context_file=cfg.get("context_file"),
                 metric=af.get("metric"), metric_file=af.get("metric_file"),
                 max_iterations=af.get("max_iterations"), model=af.get("model"), effort=af.get("effort"),
                 max_cost=af.get("max_cost"), drop=af.get("drop"),
                 table=[f"{k}={v}" for k, v in af.get("tables", {}).items()],
                 steer_file=af.get("steer_file"), wait=True, max_hours=af.get("max_hours", 6)))
    cmd_audit(ns(out=out, design=cfg["design"], session=None, target=cfg["target"], gate_metric=gate_metric))
    return cmd_decide(ns(out=out, design=cfg["design"], gate_metric=gate_metric))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="autofit-gate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("split", help="carve the lockbox and write the folds of a design")
    s.add_argument("data")
    s.add_argument("--out", default="gate")
    s.add_argument("--time-column", required=True)
    s.add_argument("--lockbox-start", required=True)
    s.add_argument("--design", choices=split_mod.DESIGNS, required=True)
    s.add_argument("--holdout-share", type=float, default=0.2)
    s.add_argument("--first-year", type=int)
    s.set_defaults(func=cmd_split)
    s = sub.add_parser("start", help="start Autofit on the selection rows of a design")
    s.add_argument("out")
    s.add_argument("--design", choices=split_mod.DESIGNS, required=True)
    s.add_argument("--target", required=True)
    s.add_argument("--context-file")
    s.add_argument("--metric")
    s.add_argument("--metric-file", help="a metric file for Autofit, instead of --metric")
    s.add_argument("--table", action="append", metavar="NAME=PATH", help="an extra table for Autofit")
    s.add_argument("--steer-file", help="TOML with [[note]] text = ...: notes sent after the baseline")
    s.add_argument("--max-iterations", type=int)
    s.add_argument("--model")
    s.add_argument("--effort")
    s.add_argument("--max-cost", type=float)
    s.add_argument("--drop", action="append")
    s.add_argument("--wait", action="store_true")
    s.add_argument("--max-hours", type=float, default=6)
    s.set_defaults(func=cmd_start)
    s = sub.add_parser("audit", help="per-fold gains, concentration, every experiment on the lockbox")
    s.add_argument("out")
    s.add_argument("--design", choices=split_mod.DESIGNS, required=True)
    s.add_argument("--session")
    s.add_argument("--target", required=True)
    s.add_argument("--gate-metric", default="rmse", choices=sorted(gate_metrics.METRICS))
    s.set_defaults(func=cmd_audit)
    s = sub.add_parser("decide", help="apply the deployment rule; exit 0 deploys, 3 keeps TabPFN")
    s.add_argument("out")
    s.add_argument("--design", choices=split_mod.DESIGNS, required=True)
    s.add_argument("--gate-metric", default="rmse", choices=sorted(gate_metrics.METRICS))
    s.set_defaults(func=cmd_decide)
    s = sub.add_parser("retrain", help="split, Autofit, audit and decide from one TOML config")
    s.add_argument("config")
    s.set_defaults(func=cmd_retrain)
    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
