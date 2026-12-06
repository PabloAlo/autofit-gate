"""A thin wrapper around Autofit's command line (`autofit ... --json`).

The gate drives Autofit only through its documented CLI, so it works with any Autofit install;
`AUTOFIT_BIN` names the executable (default: `autofit` on the PATH). Every wait is bounded.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

AUTOFIT = os.environ.get("AUTOFIT_BIN", "autofit")


class AutofitError(RuntimeError):
    pass


def run(args: list[str], *, session_root: str | None = None, timeout: int = 900,
        as_json: bool = True) -> dict | str:
    cmd = [AUTOFIT, *args]
    if session_root:
        cmd += ["--session-root", str(session_root)]
    if as_json:
        cmd.append("--json")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise AutofitError(f"{' '.join(cmd[:3])}... exited {p.returncode}: {(p.stderr or p.stdout)[-800:]}")
    if not as_json:
        return p.stdout
    try:
        return json.loads(p.stdout)
    except json.JSONDecodeError as e:
        raise AutofitError(f"not JSON from {' '.join(cmd[:3])}: {p.stdout[-400:]}") from e


def start(data: Path, target: str, *, context: str | None = None, metric: str | None = None,
          metric_file: str | None = None, max_iterations: int | None = None, model: str | None = None,
          effort: str | None = None, max_cost: float | None = None, fold_order: str | None = None,
          drop: list[str] = (), tables: dict[str, str] | None = None,
          session_root: str | None = None) -> str:
    args = ["start", str(data), "--target", target]
    if metric_file is not None:
        metric_file = str(Path(metric_file).resolve())
    for flag, value in [("--context", context), ("--metric", metric), ("--metric-file", metric_file),
                        ("--max-iterations", max_iterations), ("--model", model), ("--effort", effort),
                        ("--max-cost", max_cost), ("--fold-order", fold_order)]:
        if value is not None:
            args += [flag, str(value)]
    for col in drop:
        args += ["--drop", col]
    for name, path in (tables or {}).items():
        args += ["--table", f"{name}={Path(path).resolve()}"]
    out = run(args, session_root=session_root, timeout=600)
    sid = out.get("session_id") or out.get("id") or out.get("session")
    if not sid:
        raise AutofitError(f"no session id in {out}")
    return sid


def steer(sid: str, text: str, session_root: str | None = None) -> str:
    """Tell the running agent a fact or a direction (`autofit steer`); returns Autofit's reply."""
    return run(["steer", "-s", sid, text], session_root=session_root, timeout=120, as_json=False)


def status(sid: str, session_root: str | None = None) -> dict:
    return run(["status", "-s", sid], session_root=session_root, timeout=120)


def wait_until_finished(sid: str, session_root: str | None = None, max_hours: float = 6,
                        log=print) -> dict:
    """Follow the session until its fit ends. A question from the agent is answered with a plain
    resume (no steering: the agent goes on as it thinks best), and noted."""
    deadline = time.time() + max_hours * 3600
    for _ in range(2000):                       # bounded: at most this many wakes
        st = status(sid, session_root)
        if st.get("finished"):
            return st
        if st.get("paused"):
            log(f"[{sid}] paused (question: {str(st.get('question'))[:200]!r}); resuming without steering")
            run(["resume", "-s", sid], session_root=session_root, timeout=120, as_json=False)
        if time.time() > deadline:
            raise TimeoutError(f"session {sid} still running after {max_hours} h")
        try:
            run(["wait", "-s", sid], session_root=session_root, timeout=1800)
        except subprocess.TimeoutExpired:
            pass
        time.sleep(5)
    raise TimeoutError(f"session {sid}: too many waits")


def score(sid: str, csv: Path, session_root: str | None = None) -> dict:
    return run(["score", "-s", sid, str(csv)], session_root=session_root, timeout=3600)


def predict(sid: str, csv: Path, out: Path, session_root: str | None = None) -> dict:
    return run(["predict", "-s", sid, str(csv), "-o", str(out)], session_root=session_root, timeout=3600)


def results(sid: str, session_root: str | None = None) -> dict:
    return run(["results", "-s", sid], session_root=session_root, timeout=300)
