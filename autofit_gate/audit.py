"""What the session's cross-validation saw, and what holds on the lockbox.

For every scored experiment of an Autofit session:
  cv_rmse, cv_gain        from its out-of-fold predictions (the files Autofit keeps per experiment),
                          against the session's baseline on the same rows
  fold_rmse               the RMSE of each validation fold
  concentration           the share of its CV gain (in squared error) from the top 1% of days
  lockbox_rmse, lockbox_gain
                          the experiment's pipeline refit on all the selection rows and scored on
                          the lockbox, against the baseline refit the same way (one TabPFN API
                          call per experiment)
The final model is scored on the lockbox through `autofit predict`, so the gate sees exactly
what would be deployed.
"""
from __future__ import annotations

import json
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd

from . import autofit_cli
from .decide import concentration, rmse


def session_paths(session_root: Path, sid: str) -> dict:
    root = Path(session_root) / sid
    work = root / "work"
    exp = sorted(work.glob("experiments_*"))
    if not exp:
        raise FileNotFoundError(f"no experiments in {work}")
    return {"root": root, "work": work, "exp": exp[0]}


def _target_col(train: pd.DataFrame, target: str) -> str:
    """Autofit's copy of the data names the target column `target`."""
    return target if target in train else "target"


def records(exp_dir: Path) -> list[dict]:
    rows = [json.loads(line) for line in (exp_dir / "experiments.jsonl").read_text().splitlines() if line]
    return [r for r in rows if r.get("status") == "success" and r.get("dir")]


def _oof(path: Path, prefix: str = "") -> tuple[np.ndarray, np.ndarray] | None:
    p, i = path / f"{prefix}oof_preds.npy", path / f"{prefix}oof_indices.npy"
    if not (p.exists() and i.exists()):
        return None
    preds = np.load(p)
    preds = preds.mean(axis=0) if preds.ndim == 2 else preds   # (repeats, rows) for regression
    return np.load(i), preds


def cv_table(paths: dict, target: str) -> tuple[pd.DataFrame, dict]:
    """One row per experiment: CV RMSE and gain over the baseline, per-fold RMSE, concentration."""
    train = pd.read_csv(paths["work"] / "train.csv")
    y = train[_target_col(train, target)].to_numpy(float)
    folds = train["fold"].to_numpy() if "fold" in train else None
    dates = train["date"].to_numpy() if "date" in train else None
    recs = records(paths["exp"])
    base_dir = paths["exp"] / Path(recs[0]["dir"]).name
    bi, bp = _oof(base_dir)
    base_err = pd.Series(bp - y[bi], index=bi)
    rows, errors = [], {}
    for r in recs:
        d = paths["exp"] / Path(r["dir"]).name
        o = _oof(d)
        if o is None:
            continue
        idx, pred = o
        err = pd.Series(pred - y[idx], index=idx)
        common = err.index.intersection(base_err.index)
        e, b = err.loc[common].to_numpy(), base_err.loc[common].to_numpy()
        row = {"experiment": d.name, "description": r.get("description", ""),
               "session_score": (r.get("metrics") or {}).get("score"),
               "cv_rmse": rmse(e), "cv_gain": 1 - rmse(e) / rmse(b),
               "concentration": concentration(b, e), "cv_rows": int(len(common))}
        if folds is not None:
            for f in sorted(set(folds[common])):
                m = folds[common] == f
                row[f"fold_{int(f)}_rmse"] = rmse(e[m])
                row[f"fold_{int(f)}_gain"] = 1 - rmse(e[m]) / rmse(b[m])
        rows.append(row)
        errors[d.name] = (common, e, b)
    ens = _oof(paths["exp"], "best_ensemble_")
    if ens is not None:
        idx, pred = ens
        err = pd.Series(pred - y[idx], index=idx)
        common = err.index.intersection(base_err.index)
        e, b = err.loc[common].to_numpy(), base_err.loc[common].to_numpy()
        errors["final_ensemble"] = (common, e, b)
    extra = {"base_err": base_err, "dates": dates, "folds": folds, "y": y}
    return pd.DataFrame(rows), {"errors": errors, **extra}


def refit_predict(pipeline_pkl: Path, X: pd.DataFrame, y: pd.Series, X_new: pd.DataFrame) -> np.ndarray:
    """Refit a saved experiment pipeline on (X, y) and predict X_new (TabPFN API calls)."""
    pipeline = cloudpickle.loads(pipeline_pkl.read_bytes())
    pipeline.fit(X, y)
    model = pipeline.steps[-1][1]
    from autofit.core.evaluate import transform_steps
    return np.asarray(model.predict(transform_steps(pipeline[:-1], X_new)), dtype=float)


def lockbox_table(paths: dict, target: str, lockbox: pd.DataFrame, experiments: list[str],
                  cache: Path) -> pd.DataFrame:
    """Lockbox RMSE and MAE of each experiment refit on all selection rows; cached per experiment."""
    # Autofit's model signs the TabPFN client in itself (TABPFN_TOKEN or `autofit login`).
    train = pd.read_csv(paths["work"] / "train.csv")
    tcol = _target_col(train, target)
    X = train.drop(columns=[c for c in [tcol, "fold"] if c in train])
    y = train[tcol]
    X_new = lockbox[X.columns]
    y_new = lockbox[target].to_numpy(float)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in experiments:
        f = cache / f"{name}.npy"
        if f.exists():
            pred = np.load(f)
        else:
            pred = refit_predict(paths["exp"] / name / "pipeline.pkl", X, y, X_new)
            np.save(f, pred)
        e = pred - y_new
        rows.append({"experiment": name, "lockbox_rmse": rmse(e), "lockbox_mae": float(np.mean(np.abs(e)))})
    out = pd.DataFrame(rows)
    base = out.iloc[0]
    out["lockbox_gain"] = 1 - out["lockbox_rmse"] / base["lockbox_rmse"]
    out["lockbox_mae_gain"] = 1 - out["lockbox_mae"] / base["lockbox_mae"]
    return out


def final_on_lockbox(sid: str, session_root: Path, lockbox_csv: Path, target: str, out: Path) -> np.ndarray:
    """The deployed model's lockbox predictions, through `autofit predict` (what would serve)."""
    if not out.exists():
        autofit_cli.predict(sid, lockbox_csv, out, session_root=str(session_root))
    p = pd.read_csv(out)
    col = [c for c in p.columns if c.lower() in ("prediction", "predictions", f"{target}_pred", target)]
    return p[col[0] if col else p.columns[-1]].to_numpy(float)
