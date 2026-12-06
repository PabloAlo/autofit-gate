"""Simple references on the held-out year: persistence, a 7-day mean, climatology, XGBoost, Random Forest.

    python -m examples.nyc_pm25.references runs/nyc_pm25

Every reference sees the same 3,759 days Autofit saw and is scored on the same held-out year, against
plain TabPFN refit on those days (the audit's baseline predictions) and Autofit's final models. XGBoost
picks its number of trees on the latest 20% of the days it sees (never on the held-out year), then
refits on all of them. Writes runs/nyc_pm25/references.csv and references_preds.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from autofit_gate.decide import block_bootstrap, lockbox_gain, rmse

TARGET = "pm25"


def climatology(sel: pd.DataFrame, days: pd.Series, window: int = 7) -> np.ndarray:
    """Mean of the seen days within `window` days of the same day of the year."""
    d_sel = pd.to_datetime(sel["date"]).dt.dayofyear.to_numpy()
    y_sel = sel[TARGET].to_numpy(float)
    out = []
    for d in pd.to_datetime(days).dt.dayofyear.to_numpy():
        gap = np.abs(d_sel - d)
        out.append(y_sel[np.minimum(gap, 366 - gap) <= window].mean())
    return np.array(out)


def xgboost_model(X: pd.DataFrame, y: np.ndarray, X_new: pd.DataFrame) -> tuple[np.ndarray, int]:
    import xgboost as xgb
    params = dict(learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  tree_method="hist", n_jobs=8, random_state=0)
    cut = int(round(0.8 * len(X)))                  # rows are in time order: validate on the latest 20%
    probe = xgb.XGBRegressor(n_estimators=3000, early_stopping_rounds=100, **params)
    probe.fit(X.iloc[:cut], y[:cut], eval_set=[(X.iloc[cut:], y[cut:])], verbose=False)
    rounds = int(probe.best_iteration) + 1
    model = xgb.XGBRegressor(n_estimators=rounds, **params).fit(X, y)
    return model.predict(X_new), rounds


def random_forest(X: pd.DataFrame, y: np.ndarray, X_new: pd.DataFrame) -> np.ndarray:
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=500, min_samples_leaf=3, max_features=0.5, n_jobs=8,
                                  random_state=0).fit(X, y)
    return model.predict(X_new)


def main(out: Path) -> pd.DataFrame:
    sel = pd.read_csv(out / "selection_forward.csv")
    lock = pd.read_csv(out / "lockbox.csv")
    y = lock[TARGET].to_numpy(float)
    feats = [c for c in sel.columns if c not in (TARGET, "fold", "date")]
    X, X_new = sel[feats], lock[feats]
    preds = {
        "persistence (the day before)": lock["pm_lag1"].to_numpy(float),
        "mean of the 7 days before": lock["pm_mean7"].to_numpy(float),
        "climatology (same day of year, ±7 days)": climatology(sel, lock["date"]),
    }
    preds["XGBoost"], rounds = xgboost_model(X, sel[TARGET].to_numpy(float), X_new)
    preds["Random Forest"] = random_forest(X, sel[TARGET].to_numpy(float), X_new)
    preds["plain TabPFN"] = np.load(out / "audit_holdout" / "lockbox_preds" / "001_baseline.npy")
    for d in ["holdout", "years", "forward"]:
        f = out / f"audit_{d}" / "final_lockbox.csv"
        if f.exists():
            p = pd.read_csv(f)
            preds[f"Autofit, design {d}"] = p[p.columns[-1]].to_numpy(float)
    base_err = preds["plain TabPFN"] - y
    rows = []
    for name, p in preds.items():
        e = p - y
        lo, hi = block_bootstrap(base_err, e)
        rows.append({"model": name, "rmse": rmse(e), "mae": float(np.mean(np.abs(e))),
                     "gain_vs_tabpfn": lockbox_gain(base_err, e), "gain_lo90": lo, "gain_hi90": hi})
    table = pd.DataFrame(rows)
    table.to_csv(out / "references.csv", index=False)
    pd.DataFrame({"date": lock["date"], TARGET: y, **preds}).to_csv(out / "references_preds.csv", index=False)
    print(f"XGBoost rounds (chosen on the latest 20% of the seen days): {rounds}")
    print(table.round(4).to_string(index=False))
    return table


def figure(out: Path, path: Path) -> None:
    """(a) RMSE and MAE on the held-out year; (b) the smoke that stayed upstate, early August 2025."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from autofit_gate import retro
    retro.use()
    t = pd.read_csv(out / "references.csv")
    pr = pd.read_csv(out / "references_preds.csv", parse_dates=["date"])
    lock = pd.read_csv(out / "lockbox.csv", parse_dates=["date"])
    face = {"plain TabPFN": retro.BLACK, "Autofit, design holdout": retro.BLUE,
            "Autofit, design years": retro.MAGENTA, "Autofit, design forward": retro.RED}
    fig = plt.figure(figsize=(190 / 25.4, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.55], wspace=0.08)
    ax0, ax1 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax2 = fig.add_subplot(gs[2])
    order = t.iloc[::-1].reset_index(drop=True)
    for ax, col, ttl in [(ax0, "rmse", "(a) RMSE"), (ax1, "mae", "MAE")]:
        for i, r in order.iterrows():
            c = face.get(r["model"])
            ax.barh(i, r[col], height=0.7, facecolor=c if c else "white", edgecolor=retro.BLACK,
                    hatch=None if c else "////", lw=0.6)
            ax.text(r[col] + 0.1, i, f"{r[col]:.2f}", va="center", fontsize=6.5)
        ax.set_title(ttl)
        ax.set_xlim(0, order[col].max() * 1.25)
        ax.set_xlabel("\u00b5g/m$^3$, held-out year")
    ax0.set_yticks(range(len(order)), order["model"], fontsize=6.5)
    ax1.set_yticks([])
    w = (pr["date"] >= "2025-07-27") & (pr["date"] <= "2025-08-16")
    d, lw = pr[w], lock[(lock["date"] >= "2025-07-27") & (lock["date"] <= "2025-08-16")]
    ax2.plot(lw["date"], lw["upstate_lag1"], color=retro.MAGENTA, ls=":", lw=1.2, label="upstate, the day before")
    ax2.plot(d["date"], d["XGBoost"], color=retro.GREEN, marker="P", ms=4, lw=1.0, label="XGBoost")
    ax2.plot(d["date"], d["Random Forest"], color=retro.CYAN, marker="D", ms=3.5, lw=1.0, label="Random Forest")
    ax2.plot(d["date"], d["plain TabPFN"], color=retro.RED, marker="o", ms=3.5, lw=1.0, label="plain TabPFN")
    ax2.plot(d["date"], d[TARGET], color=retro.BLACK, marker="s", ms=3.5, lw=1.6, label="measured, Queens College")
    ax2.set_ylabel("PM$_{2.5}$ (\u00b5g/m$^3$)")
    ax2.set_title("(b) Smoke that stayed upstate, 27 Jul to 16 Aug 2025")
    import matplotlib.dates as mdates
    ax2.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[28, 1, 5, 9, 13]))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax2.set_ylim(0, 100)
    ax2.legend(loc="upper left", fontsize=6.5, ncol=2, columnspacing=1.0)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    o = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/nyc_pm25")
    main(o)
    figure(o, Path("figures") / "heldout_references.png")
