"""The gate's report across designs: the shake-up plot, where the CV error lives, the decisions.

    python -m autofit_gate.report runs/nyc_pm25 --target pm25
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .audit import session_paths

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
DESIGN_COLOR = {"holdout": ORANGE, "years": AQUA, "forward": BLUE}
DESIGN_LABEL = {"holdout": "D1 holdout (latest 20%)", "years": "D2 leave one year out",
                "forward": "D3 forward (past only)"}
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(out: Path, design: str) -> dict | None:
    a = out / f"audit_{design}"
    if not (a / "experiments.csv").exists():
        return None
    d = {"experiments": pd.read_csv(a / "experiments.csv"),
         "decision": json.loads((a / "decision.json").read_text()) if (a / "decision.json").exists() else None,
         "score": json.loads((a / "autofit_score_lockbox.json").read_text())
         if (a / "autofit_score_lockbox.json").exists() else None,
         "sid": (out / f"session_{design}.txt").read_text().strip()}
    return d


def smoke_share(out: Path, design: str, target: str) -> dict:
    """Share of the baseline's validation squared error in June-July 2023, and in the top 1% days."""
    sid = (out / f"session_{design}.txt").read_text().strip()
    paths = session_paths(out / "sessions", sid)
    train = pd.read_csv(paths["work"] / "train.csv")
    exp = sorted(d for d in paths["exp"].iterdir() if d.is_dir() and d.name.startswith("001_"))[0]
    idx, pred = np.load(exp / "oof_indices.npy"), np.load(exp / "oof_preds.npy")
    pred = pred.mean(axis=0) if pred.ndim == 2 else pred
    tcol = target if target in train else "target"
    se = (pred - train[tcol].to_numpy(float)[idx]) ** 2
    dates = pd.to_datetime(train["date"].to_numpy()[idx])
    smoke = (dates >= "2023-06-01") & (dates <= "2023-07-31")
    k = max(1, int(np.ceil(0.01 * len(se))))
    return {"design": design, "validation_days": int(len(se)),
            "june_july_2023_share": float(se[smoke].sum() / se.sum()),
            "top1pct_days_share": float(np.sort(se)[::-1][:k].sum() / se.sum()),
            "baseline_cv_rmse": float(np.sqrt(se.mean()))}


def final_members(out: Path, design: str, sid: str) -> dict:
    """The final model's members and weights (Autofit's final_model.json)."""
    f = out / "published" / f"{design}_{sid}" / "final_model.json"
    return json.loads(f.read_text()).get("weights", {}) if f.exists() else {}


def fig_shakeup(data: dict, path: Path, out: Path | None = None) -> list[dict]:
    designs = [d for d in ["holdout", "years", "forward"] if data.get(d) is not None]
    fig, axes = plt.subplots(1, len(designs), figsize=(4.2 * len(designs), 4.4), sharey=True, squeeze=False)
    rhos = []
    for ax, d in zip(axes[0], designs):
        t = data[d]["experiments"].iloc[1:]          # the baseline is the zero point
        ax.axhline(0, color=MUTED, lw=1)
        ax.axvline(0, color=MUTED, lw=1)
        ax.scatter(100 * t["cv_gain"], 100 * t["lockbox_gain"], s=46, color=DESIGN_COLOR[d],
                   edgecolor="white", linewidth=1.5, zorder=3)
        members = final_members(out, d, data[d]["sid"]) if out is not None else {}
        top = max(members, key=members.get) if members else None
        if top is not None and top in set(t["experiment"]):
            r = t[t["experiment"] == top].iloc[0]
            ax.scatter([100 * r["cv_gain"]], [100 * r["lockbox_gain"]], s=170, facecolor="none",
                       edgecolor=INK, linewidth=1.5, zorder=4)
            ax.annotate("Autofit's pick", (100 * r["cv_gain"], 100 * r["lockbox_gain"]), xytext=(-10, -16),
                        textcoords="offset points", ha="right", fontsize=9, color=INK)
        rho, p = stats.spearmanr(t["cv_gain"], t["lockbox_gain"]) if len(t) > 2 else (np.nan, np.nan)
        rhos.append({"design": d, "spearman_rho": float(rho), "p": float(p), "n": int(len(t))})
        ax.set_title(f"{DESIGN_LABEL[d]}\nSpearman ρ = {rho:+.2f} (n = {len(t)})", loc="left", fontsize=10)
        ax.set_xlabel("CV gain over the baseline (%)")
    axes[0][0].set_ylabel("Lockbox gain over the baseline (%)")
    fig.suptitle("Shake-up: does an experiment's CV gain hold on the unseen year?", x=0.01, y=1.06,
                 ha="left", fontsize=12, color=INK)
    fig.savefig(path)
    plt.close(fig)
    return rhos


def fig_error_share(smoke: list[dict], out: Path, path: Path) -> None:
    """Share of validation days vs share of the baseline's squared error in June-July 2023."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels, y = [], np.arange(len(smoke))
    for i, s in enumerate(smoke):
        sid = (out / f"session_{s['design']}.txt").read_text().strip()
        train = pd.read_csv(session_paths(out / "sessions", sid)["work"] / "train.csv")
        val = train[train["fold"] >= 0]["date"]
        days = ((val >= "2023-06-01") & (val <= "2023-07-31")).mean()
        ax.barh(i + 0.18, 100 * days, height=0.34, color=GRID, edgecolor=MUTED)
        ax.barh(i - 0.18, 100 * s["june_july_2023_share"], height=0.34, color=DESIGN_COLOR[s["design"]])
        ax.text(100 * days + 1, i + 0.18, f"{100 * days:.1f}% of the validation days", va="center", fontsize=9)
        ax.text(100 * s["june_july_2023_share"] + 1, i - 0.18,
                f"{100 * s['june_july_2023_share']:.0f}% of the squared error", va="center", fontsize=9)
        labels.append(DESIGN_LABEL[s["design"]])
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 115)
    ax.set_xlabel("June-July 2023 (wildfire smoke), % of the session's validation")
    ax.grid(axis="y", visible=False)
    ax.set_title("Two months of smoke decide what plain TabPFN's validation error is", loc="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def fig_concentration(data: dict, path: Path) -> dict:
    """Lockbox gain of concentrated vs spread-out experiments (H3)."""
    rows = []
    for d, v in data.items():
        if v is None:
            continue
        t = v["experiments"].iloc[1:].copy()
        t["design"] = d
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    t = t[t["concentration"].notna()]
    conc = t[t["concentration"] > 0.5]["lockbox_gain"]
    spread = t[t["concentration"] <= 0.5]["lockbox_gain"]
    test = (stats.mannwhitneyu(conc, spread, alternative="less") if len(conc) and len(spread) else None)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for d in ["holdout", "years", "forward"]:
        s = t[t["design"] == d]
        ax.scatter(100 * s["concentration"], 100 * s["lockbox_gain"], s=46, color=DESIGN_COLOR[d],
                   edgecolor="white", linewidth=1.5, label=DESIGN_LABEL[d], zorder=3)
    ax.axvline(50, color=MUTED, lw=1, ls="--")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("Share of the CV gain from the top 1% of validation days (%)")
    ax.set_ylabel("Lockbox gain over the baseline (%)")
    ax.legend(fontsize=9, loc="best")
    ax.set_title("Experiments whose CV gain rests on a few days", loc="left", fontsize=11)
    fig.savefig(path)
    plt.close(fig)
    return {"n_concentrated": int(len(conc)), "n_spread": int(len(spread)),
            "median_lockbox_gain_concentrated": float(conc.median()) if len(conc) else None,
            "median_lockbox_gain_spread": float(spread.median()) if len(spread) else None,
            "mannwhitney_p_one_sided": float(test.pvalue) if test is not None else None}


def copy_session_reports(out: Path, data: dict) -> None:
    dest = out / "session_reports"
    dest.mkdir(exist_ok=True)
    for d, v in data.items():
        if v is None:
            continue
        paths = session_paths(out / "sessions", v["sid"])
        for name in ["report.html", "leaderboard.md"]:
            src = paths["exp"] / name
            if src.exists():
                shutil.copy(src, dest / f"{d}_{v['sid']}_{name}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--target", default="pm25")
    p.add_argument("--figures", default="figures")
    a = p.parse_args(argv)
    out, figs = Path(a.out), Path(a.figures)
    figs.mkdir(exist_ok=True)
    data = {d: load(out, d) for d in ["holdout", "years", "forward"]}
    summary = {"smoke": [smoke_share(out, d, a.target) for d in data if data[d] is not None]}
    summary["shakeup"] = fig_shakeup(data, figs / "shakeup.png", out)
    fig_error_share(summary["smoke"], out, figs / "where_the_error_lives.png")
    summary["concentration"] = fig_concentration(data, figs / "concentration.png")
    summary["designs"] = {}
    for d, v in data.items():
        if v is None:
            continue
        summary["designs"][d] = {"session": v["sid"], "decision": v["decision"], "autofit_score": v["score"]}
    from .export import export
    export(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
