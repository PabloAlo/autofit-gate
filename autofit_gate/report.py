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

from . import retro

WIDTH = 190 / 25.4
DESIGNS = ["holdout", "years", "forward"]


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


def fig_series(out: Path, data_csv: Path, target: str, path: Path) -> None:
    """(a) The series and its one extreme episode; (b) which days validate in each design."""
    df = pd.read_csv(data_csv, parse_dates=["date"])
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(WIDTH, 3.9), sharex=True,
                                  gridspec_kw={"height_ratios": [2.3, 1.0], "hspace": 0.38})
    lock = json.loads((out / "split_forward.json").read_text())["lockbox"]
    l0, l1 = pd.Timestamp(lock[0]), pd.Timestamp(lock[1]) + pd.Timedelta(days=1)
    ax.axvspan(l0, l1, facecolor="white", edgecolor=retro.CYAN, hatch="////", lw=0.0, zorder=0)
    ax.plot(df["date"], df[target], color=retro.BLACK, lw=0.5)
    peak = df.loc[df[target].idxmax()]
    ax.annotate(f"wildfire smoke, {peak[target]:.1f} \u00b5g/m$^3$ on {peak['date']:%d %b %Y}",
                xy=(peak["date"], peak[target]), xytext=(peak["date"] - pd.Timedelta(days=1500), 175),
                arrowprops=dict(arrowstyle="->", color=retro.BLACK, lw=0.8), fontsize=8)
    ax.text(l0 + (l1 - l0) / 2, 150, "held out\n(private\nleaderboard)", ha="center", fontsize=8,
            bbox=dict(facecolor="white", edgecolor=retro.BLACK, lw=0.6, pad=2))
    ax.set_ylabel("PM$_{2.5}$ at Queens College\n(\u00b5g/m$^3$, daily mean)")
    ax.set_ylim(0, 215)
    retro.title(ax, "a", "The series Autofit sees, and the year it never sees")
    # (b) one row per design: validated days filled, training-only days open, held-out year hatched
    for row, d in enumerate(reversed(DESIGNS)):
        info = json.loads((out / f"split_{d}.json").read_text())
        st = retro.DESIGN[d]
        for f, seg in info["folds"].items():
            x0, x1 = pd.Timestamp(seg["from"]), pd.Timestamp(seg["to"]) + pd.Timedelta(days=1)
            if int(f) < 0:
                ax2.barh(row, (x1 - x0).days, left=x0, height=0.6, facecolor="white", edgecolor=st["color"], lw=0.8)
            else:
                ax2.barh(row, (x1 - x0).days, left=x0, height=0.6, facecolor=st["color"],
                         edgecolor=retro.BLACK, lw=0.5, alpha=0.85 if int(f) % 2 else 1.0)
        ax2.barh(row, (l1 - l0).days, left=l0, height=0.6, facecolor="white", edgecolor=retro.CYAN,
                 hatch="////", lw=0.8)
    ax2.set_yticks(range(3), [retro.DESIGN[d]["label"] for d in reversed(DESIGNS)])
    ax2.set_ylim(-0.6, 2.6)
    ax2.tick_params(axis="y", length=0)
    retro.title(ax2, "b", "")
    ax2.set_title("(b) Validation folds (filled), training only (open), held out (hatched)", fontsize=9)
    ax2.set_xlim(pd.Timestamp("2015-01-01"), pd.Timestamp("2026-07-01"))
    fig.savefig(path)
    plt.close(fig)


def fig_shakeup(data: dict, path: Path, out: Path | None = None) -> list[dict]:
    designs = [d for d in DESIGNS if data.get(d) is not None]
    fig, axes = plt.subplots(1, len(designs), figsize=(WIDTH, 2.7), sharex=True, sharey=True, squeeze=False)
    rhos = []
    for i, (ax, d) in enumerate(zip(axes[0], designs)):
        st = retro.DESIGN[d]
        t = data[d]["experiments"].iloc[1:]          # the baseline is the zero point
        ax.axhline(0, color=retro.BLACK, lw=0.7, ls="--")
        ax.axvline(0, color=retro.BLACK, lw=0.7, ls="--")
        ax.plot(100 * t["cv_gain"], 100 * t["lockbox_gain"], ls="none", marker=st["marker"],
                color=st["color"], mfc="white" if d == "holdout" else st["color"], mew=1.3, ms=5.5)
        members = final_members(out, d, data[d]["sid"]) if out is not None else {}
        top = max(members, key=members.get) if members else None
        if top is not None and top in set(t["experiment"]):
            r = t[t["experiment"] == top].iloc[0]
            ax.plot([100 * r["cv_gain"]], [100 * r["lockbox_gain"]], ls="none", marker="o", ms=13,
                    mfc="none", mec=retro.BLACK, mew=1.2)
        rho, pval = stats.spearmanr(t["cv_gain"], t["lockbox_gain"]) if len(t) > 2 else (np.nan, np.nan)
        rhos.append({"design": d, "spearman_rho": float(rho), "p": float(pval), "n": int(len(t))})
        retro.title(ax, "abc"[i], f"{st['label']}\nSpearman $\\rho$ = {rho:+.2f}, $n$ = {len(t)}".replace("-0.", "\u22120."))
        ax.set_xlabel("CV gain over plain TabPFN (%)")
    axes[0][0].set_ylabel("Gain on the held-out year (%)")
    from matplotlib.lines import Line2D
    ring = Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=retro.BLACK, mew=1.2)
    fig.legend([ring], ["the experiment Autofit kept as its final model (in D3, the larger member of a 2:1 ensemble)"],
               loc="upper center", bbox_to_anchor=(0.5, 0.0), fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)
    return rhos


def fig_error_share(smoke: list[dict], out: Path, path: Path) -> None:
    """Share of validation days vs share of plain TabPFN's squared error in June-July 2023."""
    fig, ax = plt.subplots(figsize=(WIDTH * 0.72, 2.4))
    order = [s for d in DESIGNS for s in smoke if s["design"] == d][::-1]
    for i, s in enumerate(order):
        st = retro.DESIGN[s["design"]]
        sid = (out / f"session_{s['design']}.txt").read_text().strip()
        train = pd.read_csv(session_paths(out / "sessions", sid)["work"] / "train.csv")
        val = train[train["fold"] >= 0]["date"]
        days = ((val >= "2023-06-01") & (val <= "2023-07-31")).mean()
        ax.barh(i + 0.19, 100 * days, height=0.36, facecolor="white", edgecolor=retro.BLACK, hatch="////", lw=0.6)
        ax.barh(i - 0.19, 100 * s["june_july_2023_share"], height=0.36, facecolor=st["color"],
                edgecolor=retro.BLACK, lw=0.6)
        ax.text(100 * days + 1.2, i + 0.19, f"{100 * days:.1f}% of the days", va="center", fontsize=7.5)
        ax.text(100 * s["june_july_2023_share"] + 1.2, i - 0.19,
                f"{100 * s['june_july_2023_share']:.0f}% of the squared error", va="center", fontsize=7.5)
    ax.set_yticks(range(len(order)), [retro.DESIGN[s["design"]]["label"] for s in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 118)
    ax.set_xlabel("June-July 2023, share of each design's validation (%)")
    ax.set_title("Two months of smoke and plain TabPFN's validation error")
    fig.savefig(path)
    plt.close(fig)


def concentration_stats(data: dict) -> dict:
    """Held-out gains of experiments whose CV gain is concentrated vs spread out (H3)."""
    t = pd.concat([v["experiments"].iloc[1:] for v in data.values() if v is not None], ignore_index=True)
    t = t[t["concentration"].notna()]
    conc = t[t["concentration"] > 0.5]["lockbox_gain"]
    spread = t[t["concentration"] <= 0.5]["lockbox_gain"]
    test = stats.mannwhitneyu(conc, spread, alternative="less") if len(conc) and len(spread) else None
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
    p.add_argument("--data", default="data/nyc_pm25.csv")
    a = p.parse_args(argv)
    out, figs = Path(a.out), Path(a.figures)
    figs.mkdir(exist_ok=True)
    retro.use()
    data = {d: load(out, d) for d in ["holdout", "years", "forward"]}
    summary = {"smoke": [smoke_share(out, d, a.target) for d in data if data[d] is not None]}
    summary["shakeup"] = fig_shakeup(data, figs / "shakeup.png", out)
    fig_error_share(summary["smoke"], out, figs / "where_the_error_lives.png")
    fig_series(out, Path(a.data), a.target, figs / "series_and_designs.png")
    summary["concentration"] = concentration_stats(data)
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
