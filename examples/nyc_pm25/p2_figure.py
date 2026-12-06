"""Figure of P2 (prereg/PREREGISTRATION_v2.md), from the run files (no API calls).

    python -m examples.nyc_pm25.prereg_v2      # first: writes runs/prereg_v2.json
    python -m examples.nyc_pm25.p2_figure      # writes figures/p2_geoscf.png

(a) The session with the GEOS-CF table and the steering notes: each experiment's CV gain against its
held-out gain (RMSE, the whole held-out year), filled when its code feeds the table to the pipeline.
(b) The pre-registered comparisons on the held-out days the forecasts cover (2025-06-01 to
2025-12-31), and the gate's on the whole year: RMSE gain with its 90% weekly block-bootstrap interval.
(c) Summer 2025 in the held-out year: measured, plain TabPFN, the final model, and the GEOS-CF
forecast for the city cell (daily mean, right axis).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from autofit_gate import retro
from examples.nyc_pm25.prereg_v2 import uses_table

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 190 / 25.4


def main() -> None:
    retro.use()
    run = ROOT / "runs" / "nyc_pm25_geoscf"
    t = pd.read_csv(run / "audit_holdout" / "experiments.csv").iloc[1:]
    code = next((run / "published").glob("holdout_*/experiments"))
    used = np.array([uses_table((code / f"{e}.py").read_text()) for e in t["experiment"]])
    p2 = json.loads((ROOT / "runs" / "prereg_v2.json").read_text())["P2"]
    fig = plt.figure(figsize=(WIDTH, 6.0))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.25], height_ratios=[1, 0.95], hspace=0.42, wspace=0.55)
    ax, bx, cx = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])

    ax.axhline(0, color=retro.BLACK, lw=0.7, ls="--")
    ax.axvline(0, color=retro.BLACK, lw=0.7, ls="--")
    x, y = 100 * t["cv_gain"].to_numpy(), 100 * t["lockbox_gain"].to_numpy()
    ax.plot(x[used], y[used], ls="none", marker="o", color=retro.BLUE, ms=6, label="feeds the GEOS-CF table")
    ax.plot(x[~used], y[~used], ls="none", marker="o", color=retro.BLUE, mfc="white", mew=1.3, ms=6,
            label="does not")
    rho = stats.spearmanr(t["cv_gain"], t["lockbox_gain"]).statistic
    retro.title(ax, "a", f"P2, with the table and the notes\nSpearman $\\rho$ = {rho:+.2f}, $n$ = {len(t)}"
                .replace("-0.", "−0."))
    ax.set_xlabel("CV gain over plain TabPFN (%)")
    ax.set_ylabel("Gain on the held-out year (%)")
    ax.legend(loc="best", fontsize=6.5)

    g = p2["gate_full_year"]
    rows = [
        ("P2b: Autofit with the table\nvs plain TabPFN", p2["P2b"]["gain"], p2["P2b"]["interval90"], retro.BLUE, "o"),
        ("P2c: Autofit with the table\nvs the control", p2["P2c"]["gain"], p2["P2c"]["interval90"], retro.BLUE, "o"),
        ("control: plain TabPFN with two\nGEOS-CF columns vs without", p2["the_two_columns_alone"]["gain"],
         p2["the_two_columns_alone"]["interval90"], retro.RED, "s"),
        ("gate, whole held-out year:\nAutofit vs plain TabPFN", g["lockbox_gain"], g["lockbox_gain_interval"],
         retro.BLACK, "D"),
    ]
    bx.axvline(0, color=retro.BLACK, lw=0.7, ls="--")
    for i, (label, gain, (lo, hi), color, marker) in enumerate(rows):
        yy = len(rows) - 1 - i
        bx.errorbar(100 * gain, yy, xerr=[[100 * (gain - lo)], [100 * (hi - gain)]], fmt=marker, color=color,
                    ms=5, lw=1.1, capsize=3)
        bx.text(100 * gain, yy + 0.16, f"{100 * gain:+.1f}%".replace("-", "−"), fontsize=6.5, va="bottom",
                ha="center")
    bx.set_yticks(range(len(rows)))
    bx.set_yticklabels([r[0] for r in rows][::-1], fontsize=6.5)
    bx.set_ylim(-0.6, len(rows) - 0.3)
    bx.set_xlabel("RMSE gain, 90% interval (%)")
    retro.title(bx, "b", "Held-out days with forecasts (Jun-Dec 2025)")

    lock = pd.read_csv(run / "lockbox.csv", parse_dates=["date"])
    z = np.load(run / "audit_holdout" / "final_errors.npz")
    y = lock["pm25"].to_numpy(float)
    lock["base"], lock["final"] = z["lock_base"] + y, z["lock_model"] + y
    tab = pd.read_csv(ROOT / "tables" / "geoscf_nyc.csv", parse_dates=["date"])
    city = tab[tab["cell"] == "city"].groupby("date")["pm25_rh35_gcc"].mean()
    w = lock[(lock["date"] >= "2025-06-01") & (lock["date"] <= "2025-08-31")]
    gx = cx.twinx()
    gc = city.reindex(w["date"])
    gx.plot(gc.index, gc.to_numpy(), color=retro.GREEN, ls="--", lw=0.9, label="GEOS-CF forecast, city cell (right axis)")
    gx.set_ylabel("GEOS-CF forecast (µg/m$^3$)", color=retro.GREEN)
    gx.tick_params(axis="y", colors=retro.GREEN)
    gx.set_ylim(0, 1.45 * np.nanmax(gc.to_numpy()))
    cx.plot(w["date"], w["pm25"], color=retro.BLACK, marker="s", ms=2.8, lw=1.5, label="measured")
    cx.plot(w["date"], w["base"], color=retro.RED, marker="o", mfc="white", ms=3.0, lw=0.9, label="plain TabPFN-4")
    cx.plot(w["date"], w["final"], color=retro.BLUE, marker="o", ms=3.0, lw=0.9,
            label="Autofit with the table (deployed by the gate)")
    cx.set_ylim(0, 1.45 * max(w[["pm25", "base", "final"]].max()))
    cx.set_zorder(gx.get_zorder() + 1)
    cx.patch.set_visible(False)
    cx.set_ylabel("PM$_{2.5}$ (µg/m$^3$)")
    cx.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    cx.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    h1, l1 = cx.get_legend_handles_labels()
    h2, l2 = gx.get_legend_handles_labels()
    cx.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.5, ncol=2)
    retro.title(cx, "c", "Queens College, summer 2025 (held-out year)")
    fig.savefig(ROOT / "figures" / "p2_geoscf.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
