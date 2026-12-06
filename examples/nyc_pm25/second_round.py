"""Figure of the second round (prereg/PREREGISTRATION_v2.md), from the run files (no API calls).

    python -m examples.nyc_pm25.second_round        # writes figures/second_round.png

(a) P1, the session scored in AQI points: each experiment's CV gain against its held-out gain, filled
when its code builds the years-since-2015 trend (`t_years`); the arrow is the one change from 002 to 006.
(b) TabPFN's ceiling: June 2023, measured against plain TabPFN-4 trained on 2015-2022, with the target
as it is and relative to the day before.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from autofit_gate import retro

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 190 / 25.4


def main() -> None:
    retro.use()
    run = ROOT / "runs" / "nyc_pm25_aqi"
    t = pd.read_csv(run / "audit_holdout" / "experiments.csv").iloc[1:]
    code = next((run / "published").glob("holdout_*/experiments"))
    trend = np.array([("t_years" in (code / f"{e}.py").read_text()) for e in t["experiment"]])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
    ax.axhline(0, color=retro.BLACK, lw=0.7, ls="--")
    ax.axvline(0, color=retro.BLACK, lw=0.7, ls="--")
    x, y = 100 * t["cv_gain"].to_numpy(), 100 * t["lockbox_gain"].to_numpy()
    ax.plot(x[trend], y[trend], ls="none", marker="o", color=retro.RED, ms=6, label="builds the years-since-2015 trend")
    ax.plot(x[~trend], y[~trend], ls="none", marker="o", color=retro.RED, mfc="white", mew=1.3, ms=6,
            label="does not")
    e = t.set_index("experiment")
    a0, a1 = e.loc["002_portfolio_preprocess"], e.loc["006_date_to_time_index"]
    ax.annotate("", xy=(100 * a1["cv_gain"], 100 * a1["lockbox_gain"]),
                xytext=(100 * a0["cv_gain"], 100 * a0["lockbox_gain"]),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=retro.BLACK))
    mx = 50 * (a0["cv_gain"] + a1["cv_gain"])
    my = 50 * (a0["lockbox_gain"] + a1["lockbox_gain"])
    ax.text(mx + 0.25, my + 0.35, "002 → 006: adds t_years", fontsize=6.5, ha="left")
    rho = stats.spearmanr(t["cv_gain"], t["lockbox_gain"]).statistic
    retro.title(ax, "a", f"P1, scored in AQI points\nSpearman $\\rho$ = {rho:+.2f}, $n$ = {len(t)}".replace("-0.", "−0."))
    ax.set_xlabel("CV gain over plain TabPFN (%)")
    ax.set_ylabel("Gain on the held-out year (%)")
    ax.legend(loc="upper right", fontsize=6.5)
    c = pd.read_csv(ROOT / "runs" / "ceiling" / "forecasts_2023.csv", parse_dates=["date"])
    w = c[(c["date"] >= "2023-05-30") & (c["date"] <= "2023-06-20")]
    bx.axhline(58.71, color=retro.BLACK, ls=":", lw=0.8)
    bx.text(pd.Timestamp("2023-06-10"), 61.5, "highest day in the training years (58.7)", fontsize=6.5)
    bx.plot(w["date"], w["pm25"], color=retro.BLACK, marker="s", ms=3.5, lw=1.6, label="measured")
    bx.plot(w["date"], w["level"], color=retro.RED, marker="o", ms=3.5, lw=1.0, label="TabPFN-4, target as is")
    bx.plot(w["date"], w["relative"], color=retro.BLUE, marker="D", ms=3.2, lw=1.0, ls="--",
            label="TabPFN-4, relative to the day before")
    bx.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 9, 13, 17]))
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    bx.set_ylabel("PM$_{2.5}$ (µg/m$^3$)")
    retro.title(bx, "b", "Queens College, June 2023 (trained on 2015-2022)")
    bx.legend(loc="upper right", fontsize=6.5)
    fig.savefig(ROOT / "figures" / "second_round.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
