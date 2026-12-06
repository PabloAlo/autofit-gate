"""Map of the example: the target monitor, the other city monitors and the upstate ones behind `upstate_lag*`.

    python -m examples.nyc_pm25.study_area          # writes figures/study_area.png

Monitor coordinates from the EPA AQS 2025 daily file (data/raw/aqs_ny_sites_2025.csv); land, lakes and
state borders from Natural Earth 1:50m (public domain), clipped in examples/nyc_pm25/static/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

from autofit_gate import retro

ROOT = Path(__file__).resolve().parents[2]
WATER = "#e8f7f7"


def main() -> None:
    retro.use()
    sites = pd.read_csv(ROOT / "data/raw/aqs_ny_sites_2025.csv", dtype={"county": str, "site": str})
    static = Path(__file__).parent / "static"
    fig, ax = plt.subplots(figsize=(190 / 25.4 * 0.62, 4.6))
    ax.set_facecolor(WATER)
    for name, face, edge, lw, ls in [("coast_ne_us_lonlat", "white", retro.BLACK, 0.6, "-"),
                                     ("lakes_ne_us_lonlat", WATER, retro.BLACK, 0.5, "-"),
                                     ("states_ne_us_lonlat", "none", retro.BLACK, 0.4, ":"),
                                     ("new_york_state_lonlat", "none", retro.BLACK, 1.2, "-")]:
        rings = np.load(static / f"{name}.npz")
        for k in rings.files:
            ax.add_patch(Polygon(rings[k], closed=True, facecolor=face, edgecolor=edge, lw=lw, ls=ls))
    styles = {
        "upstate": dict(marker="^", color=retro.BLUE, mfc="white", ms=6, mew=1.3,
                        label="upstate monitors, averaged into upstate_lag1 and _lag2"),
        "metro (not used)": dict(marker="s", color=retro.BLACK, mfc="white", ms=5, mew=1.0,
                                 label="metro-area monitors (not used)"),
        "city": dict(marker="o", color=retro.RED, mfc="white", ms=5, mew=1.2, label="other New York City monitors"),
        "target": dict(marker="*", color=retro.RED, mfc=retro.RED, ms=13, mew=0.8,
                       label="Queens College, the monitor forecast (AQS 36-081-0124)"),
    }
    for g, st in styles.items():
        s = sites[sites["group"] == g]
        ax.plot(s["lon"], s["lat"], ls="none", **st)
    t = sites[sites["group"] == "target"].iloc[0]
    ax.annotate("New York City", (t["lon"] - 0.12, t["lat"] - 0.05), xytext=(t["lon"] - 1.9, t["lat"] - 0.38),
                fontsize=8, arrowprops=dict(arrowstyle="-", color=retro.BLACK, lw=0.6))
    lat0 = 42.5
    ax.set_xlim(-80.2, -71.6)
    ax.set_ylim(40.2, 45.2)
    ax.set_aspect(1 / np.cos(np.deg2rad(lat0)))
    km_per_deg = 111.32 * np.cos(np.deg2rad(lat0))
    x0, y0 = -79.6, 40.55
    ax.plot([x0, x0 + 100 / km_per_deg], [y0, y0], color=retro.BLACK, lw=2)
    ax.text(x0 + 50 / km_per_deg, y0 + 0.12, "100 km", ha="center", fontsize=7)
    ax.annotate("N", xy=(-72.1, 44.9), xytext=(-72.1, 44.3), ha="center", fontsize=8,
                arrowprops=dict(arrowstyle="-|>", color=retro.BLACK, lw=0.8))
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_title("New York State PM$_{2.5}$ monitors (EPA AQS, 2025)")
    ax.text(-75.6, 42.6, "NEW YORK", fontsize=8, ha="center", style="italic")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=7, handlelength=1.5, ncol=1)
    out = ROOT / "figures" / "study_area.png"
    fig.savefig(out)
    plt.close(fig)
    print(out, sites.groupby("group").size().to_dict())


if __name__ == "__main__":
    main()
