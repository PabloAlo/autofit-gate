"""Figure of P3 (prereg/PREREGISTRATION_v2.md), from runs/p3/p3.json (no API calls).

    python -m examples.nyc_pm25.p3 report      # first: writes runs/p3/p3.json
    python -m examples.nyc_pm25.p3_figure      # writes figures/p3_gate.png

(a) Each held-out year: RMSE gain of Autofit's final model over plain TabPFN, with its 90% weekly
block-bootstrap interval, for the default arm and the framed arm (GEOS-CF table and notes). Filled
marker: the gate deployed Autofit; open: it kept plain TabPFN.
(b) Regret summed over the four years (RMSE of the option taken minus that of the better option, in
µg/m³): the gate, always Autofit and always plain TabPFN, per arm.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autofit_gate import retro

ROOT = Path(__file__).resolve().parents[2]
WIDTH = 190 / 25.4
ARM = {"default": dict(color=retro.RED, marker="o", label="default: no table, no notes"),
       "framed": dict(color=retro.BLUE, marker="s", label="framed: GEOS-CF table and the notes")}


def main() -> None:
    retro.use()
    p3 = json.loads((ROOT / "runs" / "p3" / "p3.json").read_text())
    rows = [r for r in p3["rows"] if not r.get("missing")]
    origins = sorted({r["origin"] for r in rows})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})

    ax.axvline(0, color=retro.BLACK, lw=0.7, ls="--")
    for arm, st in ARM.items():
        off = -0.14 if arm == "default" else 0.14
        for r in (x for x in rows if x["arm"] == arm):
            yy = len(origins) - 1 - origins.index(r["origin"]) + off
            g, (lo, hi) = 100 * r["gain"], (100 * v for v in r["interval90"])
            ax.errorbar(g, yy, xerr=[[g - lo], [hi - g]], fmt="none", ecolor=st["color"], lw=1.0, capsize=2.5)
            ax.plot(g, yy, ls="none", marker=st["marker"], color=st["color"], ms=5,
                    mfc=st["color"] if r["deploy"] == "autofit" else "white", mew=1.2)
    for arm, st in ARM.items():
        ax.plot([], [], ls="none", marker=st["marker"], color=st["color"], mfc="white", mew=1.2, label=st["label"])
    ax.plot([], [], ls="none", marker="o", color=retro.BLACK, label="filled: the gate deployed Autofit")
    ax.set_yticks(range(len(origins)))
    ax.set_yticklabels([f"{o[:4]}-{int(o[:4]) + 1}" for o in origins][::-1])
    ax.set_ylim(-0.6, len(origins) - 0.4)
    ax.set_xlabel("RMSE gain over plain TabPFN, 90% interval (%)")
    retro.title(ax, "a", "Four held-out years, June to May")

    width = 0.36
    labels = ["the gate", "always Autofit", "always TabPFN"]
    for i, (arm, st) in enumerate(ARM.items()):
        r = [x for x in rows if x["arm"] == arm]
        if len(r) != len(origins):
            continue
        best = [min(x["rmse_plain_tabpfn"], x["rmse_autofit"]) for x in r]
        vals = [sum(x["regret_gate"] for x in r), sum(x["regret_always_autofit"] for x in r),
                sum(x["rmse_plain_tabpfn"] - b for x, b in zip(r, best))]
        xs = np.arange(3) + (i - 0.5) * width
        bx.bar(xs, vals, width=width * 0.92, color="white", edgecolor=st["color"], lw=1.1,
               hatch="////" if arm == "framed" else None, label=arm)
        for x, v in zip(xs, vals):
            bx.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    bx.set_xticks(range(3))
    bx.set_xticklabels(labels, fontsize=7)
    bx.set_ylabel("Summed regret (µg/m$^3$ of RMSE)")
    top = bx.get_ylim()[1]
    bx.set_ylim(0, 1.25 * top)
    bx.legend(loc="upper left", fontsize=6.5)
    retro.title(bx, "b", "Regret over the four years")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7)
    fig.savefig(ROOT / "figures" / "p3_gate.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
