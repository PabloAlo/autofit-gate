# Issue draft for PriorLabs/autofit

**Title:** Rows in time order: one extreme period can pick the session's experiments (repro with public data)

### What I did

Autofit 0.1.1 on a public daily series, tomorrow's PM2.5 at one New York City monitor
(EPA AQS, 2015-2026, about 3,800 days), with the latest year held out where Autofit never sees it.
Three sessions, 15 experiments each, identical except for the `fold` column:

1. the recommended setup for time order: the latest 20% of rows = fold 0, the rest = -1;
2. one fold per calendar year (each trains on all other years, later ones included);
3. one fold per year trained on earlier years only (the change in the linked PR).

### What happens

The June 2023 wildfire smoke (two months, up to 202.6 µg/m³ when other years stay under 60) holds
62% to 87% of plain TabPFN's validation squared error in all three designs. In 34 of the 35
experiments that beat the baseline in CV, the top 1% of validation days give more than the whole
gain (the other 99% get worse in sum); in all 35 they give more than half of it. The agent sees this and works on it ("gained on the smoke fold"), which is what CV rewards.

On the held-out year the final models score +5.1%, -6.7% and -3.6% RMSE against plain TabPFN, and
across experiments CV gain and held-out gain correlate at Spearman +0.25, -0.62 and -0.37. In the
leave-one-year-out session the four experiments that look best in CV all lose 4% to 15% on the
held-out year: a fractional-year trend feature, for example, interpolates between the years
around each fold and has to extrapolate on new days.

### Two things that would have helped

- Per-fold scores in the leaderboard and the report (the agent wrote its own `perfold.py` in an
  earlier session to see them), and a warning when most of an experiment's CV gain comes from a
  few rows or one fold.
- Folds that only look back for rows in time order. The linked PR adds `--fold-order time`
  (`fold_order: "time"` in `start_session`): each fold trains only on the earlier folds and the
  negative rows. On its own it did not fix this series (the smoke days dominate the metric
  whatever the folds are), but it removes the training-on-the-future part.

### Repro

https://github.com/PabloAlo/autofit-gate: `python -m examples.nyc_pm25.prepare`, then the loop in
its README. All three sessions' reports, records and experiment scripts are in
`runs/nyc_pm25/published/`, the per-experiment audit in `runs/nyc_pm25/audit_*/experiments.csv`.

`autofit doctor`: Autofit from main at 7ba1494 with the PR's commit on top, for all three sessions
(designs 1 and 2 use the default fold order), Claude Code 2.1.336, uv 0.12.16, Linux.
