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

A fourth session, scored in AQI points (a metric file) so that the smoke days no longer dominate,
still pointed the wrong way: 32% of its final model's CV gain comes from the top 1% of days, yet CV
gain and held-out gain correlate at Spearman -0.45 across its experiments. One column explains
most of it. Experiment 006 is experiment 002 plus `t_years`, the years since 2015-01-01: it moved
the CV gain from +0.4% to +6.0% and the held-out gain from -1.7% to -7.1%, and three of the four
members of the final ensemble carry it. The validation fold comes after the training rows, as the
held-out year does; the same column helped on the first and hurt on the second.

A fifth session got NASA's GEOS-CF smoke forecast as a lookup table (`--table`) and three notes
sent with `autofit steer`. Its final model's CV gain still came from the top 1% of days (104%), but
CV and held-out gains agreed this time (Spearman +0.69 across 13 experiments), and the final model
gained 19.7% RMSE on the held-out year (90% interval +8.6% to +29.1%). With a feature that
anticipates the extreme days, the same validation fold ranked the experiments well. Three more
held-out years set up the same way (2021-22, 2023-24 and 2024-25) gave +2.1%, +10.1% and +6.7%.

### Three things that would have helped

- Per-fold scores in the leaderboard and the report (the agent wrote its own `perfold.py` in an
  earlier session to see them), and a warning when most of an experiment's CV gain comes from a
  few rows or one fold.
- Folds that only look back for rows in time order. The linked PR adds `--fold-order time`
  (`fold_order: "time"` in `start_session`): each fold trains only on the earlier folds and the
  negative rows. On its own it did not fix this series (the smoke days dominate the metric
  whatever the folds are), but it removes the training-on-the-future part.
- A note in the agent's guidance that a trend built from the date has to extrapolate on every
  day the model will predict, so a single recent validation fold can reward it by chance.

### Repro

https://github.com/PabloAlo/autofit-gate: `python -m examples.nyc_pm25.prepare`, then the loop in
its README. All three sessions' reports, records and experiment scripts are in
`runs/nyc_pm25/published/`, the per-experiment audit in `runs/nyc_pm25/audit_*/experiments.csv`.

`autofit doctor`: Autofit from main at 7ba1494 with the PR's commit on top, for all three sessions
(designs 1 and 2 use the default fold order), Claude Code 2.1.336, uv 0.12.16, Linux.
