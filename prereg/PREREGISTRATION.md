# Pre-registration (committed before any Autofit session on these data)

Written on 2026-12-05, before the first Autofit session and before any model saw the lockbox.

## Why

Autofit picks its experiments and its ensemble by cross-validation. With rows in time order it
validates on one period (its recommended setup), or on user-defined blocks in which every block
also trains on the later ones. In a private test on another series (not published), one block held
an extreme episode; the experiments Autofit kept fixed that block and were worse than plain
TabPFN on the following year. This study asks whether that happens on public data, whether a
validation that only looks back avoids it, and whether a simple deployment gate would have caught it.

## Data

`data/nyc_pm25.csv`, built by `python -m examples.nyc_pm25.prepare`: one row per day from
2015-02-01 to 2026-05-31; the target `pm25` is the daily mean PM2.5 (µg/m³) at Queens College
(EPA AQS site 36-081-0124); features are PM2.5 up to the day before (city and upstate New York),
ERA5 weather of the day and the day before (Open-Meteo), and the calendar. The June 2023 wildfire
smoke (up to 202.6 µg/m³ on 2023-06-07) is the extreme episode.

## Split

- **Lockbox** ("private leaderboard"): 2025-06-01 to 2026-05-31. No Autofit session sees it; it is
  scored only after the three sessions below have ended.
- **Selection data**: 2015-02-01 to 2025-05-31, given to Autofit.

## Three validation designs (one Autofit session each)

| Design | `fold` column | How a fold trains |
|---|---|---|
| D1 `holdout` | latest 20% of the selection rows = 0, the rest = -1 | on the earlier rows (Autofit's recommended setup for time order) |
| D2 `years` | calendar year: 2015 = 0 ... 2025 = 10 | on every other year, later ones included (Autofit's `fold` semantics) |
| D3 `forward` | 2015-2017 = -1, then 2018 = 0 ... 2025 = 7 | only on earlier years (`--fold-order time`, the change proposed to Autofit) |

Everything else is identical: the same CSV, the same context text (`examples/nyc_pm25/context.md`),
Autofit from the same commit (the fork with `--fold-order`), `--metric rmse`, `--max-iterations 15`,
`--model claude-opus-5-5`, default effort, no steering during the run.

## Outcomes

1. **Primary.** For each design, the lockbox RMSE of Autofit's final model relative to plain
   TabPFN fit on the same selection data (`autofit score` on the lockbox): the lockbox gain.
2. For each experiment of each session: its cross-validation gain over the session's baseline
   (from the session) and its lockbox gain (`autofit-gate audit` refits the experiment on all the
   selection data and scores the lockbox). Spearman correlation between the two per design.
3. Gain concentration of each experiment and of the final model: the share of its CV gain in
   squared error that comes from the top 1% of validation days.
4. The share of the baseline's validation squared error that falls in June-July 2023, per design.
5. Lockbox MAE, as a check that does not weight extreme days as much.

## Hypotheses

- **H1** (the trap exists): in D1 and D2, June-July 2023 holds more than half of the baseline's
  validation squared error.
- **H2** (it matters): the lockbox gain is lowest in D1 and highest in D3. One session per design,
  so this comparison is descriptive, not a test.
- **H3** (the gate helps): experiments whose CV gain is concentrated (top-1% share above 50%) have
  lower lockbox gains than the others (one-sided Mann-Whitney over all sessions' experiments).

## Gate rule (fixed now; `autofit_gate/decide.py`)

Deploy Autofit's final model if its lockbox gain is positive and either its CV gain is not
concentrated (top-1% share at most 50%) or the 90% block-bootstrap interval of its lockbox gain
(weekly blocks, 2,000 resamples) is above zero. Otherwise keep plain TabPFN. The exit code says
which (0: deploy, 3: keep the baseline), so a cron job or a CI step can act on it.

## Budget

At most 6M TabPFN credits for the sessions and the audit, and 6 USD of agent use per session
(`--max-cost 6`).
