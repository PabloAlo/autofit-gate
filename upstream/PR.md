# Pull request draft for PriorLabs/autofit

**Branch:** `PabloAlo:time-ordered-folds` → `PriorLabs:main` (one commit, `0001-folds-in-time-order.patch`)

**Title:** Folds in time order: `--fold-order time` trains each fold only on earlier folds

### Why

With a `fold` column, every fold trains on all other folds. For rows in time order that means
training on the future, so the skill recommends a single latest-period holdout, which is noisy and
can be one unusual period. This adds the usual backtest: give the periods fold values `0, 1, 2, ...`
in time order and the earliest rows `-1`, start with `--fold-order time`, and each fold is predicted
by a model trained only on the earlier folds and the negative rows. Issue #16 has a repro on
public data.

### What changes

- `evaluate.py`: `_predefined_fold_splits(..., time_order=True)` trains fold `f` on rows with
  `fold < f`; `evaluate()` reads `fold_order` from the session's `_cv_config.json`, so `train.py`
  and the agent never touch it (both the per-fold path and server CV get the same splits).
- `prompt.py`: writes `fold_order` into `_cv_config.json` and tells the agent the folds train on the
  past only.
- `autofit.py`, `host.py`, `cli.py`, `mcp_server.py`: the option end to end (`--fold-order {any,time}`,
  `fold_order` in `start_session`), validated; `check_data` refuses time order without a `fold`
  column or without earlier rows for the first fold, with a message that says what to do. For a
  classification it also refuses rows before the earliest fold that miss a class, since that fold's
  model would predict fewer classes than the others (`_predefined_fold_splits` checks the same).
- `sessions.py`, `control.py`, `report_facts.py`, `report_html.py`, `fingerprint.py`: the setup line,
  `status --json` (`setup.cv.fold_order`), the report's wording, and the CV key (sessions with
  another fold order are not compared).
- `skills/autofit/SKILL.md`: offers "several periods, each predicted from the rows before it"
  next to the latest-rows holdout, which stays the recommendation.

The default (`any`) behaves exactly as before.

### Tests

New: the splits in time order, the refusal without earlier rows or with a class missing from them,
an `evaluate()` run where no fold in time order trains on a later row (and one in any order that
does), `check_data`, and the CLI option. `uv run ruff check .`, `uv run ruff format --check .` and
`uv run pytest -n 4 tests` (1,191 passed) are clean.

### Tried live

A 15-experiment session on the repro data ran end to end with `--fold-order time`
(`status --json` shows `fold_order: "time"`; session `e65bab` in the repro repository).
