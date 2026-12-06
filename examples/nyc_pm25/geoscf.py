"""NASA GEOS-CF surface PM2.5 forecasts for the city and upstate, as a lookup table for Autofit (P2).

    python -m examples.nyc_pm25.geoscf download --start 2020-04-25 --end 2025-12-31   # 2 requests at a time
    python -m examples.nyc_pm25.geoscf table                                          # -> tables/geoscf_nyc.csv
    python -m examples.nyc_pm25.geoscf check                                          # -> tables/geoscf_check.json

For each day D, the forecast run issued at 12z on D-1 (written by about 23 UTC, so known on the
evening before D): the hourly mean surface PM2.5 at 35% relative humidity (`pm25_rh35_gcc`, µg/m³)
for the 24 hours of D in local standard time (05:30z on D to 04:30z on D+1), on five cells of the
0.25° grid: the city's (40.75°N, 73.75°W), two to the north (41.75°N and 42.75°N at 73.75°W) and two
to the north-west (41.75°N 74.75°W, 42.75°N 75.75°W). The v1 forecast runs are 120 hourly steps long
(five days) from 2020-04-24 on; earlier runs are 30 hours long and stop at 17:30z on D, so the table
starts on 2020-04-25 and ends on 2025-12-31 (run lengths from the server's DDS, read on 2026-12-06:
`time = 120` for the run of 2025-06-01, `time = 30` for 2020-03-01).
Source: NASA GMAO, OPeNDAP at opendap.nccs.nasa.gov (Keller et al. 2021, doi:10.1029/2020MS002413).
The raw responses are cached in data/raw/geoscf/ (not in git); the table is long: date, cell, hour
(0-23, local standard time) and pm25_rh35_gcc (named after the GEOS-CF variable, apart from the target).
A response whose time axis is not the run's hours (a server fault seen for a few runs) is kept as
`<run>.bad` and left out, so that day has no row.
"""
from __future__ import annotations

import argparse
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "raw" / "geoscf"
TABLE = ROOT / "tables" / "geoscf_nyc.csv"
BASE = "https://opendap.nccs.nasa.gov/dods/gmao/geos-cf/fcast/aqc_tavg_1hr_g1440x721_v1/aqc_tavg_1hr_g1440x721_v1"
# Hours 17..40 of the 12z run are 05:30z on D to 04:30z on D+1 (00:30 to 23:30 EST on D).
# Latitude 523:4:531 = 40.75, 41.75, 42.75 °N; longitude 417:4:425 = 75.75, 74.75, 73.75 °W.
QUERY = "pm25_rh35_gcc[17:40][0][523:4:531][417:4:425],time[17:40]"
CELLS = {"city": (0, 2), "north_1deg": (1, 2), "north_2deg": (2, 2), "northwest_1deg": (1, 1),
         "northwest_2deg": (2, 0)}       # (latitude index, longitude index) in the 3 x 3 box
USER_AGENT = "autofit-gate example (python urllib)"


def url(run: date) -> str:
    return f"{BASE}.{run:%Y%m%d}_12z.ascii?{QUERY}"


def fetch(run: date, tries: int = 3, timeout: int = 60) -> str | None:
    """The raw ascii response for the run of that date, or None if the server has no such run."""
    req = urllib.request.Request(url(run), headers={"User-Agent": USER_AGENT})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                text = r.read().decode("ascii", errors="replace")
            return text if text.startswith("pm25_rh35_gcc") else None
        except urllib.error.HTTPError as e:
            if e.code in (400, 404):
                return None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"no answer for the run of {run} after {tries} tries")


class BadTimeAxis(ValueError):
    """The server returned a time axis that is not the run's hours (seen for a few runs)."""


def parse(text: str) -> np.ndarray:
    """Values as [hour, lat, lon] (24 x 3 x 3), checking that the first hour is 05:30z."""
    vals, times, part = np.full((24, 3, 3), np.nan), [], "data"
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("time,"):
            if part != "done":                           # the time map comes twice: read the first
                part = "time"
            continue
        if part == "data" and line.startswith("["):
            idx, rest = line.split("]", 3)[:3], line.split(",", 1)[1]
            t, _, la = (int(x.strip("[")) for x in idx)
            vals[t, la, :] = [float(v) for v in rest.split(",")]
        elif part == "time" and line and line[0].isdigit():
            times += [float(v) for v in line.split(",")]
            part = "done"
    steps = np.diff(times) if len(times) > 1 else np.array([0.0])
    if not times or abs((times[0] % 1) * 24 - 5.5) > 0.01 or np.any(np.abs(steps - 1 / 24) > 1e-3):
        raise BadTimeAxis("unexpected time axis: hourly steps from 05:30z on day D expected")
    return vals


class ServerDown(RuntimeError):
    pass


def _one(run: date, pause: float, state: dict) -> str:
    """Fetch and cache one run: 'got', 'missing' (no such run), 'cached' or 'failed' (retry later)."""
    f = CACHE / f"{run:%Y%m%d}_12z.txt"
    miss = CACHE / f"{run:%Y%m%d}_12z.missing"
    bad = CACHE / f"{run:%Y%m%d}_12z.bad"
    if f.exists() or miss.exists() or bad.exists():
        return "cached"
    if state["consecutive_failures"] >= 10:
        raise ServerDown("10 runs in a row without an answer: the server looks down, try later")
    try:
        text = fetch(run)
    except RuntimeError:
        state["consecutive_failures"] += 1
        time.sleep(60)                                   # back off before this worker asks again
        return "failed"
    state["consecutive_failures"] = 0
    time.sleep(pause)
    if text is None:
        miss.write_text("no run on the server\n")
        return "missing"
    try:
        parse(text)
    except BadTimeAxis:
        bad.write_text(text)                             # kept for the record, left out of the table
        return "bad"
    f.write_text(text)
    return "got"


def download(start: date, end: date, pause: float = 1.0, workers: int = 2, log=print) -> dict:
    """One request per run date, `workers` at a time. Runs that time out are listed for a later pass."""
    from concurrent.futures import ThreadPoolExecutor
    CACHE.mkdir(parents=True, exist_ok=True)
    runs = [start - timedelta(days=1) + timedelta(days=i) for i in range((end - start).days + 1)]
    counts = {"got": 0, "missing": 0, "cached": 0, "failed": 0, "bad": 0}
    state = {"consecutive_failures": 0}
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (run, status) in enumerate(zip(runs, pool.map(lambda r: _one(r, pause, state), runs))):
            counts[status] += 1
            if status == "failed":
                failed.append(f"{run:%Y-%m-%d}")
            if (i + 1) % 100 == 0:
                log(f"{runs[i] + timedelta(days=1)}: {counts}")
    return {**counts, "failed_runs": failed}


FIRST_RUN = date(2020, 4, 24)        # the first 120-hour run; the table starts the day after


def table() -> pd.DataFrame:
    rows = []
    for f in sorted(CACHE.glob("*_12z.txt")):
        run = date(int(f.name[:4]), int(f.name[4:6]), int(f.name[6:8]))
        if run < FIRST_RUN:                       # a stray long run of 2019 left from a first probe
            continue
        d = (run + timedelta(days=1)).isoformat()
        v = parse(f.read_text())
        for cell, (la, lo) in CELLS.items():
            for h in range(24):
                rows.append((d, cell, h, round(float(v[h, la, lo]), 3)))
    out = pd.DataFrame(rows, columns=["date", "cell", "hour", "pm25_rh35_gcc"])
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLE, index=False)
    print(TABLE, len(out), "rows,", out["date"].nunique(), "days,", out["date"].min(), "to", out["date"].max())
    return out


def check() -> dict:
    """Checks of the table against itself and, on the selection days only, against the monitor."""
    import json
    t = pd.read_csv(TABLE)
    days = pd.date_range(FIRST_RUN + timedelta(days=1), "2025-12-31").strftime("%Y-%m-%d")
    w = t.pivot_table(index=["date", "cell"], columns="hour", values="pm25_rh35_gcc").to_numpy()
    mid, nb = w[:, 1:-1], np.maximum(w[:, :-2], w[:, 2:])
    city = t[t["cell"] == "city"].groupby("date")["pm25_rh35_gcc"].mean()
    city.index = pd.to_datetime(city.index)
    obs = pd.read_csv(ROOT / "data" / "nyc_pm25.csv", usecols=["date", "pm25"], parse_dates=["date"])
    obs = obs[(obs["date"] >= "2020-04-25") & (obs["date"] < "2025-06-01")].set_index("date")["pm25"]
    lags = {}
    for lag in (-1, 0, 1):                       # the forecast for D + lag against the measurement on D
        x = city.shift(-lag, freq="D").reindex(obs.index)
        m = x.notna()
        lags[f"{lag:+d}"] = {"spearman": float(obs[m].corr(x[m], method="spearman")), "days": int(m.sum())}
    out = {"rows": int(len(t)), "days": int(t["date"].nunique()), "first": t["date"].min(), "last": t["date"].max(),
           "days_without_rows": sorted(set(days) - set(t["date"])),
           "pm25_rh35_gcc_range": [float(t["pm25_rh35_gcc"].min()), float(t["pm25_rh35_gcc"].max())],
           "largest_hourly_step": float(np.nanmax(np.abs(np.diff(w, axis=1)))),
           "one_hour_spikes": int(np.sum((mid - nb > 40) & (mid > 3 * nb))),
           "selection_days_2020_04_25_to_2025_05_31": {
               "city_forecast_daily_mean": float(city.reindex(obs.index).mean()),
               "measured_daily_mean": float(obs.mean()),
               "spearman_by_lag_of_the_forecast": lags}}
    f = TABLE.with_name("geoscf_check.json")
    f.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--start", default="2020-04-25")
    d.add_argument("--end", default="2025-12-31")
    d.add_argument("--pause", type=float, default=1.0)
    d.add_argument("--workers", type=int, default=2)
    sub.add_parser("table")
    sub.add_parser("check")
    a = p.parse_args()
    if a.cmd == "download":
        print(download(date.fromisoformat(a.start), date.fromisoformat(a.end), a.pause, a.workers))
    elif a.cmd == "table":
        table()
    else:
        check()


if __name__ == "__main__":
    main()
