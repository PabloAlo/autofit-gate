"""NASA GEOS-CF surface PM2.5 forecasts for the city and upstate, as a lookup table for Autofit (P2).

    python -m examples.nyc_pm25.geoscf download --start 2019-01-01 --end 2025-12-31   # one request a second
    python -m examples.nyc_pm25.geoscf table                                          # -> tables/geoscf_nyc.csv

For each day D, the forecast run issued at 12z on D-1 (written by about 23 UTC, so known on the
evening before D): the hourly mean surface PM2.5 at 35% relative humidity (`pm25_rh35_gcc`, µg/m³)
for the 24 hours of D in local standard time (05:30z on D to 04:30z on D+1), on five cells of the
0.25° grid: the city's (40.75°N, 73.75°W), two to the north (41.75°N and 42.75°N at 73.75°W) and two
to the north-west (41.75°N 74.75°W, 42.75°N 75.75°W). GEOS-CF v1 forecasts cover 2019 to 2025.
Source: NASA GMAO, OPeNDAP at opendap.nccs.nasa.gov (Keller et al. 2021, doi:10.1029/2020MS002413).
The raw responses are cached in data/raw/geoscf/ (not in git); the table is long: date, cell, hour, pm25.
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


def parse(text: str) -> np.ndarray:
    """Values as [hour, lat, lon] (24 x 3 x 3), checking that the first hour is 05:30z."""
    vals, times, part = np.full((24, 3, 3), np.nan), [], "data"
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("time,"):
            part = "time"
            continue
        if part == "data" and line.startswith("["):
            idx, rest = line.split("]", 3)[:3], line.split(",", 1)[1]
            t, _, la = (int(x.strip("[")) for x in idx)
            vals[t, la, :] = [float(v) for v in rest.split(",")]
        elif part == "time" and line and line[0].isdigit():
            times += [float(v) for v in line.split(",")]
            part = "done"
    if not times or abs((times[0] % 1) * 24 - 5.5) > 0.01:
        raise ValueError("unexpected time axis: the first hour should be 05:30z on day D")
    return vals


def download(start: date, end: date, pause: float = 1.0, log=print) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    got = missing = 0
    day = start
    for _ in range((end - start).days + 1):            # bounded: one request per day at most
        run = day - timedelta(days=1)
        f = CACHE / f"{run:%Y%m%d}_12z.txt"
        miss = CACHE / f"{run:%Y%m%d}_12z.missing"
        if not f.exists() and not miss.exists():
            text = fetch(run)
            if text is None:
                miss.write_text("no run on the server\n")
                missing += 1
            else:
                parse(text)
                f.write_text(text)
                got += 1
            time.sleep(pause)
        if day.day == 1:
            log(f"{day}: {got} downloaded, {missing} missing so far")
        day += timedelta(days=1)
    return {"downloaded": got, "missing": missing}


def table() -> pd.DataFrame:
    rows = []
    for f in sorted(CACHE.glob("*_12z.txt")):
        run = pd.Timestamp(f.name[:8])
        d = (run + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        v = parse(f.read_text())
        for cell, (la, lo) in CELLS.items():
            for h in range(24):
                rows.append((d, cell, h, round(float(v[h, la, lo]), 3)))
    out = pd.DataFrame(rows, columns=["date", "cell", "hour", "pm25"])
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(TABLE, index=False)
    print(TABLE, len(out), "rows,", out["date"].nunique(), "days,", out["date"].min(), "to", out["date"].max())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--start", default="2019-01-01")
    d.add_argument("--end", default="2025-12-31")
    d.add_argument("--pause", type=float, default=1.0)
    sub.add_parser("table")
    a = p.parse_args()
    if a.cmd == "download":
        print(download(date.fromisoformat(a.start), date.fromisoformat(a.end), a.pause))
    else:
        table()


if __name__ == "__main__":
    main()
