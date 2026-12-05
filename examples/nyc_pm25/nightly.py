"""The early-morning forecast of the day's PM2.5 at Queens College, with the model the gate deployed.

    python -m examples.nyc_pm25.nightly --gate runs/nyc_pm25 --design forward --site site/

Run it soon after midnight in New York (AirNow publishes a day's means once it ends): it
forecasts the day that starts, from PM2.5 up to the day before, as the model was trained.

1. PM2.5 of the last 28 days, at Queens College and upstate: AirNow daily files (cached in
   data/live/). AirNow data are preliminary; the model was trained on the EPA's final values.
2. The weather of the day and the day before: the Open-Meteo forecast.
3. One row for the day with the columns the model was trained on.
4. The deployed model (`deploy.json`, written by `autofit-gate decide`) predicts it: Autofit's own
   model through `autofit predict`, or plain TabPFN (the session's baseline pipeline, refit on every
   row to date). Writes site/forecast.json and site/index.html, with an alert from the US EPA's
   "unhealthy for sensitive groups" level (35.5 µg/m³, 24-hour PM2.5) up.
"""
from __future__ import annotations

import argparse
import html
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from autofit_gate import autofit_cli

from .sources import METRO_COUNTIES, NYC_COUNTIES, TARGET_SITE, airnow_day, model_table, weather_forecast

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "data" / "live"
# US EPA 24-hour PM2.5 categories (2024 revision), µg/m³: upper bound, label.
CATEGORIES = [(9.0, "Good"), (35.4, "Moderate"), (55.4, "Unhealthy for sensitive groups"),
              (125.4, "Unhealthy"), (225.4, "Very unhealthy"), (float("inf"), "Hazardous")]
ALERT_AT = 35.5


def category(x: float) -> str:
    return next(label for upper, label in CATEGORIES if x <= upper)


def recent_sites(today: date, days: int = 28) -> pd.DataFrame:
    LIVE.mkdir(parents=True, exist_ok=True)
    parts = []
    for k in range(1, days + 1):
        d = today - timedelta(days=k)
        f = LIVE / f"airnow_ny_{d:%Y%m%d}.csv"
        if not f.exists():
            try:
                airnow_day(pd.Timestamp(d)).to_csv(f, index=False)
            except Exception as e:  # a missing day stays missing; the model takes NaN
                print(f"AirNow {d}: {e}")
                continue
        parts.append(pd.read_csv(f, dtype={"county": str, "site": str}))
    return pd.concat(parts, ignore_index=True)


def day_row(day: date) -> pd.DataFrame:
    s = recent_sites(day)
    s["date"] = pd.to_datetime(s["date"])
    tgt = s[(s["county"] == TARGET_SITE[0]) & (s["site"] == TARGET_SITE[1])].groupby("date")["pm25"].mean()
    up = s[~s["county"].isin(NYC_COUNTIES | METRO_COUNTIES)].groupby("date")["pm25"].mean()
    daily = pd.DataFrame({"pm25": tgt, "upstate": up})
    w = weather_forecast()
    table = model_table(daily, w)
    row = table[table["date"] == pd.Timestamp(day)].copy()
    row["date"] = row["date"].dt.strftime("%Y-%m-%d")
    return row.drop(columns=["pm25"])


def predict(row: pd.DataFrame, gate: Path, design: str) -> tuple[float, dict]:
    deploy = json.loads((gate / f"deploy_{design}.json").read_text())
    sid = deploy["session"]
    # The full session where it ran; in a fresh clone, the slim copy `autofit_gate.export` publishes.
    root = gate / "sessions" if (gate / "sessions" / sid).exists() else gate / "published" / "deployed"
    root = str(root.resolve())
    csv = LIVE / "day_row.csv"
    row.to_csv(csv, index=False)
    if deploy["model"] == "autofit":
        out = LIVE / "day_pred.csv"
        autofit_cli.predict(sid, csv, out, session_root=root)
        p = pd.read_csv(out)
        value = float(p[p.columns[-1]].iloc[0])
    else:
        from autofit_gate.audit import refit_predict, session_paths
        paths = session_paths(Path(root), sid)
        train = pd.read_csv(paths["work"] / "train.csv")
        lock = pd.read_csv(gate / "lockbox.csv")
        train = train.drop(columns="fold").rename(columns={"target": "pm25"})
        hist = pd.concat([train, lock[train.columns]], ignore_index=True)
        X, y = hist.drop(columns="pm25"), hist["pm25"]
        base = sorted(d for d in paths["exp"].iterdir() if d.name.startswith("001_"))[0]
        value = float(refit_predict(base / "pipeline.pkl", X, y, row[X.columns])[0])
    return value, deploy


def write_site(site: Path, day: date, value: float, deploy: dict) -> dict:
    site.mkdir(parents=True, exist_ok=True)
    out = {"site": "Queens College, New York City (AQS 36-081-0124)", "for": day.isoformat(),
           "issued": datetime.now(timezone.utc).isoformat(timespec="minutes"),
           "pm25_forecast": round(value, 1), "category": category(value), "alert": value >= ALERT_AT,
           "model": deploy["model"], "session": deploy["session"], "design": deploy.get("design"),
           "gate_reason": deploy.get("reason")}
    (site / "forecast.json").write_text(json.dumps(out, indent=2))
    banner = ("<p style='background:#ec4647;color:white;padding:8px'>Alert: unhealthy for sensitive groups "
              "or worse</p>" if out["alert"] else "")
    (site / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>PM2.5 forecast, Queens</title></head>"
        f"<body style='font-family:sans-serif;max-width:40em;margin:2em auto'>{banner}"
        f"<h1>{out['pm25_forecast']} µg/m³</h1><p>Daily mean PM2.5 forecast for {out['for']} at "
        f"{html.escape(out['site'])}: <b>{out['category']}</b>.</p>"
        f"<p>Model: {html.escape(out['model'])} (Autofit session {html.escape(out['session'])}), chosen by "
        f"autofit-gate: {html.escape(str(out['gate_reason']))}.</p>"
        f"<p style='color:#6b6b6b'>Issued {out['issued']}. AirNow data are preliminary.</p></body></html>")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gate", default="runs/nyc_pm25")
    p.add_argument("--design", default="forward")
    p.add_argument("--site", default="site")
    p.add_argument("--day", default=None, help="the day to forecast, YYYY-MM-DD (default: today in New York)")
    a = p.parse_args()
    day = date.fromisoformat(a.day) if a.day else (datetime.now(timezone.utc) - timedelta(hours=5)).date()
    row = day_row(day)
    value, deploy = predict(row, Path(a.gate), a.design)
    print(json.dumps(write_site(Path(a.site), day, value, deploy), indent=2))


if __name__ == "__main__":
    main()
