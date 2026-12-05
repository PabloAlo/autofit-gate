"""Copy what a session shows into the repository, without machine paths.

    python -m autofit_gate.export runs/nyc_pm25

For each design: Autofit's HTML report, the leaderboard, the experiment records, the final
model's composition and every experiment's train.py (the agent's code), under
runs/<task>/published/<design>_<session>/. For the deployed session also the training table and
the baseline pipeline, so the nightly job can serve plain TabPFN from a fresh clone. Absolute
paths are replaced by `<repo>` or `~`.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .audit import session_paths

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".html", ".md", ".jsonl", ".json", ".py", ".csv"}


def _clean(text: str) -> str:
    return text.replace(str(ROOT), "<repo>").replace(str(Path.home()), "~")


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix in TEXT:
        dst.write_text(_clean(src.read_text(errors="replace")))
    else:
        shutil.copy(src, dst)


def export(out: Path) -> list[Path]:
    done = []
    for design in ["holdout", "years", "forward"]:
        f = out / f"session_{design}.txt"
        if not f.exists():
            continue
        sid = f.read_text().strip()
        paths = session_paths(out / "sessions", sid)
        dest = out / "published" / f"{design}_{sid}"
        for name in ["report.html", "leaderboard.md", "experiments.jsonl", "final_model.json", "_cv_config.json"]:
            if (paths["exp"] / name).exists():
                _copy(paths["exp"] / name, dest / name)
        for exp in sorted(d for d in paths["exp"].iterdir() if d.is_dir()):
            if (exp / "train.py").exists():
                _copy(exp / "train.py", dest / "experiments" / f"{exp.name}.py")
        deploy = out / f"deploy_{design}.json"
        if deploy.exists() and json.loads(deploy.read_text()).get("session") == sid:
            slim = out / "published" / "deployed" / sid / "work"
            _copy(paths["work"] / "train.csv", slim / "train.csv")
            base = sorted(d for d in paths["exp"].iterdir() if d.is_dir() and d.name.startswith("001_"))[0]
            _copy(base / "pipeline.pkl", slim / paths["exp"].name / base.name / "pipeline.pkl")
        done.append(dest)
    return done


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    a = p.parse_args()
    for d in export(Path(a.out)):
        print(d)


if __name__ == "__main__":
    main()
