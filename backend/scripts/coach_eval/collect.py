"""Analyse the local clips once and keep the results as the eval's reports.

    E:/PROJECTS/Aero_sim/.venv/Scripts/python.exe scripts/coach_eval/collect.py [--jobs 3]

Same detectors as production, no model call. Output: upload/coach_eval/results
(git-ignored), pictures stripped: a report here is numbers only. A case is
named by its number, not by the file or the person.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
REPO = BACKEND.parent
UP = REPO / "upload"
OUT = UP / "coach_eval" / "results"

TT, TRI, HOODS = "tt_aero", "triathlon", "road_hoods"
CK = "test_cranks"
CLIPS: list[tuple[str, str, str | None]] = [
    *[(f"Artur_test/IMG_{n}.MOV", "bike", TRI) for n in (6707, 6702, 6704, 6705, 6706)],
    *[(f"{CK}/**/IMG_{n}.MOV", "bike", TRI) for n in (7140, 7138, 7146, 7154, 7150, 7148)],
    *[(f"IMG_{n}.MOV", "bike", TT) for n in (4088, 4090, 4091, 4148, 4149, 9981)],
    ("FB-02.MP4", "bike", TRI), ("IMG_3088.MP4", "bike", TRI), ("doc_2026-12-02_23-25-07.mp4", "bike", TRI),
    *[(f"Check/IMG_{n}.MP4", "bike", TRI) for n in (5569, 5570, 5571, 5572, 5575, 5576, 5577, 5579, 5620)],
    ("FB-01.MP4", "bike", HOODS), ("Check/IMG_5618.MP4", "bike", HOODS),
    *[(f"IMG_{n}.MOV", "bike", HOODS) for n in (4525, 4526, 4527, 4528, 4529)],
    *[(f"IMG_{n}.MOV", "run", None) for n in (3979, 4004, 4258, 4262)],
    ("IMG_3975_cropped.mp4", "run", None),
    ("Check/IMG_5585.MOV", "run", None), ("Check/IMG_5586.MOV", "run", None),
    *[(f"Check/video_2026-11-06_00-00-{n}.mp4", "run", None) for n in (14, 46, 51)],
    *[(f"photo_run/{n}.MOV", "run", None) for n in ("0_HD", "15_left_HD", "30_right_HD", "fast_run_HD")],
    ("run_test.mp4", "run", None), ("Run00000851.mp4", "run", None),
    ("video_2026-12-02_23-26-05.mp4", "run", None), ("vid1.MOV", "run", None),
]


def strip(x):
    """Drop base64 pictures and per-frame series: numbers and words stay."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not (isinstance(v, str) and len(v) > 5000)}
    if isinstance(x, list):
        return [strip(v) for v in x] if len(x) <= 80 else []
    return x


def one(i: int, rel: str, sport: str, pos: str | None) -> str:
    out = OUT / f"c{i:02d}.json"
    if out.exists():
        return f"c{i:02d} kept"
    hits = sorted(UP.glob(rel)) or sorted(UP.rglob(Path(rel).name))
    if not hits:
        return f"c{i:02d} MISSING {rel}"
    cmd = [sys.executable, str(BACKEND / "scripts" / "analyze_local.py"), str(hits[0]), sport, "--no-llm"]
    if pos:
        cmd += ["--position", pos]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, cwd=BACKEND,
                       env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    try:
        d = json.loads(p.stdout.decode("utf-8"))
    except ValueError:
        return f"c{i:02d} FAILED {rel}: {p.stderr.decode('utf-8', 'replace')[-300:]}"
    d = strip(d)
    d.pop("overlay_video_path", None)
    out.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"c{i:02d} {sport}/{pos} score={d.get('technique_score')} withheld={bool(d.get('score_withheld'))} {time.time() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for line in ex.map(lambda t: one(t[0], *t[1]), enumerate(CLIPS, 1)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
