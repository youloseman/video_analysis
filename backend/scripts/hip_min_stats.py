#!/usr/bin/env python
"""Bike clips on production: the hip at its real minimum instead of at the knee's TDC.
Reads only; prints counts, never a user.

hip_at_tdc is sampled on the frames where the KNEE is most bent
(cycling_analyzer._series_at(tdc_indices)). The hip closes most 67-100 ms
later: on Artur's crank test 3.2-5.6 deg lower (median ~4.6), and a 12.5 mm
shorter crank moved the real minimum +2.3 deg against +0.8 on the current
reading. The bands (Retul "hip closed") describe the minimum.

Before the reading changes (it lowers every hip, so it moves scores), this
answers from each stored result's own timeline (the per-frame hip series
and the TDC/BDC frames the knee was read on, timeline.py):

1. how far the real minimum sits below the current reading, by position;
2. with the deployed scorer, how many clips' score and hip status move.

    railway ssh --service video-analysis "python scripts/hip_min_stats.py"
"""
from __future__ import annotations

import asyncio
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.core.db import SessionLocal  # noqa: E402
from app.models.analysis import Analysis  # noqa: E402
from app.services.video_analysis.biomechanics import technique_scorer as ts  # noqa: E402
from app.services.video_analysis.biomechanics.cycling_positions import get_cycling_reference  # noqa: E402

# Plausible hip angles (cycling_analyzer._HIP_TDC_BOUNDS).
HIP_BOUNDS = (20.0, 110.0)


def q(xs, nd=1):
    if not xs:
        return "n=0"
    xs = sorted(xs)
    p = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    return (f"n={len(xs)} p10 {p(.1):.{nd}f} p25 {p(.25):.{nd}f} med {statistics.median(xs):.{nd}f} "
            f"p75 {p(.75):.{nd}f} p90 {p(.9):.{nd}f}")


def hip_minimum(timeline: dict, side: str) -> float | None:
    """Median over strokes of the hip series' minimum between two BDCs around each TDC."""
    series = (timeline.get("series") or {}).get(f"{side}_hip")
    events = timeline.get("events") or []
    if not isinstance(series, list) or not events:
        return None
    bdc = sorted(e["k"] for e in events if e.get("kind") == "bdc" and isinstance(e.get("k"), int))
    tdc = sorted(e["k"] for e in events if e.get("kind") == "tdc" and isinstance(e.get("k"), int))
    mins = []
    for t in tdc:
        before = [b for b in bdc if b < t]
        after = [b for b in bdc if b > t]
        if not before or not after:
            continue
        window = [v for v in series[before[-1]:after[0] + 1]
                  if isinstance(v, (int, float)) and math.isfinite(v) and HIP_BOUNDS[0] <= v <= HIP_BOUNDS[1]]
        if len(window) >= 3:
            mins.append(min(window))
    return statistics.median(mins) if len(mins) >= 2 else None


def status(hip: float, band) -> str:
    if not band:
        return "-"
    lo, hi = band
    margin = max((hi - lo) * 0.10, 3.0)
    if lo <= hip <= hi:
        return "good"
    return "warn" if lo - margin <= hip <= hi + margin else "bad"


def score(summary: dict, position: str | None, hip: float) -> int | None:
    try:
        return ts.score_cycling({**summary, "hip_at_tdc": hip}, {}, cycling_position=position)["overall_score"]
    except Exception:
        return None


def bucket(v: int) -> str:
    return "100" if v >= 100 else "95-99" if v >= 95 else "90-94" if v >= 90 else "80-89" if v >= 80 else "<80"


async def run() -> int:
    async with SessionLocal() as db:
        rows = (await db.execute(
            select(Analysis.user_id, Analysis.kind, Analysis.result).where(Analysis.sport == "bike")
        )).all()
    clips, no_timeline = [], 0
    for uid, kind, res in rows:
        if kind == "photo" or not isinstance(res, dict) or res.get("score_withheld"):
            continue
        s = res.get("sport_specific_metrics") or {}
        side = res.get("camera_side") or s.get("camera_side")
        hip = s.get("hip_at_tdc")
        if side not in ("left", "right") or not isinstance(hip, (int, float)):
            continue
        tl = res.get("timeline")
        real = hip_minimum(tl, side) if isinstance(tl, dict) else None
        if real is None:
            no_timeline += 1
            continue
        clips.append(dict(uid=uid, pos=res.get("cycling_position") or "none", s=s, hip=float(hip), real=real))
    print(f"bike rows {len(rows)}, single-side clips with hip_at_tdc and a readable timeline {len(clips)} "
          f"(without: {no_timeline}), people {len({c['uid'] for c in clips})}")

    print("\n== real minimum minus current reading, deg (negative = the hip closes more than we say)")
    print(f"  all: {q([c['real'] - c['hip'] for c in clips])}")
    by_pos: dict[str, list] = {}
    for c in clips:
        by_pos.setdefault(c["pos"], []).append(c)
    for pos, g in sorted(by_pos.items()):
        band = get_cycling_reference(None if pos == "none" else pos).get("hip_at_tdc")
        print(f"  {pos} band {band}: shift {q([c['real'] - c['hip'] for c in g])}")
        print(f"      now  {q([c['hip'] for c in g])}")
        print(f"      real {q([c['real'] for c in g])}")
        moves = Counter(f"{status(c['hip'], band)} -> {status(c['real'], band)}" for c in g)
        print(f"      hip status: {dict(moves)}")

    before_b, after_b, moved, people = Counter(), Counter(), Counter(), set()
    for c in clips:
        a, b = score(c["s"], c["pos"], c["hip"]), score(c["s"], c["pos"], c["real"])
        if a is None or b is None:
            continue
        before_b[bucket(a)] += 1
        after_b[bucket(b)] += 1
        if a != b:
            moved[f"{bucket(a)} -> {bucket(b)}"] += 1
            people.add(c["uid"])
    print(f"\n== scores, deployed scorer, current hip -> real minimum (n={sum(before_b.values())})")
    for k in ("100", "95-99", "90-94", "80-89", "<80"):
        print(f"  {k:>6}: {before_b.get(k, 0):4d} -> {after_b.get(k, 0):4d}")
    print(f"  clips whose score moves: {sum(moved.values())}, people {len(people)}; {dict(moved)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
