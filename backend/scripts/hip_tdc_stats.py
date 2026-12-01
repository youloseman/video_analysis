#!/usr/bin/env python
"""Bike clips on production: what grading the closed hip would do to the score.
Reads only; prints counts, never a user.

technique_scorer.GRADE_CLOSED_HIP is off. Before it is switched on (Artur,
2026-12-01: "count it on the history first") this rescoring answers how many
stored clips it moves and how many 100s and As it takes away. Both scores are
computed by the deployed scorer from each stored summary, with the switch off
and on, so nothing else that changed in the scorer since a clip was analysed
leaks into the difference.

Run it on the box that can reach the database:

    railway ssh --service video-analysis "python scripts/hip_tdc_stats.py"
"""
from __future__ import annotations

import asyncio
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


def q(xs, nd=1):
    if not xs:
        return "n=0"
    xs = sorted(xs)
    p = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    return (f"n={len(xs)} min {xs[0]:.{nd}f} p10 {p(.1):.{nd}f} p25 {p(.25):.{nd}f} "
            f"med {statistics.median(xs):.{nd}f} p75 {p(.75):.{nd}f} p90 {p(.9):.{nd}f} max {xs[-1]:.{nd}f}")


def rescore(summary: dict, position: str | None, on: bool) -> int | None:
    saved = ts.GRADE_CLOSED_HIP
    ts.GRADE_CLOSED_HIP = on
    try:
        return ts.score_cycling(summary, {}, cycling_position=position)["overall_score"]
    except Exception:
        return None
    finally:
        ts.GRADE_CLOSED_HIP = saved


def bucket(v: int) -> str:
    return "100" if v >= 100 else "90-99" if v >= 90 else "80-89" if v >= 80 else "<80"


async def run() -> int:
    async with SessionLocal() as db:
        rows = (await db.execute(
            select(Analysis.user_id, Analysis.kind, Analysis.result).where(Analysis.sport == "bike")
        )).all()
    clips = []
    for uid, kind, res in rows:
        if kind == "photo" or not isinstance(res, dict):
            continue
        s = res.get("sport_specific_metrics") or res.get("summary") or {}
        if s:
            clips.append((uid, res.get("cycling_position"), s))
    print(f"bike rows {len(rows)}, clips with a stored summary {len(clips)}, "
          f"people {len({u for u, _, _ in clips})}")

    by_pos: dict[str, list[float]] = {}
    moved, red_now, people_moved = Counter(), 0, set()
    before_b, after_b = Counter(), Counter()
    first: dict = {}
    for uid, pos, s in clips:
        hip = s.get("hip_at_tdc")
        if isinstance(hip, (int, float)) and hip > 0:
            by_pos.setdefault(pos or "none", []).append(float(hip))
        a, b = rescore(s, pos, False), rescore(s, pos, True)
        if a is None or b is None:
            continue
        before_b[bucket(a)] += 1
        after_b[bucket(b)] += 1
        first.setdefault(uid, (a, b))
        if b != a:
            moved[f"{bucket(a)} -> {bucket(b)}"] += 1
            people_moved.add(uid)
            band = get_cycling_reference(pos).get("hip_at_tdc")
            if band and hip < band[0] - max((band[1] - band[0]) * .10, 3.0):
                red_now += 1

    print("\n== hip at the top of the stroke, by position (band low end in brackets)")
    for pos, xs in sorted(by_pos.items()):
        band = get_cycling_reference(None if pos == "none" else pos).get("hip_at_tdc")
        lo = band[0] if band else None
        closed = sum(x < lo - ts.SCORE_ANGLE_TOLERANCE for x in xs) if lo else 0
        print(f"  {pos} [{lo}]: {q(xs)} | graded closed: {closed}")

    total = sum(before_b.values())
    print(f"\n== scores, all clips (n={total}), hip off -> on")
    for k in ("100", "90-99", "80-89", "<80"):
        print(f"  {k:>6}: {before_b.get(k, 0):4d} -> {after_b.get(k, 0):4d}")
    print(f"  clips whose score moves: {sum(moved.values())} ({dict(moved)}); "
          f"held at B by a red hip: {red_now}; people affected: {len(people_moved)}")

    fb, fa = Counter(bucket(a) for a, _ in first.values()), Counter(bucket(b) for _, b in first.values())
    print(f"\n== first clip per person (n={len(first)}), hip off -> on")
    for k in ("100", "90-99", "80-89", "<80"):
        print(f"  {k:>6}: {fb.get(k, 0):4d} -> {fa.get(k, 0):4d}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
