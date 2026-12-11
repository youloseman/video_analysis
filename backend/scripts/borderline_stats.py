#!/usr/bin/env python
"""Bike clips on production: what the Borderline ceiling (95 / 92, f782ef6) did.
Reads only; prints counts, never a user.

technique_scorer holds a bike score at BORDERLINE_ONE_MAX (95) with one
graded row just outside its band and BORDERLINE_MORE_MAX (92) with two or
more, when nothing is red (Artur 2026-12-10). This rescoring counts, with
the deployed scorer on each stored summary, the score with the ceiling and
without it (both maxima set to 100), so the difference is the ceiling only.

    railway ssh --service video-analysis "python scripts/borderline_stats.py"
"""
from __future__ import annotations

import asyncio
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.core.db import SessionLocal  # noqa: E402
from app.models.analysis import Analysis  # noqa: E402
from app.services.video_analysis.biomechanics import technique_scorer as ts  # noqa: E402


def rescore(summary: dict, position: str | None, ceiling: bool) -> dict | None:
    saved = ts.BORDERLINE_ONE_MAX, ts.BORDERLINE_MORE_MAX
    if not ceiling:
        ts.BORDERLINE_ONE_MAX = ts.BORDERLINE_MORE_MAX = 100
    try:
        return ts.score_cycling(summary, {}, cycling_position=position)
    except Exception:
        return None
    finally:
        ts.BORDERLINE_ONE_MAX, ts.BORDERLINE_MORE_MAX = saved


def bucket(v: int) -> str:
    return "100" if v >= 100 else "95-99" if v >= 95 else "90-94" if v >= 90 else "80-89" if v >= 80 else "<80"


async def run() -> int:
    async with SessionLocal() as db:
        rows = (await db.execute(
            select(Analysis.user_id, Analysis.kind, Analysis.result).where(Analysis.sport == "bike")
        )).all()
    before_b, after_b, moved, because, people = Counter(), Counter(), Counter(), Counter(), set()
    first: dict = {}
    n = 0
    for uid, kind, res in rows:
        if kind == "photo" or not isinstance(res, dict) or res.get("score_withheld"):
            continue
        s = res.get("sport_specific_metrics") or {}
        if not s:
            continue
        pos = res.get("cycling_position")
        a, b = rescore(s, pos, False), rescore(s, pos, True)
        if not a or not b:
            continue
        n += 1
        sa, sb = a["overall_score"], b["overall_score"]
        before_b[bucket(sa)] += 1
        after_b[bucket(sb)] += 1
        first.setdefault(uid, (sa, sb))
        if sa != sb:
            moved[f"{sa} -> {sb}"] += 1
            people.add(uid)
            for row in ((b.get("coverage") or {}).get("borderline") or {}).get("because") or []:
                because[row] += 1
    print(f"bike rows {len(rows)}, scored video clips {n}, people {len({u for u in first})}")
    print("\n== score buckets, no ceiling -> ceiling")
    for k in ("100", "95-99", "90-94", "80-89", "<80"):
        print(f"  {k:>6}: {before_b.get(k, 0):4d} -> {after_b.get(k, 0):4d}")
    print(f"  clips held: {sum(moved.values())}, people {len(people)}")
    print(f"  moves: {dict(sorted(moved.items(), key=lambda kv: -kv[1]))}")
    print(f"  rows behind the hold: {dict(because.most_common())}")
    fa = sum(1 for a, _ in first.values() if a >= 100)
    fb = sum(1 for _, b in first.values() if b >= 100)
    print(f"\n== first clip per person (n={len(first)}): 100s {fa} -> {fb}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
