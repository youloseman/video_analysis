#!/usr/bin/env python
"""Bike clips on production: what the foot-adjusted knee would do to the saddle verdict.
Reads only; prints counts, never a user.

The crank test (2026-12-10, biomechanics/knee_foot.py) showed the knee at the
bottom of the stroke moving about 0.4 deg per degree of ankle angle, the toe
pointing down bending the knee by itself. Before the saddle verdict reads
knee + 0.4 x (ankle - REF), this answers (Artur: "пересчитай по проду"):

1. Where prod ankles sit, by detector and side: REF has to be the typical
   foot, or every verdict moves and not only the ankling riders'.
2. With REF = 110 (the crank test) and REF = the prod median, how many clips'
   saddle verdict and score change, which way, and how many people.

Both scores come from the deployed scorer on each stored summary, with only
knee_at_bdc swapped, so nothing else that changed since a clip ran leaks in.

    railway ssh --service video-analysis "python scripts/knee_foot_stats.py"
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
from app.services.video_analysis.biomechanics.cycling_positions import (  # noqa: E402
    get_cycling_reference,
    knee_bdc_high_margin,
    measured_by_rtmpose,
    saddle_verdict,
)
from app.services.video_analysis.biomechanics.knee_foot import KNEE_PER_ANKLE  # noqa: E402


def q(xs, nd=1):
    if not xs:
        return "n=0"
    xs = sorted(xs)
    p = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    return (f"n={len(xs)} p10 {p(.1):.{nd}f} p25 {p(.25):.{nd}f} med {statistics.median(xs):.{nd}f} "
            f"p75 {p(.75):.{nd}f} p90 {p(.9):.{nd}f}")


def score(summary: dict, position: str | None, knee: float) -> int | None:
    try:
        return ts.score_cycling({**summary, "knee_at_bdc": knee}, {}, cycling_position=position)["overall_score"]
    except Exception:
        return None


def verdict(knee: float, position: str | None, side: str | None, detector: str | None) -> str | None:
    band = get_cycling_reference(position).get("knee_at_bdc")
    if not band:
        return None
    return saddle_verdict(knee, band[0], band[1], knee_bdc_high_margin(side, detector))


def bucket(v: int) -> str:
    return "100" if v >= 100 else "95-99" if v >= 95 else "90-94" if v >= 90 else "80-89" if v >= 80 else "<80"


async def run() -> int:
    async with SessionLocal() as db:
        rows = (await db.execute(
            select(Analysis.user_id, Analysis.kind, Analysis.result).where(Analysis.sport == "bike")
        )).all()
    clips = []
    for uid, kind, res in rows:
        if kind == "photo" or not isinstance(res, dict) or res.get("score_withheld"):
            continue
        s = res.get("sport_specific_metrics") or {}
        side = res.get("camera_side") or s.get("camera_side")
        knee, ankle = s.get("knee_at_bdc"), s.get("ankle_at_bdc")
        if side not in ("left", "right") or not isinstance(knee, (int, float)):
            continue
        clips.append(dict(uid=uid, pos=res.get("cycling_position"), side=side, s=s, knee=float(knee),
                          ankle=float(ankle) if isinstance(ankle, (int, float)) else None,
                          det="rtmpose" if measured_by_rtmpose(s.get("pose_detector")) else "mediapipe"))
    with_ankle = [c for c in clips if c["ankle"] is not None]
    print(f"bike rows {len(rows)}, single-side clips with a knee {len(clips)}, with an ankle {len(with_ankle)}, "
          f"people {len({c['uid'] for c in with_ankle})}")

    print("\n== ankle angle at BDC (larger = toe further down)")
    for det in ("rtmpose", "mediapipe"):
        for side in ("left", "right"):
            xs = [c["ankle"] for c in with_ankle if c["det"] == det and c["side"] == side]
            print(f"  {det:9} {side:5}: {q(xs)}")
    xs_all = [c["ankle"] for c in with_ankle]
    print(f"  all            : {q(xs_all)}")
    rt = [c["ankle"] for c in with_ankle if c["det"] == "rtmpose"]
    med_rt = statistics.median(rt) if rt else None

    # Across clips, does a lower knee go with a toe further down, as inside one clip?
    for det in ("rtmpose", "mediapipe"):
        g = [c for c in with_ankle if c["det"] == det]
        if len(g) > 5:
            mk, ma = statistics.mean(c["knee"] for c in g), statistics.mean(c["ankle"] for c in g)
            cov = sum((c["knee"] - mk) * (c["ankle"] - ma) for c in g)
            var = sum((c["ankle"] - ma) ** 2 for c in g)
            print(f"  knee vs ankle across {det} clips: slope {cov / var:+.2f} deg/deg (n={len(g)})")

    for ref in [110.0] + ([round(med_rt, 1)] if med_rt is not None else []):
        for det in ("rtmpose", "all"):
            g = [c for c in with_ankle if det == "all" or c["det"] == det]
            if not g:
                continue
            moved_v, moved_s, people, before_b, after_b = Counter(), Counter(), set(), Counter(), Counter()
            shifts = []
            for c in g:
                adj = c["knee"] + KNEE_PER_ANKLE * (c["ankle"] - ref)
                shifts.append(adj - c["knee"])
                va, vb = verdict(c["knee"], c["pos"], c["side"], c["s"].get("pose_detector")), \
                    verdict(adj, c["pos"], c["side"], c["s"].get("pose_detector"))
                if va != vb:
                    moved_v[f"{va} -> {vb}"] += 1
                    people.add(c["uid"])
                a, b = score(c["s"], c["pos"], c["knee"]), score(c["s"], c["pos"], adj)
                if a is not None and b is not None:
                    before_b[bucket(a)] += 1
                    after_b[bucket(b)] += 1
                    if bucket(a) != bucket(b):
                        moved_s[f"{bucket(a)} -> {bucket(b)}"] += 1
            print(f"\n== REF {ref} deg, {det} clips (n={len(g)}): knee shift {q(shifts)}")
            print(f"  |shift| >= 3 deg: {sum(abs(x) >= 3 for x in shifts)}")
            print(f"  saddle verdict changes: {sum(moved_v.values())}, people {len(people)}")
            for k, v in moved_v.most_common():
                print(f"    {k}: {v}")
            print("  score buckets before -> after")
            for k in ("100", "95-99", "90-94", "80-89", "<80"):
                print(f"    {k:>6}: {before_b.get(k, 0):4d} -> {after_b.get(k, 0):4d}")
            print(f"  bucket moves: {dict(moved_s)}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
