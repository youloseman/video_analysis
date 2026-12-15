#!/usr/bin/env python
"""Bike clips on production: what the golden-position rule would do to the score.
Reads only; prints counts, never a user.

golden_position.GOLDEN_TOP is off. Before it is switched on (Artur,
2026-12-14: a 100 for about 2 % of clips, the golden aero position only) this
rescoring says how many stored clips would still read 100, where the rest
would land, and which golden metric holds people back most. Both scores come
from the deployed scorer on each stored summary, with the switch off and on.

    railway ssh --service video-analysis "python scripts/golden_top_stats.py"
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
from app.services.video_analysis.biomechanics import golden_position as gp  # noqa: E402
from app.services.video_analysis.biomechanics import technique_scorer as ts  # noqa: E402

BUCKETS = ("100", "95-99", "90-94", "80-89", "<80")


def rescore(summary: dict, position: str | None, on: bool) -> dict | None:
    saved = gp.GOLDEN_TOP
    gp.GOLDEN_TOP = on
    try:
        return ts.score_cycling(summary, {}, cycling_position=position)
    except Exception:
        return None
    finally:
        gp.GOLDEN_TOP = saved


def bucket(v: int) -> str:
    return ("100" if v >= 100 else "95-99" if v >= 95 else "90-94" if v >= 90
            else "80-89" if v >= 80 else "<80")


def table(title: str, before: Counter, after: Counter) -> None:
    n = sum(before.values()) or 1
    print(f"\n== {title} (n={sum(before.values())}), golden off -> on")
    for k in BUCKETS:
        b, a = before.get(k, 0), after.get(k, 0)
        print(f"  {k:>6}: {b:4d} ({100 * b / n:4.1f}%) -> {a:4d} ({100 * a / n:4.1f}%)")


def photo_rescore(res: dict, data: dict, stored: int | None) -> tuple[int, int] | None:
    """(before, after) for a stored bike photo. The golden cap is the scorer's
    last step, so the stored score held at the corridor's cap is exact."""
    angles = res.get("angles")
    score = (res.get("score") or {}).get("overall_score", stored)
    if not isinstance(angles, dict) or not isinstance(score, (int, float)):
        return None
    pos = res.get("cycling_position") or (data or {}).get("position") or (data or {}).get("cycling_position")
    a = gp.assess(pos, gp.photo_readings(angles))
    after = int(score) if a is None else min(int(score), a["max"])
    return int(score), after


async def run() -> int:
    from app.models.user import TIER_ADMIN, User

    async with SessionLocal() as db:
        rows = (await db.execute(
            select(Analysis.user_id, Analysis.kind, Analysis.result, Analysis.data, Analysis.score, User.tier)
            .join(User, User.id == Analysis.user_id)
            .where(Analysis.sport == "bike").order_by(Analysis.created_at_ms)
        )).all()
    admin = {uid for uid, *_, tier in rows if tier == TIER_ADMIN}
    print(f"bike rows {len(rows)}; admin accounts left out: {len(admin)}")

    for label, want in (("VIDEO", "video"), ("PHOTO", "photo")):
        pairs = []          # (user, before, after, golden assessment or None)
        for uid, kind, res, data, stored, _tier in rows:
            if uid in admin or not isinstance(res, dict):
                continue
            if want == "photo":
                if kind != "photo":
                    continue
                ba = photo_rescore(res, data, stored)
                if ba:
                    pairs.append((uid, ba[0], ba[1], None))
                continue
            if kind == "photo":
                continue
            s = res.get("sport_specific_metrics") or res.get("summary") or {}
            if not s:
                continue
            pos = res.get("cycling_position")
            a, b = rescore(s, pos, False), rescore(s, pos, True)
            if a is None or b is None:
                continue
            pairs.append((uid, a["overall_score"], b["overall_score"], (b.get("coverage") or {}).get("golden")))
        people = {u for u, *_ in pairs}
        print(f"\n######## {label}: {len(pairs)} scored, {len(people)} people")
        if not pairs:
            continue
        table("all", Counter(bucket(x) for _, x, _, _ in pairs), Counter(bucket(y) for _, _, y, _ in pairs))
        first, last = {}, {}
        for u, x, y, _ in pairs:
            first.setdefault(u, (x, y))
            last[u] = (x, y)
        table("first per person", Counter(bucket(x) for x, _ in first.values()),
              Counter(bucket(y) for _, y in first.values()))
        n = len(people)
        ever_b = {u for u, x, _, _ in pairs if x >= 100}
        ever_a = {u for u, _, y, _ in pairs if y >= 100}
        print(f"\n  people with at least one 100: {len(ever_b)} ({100 * len(ever_b) / n:.1f}%) -> "
              f"{len(ever_a)} ({100 * len(ever_a) / n:.1f}%)")
        lb = sum(x >= 100 for x, _ in last.values())
        la = sum(y >= 100 for _, y in last.values())
        print(f"  people whose latest is 100: {lb} ({100 * lb / n:.1f}%) -> {la} ({100 * la / n:.1f}%)")
        if want == "video":
            holds, missing = Counter(), Counter()
            for _, x, _, g in pairs:
                if x >= 90 and g and not g.get("golden"):
                    for gap in g.get("gaps") or []:
                        holds[f"{gap['field']} {gap['side']}"] += 1
                    for f in g.get("missing") or []:
                        missing[f] += 1
            print("\n  what holds a 90+ clip off the golden position (a clip can count twice)")
            for k, v in holds.most_common():
                print(f"    {k}: {v}")
            for k, v in missing.most_common():
                print(f"    not measured: {k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
