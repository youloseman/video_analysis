"""The golden position: what a 100 asks for on top of "every row in its band".

Artur, 2026-12-14 ("Нужно балл 100 практически никому не давать, может 2%"):
a 100 is the fastest position the healthy bands allow, not merely a position
with nothing wrong in it. Inside the bands the bike score used to stop
moving: a third of first clips read 100 (scripts/hip_tdc_stats.py on
production, 2026-12-01), so the number told a good rider nothing and "vs your
last ride" said nothing either.

The golden corridor is the middle half (Q1-Q3) of the Kona 2026 pro field
(Artur, 2026-12-30), re-measured on 80 riders, every point checked by hand:

- trunk 15-24 deg. The pros' middle half starts at 19; the floor stays at 15
  (Artur, 2026-12-30), so a rider flatter than most pros loses nothing;
- shoulder 81-91, elbow 78-88, forearm tilt 21-27 deg;
- helmet no higher above the back than the pros' upper quarter starts
  (23 % of the torso): lower is better, so it has no floor.

Few of the pros sit inside all five at once (11 of 79 riders with every
angle read): an age-grouper there is riding a pro's position. Until this date
the corridor was set from the first 32 positions (trunk 15-20, helmet 18).

The knee and the hip are not in it: they are power and health, and the bands
already ask for them (a Borderline or red row stops the score at 95 or 89).

Outside the corridor a clip with nothing amber or red keeps its A and loses
points by how far it sits from the corridor, so the score moves again inside
the A: a rider who drops the trunk 3 deg sees it. A golden metric that was not
measured is not golden: the top of the scale is for a position we have seen
whole. The helmet is the exception (Artur, 2026-12-14): not seen, or no helmet
worn, it simply leaves the corridor -- it reads on a minority of clips.

Road positions get the low end of their trunk band (and a bent elbow on the
hoods); there is no pro field for them, so the corridor is the band's own
racing end. Casual has none: a comfort position is not raced against the
clock, and its score is left as it was.

Switched by GOLDEN_TOP: on since 2026-12-14, after scripts/golden_top_stats.py
on production's stored clips (admin left out): people with at least one 100
went from 31 of 185 (16.8 %) to 4 (2.2 %); every clip under 90 unchanged.
"""
from __future__ import annotations

import math
from typing import Any

GOLDEN_TOP = True

# The most a clip outside the corridor can read, and the least the corridor
# alone can take it to: an A stays an A, it is the red and amber rows that
# take the grade.
NOT_GOLDEN_MAX = 99
GOLDEN_FLOOR = 90

# Left out when not read, rather than counted as not golden (Artur, 2026-12-14).
OPTIONAL = frozenset({"helmet_above_back"})

# field -> (low, high); None = open on that side. Units as the summary keeps them.
GOLDEN: dict[str, dict[str, tuple[float | None, float | None]]] = {
    "triathlon": {
        "trunk_angle_avg": (15.0, 24.0),
        "helmet_above_back": (None, 23.0),
        "shoulder_angle_avg": (81.0, 91.0),
        "elbow_angle_avg": (78.0, 88.0),
        "forearm_tilt_avg": (21.0, 27.0),
    },
    "tt_aero": {
        "trunk_angle_avg": (15.0, 24.0),
        "helmet_above_back": (None, 23.0),
        "shoulder_angle_avg": (81.0, 91.0),
        "elbow_angle_avg": (78.0, 88.0),
        "forearm_tilt_avg": (21.0, 27.0),
    },
    "road_hoods": {
        "trunk_angle_avg": (None, 38.0),
        "elbow_angle_avg": (145.0, 160.0),
    },
    "road_drops": {
        "trunk_angle_avg": (None, 28.0),
    },
}

# Points per unit outside the corridor. The trunk costs most: it is the lever
# the drag studies rank first (van Druenen & Blocken 2023).
COST_PER_UNIT = {
    "trunk_angle_avg": 1.0,
    "helmet_above_back": 0.5,
    "shoulder_angle_avg": 0.5,
    "elbow_angle_avg": 0.5,
    "forearm_tilt_avg": 0.5,
}
COST_NOT_MEASURED = 1.0

LABELS = {
    "trunk_angle_avg": "Trunk angle",
    "helmet_above_back": "Head above the back",
    "shoulder_angle_avg": "Shoulder angle",
    "elbow_angle_avg": "Elbow angle",
    "forearm_tilt_avg": "Forearm tilt",
}
UNITS = {"helmet_above_back": "%"}

# The photo's angle keys, for the same corridor.
PHOTO_KEYS = {
    "trunk": "trunk_angle_avg",
    "helmet_above_back": "helmet_above_back",
    "shoulder": "shoulder_angle_avg",
    "elbow": "elbow_angle_avg",
    "forearm_tilt": "forearm_tilt_avg",
}


def corridor(position: str | None) -> dict[str, tuple[float | None, float | None]] | None:
    return GOLDEN.get(position or "")


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
        return float(v)
    return None


def assess(position: str | None, readings: dict[str, Any]) -> dict[str, Any] | None:
    """Where the readings sit against the corridor, or None for a position
    without one. ``readings`` is keyed like the summary (trunk_angle_avg ...);
    the helmet must already be the graded reading (None when untrusted)."""
    band = corridor(position)
    if band is None:
        return None
    gaps: list[dict[str, Any]] = []
    missing: list[str] = []
    points = 0.0
    for field, (lo, hi) in band.items():
        v = _num(readings.get(field))
        if v is None or (field != "forearm_tilt_avg" and v <= 0):
            if field in OPTIONAL:
                continue
            missing.append(field)
            points += COST_NOT_MEASURED
            continue
        if lo is not None and v < lo:
            side, off, target = "low", lo - v, lo
        elif hi is not None and v > hi:
            side, off, target = "high", v - hi, hi
        else:
            continue
        points += off * COST_PER_UNIT[field]
        gaps.append({"field": field, "label": LABELS[field], "value": round(v, 1),
                     "target": target, "side": side, "off": round(off, 1),
                     "unit": UNITS.get(field, "°")})
    gaps.sort(key=lambda g: -g["off"] * COST_PER_UNIT[g["field"]])
    golden = not gaps and not missing
    cap = 100 if golden else max(GOLDEN_FLOOR, min(NOT_GOLDEN_MAX, 100 - math.ceil(points)))
    return {"golden": golden, "max": cap, "gaps": gaps, "missing": missing}


def apply(overall: int, position: str | None, readings: dict[str, Any]) -> tuple[int, dict[str, Any] | None]:
    """(score, assessment): the score held at the corridor's cap when the
    switch is on. Never raises a score, never takes an A below 90."""
    if not GOLDEN_TOP:
        return overall, None
    a = assess(position, readings)
    if a is None:
        return overall, None
    if overall > a["max"]:
        a["held_from"] = overall
        overall = a["max"]
    return overall, a


def photo_readings(angles: dict[str, Any]) -> dict[str, Any]:
    return {field: angles.get(key) for key, field in PHOTO_KEYS.items()}


def held(assessment: dict[str, Any], score: Any, held_from: Any) -> dict[str, Any]:
    """The assessment for a report showing ``score``: it names what it held the
    score from only when it is what holds it."""
    out = {k: v for k, v in assessment.items() if k != "held_from"}
    if held_from is not None and score == out["max"] and held_from > score:
        out["held_from"] = held_from
    return out


def public(assessment: Any) -> dict[str, Any] | None:
    """For a free reader: which measures are outside, never by how much."""
    if not isinstance(assessment, dict):
        return None
    out = {k: assessment[k] for k in ("golden", "max", "missing", "held_from") if k in assessment}
    out["gaps"] = [{k: g.get(k) for k in ("field", "label", "side")}
                   for g in assessment.get("gaps") or []]
    return out
