"""What is left to gain on a clip that already scores 90 or more.

SCORE_HEADROOM_PLAN step B1 (Artur, 2026-12-01). Half of first bike clips read
90+ and a fifth read 100, and the scale says nothing more to them: inside the A
the score does not move, so "nothing to fix" was where the report ended and the
reason to come back went with it. This names the next number that can move,
from what the analysis has already measured -- no new measurement, no invented
penalty:

1. ceiling  -- a measure not graded, which is what held the score at 95;
2. near_limit -- a reading inside its band but close to the edge that costs
   points to cross (llm_recommendations._edge_side, a fifth of the band);
3. aero     -- the minutes the aero levers leave on the rider's course
   (aero_estimator, the same figure as the aero panel).

Before all three, when the golden rule is on: how far the position sits from
the golden corridor that a 100 asks for (golden_position.py).

At most three lines, in that order, the second edge reading only if there is
room. Nothing when nothing applies: an empty block is not shown.
"""
from __future__ import annotations

from typing import Any

WHATS_LEFT_MIN = 90
MAX_ITEMS = 3


def _edge_items(sport: str, position: str | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    from app.services.video_analysis.concern_hints import unit_for
    from app.services.video_analysis.llm_recommendations import _video_concerns

    out = []
    for c in _video_concerns(sport, position, summary):
        lo, hi = c.get("lo"), c.get("hi")
        if not c.get("edge") or lo is None or hi is None or hi <= lo:
            continue
        # Closest to the limit first, as a share of the band: degrees and
        # centimetres cannot be ranked against each other raw.
        gap = (hi - c["value"]) if c.get("side") == "high" else (c["value"] - lo)
        out.append((gap / (hi - lo), {
            "kind": "near_limit", "field": c["field"], "label": c["label"],
            "value": round(float(c["value"]), 1), "lo": lo, "hi": hi, "side": c.get("side"),
            "unit": unit_for(c["field"]),
        }))
    return [item for _, item in sorted(out, key=lambda x: x[0])]


def _aero_item(summary: dict[str, Any]) -> dict[str, Any] | None:
    course = (summary.get("aero_estimate") or {}).get("course") or {}
    mins = course.get("minutes_range")
    if not mins or len(mins) != 2 or not max(mins) > 0:
        return None
    return {"kind": "aero", "minutes_range": [float(mins[0]), float(mins[1])],
            "distance_km": course.get("distance_km"), "speed_kmh": course.get("speed_kmh")}


def build(
    sport: str, cycling_position: str | None, summary: dict[str, Any],
    scoring: dict[str, Any], score_withheld: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The block for a scored clip at WHATS_LEFT_MIN or above, else None."""
    score = (scoring or {}).get("overall_score")
    if score_withheld or not isinstance(score, (int, float)) or score < WHATS_LEFT_MIN:
        return None
    items: list[dict[str, Any]] = []
    # The golden position first: what stands between this clip and 100
    # (golden_position.py). The three-line cap leaves the others less room.
    from app.services.video_analysis.biomechanics.golden_position import LABELS as GOLDEN_LABELS

    golden = ((scoring or {}).get("coverage") or {}).get("golden") or {}
    if golden and not golden.get("golden"):
        items.append({"kind": "golden", "max": golden.get("max"),
                      "gaps": list(golden.get("gaps") or [])[:2],
                      "missing": [GOLDEN_LABELS.get(f, f) for f in golden.get("missing") or []]})
    ceiling = ((scoring or {}).get("coverage") or {}).get("ceiling") or {}
    if ceiling.get("because"):
        items.append({"kind": "ceiling", "max": ceiling.get("max"),
                      "measures": list(ceiling["because"])})
    edges = _edge_items(sport, cycling_position, summary)
    items += edges[:1]
    aero = _aero_item(summary) if sport == "bike" else None
    if aero:
        items.append(aero)
    items += edges[1:2]
    items = items[:MAX_ITEMS]
    return {"score": int(score), "items": items} if items else None


def public(block: dict[str, Any] | None) -> dict[str, Any] | None:
    """The same lines for a reader who has not paid: what and where, never the
    number. A ceiling names measures (score_coverage already does, free); an
    edge reading keeps its name and side, not its value or band; the aero line
    says there are minutes, not how many."""
    if not block:
        return None
    items = []
    for it in block.get("items") or []:
        kind = it.get("kind")
        if kind == "ceiling":
            items.append(dict(it))
        elif kind == "near_limit":
            items.append({k: it.get(k) for k in ("kind", "field", "label", "side")})
        elif kind == "aero":
            items.append({"kind": "aero", "distance_km": it.get("distance_km"), "locked": True})
        elif kind == "golden":
            items.append({"kind": "golden", "max": it.get("max"), "missing": list(it.get("missing") or []),
                          "gaps": [{k: g.get(k) for k in ("field", "label", "side")} for g in it.get("gaps") or []]})
    return {"score": block.get("score"), "items": items, "locked": True} if items else None
