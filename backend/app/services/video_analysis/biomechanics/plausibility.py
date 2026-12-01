"""Measurements a body cannot produce, and positions the rider was not in.

A DB-wide audit (2026-10-15) found the report printing numbers no rider can
hold: a knee at the bottom of the stroke of 172 deg (the leg locked straight
on the pedal), 34 deg at the top, a shoulder of 150 deg, a running cadence of
118 or 220. Almost all came from clips framed "tiny", where the pose model
puts joints on the wrong limb. One such number in a table is enough for a
reader to stop trusting the rest, so they leave the report: no score, no
finding, no label on the picture -- and a warning that says what was left
out and why.

A second, different case looked the same in the audit: on the triathlon
position, elbows of 150-172 deg and a torso of 61 deg. Those are measured
correctly -- the rider was sitting up on the base bar, not on the
extensions. Grading that against aero bands produced scores of 30, so the
score is withheld and the rider is asked to pick the position they rode;
every number stays.

The ranges are deliberately wide: they catch what cannot be, not what is
merely unusual. The per-frame envelope (base_analyzer.ANGLE_ENVELOPES) drops
single artefact frames; this looks at the clip's summary.
"""
from __future__ import annotations

import math
from typing import Any

from app.services.video_analysis.biomechanics.cycling_positions import AERO_POSITIONS

# field -> ((lo, hi), angle_history keys that print it, label)
_BIKE = {
    "knee_at_bdc": ((122.0, 162.0), (), "knee at the bottom of the stroke"),
    "knee_at_tdc": ((40.0, 100.0), (), "knee at the top of the stroke"),
    "hip_at_tdc": ((30.0, 90.0), (), "hip at the top of the stroke"),
    "shoulder_angle_avg": ((40.0, 135.0), ("{side}_shoulder",), "shoulder"),
}
_BIKE_AERO = {
    "forearm_tilt_avg": ((-20.0, 50.0), ("{side}_forearm_tilt",), "forearm tilt"),
}
_RUN = {
    "cadence_spm": ((135.0, 225.0), (), "cadence"),
    "trunk_lean_avg": ((-15.0, 30.0), ("trunk_lean",), "trunk lean"),
}
# Above these on aero bars the rider is on the base bar, not the extensions.
AERO_TRUNK_MAX = 45.0
AERO_ELBOW_MAX = 140.0
# A dropped knee reading takes the saddle verdict built on it with it.
_DEPENDENTS = {"knee_at_bdc": ("saddle_height_assessment", "saddle_fit_score")}

# A knee past 162 at the bottom is what a saddle far too high measures, not
# only what a skeleton on the wrong limb draws. Artur filmed one session at
# five known heights (2026-11-30, TT bike, framed "ok"): 133, 140, 146, 157
# and 166 at +4 cm, steady across 13 strokes (161.7-171.6). Dropping the 166
# told the rider with the worst saddle "no change" and graded him above the
# +2 cm clip. The audit's 172s came from clips framed tiny, so the reading is
# kept up to this cap when the rider fills the frame and the knee reads the
# same stroke after stroke; on any other clip 162 stands.
KNEE_BDC_TRUSTED_MAX = 175.0


def _trusted_high_knee(v: float, summary: dict[str, Any], framing_verdict: str | None) -> bool:
    from app.services.video_analysis.biomechanics.cycling_positions import knee_bdc_unsteady

    return (v <= KNEE_BDC_TRUSTED_MAX and framing_verdict == "ok"
            and not knee_bdc_unsteady(summary))


def _num(v: Any) -> float | None:
    if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
        return float(v)
    return None


def drop_implausible(
    sport: str, position: str | None, summary: dict[str, Any],
    angle_stats: dict[str, Any], angle_history: dict[str, Any], side: str | None,
    framing_verdict: str | None = None,
) -> list[dict[str, Any]]:
    """Remove every summary value outside what a body can do; return them.

    Mutates ``summary`` (the value and anything built on it), ``angle_stats``
    (the table's row) and ``angle_history`` (the picture's label) in place.
    ``framing_verdict`` (tracking_diagnostics.compute_framing) lets a high
    knee at the bottom stand on a well-framed, steady clip.
    """
    table = dict(_RUN) if sport == "run" else {
        **_BIKE, **(_BIKE_AERO if position in AERO_POSITIONS else {})}
    dropped = []
    for field, ((lo, hi), keys, label) in table.items():
        v = _num(summary.get(field))
        if v is None or lo <= v <= hi:
            continue
        if field == "knee_at_bdc" and v > hi and _trusted_high_knee(v, summary, framing_verdict):
            continue
        summary[field] = None
        for dep in _DEPENDENTS.get(field, ()):
            summary.pop(dep, None)
        for k in keys:
            name = k.format(side=side or "")
            angle_stats.pop(name, None)
            angle_history.pop(name, None)
        dropped.append({"field": field, "label": label, "value": round(v, 1), "lo": lo, "hi": hi})
    return dropped


def implausible_warning(dropped: list[dict[str, Any]]) -> str:
    parts = ", ".join(f"{d['label']} {d['value']:g}" for d in dropped)
    return (f"Some readings came out beyond what a body can do ({parts}) and were left "
            "out of the report rather than shown. That almost always means the pose model "
            "put a joint on the wrong limb, usually because the rider is small in the frame. "
            "Film closer, side-on, so you fill most of the picture.")


# A road position this low with elbows this bent is well past the warning limits of
# both road bands (cycling_positions: trunk 35 and 25, elbow 140): 23 and 94 on a
# rider on a TT bike, entered as hoods, scored 46/D with nothing to say why.
ROAD_LOOKS_AERO = {"road_hoods": (30.0, 120.0), "road_drops": (25.0, 120.0)}
_ROAD_NAME = {"road_hoods": "road hoods", "road_drops": "road drops"}


def looks_aero_on_road(position: str | None, summary: dict[str, Any]) -> str | None:
    """A sentence when a road clip looks like aero bars, else None.

    Says so and leaves the score standing, unlike ``position_mismatch``: a rider
    can hold a low, bent-arm position on the hoods, and only they know.
    """
    limits = ROAD_LOOKS_AERO.get(position or "")
    trunk = _num(summary.get("trunk_angle_avg"))
    elbow = _num(summary.get("elbow_angle_avg"))
    if not limits or trunk is None or elbow is None or trunk >= limits[0] or elbow >= limits[1]:
        return None
    return (f"Entered as {_ROAD_NAME[position]}, but the torso at {trunk:.0f}° and elbows at "
            f"{elbow:.0f}° look like aero bars, so these numbers are read against the wrong "
            "ranges. If that's an aero position, run it again as one.")


def position_mismatch(position: str | None, summary: dict[str, Any]) -> str | None:
    """A sentence when an aero-bar clip does not look like aero bars, else None."""
    if position not in AERO_POSITIONS:
        return None
    trunk = _num(summary.get("trunk_angle_avg"))
    elbow = _num(summary.get("elbow_angle_avg"))
    seen = []
    if trunk is not None and trunk > AERO_TRUNK_MAX:
        seen.append(f"torso at {trunk:.0f}°")
    if elbow is not None and elbow > AERO_ELBOW_MAX:
        seen.append(f"elbows at {elbow:.0f}°")
    if not seen:
        return None
    return (f"This doesn't look like riding on the aero bars ({' and '.join(seen)}): more "
            "like the base bar. The score is withheld rather than grading this against aero "
            "ranges. Run it again with the position you rode, or film on the extensions.")
