"""The knee at the bottom of the stroke between two clips, with the foot taken out.

The knee angle at BDC is read from hip, knee and ankle. The ankle rides on
the pedal, so how far the toe points down at the bottom moves the ankle up
or down and bends the knee by itself, with the saddle where it was.

Measured on Artur's crank test (2026-12-10: 23 clips, 2 crank lengths x 3
saddle heights, 2 clips a side each, camera and rider fixed). Inside one
clip, stroke to stroke, the knee closes about 0.4 deg for every degree the
toe drops. Between two clips of one unchanged setup the raw knee differed by
up to 6.6 deg (pooled SD 2.4), all of it in the ankle point; with
0.4 x the ankle angle's change taken out, 4.5 deg (SD 1.4). The hip and
shoulder sat in the same pixels, so the rider and the camera had not moved.

Two uses:

- where two clips are COMPARED (did the saddle change work?): the change
  with 0.4 x the ankle's change taken out (``comparison_shift``);
- the saddle verdict on one clip, from the athlete's SECOND clip on
  (``apply_foot_reference``, Artur 2026-12-10): the knee read at the foot
  angle this athlete usually rides with, the median of their own earlier
  clips of the same setup, position and detector. Never a reference shared
  across people: on 390 prod clips the ankle between riders was mostly
  anatomy, shoe and tracking (slope +0.14, the wrong sign), and a common
  reference changed 39% of verdicts. Their own reference cancels all of
  that and leaves the day-to-day foot. A first clip stays as measured.

``ankle_at_bdc`` is the knee-ankle-toe angle at the BDC frames
(cycling_analyzer._ankle_at_bdc): larger = toe further down.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable
from typing import Any

from app.services.video_analysis.biomechanics.cycling_positions import pose_detector_of

# Knee degrees per degree of ankle angle, from the within-clip slope.
KNEE_PER_ANKLE = 0.4
# Below this the adjusted change is the raw one, to a rounding.
MIN_SHIFT_DEG = 1.0
# An ankle angle that moved this much between two clips is a foot the model
# lost (toe on the floor, ankle on the crank), not a foot that moved.
ANKLE_JUMP_MAX_DEG = 20.0


def knee_foot_shift(ankle_then: Any, ankle_now: Any) -> float:
    """Degrees to add to (knee_now - knee_then) for the change the saddle made.

    0.0 when either ankle reading is missing, when the foot jumped past what a
    foot does, or when the shift is under ``MIN_SHIFT_DEG``."""
    if not isinstance(ankle_then, (int, float)) or not isinstance(ankle_now, (int, float)):
        return 0.0
    moved = float(ankle_now) - float(ankle_then)
    if abs(moved) > ANKLE_JUMP_MAX_DEG:
        return 0.0
    shift = round(KNEE_PER_ANKLE * moved, 1)
    return shift if abs(shift) >= MIN_SHIFT_DEG else 0.0


def ankle_of(result: dict[str, Any] | None) -> float | None:
    """A stored bike video result's ankle angle at BDC, or None."""
    if not isinstance(result, dict) or result.get("kind") == "photo":
        return None
    v = (result.get("sport_specific_metrics") or {}).get("ankle_at_bdc")
    return float(v) if isinstance(v, (int, float)) else None


def applied_of(result: dict[str, Any] | None) -> float:
    """The foot shift already inside a stored result's knee at BDC, or 0."""
    if not isinstance(result, dict):
        return 0.0
    fr = (result.get("sport_specific_metrics") or {}).get("foot_reference") or {}
    v = fr.get("shift")
    return float(v) if isinstance(v, (int, float)) else 0.0


def comparison_shift(ankle_then: Any, ankle_now: Any,
                     applied_then: float = 0.0, applied_now: float = 0.0) -> float:
    """Degrees to add to (knee_now - knee_then) between two clips as stored.

    A knee read against the athlete's own foot (``apply_foot_reference``)
    already carries ``applied``; that part comes back out first, so the
    foot is never taken out twice."""
    return round(knee_foot_shift(ankle_then, ankle_now) - (applied_now - applied_then), 1)


# How many of the athlete's latest clips make their usual foot.
REFERENCE_CLIPS = 5
# A camera side of "both" is a merged pair session, not one leg's reading.
_NOT_ONE_SIDE = {"both"}


def foot_reference_from(results: Iterable[dict[str, Any] | None],
                        position: str | None) -> dict[str, dict[str, Any]]:
    """The athlete's usual ankle at BDC per detector, from earlier results.

    ``results`` newest first, already narrowed to one owner, athlete and
    setup. Kept: bike video results on the same position, with a score
    shown (a withheld clip's points are in doubt) and an ankle reading.
    Returns ``{detector: {"ankle": median, "clips": n}}``, at most
    ``REFERENCE_CLIPS`` clips each; empty when there is none."""
    by: dict[str, list[float]] = {}
    for r in results:
        if not isinstance(r, dict) or r.get("kind") == "photo":
            continue
        if r.get("cycling_position") != position or r.get("score_withheld"):
            continue
        sm = r.get("sport_specific_metrics") or {}
        if sm.get("camera_side") in _NOT_ONE_SIDE or r.get("camera_side") in _NOT_ONE_SIDE:
            continue
        ankle, det = ankle_of(r), pose_detector_of(sm)
        if ankle is None or not det:
            continue
        got = by.setdefault(det, [])
        if len(got) < REFERENCE_CLIPS:
            got.append(ankle)
    return {d: {"ankle": round(statistics.median(v), 1), "clips": len(v)}
            for d, v in by.items() if v}


def apply_foot_reference(summary: dict[str, Any],
                         reference: dict[str, dict[str, Any]] | None) -> dict[str, Any] | None:
    """Read this clip's knee at BDC at the athlete's usual foot angle, in place.

    ``summary["knee_at_bdc"]`` (and the near side's key, if the summary has
    one) becomes measured + 0.4 x (ankle now - usual ankle), so the score,
    the fit plan, the saddle millimetres and every card read one number, as
    with the axle level. ``summary["foot_reference"]`` keeps what was
    measured and why it moved. Nothing changes without a reference for this
    clip's detector, without an ankle reading, when the foot jumped more than
    a foot does, or under a degree (``knee_foot_shift``)."""
    det = pose_detector_of(summary)
    ref = (reference or {}).get(det) if det else None
    knee, ankle = summary.get("knee_at_bdc"), summary.get("ankle_at_bdc")
    if not ref or not isinstance(knee, (int, float)) or not isinstance(ankle, (int, float)):
        return None
    shift = knee_foot_shift(ref.get("ankle"), ankle)
    if not shift:
        return None
    info = {
        "knee_measured": round(float(knee), 1),
        "shift": shift,
        "ankle_now": round(float(ankle), 1),
        "ankle_usual": ref["ankle"],
        "clips": int(ref.get("clips") or 0),
    }
    summary["knee_at_bdc"] = round(float(knee) + shift, 2)
    near_key = f"{summary.get('near_side')}_knee_at_bdc"
    if isinstance(summary.get(near_key), (int, float)):
        summary[near_key] = round(float(summary[near_key]) + shift, 2)
    summary["foot_reference"] = info
    return info
