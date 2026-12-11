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

This is used where two clips are COMPARED (did the saddle change work?),
never for the saddle verdict on one clip: the coefficient comes from one
rider, and a single clip has nothing to subtract.

``ankle_at_bdc`` is the knee-ankle-toe angle at the BDC frames
(cycling_analyzer._ankle_at_bdc): larger = toe further down.
"""

from __future__ import annotations

from typing import Any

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
