"""Where the near arm and torso sit on the delivered keyframe.

The setup-change card (SPA, buildChangeCard) draws the earlier clip's torso
and forearm angles as dashed lines on the later clip's frame: the same hip and
elbow, the segment turned by the difference in angle. Turning the later
segment, rather than drawing the earlier angle from the image horizontal,
keeps the camera's own tilt out of the comparison. It needs four points on
the frame that was delivered; nothing else reads them.
"""
from __future__ import annotations

import math
from typing import Any

# MediaPipe indices: shoulder, elbow, wrist, hip, per side.
_SIDES = {"left": (11, 13, 15, 23), "right": (12, 14, 16, 24)}
_NAMES = ("sh", "el", "wr", "hip")
_MIN_VIS = 0.3


def _xy(lm: Any) -> tuple[float, float, float] | None:
    if lm is None:
        return None
    if isinstance(lm, (list, tuple)):
        if len(lm) < 2:
            return None
        x, y = lm[0], lm[1]
        vis = lm[3] if len(lm) > 3 else 1.0
    else:
        x, y = getattr(lm, "x", None), getattr(lm, "y", None)
        vis = getattr(lm, "visibility", 1.0)
    try:
        x, y, vis = float(x), float(y), float(1.0 if vis is None else vis)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y, vis


def keyframe_joints(landmarks: Any, near_side: str | None) -> dict[str, list[float]] | None:
    """{"sh","el","wr","hip": [x, y]} normalized to the frame, near side only.

    None when the side is unknown or any of the four points is missing or
    barely seen: a dashed line from a guessed hip is worse than no line.
    """
    idx = _SIDES.get(str(near_side or "").lower())
    if idx is None or not landmarks:
        return None
    out: dict[str, list[float]] = {}
    for name, i in zip(_NAMES, idx):
        if i >= len(landmarks):
            return None
        p = _xy(landmarks[i])
        if p is None or p[2] < _MIN_VIS:
            return None
        out[name] = [round(p[0], 4), round(p[1], 4)]
    return out
