"""Find the rider on a bike PHOTO without looking for a face.

Why: BlazePose finds a person by the face. In an aero helmet with the head down
there is hardly one, so on 150 Kona 2026 pro photos (2026-12-30) MediaPipe
found nobody on 40, and on 17 more its box was wrong and dragged RTMPose, which
is cropped on that box, onto the wrong place: arms and shoulders 12+ cm off,
six of them graded. RTMPose itself was never the problem. Started on the whole
frame and re-cropped on its own points it read all 150 with no joint 12 cm off.

How: RTMPose starts from several windows of the frame (a rider under about 60 %
of the frame is lost on the whole-frame start) and is re-cropped on its own
points until the box settles. Bodies that converged to the same place are one
candidate; among different people the one with a bicycle under them wins. It
starts clean on purpose: re-cropping from a wrong MediaPipe box left 6 of those
17 wrong after three rounds.

Photos of a bike, and the bike clips MediaPipe loses (rider_track.py). The run
names its legs by position (photo_analyzer._name_run_legs).
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from app.services.video_analysis.detectors.rtmpose_refiner import (
    ARM,
    BLAZE_FROM_HALPE,
    LEG,
    predict,
)

# Mean RTMPose score over the near shoulder, elbow, wrist, hip, knee and ankle.
# Kona riders 0.65-1.0; frames with nobody in them stayed under 0.47.
MIN_BODY_SCORE = 0.60
# A joint of an accepted body is measured from this score up. Under
# MIN_LANDMARK_VISIBILITY (0.7) the angle functions read nothing, and on the
# study's joints scored 0.6-0.7 the error was no worse than on 0.7-0.8
# (95th percentile 4.5 against 4.1 cm).
MIN_JOINT_SCORE = 0.55
_READABLE = 0.7
# The leg on the side the rider shows is the near one. The other leg (or arm)
# is taken only when RTMPose is this much surer of it: on 149 of 150 photos
# the near leg was the surer or level, on the one exception by 0.30 (a rider
# twisted round to drink, whose labels came out crossed).
SURER_BY = 0.15
# Shoulders this far apart, in torso lengths, are not seen from the side
# (side-on Kona riders: median 0.08, the most twisted 0.39).
FRONT_VIEW_SHOULDERS = 0.6
_BOX_SCORE = 0.3
_ROUNDS = 3
_BIKE_BONUS = 0.15
_SIZE_BONUS = 0.10
NEAR = {"left": (11, 13, 15, 23, 25, 27), "right": (12, 14, 16, 24, 26, 28)}
# BlazePose head point -> Halpe-26: nose, eyes, ears.
_HEAD = {0: 0, 2: 1, 5: 2, 7: 3, 8: 4}
# BlazePose points RTMPose does not have, and the point that stands in for each.
_STAND_IN = {1: 2, 3: 2, 4: 5, 6: 5, 9: 0, 10: 0,
             17: 15, 19: 15, 21: 15, 18: 16, 20: 16, 22: 16}


def _windows(w: int, h: int) -> list[tuple[float, float, float, float]]:
    """Start boxes: the frame, then overlapping 60 % and 35 % windows. ``predict``
    pads a box by a quarter, so each is handed over a fifth smaller."""
    out = []
    for size in (1.0, 0.6, 0.35):
        for cx in ((0.5,) if size == 1.0 else (size / 2, 0.5, 1 - size / 2)):
            for cy in ((0.5,) if size == 1.0 else (0.35, 0.65)):
                r = size * 0.4
                out.append(((cx - r) * w, (cy - r) * h, (cx + r) * w, (cy + r) * h))
    return out


def body_box(kps: np.ndarray, sc: np.ndarray) -> tuple[float, float, float, float]:
    ok = sc > _BOX_SCORE
    if ok.sum() < 6:
        ok = np.isin(np.arange(len(sc)), np.argsort(-sc)[:8])
    p = kps[ok & np.isfinite(kps).all(1)]
    if len(p) < 2:
        return 0.0, 0.0, 0.0, 0.0
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def named_points(kps: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """RTMPose's points under BlazePose's numbers, the near chains under the
    label of the side in view, and that side."""
    pts, scores = np.full((33, 2), np.nan), np.zeros(33)
    for b, h in {**BLAZE_FROM_HALPE, **_HEAD}.items():
        pts[b], scores[b] = kps[h], sc[h]
    # A rider heading for the right edge shows the right side, always.
    side = "right" if np.nanmean(pts[[11, 12], 0]) >= np.nanmean(pts[[23, 24], 0]) else "left"
    far = "left" if side == "right" else "right"
    for groups in (LEG, ARM):
        N, F = groups[side], groups[far]
        if scores[F].mean() - scores[N].mean() > SURER_BY:
            pts[N + F], scores[N + F] = pts[F + N].copy(), scores[F + N].copy()
    return pts, scores, side


def _on_a_bike(image_bgr: np.ndarray, pts: np.ndarray, side: str) -> bool:
    """Whether a pair of wheels sits under this body where a bicycle's would."""
    from app.services.video_analysis.biomechanics.bb_detect import detect_crank

    _, _, _, hip, knee, ankle = (pts[i] for i in NEAR[side])
    leg = float(np.linalg.norm(knee - hip) + np.linalg.norm(ankle - knee))
    if not np.isfinite(leg) or leg < 10:
        return False
    found = detect_crank(image_bgr, (float(hip[0]), float(hip[1])), leg, 1 if side == "right" else -1)
    return found.get("method") in ("chainring", "wheels")


def find_rider(session: Any, image_bgr: np.ndarray, starts: int | None = None,
               near_box: tuple[float, float, float, float] | None = None) -> dict[str, Any] | None:
    """The rider's points on one photo, or None when no body is convincing.

    ``points`` (33, 2) in pixels under BlazePose's numbers and ``scores`` (33,);
    ``side`` in view, ``confidence`` (mean near-joint score), ``on_bike`` (only
    looked for among several people),
    ``people`` (different bodies seen), ``head_top`` with its score, ``box``.

    ``starts``: only the first so many windows (1 = the whole frame), a
    quick check, not a search. ``near_box``: only from
    here, where he was a moment ago; same shortcut.
    """
    import cv2

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    bodies: list[dict[str, Any]] = []
    for start in ([near_box] if near_box else _windows(w, h)[:starts]):
        kps, sc = predict(session, rgb, start)
        for _ in range(_ROUNDS):
            box = body_box(kps, sc)
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                break
            kps, sc = predict(session, rgb, box)
        pts, scores, side = named_points(kps, sc)
        near = list(NEAR[side])
        conf = float(scores[near].mean())
        if conf < MIN_BODY_SCORE or not np.isfinite(pts[near]).all():
            continue
        shoulder, hip = pts[near[0]], pts[near[3]]
        torso = float(np.linalg.norm(shoulder - hip))
        if torso < 8:
            continue
        body = {"head_top": (float(kps[17][0]), float(kps[17][1])), "head_top_score": float(sc[17]),
                "points": pts, "scores": scores, "side": side, "confidence": conf,
                "torso": torso, "box": body_box(kps, sc)}
        same = next((b for b in bodies if np.median(np.linalg.norm(
            b["points"][near] - pts[near], axis=1)) < 0.4 * max(torso, b["torso"])), None)
        if same is None:
            bodies.append(body)
        elif conf > same["confidence"]:
            same.update(body)
    if not bodies:
        return None
    largest = max(b["torso"] for b in bodies)
    for b in bodies:
        # The wheels settle which of several people rides. With one person they
        # settle nothing, and looking for them took 19 s in front of a forest.
        b["on_bike"] = len(bodies) > 1 and _on_a_bike(image_bgr, b["points"], b["side"])
        b["rank"] = b["confidence"] + _BIKE_BONUS * b["on_bike"] + _SIZE_BONUS * b["torso"] / largest
    best = max(bodies, key=lambda b: b["rank"])
    return {**best, "people": len(bodies)}


def as_landmarks(rider: dict[str, Any], w: int, h: int) -> tuple[list[Any], list[Any]]:
    """``(normalized, world)`` in the shape MediaPipe returns.

    The bike reads its angles off the picture, and takes nothing from the world
    landmarks but which side is nearer, so those are the picture's own points
    in metres (torso 0.5 m) with the near side in front.
    """
    pts, sc, near = rider["points"], rider["scores"], rider["side"]
    hip = pts[23 if near == "left" else 24]
    metres = 0.5 / rider["torso"]
    normalized, world = [], []
    for i in range(33):
        src = _STAND_IN.get(i, i)
        p, s = pts[src], float(sc[src])
        if src != i or not np.isfinite(p).all():
            s = 0.0
        if not np.isfinite(p).all():
            p = hip
        vis = min(1.0, max(s, _READABLE)) if s >= MIN_JOINT_SCORE else min(1.0, s)
        z = 0.0 if i in (0, 9, 10) else (-0.15 if (i % 2 == 1) == (near == "left") else 0.15)
        normalized.append(SimpleNamespace(x=float(p[0] / w), y=float(p[1] / h), z=z,
                                          visibility=vis, presence=vis))
        world.append(SimpleNamespace(x=float((p[0] - hip[0]) * metres), y=float((p[1] - hip[1]) * metres),
                                     z=z, visibility=vis, presence=vis))
    return normalized, world


def seen_from_the_front(rider: dict[str, Any]) -> bool:
    return bool(np.linalg.norm(rider["points"][11] - rider["points"][12])
                > FRONT_VIEW_SHOULDERS * rider["torso"])
