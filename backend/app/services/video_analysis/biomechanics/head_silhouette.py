"""How far the helmet rises above the top of the back, read off the silhouette.

Replaces the photo "Head position" score (``calculate_head_alignment_2d``),
which asked whether the ear landmark sat below a line through the hip and
shoulder JOINT CENTRES. That line runs inside the body -- the shoulder joint is
well below the top of the back -- and the ear sits at cheekbone height, so the
answer was "yes" for every aero rider: all fifteen Kona 2026 pros scored
100/100, and a reader rightly called it meaningless (2026-10-11). It also never
saw the helmet, which is what actually sticks up into the wind.

The reference is HORIZONTAL, because the wind is (Artur, 2026-10-11). A first
version carried a line fitted along the back forward over the head; a back
that climbs toward the shoulders then lifted the line into the helmet and a
flat one left it low, so two riders with the same helmet height read -3 % and
+16 %.

From the person mask the pose model already produces (MediaPipe >= 1.0; the
float-mask accessor crashes the process in 0.10.35, on Linux too):

1. The top edge of the silhouette, one value per image column.
2. Where the back ends and the helmet begins. An aero helmet's tail often lies
   on the upper back, right where the back is highest, so the boundary is
   found, not assumed: walking forward from 75 % of hip -> shoulder, the first
   column where the edge climbs steeper than 45 deg (a back or a shoulder never
   does; a helmet's rear edge does) or sits STEP above a line fitted to the
   mid-back.
3. The top of the back = the highest edge from 20 % of hip -> shoulder up to
   that boundary. The top of the helmet = the highest edge from there to just
   past the nose. The reading is the vertical gap, as a percentage of torso
   length (hip to shoulder).

Where the tail lies flush on the back there is no step to find and the
boundary is soft: about +/-3 % on the Kona photos.

Measured, not graded: no fit source gives a target for it. What the rider gets
alongside it is the field it was calibrated on -- the Kona 2026 professional
positions (see KONA_PRO_RANGE).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.services.video_analysis.biomechanics.kona_field import KONA_PRO_FIELD

# Columns kept of the silhouette's top edge. 512 resolves a helmet on any
# photo the app accepts (a 1179 px wide frame -> 2.3 px per column) and keeps
# the signed pose blob a few kilobytes.
CONTOUR_COLUMNS = 512

# Mid-back span: the back-surface fit, and where the back's top is searched from.
BACK_SPAN = (0.20, 0.75)
# Head zone reaches this much torso past the nose.
HEAD_REACH = 0.15
# The helmet starts where the edge sits this far above the mid-back fit...
STEP = 0.025
# ...or climbs steeper than 45 deg over this window (both in torso lengths).
CLIMB_WINDOW = 0.02
# A back edge that is not close to straight is not a back (a jersey flapping,
# an arm or a bottle merged into the silhouette): no reading. The fifteen
# Kona positions fitted within 0.4-1.6 % of torso length.
MAX_FIT_RMS = 0.03
MIN_BACK_COLUMNS = 8

# A boundary the edge barely climbs at is a guess: a helmet tail lying flush on
# the back leaves no step, and the "top of the back" is then often on the
# tail. On the Kona photos a climb under this (torso lengths), or a back top
# found right at the boundary, flagged every misplaced back point (7 of 7) at
# the cost of 3 false alarms in 8 -- cheap for a "check this point" note.
CHECK_CLIMB = 0.04

# The two points the athlete can drag, as pseudo-landmark ids next to the
# 33 MediaPipe ones (photo corrections address points by index).
BACK_TOP_POINT = 100
HELMET_TOP_POINT = 101
HELMET_POINT_NAMES = {BACK_TOP_POINT: "top of the back", HELMET_TOP_POINT: "top of the helmet or head"}

_HELMET_FIELD = KONA_PRO_FIELD["helmet_above_back"]

# The Kona pro field, every top-of-back and top-of-helmet point checked by hand
# (Artur, n=32 since 2026-10-12; 21 men, 11 women; race photographs plus
# broadcast stills): 7.2-32.5 %, median 17.8, middle half 13.6-21.0 (n=31: one rider caught ducking
# the head is left out of the helmet only). Read square to the wheel-axle line
# since 2026-12-08 (it was the frame's horizontal: 6.7-33.0, median 18.4).
# Sixteen needed a helmet point moved, mostly the back point off a flush
# helmet tail, where the automatic reading runs up to 10 points low.
# Rounded half up, as the article prints it: the highest pro at 32.5 is +33
# (Python's round() would make it 32 and move the penalty curve by a point).
KONA_PRO_RANGE = (float(math.floor(_HELMET_FIELD["lo"] + 0.5)), float(math.floor(_HELMET_FIELD["hi"] + 0.5)))
KONA_PRO_MEDIAN = _HELMET_FIELD["median"]
# Where the helmet starts to cost points. Not the highest pro: twenty-eight of
# the thirty-one readings sat at +23 % or lower, and the three above it (up to +33 %)
# should not widen the free band for everyone. Unchanged from n=21, and by the
# axle levelling (2026-12-08: still 28 of 31).
KONA_PRO_FREE_UP_TO = 23.0
# Where the report's table turns the row red: the free band plus the table's
# own 3-point margin (review_pdf._status). Above it the coach's text must treat
# the head as a fix, not "on the edge" (Gona before-fit clip, 35 %, 2026-11-28).
HELMET_RED_ABOVE = KONA_PRO_FREE_UP_TO + 3.0
KONA_PRO_UNDER_FREE = "28 of the 31"
# The highest pro (+33 %): above it no one in the field sat.
KONA_PRO_HIGHEST = KONA_PRO_RANGE[1]
# What a high head costs. Until 2026-11-09 it was 2 points a percent, floored
# at 70, at 6 % of the score: a rider at +29.6 %, head visibly up on aero bars,
# lost under a point and kept 90/A (IMG_5572); no head could cost more than
# about two. Artur: a strongly raised head must cost points. Now 4 a percent up
# to the highest pro, 5 above every pro, floor 20, at 10 % of the score: the
# same clip reads 85/B, a position perfect but for a +33 % head 83/B, +38 % 73/C.
# Inside the free band nothing changed.
HELMET_POINTS_PER_PCT = 4.0
HELMET_POINTS_PER_PCT_ABOVE_PROS = 5.0
HELMET_SCORE_FLOOR = 20.0


def helmet_points(value: float) -> float:
    """The helmet reading as a 0-100 score component, for a clip and a photo alike."""
    if value <= KONA_PRO_FREE_UP_TO:
        return 100.0
    score = 100.0 - HELMET_POINTS_PER_PCT * (min(value, KONA_PRO_HIGHEST) - KONA_PRO_FREE_UP_TO)
    if value > KONA_PRO_HIGHEST:
        score -= HELMET_POINTS_PER_PCT_ABOVE_PROS * (value - KONA_PRO_HIGHEST)
    return round(max(HELMET_SCORE_FLOOR, score), 1)


def graded_helmet(value: Any, check: Any) -> float | None:
    """The helmet reading the score and the report may judge, or None.

    The "check" flag fires when no clear edge separates the helmet from the
    back: the top-of-back point may then sit on a helmet tail lying flat on
    it, which puts it too HIGH and the reading too LOW (up to 10 points on
    the Kona photos). It never errs the other way -- the helmet's top is the
    highest point of the head zone either way. So a flagged reading is a lower
    bound: one already above the free band is a finding (the head is at least
    that high), one inside it says nothing. Until 2026-10-14 every flagged
    reading was dropped: a Coach Notes client sat at +27 %, head visibly high,
    and lost no points while the report told her, in her aero helmet, to film
    in her race helmet.

    Since 2026-11-14 a flagged reading inside the free band is graded too. The
    flag fired on 31 of the 39 Kona photos, and the hand check of that field
    moved none of the 39 automatic back and helmet points: an aero tail lies
    flush with the back by design, so "no clear edge" is the normal case on a
    race helmet, not a sign the point is wrong. The rider is still told where
    the point is and that it can be dragged.
    """
    if not isinstance(value, (int, float)):
        return None
    return float(value)


def top_contour(mask: np.ndarray, columns: int = CONTOUR_COLUMNS) -> list[float | None]:
    """The silhouette's top edge: per column, the highest person pixel as a
    fraction of image height (0 = top), or None where the column is empty."""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    m = m > 0.5 if m.dtype != bool else m
    h, w = m.shape
    has = m.any(axis=0)
    first = m.argmax(axis=0)
    out: list[float | None] = []
    for j in range(columns):
        x0 = int(j * w / columns)
        x1 = max(x0 + 1, int((j + 1) * w / columns))
        sel = has[x0:x1]
        if not sel.any():
            out.append(None)
            continue
        out.append(round(float(first[x0:x1][sel].min()) / h, 4))
    return out


def helmet_above_back(
    contour: list[float | None] | None,
    shoulder: tuple[float, float],
    hip: tuple[float, float],
    nose: tuple[float, float],
    aspect: float,
) -> dict[str, Any] | None:
    """Helmet top above the top of the back, % of torso length -- or None.

    ``shoulder``/``hip``/``nose`` are normalized image coordinates (x of the
    width, y of the height) of the near side; ``aspect`` is width / height, so
    x * aspect and y share one unit. None when the silhouette cannot carry the
    reading: no contour, a back edge too short or too crooked to be a back, no
    head in front of the back, or a helmet cut off by the top of the frame.
    """
    if not contour or aspect <= 0:
        return None
    n = len(contour)
    sx, sy = shoulder
    hx, hy = hip
    torso = math.hypot((sx - hx) * aspect, sy - hy)
    if torso <= 1e-6 or abs(sx - hx) * aspect < 0.25 * torso:
        return None  # torso near vertical in the image: no back to measure along
    step = 1 if sx > hx else -1

    def col(x: float) -> int:
        return int(min(n - 1, max(0, math.floor(x * n))))

    def x_of(j: int) -> float:
        return (j + 0.5) / n

    a, b = (col(hx + f * (sx - hx)) for f in BACK_SPAN)
    mid = [(x_of(j) * aspect, contour[j]) for j in range(min(a, b), max(a, b) + 1)
           if contour[j] is not None]
    if len(mid) < max(MIN_BACK_COLUMNS, 0.6 * (abs(b - a) + 1)):
        return None
    xs = np.array([p[0] for p in mid])
    ys = np.array([p[1] for p in mid])
    k, c = np.polyfit(xs, ys, 1)
    rms = float(np.sqrt(np.mean((ys - (k * xs + c)) ** 2)))
    if rms / torso > MAX_FIT_RMS:
        return None

    # Walk forward from 75 % to where the helmet begins.
    end = col(nose[0])
    win = max(1, round(CLIMB_WINDOW * torso / aspect * n))
    boundary = None
    j = b
    while (end - j) * step > 0:
        y = contour[j]
        ahead = contour[min(n - 1, max(0, j + step * win))]
        if y is not None:
            climbs = ahead is not None and (y - ahead) > CLIMB_WINDOW * torso
            if climbs or (k * x_of(j) * aspect + c) - y > STEP * torso:
                boundary = j
                break
        j += step
    if boundary is None:
        boundary = col(sx)

    def highest(j0: int, j1: int) -> tuple[float, int] | None:
        best = None
        for jj in range(min(j0, j1), max(j0, j1) + 1):
            y = contour[jj]
            if y is not None and (best is None or y < best[0]):
                best = (y, jj)
        return best

    back = highest(a, boundary)
    head = highest(boundary, col(nose[0] + step * HEAD_REACH * torso / aspect))
    if back is None or head is None:
        return None
    if head[0] <= 0.002:
        return None  # the silhouette runs off the top of the frame: helmet cut off

    back_y, back_j = back
    head_y, head_j = head
    ahead = contour[min(n - 1, max(0, boundary + step * win))]
    climb = (contour[boundary] - ahead) / torso if (
        contour[boundary] is not None and ahead is not None) else 0.0
    return _geometry(
        (x_of(back_j), back_y), (x_of(head_j), head_y), torso,
        boundary_x=x_of(boundary), fit_rms_pct=rms / torso * 100.0,
        check=bool(climb < CHECK_CLIMB or abs(back_j - boundary) <= 1),
    )


def _geometry(back: tuple[float, float], head: tuple[float, float], torso: float,
              **extra: Any) -> dict[str, Any]:
    out = {
        "value": round(float(back[1] - head[1]) / torso * 100.0, 1),
        # A level line through the top of the back, out to the helmet's top.
        "line": [[round(back[0], 4), round(back[1], 4)],
                 [round(head[0], 4), round(back[1], 4)]],
        "back_point": [round(back[0], 4), round(back[1], 4)],
        "head_point": [round(head[0], 4), round(head[1], 4)],
        "torso": torso,
    }
    for k, v in extra.items():
        out[k] = round(v, 4) if isinstance(v, float) else v
    return out


# Where the top of the back and of the helmet sit against the joints, in torso
# lengths. Back: along the hip-shoulder line from the hip, and square off it on
# the upper side. Helmet: from RTMPose's head-top point, back and up in the
# picture. Medians of the points placed by hand on 141 Kona 2026 pro photos
# (2026-12-30). On riders the numbers were not fitted on, the reading was 2.9
# points off the hand's at the median and 6.9 at the 90th percentile, on every
# photo; the outline read 110 of 141, at 5.1 and 19.4. Snapping these points to
# the outline where it was near gained nothing.
# Aero helmets only: on a bare head or a round helmet this reads 5 to 20 points
# high, so the outline goes first wherever MediaPipe sees the rider
# (photo_analyzer._outline_of_the_same_rider).
_BACK_ALONG, _BACK_OFF = 0.811, 0.306
_HELMET_BACK, _HELMET_UP = 0.164, 0.215


def helmet_points_from_body(
    shoulder: tuple[float, float], hip: tuple[float, float],
    head_top: tuple[float, float], aspect: float,
) -> list[list[float]] | None:
    """``[back, helmet]`` normalized points placed from the joints, or None."""
    (sx, sy), (hx, hy), (tx, ty) = shoulder, hip, head_top
    dx, dy = (sx - hx) * aspect, sy - hy
    torso = math.hypot(dx, dy)
    if not all(map(math.isfinite, (dx, dy, tx, ty))) or aspect <= 0 or torso <= 1e-6:
        return None
    ahead = 1.0 if dx >= 0 else -1.0
    back = (hx + (_BACK_ALONG * dx + _BACK_OFF * dy * ahead) / aspect,
            hy + _BACK_ALONG * dy - _BACK_OFF * dx * ahead)
    helmet = (tx - _HELMET_BACK * torso * ahead / aspect, ty - _HELMET_UP * torso)
    if helmet[1] <= 0.002:
        return None  # the helmet is cut off by the top of the frame
    return [[round(back[0], 6), round(back[1], 6)], [round(helmet[0], 6), round(helmet[1], 6)]]


def helmet_from_points(
    points: list[list[float]], shoulder: tuple[float, float],
    hip: tuple[float, float], aspect: float,
) -> dict[str, Any] | None:
    """The reading off two placed points. Flagged for a check: they are where
    these points usually are, not an edge that was seen."""
    torso = math.hypot((shoulder[0] - hip[0]) * aspect, shoulder[1] - hip[1])
    if not math.isfinite(torso) or torso <= 1e-6:
        return None
    return _geometry(tuple(points[0]), tuple(points[1]), torso, check=True)


def apply_point_corrections(
    helmet: dict[str, Any], offsets: dict[int, tuple[float, float]],
) -> dict[str, Any]:
    """The reading with the athlete's own top-of-back / top-of-helmet points.

    ``offsets`` maps BACK_TOP_POINT / HELMET_TOP_POINT to (dx, dy) in
    normalized image units, added to where the silhouette put them. A point
    the athlete placed is a point checked: the "check this point" flag goes.
    """
    bdx, bdy = offsets.get(BACK_TOP_POINT, (0.0, 0.0))
    hdx, hdy = offsets.get(HELMET_TOP_POINT, (0.0, 0.0))
    (bx, by), (hx, hy) = helmet["back_point"], helmet["head_point"]
    return _geometry(
        (bx + bdx, by + bdy), (hx + hdx, hy + hdy), helmet["torso"],
        auto_value=helmet["value"],
        auto_back_point=helmet.get("auto_back_point", helmet["back_point"]),
        auto_head_point=helmet.get("auto_head_point", helmet["head_point"]),
        moved=sorted(offsets), check=False,
    )
