"""Follow the rider on a bike CLIP without looking for a face.

Since 2026-12-31 this is the bike's first reader (runner._read_bike_clip): on 26
ordinary clips MediaPipe's visibility blinked the near leg out of the overlay on
8 % of frames, here on none. ``tracker_doubt`` and MediaPipe's view of the camera
angle decide which clips still go the MediaPipe way; below, how it began, as the
rescue pass for clips MediaPipe loses.

Why: MediaPipe finds people by the face. On an ordinary clip (trainer, road
bike, riders filmed close) it reads every frame and stays the detector. On a
rider passing on the road, head down in a helmet, it loses frames and puts the
trunk off the body. On 38 bike clips (2026-12-30) the check fired on 6 of the
9 road passes and on none of the 29 ordinary clips, which makes it a trigger:
``rider_lost`` compares a few frames against :func:`rider_finder.find_rider`,
and only a clip that fails is read again with :class:`RiderTracker`.

The tracker finds the rider once, follows RTMPose's own points from frame to
frame and looks again when they stop being a body. It stands where MediaPipe
stood inside :class:`RTMPoseRefiner`; everything after detection is unchanged.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from app.services.video_analysis.detectors.base import (
    DetectorConfig,
    DetectorFrame,
    DetectorLandmark,
    PoseDetector,
)
from app.services.video_analysis.detectors.rider_finder import (
    FRONT_VIEW_SHOULDERS,
    MIN_BODY_SCORE,
    NEAR,
    as_landmarks,
    body_box,
    find_rider,
    named_points,
)
from app.services.video_analysis.detectors.rtmpose_refiner import predict

# Margin of the final reading's crop (the refiner's own is 1.25, set for
# MediaPipe's points). Knee at the bottom of the stroke against dots stuck on
# hip and knee, 8 trainer clips, 49 strokes (2026-12-30): 0.9 -> -7.0 deg,
# 1.0 -> -3.4, 1.1 -> -2.7, 1.25 -> -3.9, 1.4 -> -4.6; the ordinary bike way
# reads -2.8 there, so with 1.1 the two ways agree.
READ_PADDING = 1.1

# Frames between two searches while nobody is in the picture.
SEARCH_EVERY = 10
# The hidden leg (knee, ankle, heel, toe) is partly guessed. Handed on as
# surely seen, it made the leg-identity step trade the legs on 66 of 301
# frames of a clip whose labels were right; under the visibility gate it is
# left out, as MediaPipe's own low visibility there leaves it.
_HIDDEN_LEG = {"left": (26, 28, 30, 32), "right": (25, 27, 29, 31)}
HIDDEN_LEG_VISIBILITY = 0.3
# The near heel and toe between these scores are drawn but not measured (the
# angle functions read from 0.7 up): the foot line blinked out on up to 5 % of
# a clip's frames while the points sat on the shoe.
_NEAR_FOOT = {"left": (29, 31), "right": (30, 32)}
FOOT_DRAWN_FROM = 0.3
FOOT_DRAWN_VISIBILITY = 0.55

# When a clip read by the tracker is handed to MediaPipe instead (see
# ``tracker_doubt``). Shares of the clip's frames; lengths in torsos.
MIN_READ_SHARE = 0.6
MAX_OTHER_SIDE_SHARE = 0.05
JUMP_TORSOS = 0.6
JUMP_SCALE = 1.4
MAX_FRONT_SHARE = 0.3
# Pictures MediaPipe looks at to judge the camera angle.
VIEW_FRAMES = 36

# The check: pictures compared, and how far around the rider's stay they reach.
CHECK_FRAMES = 32
AROUND = 0.3
MAX_SEARCHES = 8
# A shoulder or hip this far off (torso lengths) is not on his body; a knee or
# ankle less visible than this is dropped by the stabiliser (its MIN_VISIBILITY).
OFF_BODY = 0.25
LEG_SEEN = 0.4
# Lost: off his body on this many pictures (no ordinary clip had one), or the
# near leg dropped on this share (ordinary clips up to a fifth: at the bottom
# of the stroke the leg hides behind the frame).
OFF_FRAMES = 2
UNREAD_SHARE = 0.35


class RiderTracker(PoseDetector):
    """RTMPose following its own points, in the shape of a detector."""

    def __init__(self, config: DetectorConfig, session: Any) -> None:  # noqa: D107
        super().__init__(config)
        self._cfg = config
        self._session = session
        self._box: tuple[float, float, float, float] | None = None
        self._frame = 0
        self._search_at = 0
        self.searches = 0

    def _follow(self, rgb: np.ndarray) -> dict[str, Any] | None:
        kps, sc = predict(self._session, rgb, self._box)
        pts, scores, side = named_points(kps, sc)
        near = list(NEAR[side])
        torso = float(np.linalg.norm(pts[near[0]] - pts[near[3]]))
        if float(scores[near].mean()) < MIN_BODY_SCORE or not np.isfinite(pts[near]).all() or torso < 8:
            return None
        self._box = body_box(kps, sc)
        return {"points": pts, "scores": scores, "side": side, "torso": torso}

    def detect(self, image_rgb: np.ndarray, timestamp_ms: int | None = None) -> DetectorFrame | None:
        self._frame += 1
        rider = self._follow(image_rgb) if self._box is not None else None
        if rider is None:
            self._box = None
            if self._frame < self._search_at:
                return None
            self.searches += 1
            rider = find_rider(self._session, image_rgb[:, :, ::-1].copy())
            if rider is None:
                self._search_at = self._frame + SEARCH_EVERY
                return None
            self._box = rider["box"]
        h, w = image_rgb.shape[:2]
        hidden = _HIDDEN_LEG[rider["side"]]
        foot = _NEAR_FOOT[rider["side"]]

        def seen(i: int, v: float) -> float:
            if i in hidden:
                return min(v, HIDDEN_LEG_VISIBILITY)
            if i in foot and v >= FOOT_DRAWN_FROM:
                return max(v, FOOT_DRAWN_VISIBILITY)
            return v

        normalized, world = (
            [DetectorLandmark(p.x, p.y, p.z, seen(i, p.visibility))
             for i, p in enumerate(points)]
            for points in as_landmarks(rider, w, h))
        return DetectorFrame(normalized_landmarks=normalized, world_landmarks=world)

    @property
    def session(self) -> Any:
        return self._session

    def close(self) -> None:
        self._box = None

    @property
    def name(self) -> str:
        return "rider_track"

    @property
    def config(self) -> DetectorConfig:
        return self._cfg


def tracker_doubt(frames: list[dict[str, Any]], sampled: int) -> str | None:
    """Why this reading should not stand on its own, or None.

    ``few_frames``: nobody was found on much of the clip. ``both_sides``: the
    rider showed his left on some frames and his right on others, which one
    rider on one clip does not. ``jumped``: the body moved further between two
    frames than its own speed explains, or changed size at once: the tracker
    stepped onto somebody else. ``front``: shoulders far apart, not a side view.
    """
    if not frames or len(frames) < MIN_READ_SHARE * max(1, sampled):
        return "few_frames"
    left, hip, torso, front, at = [], [], [], [], []
    for f in frames:
        n, w, h = f["normalized_landmarks"], f["frame_width"], f["frame_height"]
        is_left = f["world_landmarks"][11].z < 0
        s, o, p = (11, 12, 23) if is_left else (12, 11, 24)
        xy = {i: np.array([n[i].x * w, n[i].y * h]) for i in (s, o, p)}
        left.append(is_left)
        hip.append(xy[p])
        torso.append(float(np.linalg.norm(xy[s] - xy[p])))
        front.append(abs(xy[s][0] - xy[o][0]) > FRONT_VIEW_SHOULDERS * torso[-1])
        at.append(f["frame_idx"])
    share = float(np.mean(left))
    if min(share, 1.0 - share) > MAX_OTHER_SIDE_SHARE:
        return "both_sides"
    if float(np.mean(front)) > MAX_FRONT_SHARE:
        return "front"
    if len(frames) >= 8:
        t, step = np.array(torso), np.diff(np.array(at)).astype(float)
        speed = np.diff(np.array(hip), axis=0) / step[:, None]
        pad = np.pad(speed, ((3, 3), (0, 0)), mode="edge")
        usual = np.median(np.stack([pad[i:i + len(speed)] for i in range(7)]), axis=0)
        off = np.linalg.norm(speed - usual, axis=1) * step / np.median(t)
        scale = np.maximum(t[1:] / t[:-1], t[:-1] / t[1:])
        if (off > JUMP_TORSOS).any() or (scale > JUMP_SCALE).any():
            return "jumped"
    return None


def camera_view_from(probes: list[tuple[int, bytes]], frames: list[dict[str, Any]],
                     read: Any) -> dict[str, Any]:
    """``detect_camera_view`` on MediaPipe's landmarks from a few pictures.

    The tracker has no depth to offer: its z only says which side is nearer. So
    ``read`` (an image -> world landmarks or None) looks at the rider, cut out
    by the tracker's own points so that he is large and alone.
    """
    import cv2

    from app.services.video_analysis.biomechanics.camera_view import detect_camera_view

    by = {f["frame_idx"]: f for f in frames}
    probes = [p for p in probes if p[0] in by]
    if len(probes) > VIEW_FRAMES:
        keep = np.linspace(0, len(probes) - 1, VIEW_FRAMES).round().astype(int)
        probes = [probes[i] for i in keep]
    out = []
    for idx, jpeg in probes:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        pts = np.array([[lm.x * w, lm.y * h] for lm in by[idx]["normalized_landmarks"]])
        lo, hi = pts.min(0), pts.max(0)
        half = 0.7 * float((hi - lo).max())
        cx, cy = (lo + hi) / 2
        x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
        cut = image[y0:int(cy + half), x0:int(cx + half)]
        if min(cut.shape[:2]) < 32:
            continue
        world = read(cv2.cvtColor(cut, cv2.COLOR_BGR2RGB))
        if world:
            out.append({"world_landmarks": world, "normalized_landmarks": world})
    return detect_camera_view(out)


def _on_body(record: dict[str, Any] | None, rider: dict[str, Any], w: int, h: int) -> bool:
    """Whether a frame's shoulder and hip sit on this rider, under either label."""
    if record is None:
        return False
    lms = record["normalized_landmarks"]
    for pair, i in (((11, 12), 0), ((23, 24), 3)):
        want = rider["points"][NEAR[rider["side"]][i]]
        off = [np.hypot(lms[j].x * w - want[0], lms[j].y * h - want[1]) for j in pair]
        if not np.nanmin(np.append(off, np.inf)) <= OFF_BODY * rider["torso"]:
            return False
    return True


def _leg_seen(record: dict[str, Any], rider: dict[str, Any]) -> bool:
    lms, near = record["normalized_landmarks"], NEAR[rider["side"]]
    return min(lms[near[4]].visibility, lms[near[5]].visibility) >= LEG_SEEN


def rider_lost(session: Any, probes: list[tuple[int, bytes]], frames: list[dict[str, Any]],
               ) -> dict[str, Any]:
    """Compare the clip's frames with the finder on a few of its pictures.

    ``probes``: ``(frame_idx, jpeg)`` kept while the clip was read. Pictures
    where the finder sees nobody say nothing either way. ``off``: the others
    where the clip has no skeleton or one that is not on his body. ``unread``:
    where it is on his body but the near leg would be dropped.
    """
    import cv2

    by = {f["frame_idx"]: f for f in frames}
    if by:
        # The rider's stay in the picture and a little around it: he is lost
        # most often while riding in or out.
        first, last = min(by), max(by)
        pad = AROUND * (last - first + 1)
        probes = [p for p in probes if first - pad <= p[0] <= last + pad]
    if len(probes) > CHECK_FRAMES:
        keep = np.linspace(0, len(probes) - 1, CHECK_FRAMES).round().astype(int)
        probes = [probes[i] for i in keep]
    seen: list[int] = []
    off: list[int] = []
    unread: list[int] = []
    box = None
    searches = 0
    for idx, jpeg in probes:
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        # Cheap looks first: where he was on the last picture, then the whole
        # frame. The full search is only for a rider neither of them settles.
        rider = find_rider(session, image, near_box=box) if box else None
        rider = rider or find_rider(session, image, starts=1)
        if (rider is None or not _on_body(by.get(idx), rider, w, h)) and searches < MAX_SEARCHES:
            searches += 1
            rider = find_rider(session, image) or rider
        if rider is None:
            continue
        box = rider["box"]
        seen.append(idx)
        if not _on_body(by.get(idx), rider, w, h):
            off.append(idx)
        elif not _leg_seen(by[idx], rider):
            unread.append(idx)
    lost = len(off) >= OFF_FRAMES or (
        len(unread) >= OFF_FRAMES and len(unread) >= UNREAD_SHARE * len(seen))
    return {"checked": len(probes), "seen": len(seen), "off": len(off), "unread": len(unread), "lost": lost}
