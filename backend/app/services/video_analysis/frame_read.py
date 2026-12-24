"""Reading the frame a measurement actually belongs to.

OpenCV's frame-index seek is not exact on long-GOP phone footage, and it does
not admit it. On Artur's own clip (IMG_4088, iPhone HEVC, 1584x2816 at 60 fps)
``cap.set(CAP_PROP_POS_FRAMES, 216)`` decodes the frame that sequential
decoding calls 223, and ``CAP_PROP_POS_FRAMES`` still reports 216 afterwards.

Anything that draws on, or measures from, a seeked frame while using that
frame's stored landmarks is then putting one moment on top of another. The
keyframe that leads the report did exactly that: the skeleton was seven frames
behind its own photograph. Shoulders and hips hardly move in seven frames --
at the bottom of the pedal stroke the foot moves a shoe's length, and the
first thing the reader sees is a foot drawn beside the shoe instead of on it
(Artur, 2026-12-24: "оверлей лёг плохо... доверие к инструменту падает").

The presentation timestamp is honest where the frame index is not, so: seek a
little before the target and step forward until the decoder's own clock
reaches it. About twenty decodes for one frame, against a full sequential pass
(kinogram._read_frames does that, and pays it once for six tiles).
"""

from __future__ import annotations

from typing import Any

# How far before the target to aim the seek. The error measured on IMG_4088 is
# seven frames (117 ms at 60 fps); 250 ms clears it with room, and each extra
# frame of margin costs one decode.
SEEK_MARGIN_MS = 250.0
# Half a frame at 60 fps: the tolerance for "the clock has reached the target".
HALF_FRAME_MS = 8.0
# Each retry doubles back by this much when the seek still landed past the
# target (a container with a very long GOP).
RETRY_BACK_MS = 1000.0
MAX_RETRIES = 4


def frame_at(cv2_mod: Any, cap: Any, want_ms: float) -> Any | None:
    """The decoded frame whose presentation time is ``want_ms``, or None.

    ``cap`` is an open VideoCapture; it is left positioned just after the
    frame returned, so callers asking for frames in increasing order pay only
    the decodes between them.
    """
    back = 0.0
    frame = None
    ms = float("inf")
    for _ in range(MAX_RETRIES):
        cap.set(cv2_mod.CAP_PROP_POS_MSEC, max(0.0, want_ms - SEEK_MARGIN_MS - back))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        ms = float(cap.get(cv2_mod.CAP_PROP_POS_MSEC))
        if ms <= want_ms + HALF_FRAME_MS:
            break
        back += RETRY_BACK_MS
    else:
        return None             # never landed before the target: better nothing
    while ms < want_ms - HALF_FRAME_MS:
        ok, nxt = cap.read()
        if not ok or nxt is None:
            break               # end of file: the last frame read is the best we have
        frame, ms = nxt, float(cap.get(cv2_mod.CAP_PROP_POS_MSEC))
    return frame


def frame_for(cv2_mod: Any, cap: Any, record: dict[str, Any]) -> Any | None:
    """The frame one stabilized record was measured on.

    Uses the record's own timestamp; falls back to the frame-index seek when a
    record carries no timestamp (an older stored analysis), because a frame
    that may be a few off still beats no picture at all.
    """
    ms = record.get("timestamp_ms")
    if isinstance(ms, (int, float)):
        got = frame_at(cv2_mod, cap, float(ms))
        if got is not None:
            return got
    cap.set(cv2_mod.CAP_PROP_POS_FRAMES, record.get("frame_idx") or 0)
    ok, frame = cap.read()
    return frame if ok else None
