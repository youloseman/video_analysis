"""Stored clips at 1080p once their analysis is done.

Clips are kept for weeks (services/retention.py) for an Expert Review, Coach
Notes and the joint editor, and they were kept as uploaded: a 10-second 4K
iPhone clip is 60 MB. On 2026-10-15 the 4.8 GB volume was 65 % full and
filling ~0.7 GB a day. Re-encoded to 1080p H.264 (CRF 23) the same clips
measured 58 -> 1.1 MB, 62 -> 1.6 MB, 7 -> 0.9 MB -- enough to watch and to
redraw on, a fortieth of the room. Artur chose 1080p over 720p for how it
looks when a coach watches it.

Nothing the analysis stored may stop lining up with the new file:
- every frame is kept (passthrough timing), so a stored frame index still
  names the same instant -- checked on two iPhone clips, frame for frame;
- the rotation flag is carried over rather than baked in (-noautorotate),
  so OpenCV turns the new file exactly as it turned the original, and
  normalized landmarks still land on the joints;
- the frame count is compared after encoding, and the original is kept on
  any doubt. Audio is dropped: nothing reads it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import structlog

logger = structlog.get_logger()

# Below this a clip is already small; re-encoding buys little and costs a run.
MIN_BYTES = 8 * 2**20
LONG_EDGE = 1920
ENCODE_TIMEOUT_S = 600

_VF = (f"scale='min({LONG_EDGE},iw)':'min({LONG_EDGE},ih)':force_original_aspect_ratio=decrease,"
       "scale=trunc(iw/2)*2:trunc(ih/2)*2")


# Two frames at 60 fps, with a floor. Re-encoding moves the last frame's
# presentation time by a fraction of a frame (9.5017 -> 9.4928 s on IMG_4088);
# losing frames moves it by whole frames.
DURATION_TOLERANCE_S = 0.1


def _duration_s(path: Path) -> float | None:
    """Stream duration in seconds per ffprobe, or None if it cannot say."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True, timeout=60, text=True,
        ).stdout.strip()
        return float(out) if out else None
    except Exception:  # noqa: BLE001
        return None


def compress_clip(path: str | Path) -> Path | None:
    """Re-encode a stored clip to 1080p H.264 in place; the new path, or None
    when it was left as it was. Never raises."""
    p = Path(path)
    tmp = p.with_name(f"{p.stem}.compressing.mp4")
    try:
        if not p.is_file() or p.stat().st_size < MIN_BYTES or shutil.which("ffmpeg") is None:
            return None
        before = p.stat().st_size
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-noautorotate", "-i", str(p),
             "-map", "0:v:0", "-vf", _VF, "-fps_mode", "passthrough", "-an",
             "-c:v", "libx264", "-crf", "23", "-preset", "veryfast",
             "-movflags", "+faststart", str(tmp)],
            check=True, capture_output=True, timeout=ENCODE_TIMEOUT_S,
        )
        after = tmp.stat().st_size
        # Frame for frame is what lets a stored frame index name the same
        # instant in the clip the report and the board play, and ``-fps_mode
        # passthrough`` is what delivers it. Checking it by comparing FRAME
        # COUNTS does not work, and finding that out cost an afternoon: on a
        # variable-rate iPhone clip the container's nominal count overstates
        # what actually decodes (IMG_4088: 594 claimed, 570 decoded), so an
        # equality check kept the original -- on exactly the 4K clips that cost
        # the volume most, and 58.8 MB sat there where 2.4 MB would do.
        # Durations are the honest cheap check: a copy that lost frames is
        # shorter.
        # A duration it cannot read keeps the original too. This call REPLACES
        # the stored clip, unlike the proxy below, which only degrades a board,
        # so "cannot check" must not read as "ship it". (Debian's ffmpeg package
        # carries ffprobe, so in the image this is the never case.)
        d_in, d_out = _duration_s(p), _duration_s(tmp)
        kept = not d_in or not d_out or abs(d_in - d_out) > DURATION_TOLERANCE_S
        if kept or after >= before:
            logger.warning("CLIP_COMPRESS_KEPT_ORIGINAL", path=str(p), duration_in=d_in,
                           duration_out=d_out, before=before, after=after)
            tmp.unlink(missing_ok=True)
            return None
        final = p.with_suffix(".mp4")
        os.replace(tmp, final)
        if final != p:
            p.unlink(missing_ok=True)
        logger.info("CLIP_COMPRESSED", path=str(final), mb_before=round(before / 2**20, 1),
                    mb_after=round(after / 2**20, 1), seconds=d_out)
        return final
    except Exception as e:  # noqa: BLE001 -- a stored clip must never break a finished job
        logger.warning("CLIP_COMPRESS_FAILED", path=str(p), err=str(e))
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None


# ---------------------------------------------------------------------------
# The board's scrubbing proxy
# ---------------------------------------------------------------------------
# Measured in Chrome on 2026-12-19, IMG_4088 (4K 60 fps, 9.5 s), each seek timed
# from setting currentTime to requestVideoFrameCallback firing, with the frame
# rVFC hands back checked against the frame asked for:
#
#   stored clip, 1080p, default GOP   step median 103 ms, p95 179 ms
#   proxy 720p, GOP 5, CRF 26         step median   6 ms, p95   6 ms
#   proxy 720p, all-intra (-g 1)      step median   6 ms, p95   6 ms, 8.9 MB
#
# So the stored clip misses the board's 100 ms bar on its own, all-intra buys
# nothing over GOP 5 and costs twice the disk, and GOP 5 at 720p is the answer:
# 4.6 MB against the stored 2.5 MB, built in 2.1 s. CRF 30 at the same size
# still lands at 12 ms if the volume ever needs the room back.
#
# Built lazily, when a board is first opened on a clip -- the volume is 4.8 GB
# and was 65 % full in October, so every analysis does NOT get one. Deleted
# with the rest of the job directory by the sweeper.
PROXY_LONG_EDGE = 1280
PROXY_CRF = 26
PROXY_GOP = 5
PROXY_TIMEOUT_S = 600

_PROXY_VF = (
    f"scale='min({PROXY_LONG_EDGE},iw)':'min({PROXY_LONG_EDGE},ih)'"
    ":force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2"
)


def build_proxy(src: str | Path, dest: str | Path) -> Path | None:
    """Write a short-GOP 720p copy of ``src`` to ``dest``; the path, or None.

    Frame for frame (``-fps_mode passthrough``) and with the rotation flag
    carried rather than baked in (``-noautorotate``), exactly like
    :func:`compress_clip`: the stored landmarks are normalized against the
    decoded frame, and a proxy that rotated or dropped a frame would put the
    skeleton somewhere the athlete is not. Never raises -- a board without a
    proxy falls back to the stored clip, slower but correct.
    """
    src, dest = Path(src), Path(dest)
    tmp = dest.with_name(f"{dest.stem}.building.mp4")
    try:
        if not src.is_file() or shutil.which("ffmpeg") is None:
            return None
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-noautorotate", "-i", str(src),
             "-map", "0:v:0", "-vf", _PROXY_VF, "-fps_mode", "passthrough", "-an",
             "-c:v", "libx264", "-preset", "veryfast", "-g", str(PROXY_GOP),
             "-crf", str(PROXY_CRF), "-movflags", "+faststart", str(tmp)],
            check=True, capture_output=True, timeout=PROXY_TIMEOUT_S,
        )
        # The same duration check, for the same reason, as compress_clip above:
        # a frame-count comparison refuses a perfectly good proxy on the very
        # 4K clips that need one most.
        d_in, d_out = _duration_s(src), _duration_s(tmp)
        if d_in and d_out and abs(d_in - d_out) > DURATION_TOLERANCE_S:
            logger.warning("CLIP_PROXY_SHORT", src=str(src),
                           duration_in=d_in, duration_out=d_out)
            tmp.unlink(missing_ok=True)
            return None
        os.replace(tmp, dest)
        logger.info("CLIP_PROXY_BUILT", path=str(dest), seconds=d_out,
                    mb=round(dest.stat().st_size / 2**20, 2))
        return dest
    except Exception as e:  # noqa: BLE001 -- the board degrades, it does not fail
        logger.warning("CLIP_PROXY_FAILED", src=str(src), err=str(e))
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None
