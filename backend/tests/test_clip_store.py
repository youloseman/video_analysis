"""Stored clips shrink to 1080p and still line up frame for frame (clip_store.py)."""
from __future__ import annotations

import shutil

import cv2
import numpy as np
import pytest

from app.services import clip_store as CS


def _frames(path) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()


def _clip(path, w=640, h=360, n=30):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for i in range(n):
        f = np.full((h, w, 3), (i * 8) % 255, np.uint8)
        cv2.putText(f, str(i), (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 6)
        vw.write(f)
    vw.release()


def test_without_ffmpeg_the_clip_is_left_alone(tmp_path, monkeypatch):
    clip = tmp_path / "input.mov"
    clip.write_bytes(b"\0" * 100)
    monkeypatch.setattr(CS, "MIN_BYTES", 0)
    monkeypatch.setattr(CS.shutil, "which", lambda _: None)
    assert CS.compress_clip(clip) is None and clip.exists()


def test_a_small_clip_is_not_touched(tmp_path):
    clip = tmp_path / "input.mp4"
    _clip(clip)
    assert CS.compress_clip(clip) is None and clip.exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_clip_is_replaced_with_every_frame_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(CS, "MIN_BYTES", 0)
    clip = tmp_path / "input.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for i in range(30):
        f = np.full((360, 640, 3), (i * 8) % 255, np.uint8)
        cv2.putText(f, str(i), (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 6)
        vw.write(f)
    vw.release()
    out = CS.compress_clip(clip)
    assert out == tmp_path / "input.mp4" and out.exists() and not clip.exists()
    assert _frames(out) == 30
    assert not list(tmp_path.glob("*.compressing.mp4"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_shorter_copy_keeps_the_original(tmp_path, monkeypatch):
    monkeypatch.setattr(CS, "MIN_BYTES", 0)
    clip = tmp_path / "input.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for _ in range(10):
        vw.write(np.zeros((360, 640, 3), np.uint8))
    vw.release()
    monkeypatch.setattr(CS, "_duration_s", lambda path: 10.0 if path == clip else 7.2)
    assert CS.compress_clip(clip) is None
    assert clip.exists() and not list(tmp_path.glob("*.compressing.mp4"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_duration_that_cannot_be_read_keeps_the_original(tmp_path, monkeypatch):
    """This call replaces the stored clip, so an unverifiable copy is dropped."""
    monkeypatch.setattr(CS, "MIN_BYTES", 0)
    clip = tmp_path / "input.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for _ in range(10):
        vw.write(np.zeros((360, 640, 3), np.uint8))
    vw.release()
    monkeypatch.setattr(CS, "_duration_s", lambda path: None)
    assert CS.compress_clip(clip) is None
    assert clip.exists() and not list(tmp_path.glob("*.compressing.mp4"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_a_clip_is_not_kept_over_a_container_frame_count(tmp_path, monkeypatch):
    """The guard that left every 4K iPhone clip at full size, pinned.

    A variable-rate iPhone container claims more frames than actually decode
    (IMG_4088: 594 claimed, 570 decoded), so comparing counts kept the original
    -- 58.8 MB on the volume where 2.4 MB would do. The check is on DURATION
    now, and a re-encode's sub-frame drift must pass it.
    """
    monkeypatch.setattr(CS, "MIN_BYTES", 0)
    clip = tmp_path / "input.avi"
    vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for i in range(30):
        vw.write(np.full((360, 640, 3), (i * 8) % 255, np.uint8))
    vw.release()
    # The real pair measured on IMG_4088: a re-encode drifts by a fraction of a
    # frame, which is what the tolerance is for.
    monkeypatch.setattr(CS, "_duration_s",
                        lambda path: 9.501667 if path == clip else 9.492817)
    out = CS.compress_clip(clip)
    assert out == tmp_path / "input.mp4" and out.exists() and not clip.exists()
