"""The frame a measurement belongs to, on a container that lies about seeking.

Artur's own clip (IMG_4088, iPhone HEVC 1584x2816 at 60 fps, 2026-12-24):
``cap.set(CAP_PROP_POS_FRAMES, 216)`` decodes the frame sequential decoding
calls 223 and ``CAP_PROP_POS_FRAMES`` still reports 216. The report's lead
picture was drawn with a skeleton seven frames behind its own photograph -- at
the bottom of the pedal stroke, a foot drawn beside the shoe instead of on it.

These fakes reproduce exactly that: honest presentation timestamps, a frame
index that lies, and a seek that lands a whole GOP late.
"""

from __future__ import annotations

import pytest

from app.services.video_analysis.frame_read import frame_at, frame_for


class FakeCv2:
    CAP_PROP_POS_MSEC = 0
    CAP_PROP_POS_FRAMES = 1


class FakeCap:
    """A capture whose seek lands ``late`` frames past where it was asked.

    Reading is sequential and honest, as a real decoder is; only the seek and
    the frame-index property lie, which is the shape of the real failure.
    """

    def __init__(self, n: int = 570, fps: float = 60.0, late: int = 7):
        self.n, self.step, self.late = n, 1000.0 / fps, late
        self.pos = 0
        self.reads = 0

    def set(self, prop: int, value: float) -> bool:
        want = int(round(value / self.step)) if prop == FakeCv2.CAP_PROP_POS_MSEC else int(value)
        # A real container always has a keyframe at the start, so a seek to the
        # beginning is the one that cannot miss; everywhere else it lands late.
        self.pos = 0 if want <= 0 else min(self.n - 1, want + self.late)
        return True

    def read(self):
        if self.pos >= self.n:
            return False, None
        frame, self.pos = f"frame{self.pos}", self.pos + 1
        self.reads += 1
        return True, frame

    def get(self, prop: int) -> float:
        # The honest clock is the one just read; the index property is not.
        return (self.pos - 1) * self.step if prop == FakeCv2.CAP_PROP_POS_MSEC else float(self.pos)


@pytest.mark.parametrize("target", [0, 1, 60, 216, 223, 300, 569])
def test_the_frame_returned_is_the_frame_asked_for(target):
    cap = FakeCap()
    got = frame_at(FakeCv2, cap, target * cap.step)
    assert got == f"frame{target}"


def test_a_seek_that_lands_a_long_way_late_is_walked_back():
    """A container with a very long GOP: one retry further back, still exact."""
    cap = FakeCap(late=40)
    assert frame_at(FakeCv2, cap, 300 * cap.step) == "frame300"


def test_the_cost_is_a_handful_of_decodes_not_the_whole_clip():
    cap = FakeCap()
    frame_at(FakeCv2, cap, 540 * cap.step)
    assert cap.reads <= 30, f"{cap.reads} decodes for one frame"


def test_a_record_without_a_timestamp_still_gets_a_picture():
    """An analysis stored before timestamps were kept: the index seek is all
    there is, and a frame that may be a few off beats no picture at all."""
    cap = FakeCap()
    assert frame_for(FakeCv2, cap, {"frame_idx": 100}) == "frame107"   # the lie, visible
    cap2 = FakeCap()
    assert frame_for(FakeCv2, cap2, {"frame_idx": 100, "timestamp_ms": 100 * cap2.step}) == "frame100"


def test_the_end_of_the_clip_does_not_come_back_empty():
    cap = FakeCap(n=10)
    assert frame_at(FakeCv2, cap, 9 * cap.step) == "frame9"
    assert frame_at(FakeCv2, cap, 100 * cap.step) is not None
