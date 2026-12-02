"""A run photo reads the trunk on the body's axis, not on the near shoulder.

Artur, 2026-12-02, on a runner the report called "leaning back": "maybe it is
just the rotation of the shoulder". It was: with the near arm swung back the
near shoulder sits behind the axis. Two upright runners read -4 and -5 from the
near shoulder and +12, +13 from the far one. On the 81 run photos we hold the
readings behind -2 went from 23 to 1 and the spread from 5.7 to 3.5 deg.
"""
from __future__ import annotations

import math
from types import SimpleNamespace as P

import pytest

from app.services.video_analysis.photo_analyzer import _run_trunk_lean


def _pose(near_sh_x: float, far_sh_x: float, *, far_vis: float = 0.9, ear_x: float = 0.52):
    """Camera on the right, running right (+x). Hips level at x=0.50."""
    pts = [P(x=0.5, y=0.5, visibility=0.9) for _ in range(33)]
    pts[8] = P(x=ear_x, y=0.22, visibility=0.9)            # near (right) ear
    pts[12] = P(x=near_sh_x, y=0.30, visibility=0.9)       # near shoulder
    pts[11] = P(x=far_sh_x, y=0.30, visibility=far_vis)    # far shoulder
    pts[24] = P(x=0.50, y=0.50, visibility=0.9)
    pts[23] = P(x=0.50, y=0.50, visibility=far_vis)
    return pts


def _deg(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy))


def test_an_arm_swung_back_is_not_a_lean_back():
    # shoulders turned: the near one 2 cm behind the hips, the far one 6 cm ahead
    lean, line = _run_trunk_lean(_pose(0.48, 0.56), "right", 24, 1.0)
    assert line == "mid"
    assert lean == pytest.approx(_deg(0.02, 0.20), abs=0.01) and lean > 0
    # the near shoulder alone said the runner leans back
    assert _deg(0.48 - 0.50, 0.20) < -5


def test_the_turn_of_the_shoulders_cancels_either_way():
    back, _ = _run_trunk_lean(_pose(0.48, 0.56), "right", 24, 1.0)
    forth, _ = _run_trunk_lean(_pose(0.56, 0.48), "right", 24, 1.0)
    assert back == pytest.approx(forth, abs=0.01)


def test_running_the_other_way_keeps_forward_positive():
    lean, _ = _run_trunk_lean(_pose(0.48, 0.56), "right", 24, -1.0)
    assert lean == pytest.approx(-_deg(0.02, 0.20), abs=0.01)


def test_a_hidden_far_side_reads_the_ear_over_the_hip():
    lean, line = _run_trunk_lean(_pose(0.48, 0.56, far_vis=0.2), "right", 24, 1.0)
    assert line == "ear"
    assert lean == pytest.approx(_deg(0.52 - 0.50, 0.50 - 0.22), abs=0.01)


def test_a_shoulder_placed_by_hand_is_the_line_that_is_read():
    pts = _pose(0.48, 0.56)
    lean, line = _run_trunk_lean(pts, "right", 24, 1.0, [{"landmark": 12, "dx": 0.0, "dy": 0.0}])
    assert line == "near" and lean == pytest.approx(_deg(-0.02, 0.20), abs=0.01)
    # a foot moved by hand does not change which trunk line is read
    assert _run_trunk_lean(pts, "right", 24, 1.0, [{"landmark": 32}])[1] == "mid"


def test_no_direction_no_number():
    lean, line = _run_trunk_lean(_pose(0.48, 0.56), "right", 24, 0.0)
    assert math.isnan(lean) and line == "near"
