"""A closed hip at the top of the stroke costs points; an open one never does
(SCORE_HEADROOM_PLAN A1, Artur 2026-12-01).

The hip had a band, a source and a medical floor and sat in the report's table,
but the score ignored it: a rider closed past the band could read 100. Only the
closed side is graded, so an open or in-band hip leaves every score exactly as
it was, and a hip past the warning margin is red and holds the A like any other
red row. Behind ``GRADE_CLOSED_HIP`` until production's history has been
rescored (scripts/hip_tdc_stats.py).
"""
from __future__ import annotations

import pytest

from app.services.video_analysis.biomechanics import technique_scorer as ts


@pytest.fixture(autouse=True)
def _golden_corridor_off(monkeypatch):
    """This file pins its own rule on positions that are clean but not golden.
    The golden corridor a 100 asks for (Artur, 2026-12-14) is pinned in
    test_golden_position.py."""
    from app.services.video_analysis.biomechanics import golden_position

    monkeypatch.setattr(golden_position, "GOLDEN_TOP", False)

# A triathlon position with every graded reading inside its band (hip 45-62).
FULL = {
    "near_side": "left", "left_knee_at_bdc": 141.0, "left_knee_at_tdc": 66.0,
    "trunk_angle_avg": 22.5, "elbow_angle_avg": 92.0, "shoulder_angle_avg": 92.0,
    "forearm_tilt_avg": 15.0, "frames_analyzed": 300,
}


@pytest.fixture
def hip_on(monkeypatch):
    monkeypatch.setattr(ts, "GRADE_CLOSED_HIP", True)


def score(hip, position="triathlon", **extra):
    return ts.score_cycling(dict(FULL, hip_at_tdc=hip, **extra), {}, position)


def test_it_is_on():
    assert ts.GRADE_CLOSED_HIP is True


def test_switched_off_the_hip_never_touches_the_score(monkeypatch):
    monkeypatch.setattr(ts, "GRADE_CLOSED_HIP", False)
    out = score(30.0)
    assert "hip_tdc" not in out["component_scores"] and out["overall_score"] == 100


@pytest.mark.parametrize("hip", [45.0, 53.0, 62.0, 80.0, 43.5])
def test_an_open_in_band_or_just_short_hip_is_not_in_the_rubric(hip_on, hip):
    """Open is comfort, in band is fine, and within the 2 deg tolerance of the
    floor is the instrument's own spread: none of them adds a component, so
    no score moves -- not even a B rider's, by a 100 averaged in."""
    out = score(hip)
    assert "hip_tdc" not in out["component_scores"]
    base = ts.score_cycling(dict(FULL), {}, "triathlon")
    assert out["coverage"]["measures_total"] == base["coverage"]["measures_total"]
    # Just short of the floor is no component, but it is a Borderline row,
    # and a 100 is every row in range (test_borderline_score, 2026-12-10).
    assert out["overall_score"] == (95 if hip < 45 else 100)
    b_rider = dict(FULL, left_knee_at_bdc=150.0)
    with_hip = ts.score_cycling(dict(b_rider, hip_at_tdc=hip), {}, "triathlon")
    without = ts.score_cycling(b_rider, {}, "triathlon")
    assert with_hip["overall_score"] == without["overall_score"]


def test_a_closed_hip_inside_the_warning_margin_costs_points_but_keeps_the_a(hip_on):
    out = score(42.5)          # 2.5 under 45: past the tolerance, inside the 3 deg margin
    assert 90 <= out["overall_score"] < 100 and out["letter_grade"] == "A"
    assert out["component_scores"]["hip_tdc"] < 100
    assert "capped_by" not in out["coverage"]


def test_a_hip_closed_past_the_margin_is_red_and_holds_the_grade_at_b(hip_on):
    out = score(38.0)
    assert out["overall_score"] == ts.GRADE_A_MIN - 1 and out["letter_grade"] == "B"
    assert out["coverage"]["capped_by"] == ["hip_tdc"]


def test_the_band_is_the_positions_own(hip_on):
    """40 deg is closed on a triathlon bike (45-62) and in band on a TT bike (42-60)
    within tolerance; on the hoods (55-70) 50 is closed."""
    assert "hip_tdc" in score(40.0)["component_scores"]
    assert "hip_tdc" not in score(40.0, "tt_aero")["component_scores"]
    road = {"near_side": "left", "left_knee_at_bdc": 140.0, "left_knee_at_tdc": 70.0,
            "trunk_angle_avg": 40.0, "elbow_angle_avg": 155.0, "shoulder_angle_avg": 80.0,
            "frames_analyzed": 300, "hip_at_tdc": 50.0}
    assert "hip_tdc" in ts.score_cycling(road, {}, "road_hoods")["component_scores"]


def test_an_unmeasured_hip_holds_nothing_back(hip_on):
    out = ts.score_cycling(dict(FULL), {}, "triathlon")
    assert out["overall_score"] == 100 and "hip_tdc" not in out["coverage"]["missing"]


@pytest.mark.parametrize("hip", [42.0, 38.0, 30.0])
def test_a_closed_hip_never_raises_a_score(hip_on, hip):
    """On a clip already worse than the hip's own component, averaging it in
    lifted the mean (FB-02 75 -> 76): the score with it is never above the
    score without it."""
    bad = dict(FULL, left_knee_at_bdc=158.0, trunk_angle_avg=31.0)
    without = ts.score_cycling(dict(bad), {}, "triathlon")["overall_score"]
    with_hip = ts.score_cycling(dict(bad, hip_at_tdc=hip), {}, "triathlon")["overall_score"]
    assert with_hip <= without
