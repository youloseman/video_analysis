"""A 100 is every measure graded and in range (Artur, 2026-11-28).

The weighted score averages over what was measured, so a clip whose knee at
the top of the stroke was never read could still say 100: the missing part of
the rubric counted as if it were perfect. More than half of bike clips and
three quarters of bike photos read 90+, and a clean partial was
indistinguishable from a clean complete reading. Now a score with part of its
rubric not graded stops at 95, and every surface that prints it says why. A
measure that does not apply to the position is not in the rubric, so it holds
nothing back.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.services.video_analysis.biomechanics import technique_scorer as ts


@pytest.fixture(autouse=True)
def _golden_corridor_off(monkeypatch):
    """This file pins its own rule on positions that are clean but not golden.
    The golden corridor a 100 asks for (Artur, 2026-12-14) is pinned in
    test_golden_position.py."""
    from app.services.video_analysis.biomechanics import golden_position

    monkeypatch.setattr(golden_position, "GOLDEN_TOP", False)

SPA = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"

# A triathlon position with every graded reading inside its band.
FULL = {
    "near_side": "left", "left_knee_at_bdc": 141.0, "left_knee_at_tdc": 66.0,
    "trunk_angle_avg": 22.5, "elbow_angle_avg": 92.0, "shoulder_angle_avg": 92.0,
    "forearm_tilt_avg": 15.0, "frames_analyzed": 300,
}


def test_the_ceiling_applies_only_when_something_was_not_graded():
    cov = {"missing": []}
    assert ts.apply_coverage_ceiling(100, cov) == 100 and "ceiling" not in cov
    cov = {"missing": ["knee_tdc"]}
    assert ts.apply_coverage_ceiling(100, cov) == ts.PARTIAL_COVERAGE_MAX
    assert cov["ceiling"] == {"max": 95, "because": ["knee_tdc"]}
    # Below the ceiling nothing is held, and nothing is said.
    cov = {"missing": ["knee_tdc"]}
    assert ts.apply_coverage_ceiling(88, cov) == 88 and "ceiling" not in cov


def test_a_complete_clean_bike_clip_still_reads_100():
    out = ts.score_cycling(dict(FULL), {}, "triathlon")
    assert out["coverage"]["missing"] == []
    assert out["overall_score"] == 100 and "ceiling" not in out["coverage"]


def test_a_clean_bike_clip_missing_a_measure_stops_at_95():
    summary = {k: v for k, v in FULL.items() if k != "left_knee_at_tdc"}
    out = ts.score_cycling(summary, {}, "triathlon")
    assert out["coverage"]["missing"] == ["knee_tdc"]
    assert out["overall_score"] == 95 and out["letter_grade"] == "A"
    assert out["coverage"]["ceiling"] == {"max": 95, "because": ["knee_tdc"]}


def test_a_measure_that_does_not_apply_holds_nothing_back():
    """Off aero bars the forearm and the helmet are not in the rubric at all."""
    road = {"near_side": "left", "left_knee_at_bdc": 143.0, "left_knee_at_tdc": 70.0,
            "trunk_angle_avg": 45.0, "elbow_angle_avg": 155.0, "shoulder_angle_avg": 88.0,
            "frames_analyzed": 300}
    out = ts.score_cycling(road, {}, "road_hoods")
    assert "forearm_tilt" not in out["coverage"]["missing"]
    assert "helmet_above_back" not in out["coverage"]["missing"]
    assert "ceiling" not in out["coverage"] or out["coverage"]["missing"]


def test_a_red_row_still_holds_the_grade_at_b_below_the_ceiling():
    summary = {k: v for k, v in FULL.items() if k != "forearm_tilt_avg"}
    summary["left_knee_at_tdc"] = 85.0     # far past 60-72: red
    out = ts.score_cycling(summary, {}, "triathlon")
    assert out["overall_score"] <= ts.GRADE_A_MIN - 1


def test_running_has_a_ceiling_too_and_a_lower_one():
    """A run stops one point under an A (tests/test_run_grade_a.py says why)."""
    import inspect

    src = inspect.getsource(ts.score_running)
    assert "apply_coverage_ceiling(overall, coverage, RUN_PARTIAL_COVERAGE_MAX)" in src


def test_a_partial_photo_stops_at_the_ceiling_too():
    from app.services.video_analysis import photo_analyzer as pa

    sc = {"overall_score": 100, "grade": "Excellent"}
    pa._hold_partial(sc)
    assert sc["overall_score"] == 95 and sc["ceiling"] == {"max": 95}
    assert sc["grade"] == pa._assign_photo_grade(95)
    low = {"overall_score": 82, "grade": "Good"}
    pa._hold_partial(low)
    assert low == {"overall_score": 82, "grade": "Good"}
    withheld = {"overall_score": None, "grade": None}
    pa._hold_partial(withheld)
    assert "ceiling" not in withheld


def test_every_surface_says_why():
    from app.services import report_pdf

    note = report_pdf.ceiling_note({"max": 95, "because": ["knee_tdc"]})
    assert note.startswith("The score stops at 95:") and "not graded on this clip" in note
    spa = SPA.read_text(encoding="utf-8")
    assert "Score stops at <span class=\"mono\">${esc(String(ceil.max))}</span>: ${ceil.max>=90?'a 100':'an A'} is every measure graded and in range" in spa
    assert ", so the score stops at ${sc.ceiling.max}" in spa
