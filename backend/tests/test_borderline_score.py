"""A Borderline row holds a bike clip under 100: at 95 with one, 92 with more.

Artur's crank test (2026-12-10): 160 mm cranks read 100/A three times with the
knee at the bottom 0.9-1.9 deg under 138-145, the table saying "Borderline"
beside the 100; 96-99 elsewhere for the same. "Давай за это наказывать." Red
still holds the grade at B (test_grade_a_no_red); a flatter aero back still
costs nothing (Artur 2026-10-11).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.services.report_pdf import _score_notes
from app.services.video_analysis.biomechanics.technique_scorer import (
    BORDERLINE_MORE_MAX,
    BORDERLINE_ONE_MAX,
    score_cycling,
)


@pytest.fixture(autouse=True)
def _golden_corridor_off(monkeypatch):
    """This file pins its own rule on positions that are clean but not golden.
    The golden corridor a 100 asks for (Artur, 2026-12-14) is pinned in
    test_golden_position.py."""
    from app.services.video_analysis.biomechanics import golden_position

    monkeypatch.setattr(golden_position, "GOLDEN_TOP", False)

# IMG_7138 (172.5 mm cranks, saddle at Artur's comfortable 13 cm): 100/A, every
# graded row inside its band.
CLEAN = {
    "frames_analyzed": 534, "camera_side": "right", "near_side": "right",
    "knee_at_bdc": 138.78, "knee_at_tdc": 65.42, "hip_at_tdc": 52.41, "hip_at_bdc": 88.77,
    "ankle_at_bdc": 113.1, "trunk_angle_avg": 23.65, "elbow_angle_avg": 92.5,
    "shoulder_angle_avg": 85.23, "forearm_tilt_avg": 16.4, "hip_angle_avg": 70.21,
    "pelvic_ratio": 2.97, "pose_detector": "mediapipe_tasks+rtmpose_m", "helmet_above_back": 18.8,
}


def _score(**kw):
    return score_cycling(dict(CLEAN, **kw), {}, "triathlon")


def test_every_row_in_range_is_100():
    out = _score()
    assert out["overall_score"] == 100 and "borderline" not in out["coverage"]


def test_one_borderline_row_stops_at_95():
    # IMG_7151, 160 mm cranks at 13 cm: knee at the bottom 136.1, read 100 before.
    out = _score(knee_at_bdc=136.1)
    assert out["overall_score"] == BORDERLINE_ONE_MAX == 95
    assert out["letter_grade"] == "A"
    assert out["coverage"]["borderline"] == {"max": 95, "because": ["knee_bdc"]}


def test_two_borderline_rows_stop_at_92():
    out = _score(knee_at_bdc=136.5, forearm_tilt_avg=36.0)
    assert out["overall_score"] == BORDERLINE_MORE_MAX == 92
    assert sorted(out["coverage"]["borderline"]["because"]) == ["forearm_tilt", "knee_bdc"]


def test_a_lower_average_is_not_raised_to_the_ceiling():
    # 2.9 deg under: the slope already took it under 95, the ceiling only caps.
    out = _score(knee_at_bdc=135.1)
    assert out["overall_score"] <= 95 and out["letter_grade"] == "A"


def test_red_is_still_b_and_not_also_borderline():
    out = _score(knee_at_bdc=133.7)  # IMG_7149: 89/B "raise the saddle"
    assert out["overall_score"] == 89 and out["coverage"]["capped_by"] == ["knee_bdc"]
    assert "borderline" not in out["coverage"]


def test_a_flatter_aero_back_still_costs_nothing():
    out = _score(trunk_angle_avg=18.0)
    assert out["overall_score"] == 100 and "borderline" not in out["coverage"]


def test_aero_rows_that_are_amber_however_far_count():
    # Closed shoulder on aero bars: the athlete's choice, never red -- but not in range.
    assert _score(shoulder_angle_avg=70.0)["coverage"]["borderline"]["because"] == ["shoulder_angle"]
    # Helmet just above where 28 of 31 pros sat (further up, its own penalty
    # already takes the score under the ceiling).
    assert _score(helmet_above_back=23.5)["coverage"]["borderline"]["because"] == ["helmet_above_back"]


def test_hip_counts_on_its_closed_side_only():
    assert _score(hip_at_tdc=43.5)["coverage"]["borderline"]["because"] == ["hip_tdc"]
    assert "borderline" not in _score(hip_at_tdc=64.0)["coverage"]


def test_the_report_says_why():
    out = _score(knee_at_bdc=136.1)
    res = {"sport_type": "bike", "cycling_position": "triathlon",
           "score_breakdown": out["component_scores"], "score_coverage": out["coverage"]}
    note = next(n for n in _score_notes(res, out["overall_score"]) if n.startswith("The score stops at 95"))
    assert note.startswith("The score stops at 95: Knee at bottom is just outside its range, "
                           "and a 100 is every measure in range.")
    # ...and why that row still scores 100 in the column above (Artur, 2026-12-24)
    assert "inside the instrument's own spread" in note
    spa = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "cov.borderline" in spa and "a 100 is every measure in range" in spa


def test_a_held_clip_is_not_told_nothing_to_change():
    # IMG_7151 end to end: 95, plan empty, and the last step read "Nothing to
    # change on the bike now" under "the score stops at 95".
    from app.services.video_analysis.concern_hints import video_next_steps

    s = dict(CLEAN, knee_at_bdc=136.1, saddle_estimate={"to_band_mm": 6.3, "direction": "none"})
    out = _score(knee_at_bdc=136.1)
    steps = video_next_steps("bike", "triathlon", s, [], fit_plan={"diagnostics": []},
                             component_scores=out["component_scores"],
                             borderline=out["coverage"]["borderline"]["because"])
    last = steps[-1]
    assert last["title"] == "Just outside its range: film once more"
    assert last["text"].startswith("The knee at the bottom of the stroke reads just outside its range")
    assert "raise the saddle about 5 mm" in last["text"]
    assert not any("Nothing to change" in x["text"] for x in steps)


def test_another_row_names_itself_without_a_number():
    from app.services.video_analysis.concern_hints import video_next_steps

    steps = video_next_steps("bike", "triathlon", dict(CLEAN, forearm_tilt_avg=36.0), [],
                             fit_plan={"diagnostics": []}, component_scores={"forearm_tilt": 100.0},
                             borderline=["forearm_tilt"])
    assert steps[-1]["text"].startswith("The forearm tilt reads just outside its range")
    assert steps[-1]["text"].endswith("that is the first thing to change.")


def test_the_app_keeps_the_decimal_that_makes_a_row_borderline():
    """The same three contradicting numbers the PDF printed (Artur's report,
    2026-12-24): "Trunk angle 25°, band 20-25°, Borderline". tile() keeps the
    decimal when rounding would put a non-optimal reading back inside its
    band; a reading in range, and anything not in degrees, stays as it was."""
    spa = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    fn = spa[spa.index("function tile(lbl,val,unit"):][:1200]
    assert "m.zone!=='optimal' && r>=range.lo && r<=range.hi) m.val=num(range.value,1)" in fn
    assert "u==='°'" in fn and "Math.round(range.value)" in fn
