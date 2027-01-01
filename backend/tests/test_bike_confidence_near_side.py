"""A bike clip is judged on the side it was filmed from.

The far side of a bike clip is never measured (cycling_analyzer emits NaN) and
the torso hides the far arm, yet both were counted as tracking failures: not
one of 36 local bike clips could read "high", and every rider was told to film
again because of joints no side view can see (Artur's export, 2026-12-17).
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services.export import ai_export
from app.services.video_analysis import llm_recommendations as llm
from app.services.video_analysis.biomechanics import kona_field
from app.services.video_analysis.biomechanics.confidence_scorer import compute_analysis_confidence

JOINTS = ("knee", "hip", "ankle", "shoulder", "elbow", "forearm_tilt")


def _stats(near: str, **lost: float) -> dict:
    far = "right" if near == "left" else "left"
    out = {f"{near}_{j}": {"nan_pct": lost.get(j, 5.0)} for j in JOINTS}
    out |= {f"{far}_{j}": {"nan_pct": 100.0} for j in JOINTS}
    return out | {"trunk_angle": {"nan_pct": 0.0}}


def _confidence(stats: dict, near: str | None) -> dict:
    return compute_analysis_confidence(
        angle_statistics=stats, frames_processed=300, butterworth_meta=None, analysis_warnings=[],
        landmark_quality={"overall_pct": 100.0, "confidence": "high"}, near_side=near)


@pytest.mark.parametrize("near", ["left", "right"])
def test_the_unmeasured_side_is_not_a_gap(near):
    out = _confidence(_stats(near), near)
    assert out["level"] == "high"
    assert out["factors"]["angles_with_high_nan"] == []


def test_a_near_joint_that_was_lost_still_counts_and_is_the_only_one_named():
    """Artur's clip: elbow and forearm on the camera side read on 0 of 296."""
    out = _confidence(_stats("left", elbow=100.0, forearm_tilt=100.0), "left")
    assert out["level"] == "medium"
    assert out["factors"]["angles_with_high_nan"] == ["left_elbow", "left_forearm_tilt"]
    assert "right_" not in out["explanation"] and "More than half" not in out["explanation"]


def test_without_a_side_nothing_is_left_out():
    assert _confidence(_stats("left"), None)["level"] == "medium"


# --- the arms are read on the camera side ---------------------------------

def _frames(hidden: set[int]) -> list[dict]:
    lms = [SimpleNamespace(visibility=0.0 if i in hidden else 0.9) for i in range(33)]
    return [{"world_landmarks": lms}] * 10


def _quality(hidden: set[int], sport: str = "bike", side: str = "left") -> dict:
    runner = pytest.importorskip("app.services.video_analysis.runner")
    return runner._compute_landmark_quality(_frames(hidden), sport, camera_side=side)


def test_a_far_arm_behind_the_torso_costs_nothing():
    lq = _quality({14, 16})
    assert lq["regions"]["upper_body"] == 100.0 and lq["confidence"] == "high"


def test_a_near_arm_out_of_sight_still_does():
    lq = _quality({13, 15})
    assert lq["regions"]["upper_body"] == 0.0 and lq["confidence"] == "medium"


def test_running_keeps_both_arms():
    assert _quality({14, 16}, sport="run")["regions"]["upper_body"] == 0.0


# --- what the export says --------------------------------------------------

def _bike(**summary) -> dict:
    return {"sport_type": "bike", "cycling_position": "triathlon", "technique_score": 89, "letter_grade": "B",
            "camera_side": "left", "angle_statistics": {},
            "sport_specific_metrics": {"knee_at_bdc": 149.6, "trunk_angle_avg": 22.8, "helmet_above_back": 6.3, **summary}}


def test_the_helmet_line_is_one_sentence_after_another():
    line = llm._helmet_prompt_line({"helmet_above_back": 6.3})
    assert "is worn rises" not in line
    assert "how far the top of the outline rises above a level line through the top of the back; NOT degrees." in line


def test_the_ankle_at_the_bottom_is_context_not_a_finding():
    below = llm._ankle_bdc_line({"ankle_at_bdc": 112.4})
    assert "112°" in below and "not pointing down" in below and "no finding" in below
    above = llm._ankle_bdc_line({"ankle_at_bdc": 128.0})
    assert "toe points down" in above and "too high" in above
    assert all("no cue for the foot" in x for x in (below, above))
    assert llm._ankle_bdc_line({}) is None
    assert below in ai_export.build_markdown(_bike(ankle_at_bdc=112.4))


def test_the_export_names_the_detector_that_ran():
    both = _bike(pose_detector="mediapipe_tasks+rtmpose_m")
    assert "BlazePose + RTMPose body joints, 2D" in ai_export.build_markdown(both)
    assert "RTMPose" in ai_export.build_json(both)["conventions"]["measurement"]
    assert "RTMPose" not in ai_export.build_markdown(_bike(pose_detector="mediapipe_tasks"))


def test_the_export_says_what_the_trunk_is_read_against():
    assert "off level moves trunk and forearm" in ai_export.build_markdown(_bike())
    levelled = {**_bike(), "level": {"ref": "axles", "front_up_deg": 1.8}}
    text = ai_export.build_markdown(levelled)
    assert "line through the wheel axles" in text and "off level moves" not in text
    run = {"sport_type": "run", "angle_statistics": {}, "sport_specific_metrics": {}}
    assert "off level" not in ai_export.build_markdown(run)
    assert "level" not in ai_export.build_json(run)["conventions"]


def test_the_helmet_field_says_it_is_one_rider_short():
    assert "helmet above back 19% (middle half 14-22%, n=75)" in kona_field.pro_field_prompt_block("triathlon")
    assert ai_export.build_json(_bike())["kona_pro_field"]["n_by_metric"] == {
        "trunk_angle_avg": 79, "shoulder_angle_avg": 79, "elbow_angle_avg": 79,
        "forearm_tilt_avg": 79, "helmet_above_back": 75}
