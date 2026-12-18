"""No knee at the bottom of the stroke, no bike score -- and the torso and arms stay.

2026-12-17: one ride (saddle 4 cm up) read 46/D, and 89/B after a colour change
alone, because the knee dropped out as unsteady and the mean went up without it.
On production 15 of 231 clips carried a score like that.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.services.result_gating import gate_free_result, gate_preview_result
from app.services.video_analysis.biomechanics import legs_unread as lu
from app.services.video_analysis.biomechanics.action_plan_builder import action_plan_to_json, build_action_plan
from app.services.video_analysis.biomechanics.cycling_positions import knee_bdc_steadiness
from app.services.video_analysis.biomechanics.sport_configs import reference_bands

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")

# One ride, saddle +4 cm: the strokes as two encodes of the same clip read them.
RIDE_A = [163.8, 170.5, 172.1, 166.9, 166.1, 163.7, 167.5, 168.2, 162.3]   # spread 4.6
RIDE_B = [165.8, 170.1, 171.6, 166.1, 165.1, 163.8, 166.5, 167.7, 161.7]   # spread 2.4
SWAPPED = [141.5, 121.2, 139.3, 132.1, 124.8, 139.1, 119.9, 135.9]          # IMG_5577


def test_a_loose_spread_with_no_stray_stroke_is_a_reading():
    a, b = knee_bdc_steadiness(RIDE_A), knee_bdc_steadiness(RIDE_B)
    assert a["spread_deg"] > 4 and a["off_share"] == 0
    assert a["unsteady"] is False and b["unsteady"] is False
    assert knee_bdc_steadiness(SWAPPED)["unsteady"] is True


def test_the_unsteady_clips_seen_on_production_stay_unsteady():
    """Every one had a stroke past 8 deg; the mildest, 1 of 11 and spread 4.4."""
    mild = [121.9, 128.0, 129.2, 129.3, 132.0, 132.2, 135.2, 135.4, 136.0, 138.6, 138.0]
    got = knee_bdc_steadiness(mild)
    assert got["off_share"] > 0 and got["spread_deg"] > 4 and got["unsteady"] is True


def _summary(**over):
    s = {
        "frames_analyzed": 300, "near_side": "left", "camera_side": "left",
        "knee_at_bdc": 128.0, "left_knee_at_bdc": 128.0, "knee_at_tdc": 50.0, "left_knee_at_tdc": 50.0,
        "hip_at_tdc": 38.0, "trunk_angle_avg": 33.0, "elbow_angle_avg": 90.0,
        "shoulder_angle_avg": 88.0, "forearm_tilt_avg": 20.0, "pelvic_ratio": 2.5,
        "diagnostics": {"bdc_tdc": {"steadiness": knee_bdc_steadiness(SWAPPED)}},
    }
    s.update(over)
    return s


def _result(**over):
    s = _summary(**over)
    w = lu.withheld_for(s)
    plan = action_plan_to_json(build_action_plan("triathlon", {}, s, 70, "C", []))
    return {
        "status": "completed", "sport_type": "bike", "cycling_position": "triathlon", "camera_side": "left",
        "technique_score": None, "letter_grade": None, "score_withheld": w,
        "sport_specific_metrics": s, "angle_statistics": {"left_knee": {"mean": 100.0}, "trunk_angle": {"mean": 33.0}},
        "fit_plan": lu.plan_for(w, plan), "detected_issues": lu.upper_issues([
            {"type": "saddle_too_low"}, {"type": "trunk_too_upright"}]),
        "reference_bands": lu.graded_bands(w, reference_bands("bike", "triathlon")),
        "ai_recommendations": None, "kinogram_base64": "x",
    }


def test_why_there_is_no_score():
    w = lu.withheld_for(_summary())
    assert w["reason"] == lu.REASON and "120-142" in w["detail"] and "near leg" in w["refilm"]
    dropped = lu.withheld_for(_summary(knee_at_bdc=None, diagnostics={}))
    assert dropped["reason"] == lu.REASON and "could not be read" in dropped["detail"]
    assert lu.withheld_for(_summary(diagnostics={})) is None, "a steady knee is scored"


def test_the_plan_keeps_the_torso_and_nothing_off_the_legs():
    r = _result()
    cards = r["fit_plan"]["diagnostics"]
    assert [c["metric_name"] for c in cards] == ["trunk_angle"]
    assert not any(g["metric"] in ("knee_at_bdc", "knee_at_tdc", "hip_angle") for g in r["fit_plan"]["good_metrics"])
    assert "film again before you move the bars" in r["fit_plan"]["fitting_sequence_note"]
    assert [i["type"] for i in r["detected_issues"]] == ["trunk_too_upright"]


def test_any_other_withheld_clip_still_has_no_plan():
    assert lu.plan_for({"reason": "quality_gate"}, {"diagnostics": [{"metric_name": "trunk_angle"}]}) is None
    plan = {"diagnostics": []}
    assert lu.plan_for(None, plan) is plan


@pytest.mark.parametrize("gate", [gate_free_result, gate_preview_result])
def test_a_free_reader_gets_the_torso_and_arms_and_no_leg_number(gate):
    out = gate(_result())
    s = out["sport_specific_metrics"]
    assert s["trunk_angle_avg"] == 33.0 and s["elbow_angle_avg"] == 90.0
    assert set(s) <= {*lu.UPPER_FIELDS, "helmet_check"}
    assert set(out["reference_bands"]) <= set(lu.UPPER_FIELDS) and out["reference_bands"]
    assert out["fit_plan"]["diagnostics"][0]["metric_name"] == "trunk_angle"
    assert "angle_statistics" not in out and "kinogram_base64" not in out
    ls = out["locked"]["lock_summary"]
    assert ls["worst"] is None and ls["adjustments"] == 0 and "fit" not in out["locked"]["unlocks"]


def test_a_scored_or_gated_free_result_is_as_locked_as_before():
    for w in (None, {"reason": "quality_gate", "detail": "x"}):
        out = gate_free_result({**_result(), "score_withheld": w, "technique_score": None if w else 80})
        assert not {"sport_specific_metrics", "fit_plan", "reference_bands", "detected_issues"} & set(out)
        assert "fit" in out["locked"]["unlocks"]


def test_the_pdf_rows_and_the_chat_do_not_grade_the_legs():
    from app.services.report_chat import withheld_block
    from app.services.review_pdf import metric_rows

    rows = {r["field"]: r for r in metric_rows(_result())}
    for f in ("knee_at_bdc", "knee_at_tdc", "hip_at_tdc"):
        assert rows[f]["band"] is None and rows[f]["noband"] == lu.NOT_GRADED
        assert rows[f]["status"] not in ("good", "warn", "bad")
    assert rows["trunk_angle_avg"]["band"] and rows["trunk_angle_avg"]["status"] == "bad"
    text = withheld_block(_result())
    assert "saddle height" in text and "torso" in text
    assert "do not give fit" in withheld_block({"score_withheld": {"reason": "quality_gate"}})


def test_the_report_pdf_renders_for_such_a_clip():
    from app.services.report_pdf import render_report_html

    html = render_report_html(_result(), {"prepared": "Prepared today"})
    assert "Trunk" in html or "Torso" in html
    assert "Raise the saddle" not in html and "shorter cranks" not in html.lower()


def test_a_two_sided_session_takes_the_knee_from_the_clip_that_read_it():
    from app.services.video_analysis.bilateral_session import build_pair_result

    good = {**_result(), "camera_side": "right", "score_withheld": None, "technique_score": 80, "letter_grade": "B"}
    good["sport_specific_metrics"] = _summary(
        knee_at_bdc=141.0, right_knee_at_bdc=141.0, near_side="right", camera_side="right", hip_at_tdc=52.0,
        diagnostics={"bdc_tdc": {"steadiness": knee_bdc_steadiness([141, 140, 142, 141, 141])}})
    bad = _result()
    for pair in ((good, bad), (bad, good)):
        out = build_pair_result(*pair, cycling_position="triathlon")
        assert out["bilateral"]["partial"] and out["bilateral"]["knee_side"] == "right"
        assert out["bilateral"]["reason"] == lu.REASON
        assert out["sport_specific_metrics"]["knee_at_bdc"] == 141.0
        assert out["sport_specific_metrics"]["hip_at_tdc"] == 52.0, "an unread hip is not averaged in"
        assert out["technique_score"] is not None and not out.get("score_withheld")
    both = build_pair_result(bad, {**_result(), "camera_side": "right"}, cycling_position="triathlon")
    assert both["technique_score"] is None and both["score_withheld"]["reason"] == lu.REASON


def test_the_screen_reads_the_same_reason():
    assert f"reason==='{lu.REASON}'" in SPA and f"  {lu.REASON}:'" in SPA
    assert "state.legsOut = legsUnread(r);" in SPA
