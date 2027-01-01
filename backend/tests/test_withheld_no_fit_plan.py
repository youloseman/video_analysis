"""A clip the quality gate refused to score gives no bike advice, and the pros
step says "Inside the bands" only of readings that are.

Artur's crank test (2026-12-10), IMG_7140: an uncut 52 s clip -- sitting up,
getting off the bike, a hand over the lens. "Not scored" sat above a fit card
"lower the pad stack" for a trunk of 41 deg, and the next steps read "Inside
the bands, but outside the whole pro field: trunk angle 41" against a band of
20-25.
"""

from __future__ import annotations

import copy
from pathlib import Path

from app.services.video_analysis import concern_hints
from app.services.video_analysis.biomechanics.kona_field import pro_gaps

INDEX = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"


def _summary(**kw):
    base = {"trunk_angle_avg": 23.0, "shoulder_angle_avg": 88.0, "elbow_angle_avg": 84.0,
            "forearm_tilt_avg": 25.0, "helmet_above_back": 17.0}
    base.update(kw)
    return base


def _steps(summary, **kw):
    return concern_hints.video_next_steps(
        "bike", "triathlon", summary, pro_gaps("triathlon", summary), **kw)


def test_withheld_bike_clip_gets_only_film_again():
    s = _summary(trunk_angle_avg=41.1, elbow_angle_avg=156.5, shoulder_angle_avg=64.9)
    plan = {"diagnostics": [{"component": "bar_position", "status": "needs_adjustment",
                             "action": "lower_bars", "priority": 1}]}
    steps = _steps(s, fit_plan=plan, withheld=True)
    assert [x["key"] for x in steps] == ["refilm"]
    assert steps[0]["title"] == "Film again"
    assert "not scored" in steps[0]["text"]
    assert not any("pro field" in x["text"] for x in steps)


def test_out_of_band_reading_is_not_called_inside_the_bands():
    # Scored clip, trunk 41 (band 20-25, field up to 28.8): the band speaks for it.
    steps = _steps(_summary(trunk_angle_avg=41.1))
    assert not any(x["key"] == "pros" for x in steps)


def test_in_band_gap_keeps_its_line(first_field_forearm):
    # Artur's own 100/A: forearm 16.4 inside 5-30, below every pro (18.8).
    steps = _steps(_summary(forearm_tilt_avg=16.4))
    pros = [x for x in steps if x["key"] == "pros"]
    assert pros and pros[0]["text"].startswith("Inside the bands, but outside the whole pro field")
    assert "forearm tilt 16.4" in pros[0]["text"]


def test_past_the_field_below_band_does_not_claim_inside_the_bands():
    # A flat aero back below the band (amber, not graded down) and below every pro.
    steps = _steps(_summary(trunk_angle_avg=9.0))
    pros = [x for x in steps if x["key"] == "pros"]
    assert pros and pros[0]["text"].startswith("Outside the whole pro field")
    assert "lower than the whole field" in pros[0]["text"].lower()


def test_scored_clip_unchanged_by_withheld_default():
    steps = _steps(_summary())
    assert not any(x["key"] == "pros" for x in steps)
    assert steps[-1]["key"] == "refilm"


def test_spa_reads_the_fit_plan_only_through_fit_plan_of():
    html = INDEX.read_text(encoding="utf-8")
    assert "function fitPlanOf(r){ return r&&(!r.score_withheld||legsUnread(r))?(r.fit_plan||null):null; }" in html
    assert "renderFitPlan(fitPlanOf(r))" in html
    body = html.replace("function fitPlanOf(r){ return r&&(!r.score_withheld||legsUnread(r))?(r.fit_plan||null):null; }", "")
    assert "r.fit_plan" not in body


def test_pdf_drops_a_saved_withheld_fit_plan():
    from app.services.report_pdf import render_report_html
    from tests.test_report_pdf import example

    r = copy.deepcopy(example("bike-road"))
    r.setdefault("fit_plan", {})["diagnostics"] = [{
        "component": "saddle_height", "status": "needs_adjustment", "action": "raise_saddle",
        "amount": "10mm", "priority": 1, "metric_name": "knee_at_bdc",
        "reason": "ZZ_WITHHELD_PROBE raise the saddle"}]
    assert "ZZ_WITHHELD_PROBE" in render_report_html(r, {})
    r["score_withheld"] = {"reason": "quality_gate", "detail": "Pedal stroke detection failed"}
    assert "ZZ_WITHHELD_PROBE" not in render_report_html(r, {})
