"""The saddle ladder: five clips whose answer is known, and what they fixed.

Artur filmed one session on his triathlon bike on a trainer, camera untouched,
the saddle at -4, -2, 0 (his own height), +2 and +4 cm (2026-11-30). The knee
at the bottom of the stroke read 133, 140, 146, 157 and 166. Three things in
the report did not follow:

- the 166 was dropped as "beyond what a body can do", so the highest saddle
  read "no change" and 89/B, above the +2 cm clip's 61/C (plausibility);
- the -4 cm clip, red in the table, was told "raise 5 mm" where the estimate
  said about 20: the card and its millimetres started at different degrees
  (saddle_estimate.ASSESS_MARGIN_DEG);
- every clip, hip 52-54 and green in the table, carried a "below 55 hurts the
  run" warning beside it (action_plan_builder).

The last section reads the five golden records (scripts/golden_baseline.py,
saddle_*): the clips are git-ignored, the records are not, so the ladder is
checked in CI and the records are checked against the clips by --golden.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.video_analysis.biomechanics import plausibility as P
from app.services.video_analysis.biomechanics.action_plan_builder import build_action_plan
from app.services.video_analysis.biomechanics.saddle_estimate import (
    estimate_saddle_change,
    format_amount,
)

STEADY = {"diagnostics": {"bdc_tdc": {"steadiness": {"spread_deg": 3.8, "unsteady": False}}}}
UNSTEADY = {"diagnostics": {"bdc_tdc": {"steadiness": {"spread_deg": 9.0, "unsteady": True}}}}


def _summary(knee, **over):
    s = {"knee_at_bdc": knee, "knee_at_tdc": 78.0, "hip_at_tdc": 53.7,
         "saddle_height_assessment": "too_high", **STEADY}
    s.update(over)
    return s


# --- A: a saddle far too high is a reading, not an artefact ------------------

def test_a_high_knee_on_a_well_framed_steady_clip_stays():
    s = _summary(166.1)
    assert P.drop_implausible("bike", "triathlon", s, {}, {}, "left", framing_verdict="ok") == []
    assert s["knee_at_bdc"] == 166.1 and s["saddle_height_assessment"] == "too_high"


@pytest.mark.parametrize("verdict", ["small", "tiny", None])
def test_on_a_small_or_unknown_frame_162_still_stands(verdict):
    s = _summary(166.1)
    dropped = P.drop_implausible("bike", "triathlon", s, {}, {}, "left", framing_verdict=verdict)
    assert [d["field"] for d in dropped] == ["knee_at_bdc"] and s["knee_at_bdc"] is None


def test_an_unsteady_knee_is_dropped_however_it_was_framed():
    s = _summary(166.1, **UNSTEADY)
    assert P.drop_implausible("bike", "triathlon", s, {}, {}, "left", framing_verdict="ok")
    assert s["knee_at_bdc"] is None


def test_past_the_trusted_cap_nothing_is_kept():
    s = _summary(P.KNEE_BDC_TRUSTED_MAX + 1)
    assert P.drop_implausible("bike", "triathlon", s, {}, {}, "left", framing_verdict="ok")
    assert s["knee_at_bdc"] is None


def test_the_low_side_is_not_widened():
    s = _summary(118.0)
    assert P.drop_implausible("bike", "triathlon", s, {}, {}, "left", framing_verdict="ok")


# --- B: the card and its millimetres start at the same degree ---------------

GEOM = {"camera_side": "left", "thigh": 2.45, "shin": 2.43, "torso": 2.52,
        "chord_bdc": 4.57, "chord_sd": 0.03, "revolutions": 10, "measured_frames": 375}
BAND = (138.0, 145.0)


def _plan(knee, **sm):
    metrics = {"knee_at_bdc": knee, "camera_side": "left",
               "saddle_estimate": estimate_saddle_change(GEOM, knee, BAND), **sm}
    return build_action_plan(
        position="triathlon", angle_statistics={}, sport_specific_metrics=metrics,
        technique_score=89, letter_grade="B", detected_issues=[],
    )


def test_the_clip_four_centimetres_low_gets_its_millimetres():
    est = estimate_saddle_change(GEOM, 133.3, BAND)
    assert est["direction"] == "raise" and 15 < est["delta_mm"] < 30
    saddle = [d for d in _plan(133.3).diagnostics if d.component == "saddle_height"]
    assert saddle and saddle[0].action == "raise_saddle"
    assert saddle[0].amount == format_amount(est, "raise") and saddle[0].amount.startswith("≈")


def test_where_the_card_says_nothing_the_estimate_gives_no_direction():
    """136 is inside the plan's 3 deg: no card, so no "raise N mm" either."""
    assert estimate_saddle_change(GEOM, 136.0, BAND)["direction"] == "none"
    assert not [d for d in _plan(136.0).diagnostics if d.component == "saddle_height"]


# --- C: no warning against a hip the band calls right -----------------------

def test_a_triathlon_hip_in_its_band_carries_no_run_warning():
    warns = _plan(141.0, hip_at_tdc=52.0).medical_warnings
    assert not [w for w in warns if "hip" in w.get("type", "")]


def test_below_the_band_the_iliac_warning_still_speaks():
    warns = _plan(141.0, hip_at_tdc=42.0).medical_warnings
    assert any(w["type"] == "iliac_artery_risk" for w in warns)


# --- D: the ladder, read from the five golden records ------------------------

GOLDEN = Path(__file__).resolve().parent / "golden"
LADDER = [("m4", -4), ("m2", -2), ("0", 0), ("p2", 2), ("p4", 4)]


def _records():
    return [(cm, json.loads((GOLDEN / f"saddle_{n}.json").read_text(encoding="utf-8")))
            for n, cm in LADDER]


def _saddle_action(rec):
    rows = [r for r in rec["exact"]["fit_plan"] if r["component"] == "saddle_height"]
    return rows[0]["action"] if rows else None


def test_the_knee_rises_with_the_saddle():
    knees = [rec["approx"]["summary.knee_at_bdc"] for _, rec in _records()]
    assert all(k is not None for k in knees), "every height measured, the highest too"
    assert knees == sorted(knees) and knees[-1] - knees[0] > 25


def test_the_plan_moves_the_saddle_toward_the_middle():
    actions = {cm: _saddle_action(rec) for cm, rec in _records()}
    assert actions == {-4: "raise_saddle", -2: None, 0: None, 2: "lower_saddle", 4: "lower_saddle"}


def test_the_score_falls_the_further_the_saddle_is_from_right():
    score = {cm: rec["approx"]["technique_score"] for cm, rec in _records()}
    assert score[-2] >= score[-4] and score[0] >= score[2] > score[4]
