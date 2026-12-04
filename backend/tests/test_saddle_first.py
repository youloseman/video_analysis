"""Saddle first: what else the report says while a saddle card is up.

Artur's five saddle heights (2026-12-01), bars untouched: the trunk ran
26.5 -> 18 deg and the knee at the top 65 -> 78 deg from -4 to +4 cm. So at
-4 cm the aero card asked for a flatter torso the saddle change partly makes
by itself, and at +4 cm a red knee at the top read as a second fault when it
is the same saddle.
"""
from __future__ import annotations

from pathlib import Path

from app.services.video_analysis.biomechanics.action_plan_builder import (
    action_plan_to_json,
    build_action_plan,
)
from app.services.video_analysis.biomechanics.aero_estimator import (
    estimate_aero,
    hold_torso,
    with_helmet_lever,
)
from app.services.video_analysis.biomechanics.cycling_positions import (
    detect_position_archetype,
    get_cycling_reference,
)
from app.services.video_analysis.llm_recommendations import _bike_data_block
from app.services.video_analysis.runner import _hold_torso_for_saddle

REF = get_cycling_reference("triathlon")
SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")


def _aero(trunk=26.5):
    return estimate_aero(trunk, "triathlon", optimal_trunk_band=REF["trunk_angle"])


def _saddle_card(bdc, tdc, delta):
    direction = "raise" if delta > 0 else "lower"
    sm = {"knee_at_bdc": bdc, "knee_at_tdc": tdc, "camera_side": "left",
          "saddle_estimate": {"direction": direction, "delta_mm": delta, "ci_mm": 8.0}}
    plan = action_plan_to_json(build_action_plan("triathlon", {}, sm, 60, "C", []))
    return plan, next(d for d in plan["diagnostics"] if d["component"] == "saddle_height")


# --- the torso waits for the saddle -----------------------------------------

def test_the_minus_four_clip_offers_a_flatter_torso_before_the_hold():
    ae = _aero()
    assert ae["next_zone"] and any(lv["key"] == "torso" and lv["status"] == "available"
                                   for lv in ae["levers"])


def test_held_torso_names_the_saddle_and_drops_its_minutes():
    ae = hold_torso(_aero(), "saddle_first", "triathlon")
    torso = next(lv for lv in ae["levers"] if lv["key"] == "torso")
    assert ae["next_zone"] is None and ae["next_zone_withheld"] == "saddle_first"
    assert torso["status"] == "held" and "Saddle first" in torso["cue"]
    assert "drag_reduction_pct" not in torso and "course" not in ae
    assert "—" not in torso["cue"]


def test_the_head_lever_stays_and_carries_the_minutes_alone():
    ae = with_helmet_lever(_aero(), 26.0, None, "triathlon")  # helmet well above the back
    assert next(lv for lv in ae["levers"] if lv["key"] == "head")["drag_reduction_pct"]
    held = hold_torso(ae, "saddle_first", "triathlon")
    head = next(lv for lv in held["levers"] if lv["key"] == "head")
    assert head["status"] == "available"
    assert held["course"]["minutes_range"][1] < ae["course"]["minutes_range"][1]


def test_nothing_to_hold_where_no_flatter_target_was_offered():
    ae = _aero(22.0)
    assert ae["next_zone"] is None and hold_torso(ae, "saddle_first", "triathlon") is ae
    assert hold_torso(None, "saddle_first", "triathlon") is None


def test_the_runner_holds_the_torso_only_under_a_saddle_card():
    plan, _ = _saddle_card(133.3, 65.0, 22.0)
    summary = {"aero_estimate": _aero()}
    _hold_torso_for_saddle(summary, plan, "triathlon")
    assert summary["aero_estimate"]["next_zone_withheld"] == "saddle_first"

    clean = action_plan_to_json(build_action_plan(
        "triathlon", {}, {"knee_at_bdc": 141.0, "knee_at_tdc": 66.0}, 95, "A", []))
    summary = {"aero_estimate": _aero()}
    _hold_torso_for_saddle(summary, clean, "triathlon")
    assert summary["aero_estimate"]["next_zone"] is not None
    _hold_torso_for_saddle(summary, None, "triathlon")
    assert summary["aero_estimate"]["next_zone"] is not None


def test_the_coach_is_told_not_to_ask_for_a_lower_torso_yet():
    held = hold_torso(_aero(), "saddle_first", "triathlon")
    block = _bike_data_block(60, "C", "triathlon", [], {"aero_estimate": held})
    assert "Do NOT suggest a lower or flatter torso now" in block
    assert "well-placed" not in block and "Flattening torso toward" not in block


def test_a_mobility_hold_no_longer_reads_as_well_placed_to_the_coach():
    ae = {**_aero(), "next_zone": None, "next_zone_withheld": "mobility_limited"}
    block = _bike_data_block(60, "C", "triathlon", [], {"aero_estimate": ae})
    assert "mobility screens" in block and "well-placed" not in block


def test_the_app_shows_a_held_torso_as_a_lever_for_after_the_saddle():
    assert "l.status==='held' ? '<span class=\"lev-tag lev-cue\">after the saddle</span>'" in SPA
    assert "${(anyAvail||held)?'':'<p class=\"aero-say\">Well placed" in SPA


# --- the knee at the top is the same saddle ---------------------------------

def test_a_high_saddle_says_the_open_knee_at_the_top_is_the_same_fault():
    _, card = _saddle_card(166.1, 78.0, -42.0)
    assert card["action"] == "lower_saddle"
    assert ("The knee at TDC is 78 deg (optimal 60-72 deg) for the same reason "
            "and closes as the saddle comes down -- ") in card["reason"]


def test_a_low_saddle_says_the_closed_knee_at_the_top_opens_with_it():
    _, card = _saddle_card(133.3, 52.0, 22.0)
    assert "opens as the saddle goes up" in card["reason"]


def test_a_knee_at_the_top_in_range_is_not_mentioned():
    _, card = _saddle_card(133.3, 65.2, 22.0)  # Artur's -4 cm
    assert "TDC" not in card["reason"]


def test_a_knee_at_the_top_out_the_other_way_is_not_blamed_on_the_saddle():
    plan, card = _saddle_card(166.1, 52.0, -42.0)
    assert "TDC" not in card["reason"]
    assert not any(d["component"] == "crank_length" for d in plan["diagnostics"])


# --- the archetype advice nobody read ---------------------------------------

def test_the_archetype_ships_no_advice_of_its_own():
    arch = detect_position_archetype(95.0, 110.0, 22.0, 60.0, "triathlon")
    assert arch and "recommendation" not in arch
    assert "bar tilt" not in str(arch)
