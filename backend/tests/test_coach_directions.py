"""What the first live measurement of the coach found (2026-12-15).

60 reports through the real model (scripts/coach_eval): the whole saddle move
named without the card's first step in 10 of 10, an open knee at the top
explained as a cramped one in 5 of 5, fit advice under a clip with no score,
and a chat that did not know the forearm or the head was out.
"""
from __future__ import annotations

import inspect

import pytest

from app.services import report_chat
from app.services.video_analysis import concern_hints as H
from app.services.video_analysis import directions as D
from app.services.video_analysis import llm_recommendations as L

LOWER = {"component": "saddle_height", "status": "needs_adjustment", "action": "lower_saddle",
         "metric_name": "knee_at_bdc", "current_value": 166.1, "target_range": [138, 145],
         "amount": "≈37 mm (±6)", "step": "20 mm"}
RAISE = {**LOWER, "action": "raise_saddle", "current_value": 133.0, "amount": "≈16 mm (±12)", "step": "10 mm"}
TRI = {"frames_analyzed": 150, "knee_at_bdc": 142.0, "knee_at_tdc": 70.0, "hip_at_tdc": 50.0, "trunk_angle_avg": 22.0,
       "elbow_angle_avg": 85.0, "shoulder_angle_avg": 90.0, "forearm_tilt_avg": 22.0}


def _prompt(summary, plan=None, position="triathlon"):
    return L._build_prompt("bike", 80, "B", position, [], {}, summary, plan)


def test_the_coach_is_handed_the_first_step():
    p = _prompt({**TRI, "knee_at_bdc": 166.1}, {"diagnostics": [LOWER]})
    assert "≈37 mm (±6) in all; FIRST STEP 20 mm" in p


@pytest.mark.parametrize("body,want", [
    ("- Lower your saddle by approximately 37 mm: the leg is too straight.",
     "the leg is too straight. Make the first 20 mm, ride on it, then film again before the rest."),
    ("- Lower your saddle 20 mm now, 37 mm in all.", "20 mm now, 37 mm in all."),
    ("- Lower your saddle.", "- Lower your saddle."),
])
def test_the_first_step_is_there_even_when_the_model_forgets(body, want):
    out = H.with_first_step(f"**Overall**\nToo high.\n\n**Fix first**\n{body}\n- Another fix.\n\n**Next session**\nRide easy.", LOWER)
    fix = out.split("**Fix first**")[1].split("**Next session**")[0]
    assert want in fix
    assert fix.count("film again before the rest") == ("Make the first" in want)
    assert "- Another fix." in fix and out.endswith("**Next session**\nRide easy.")


def test_the_next_session_cue_asks_for_the_first_step_only():
    out = H.with_first_step("**Fix first**\n- Raise the saddle 16 mm.\n\n**Next session**\n- Raise the saddle by approximately 16 mm to open the knee.", RAISE)
    assert "Raise the saddle by the first 10 mm to open the knee." in out


def test_a_report_without_a_stepped_card_is_left_alone():
    text = "**Fix first**\n- Lower the saddle 37 mm."
    assert H.with_first_step(text, None) == text
    assert H.with_first_step(text, {**LOWER, "step": None}) == text


@pytest.mark.parametrize("card,summary", [
    (LOWER, {"knee_at_bdc": 166.1, "knee_at_tdc": 78.0}), (RAISE, {"knee_at_bdc": 133.0, "knee_at_tdc": 78.0})])
def test_the_checklist_speaks_the_cards_size(card, summary):
    concerns = H.for_saddle_card(L._video_concerns("bike", "triathlon", {**TRI, **summary}), card)
    text = H.worth_a_look(concerns)
    assert "3-5 mm" not in text
    verb = "Lower" if card is LOWER else "Raise"
    assert f"{verb} the saddle {card['step']} first" in text
    if card is RAISE:
        assert "lower first" not in text and "lower saddle" not in text.lower()


def test_with_no_card_the_checklist_keeps_its_step():
    concerns = L._video_concerns("bike", "triathlon", {**TRI, "knee_at_bdc": 152.0})
    assert H.for_saddle_card(concerns, None) is concerns
    assert "3-5 mm" in H.worth_a_look(concerns)


def test_an_open_knee_at_the_top_is_not_a_cramped_one():
    p = _prompt({**TRI, "knee_at_tdc": 79.0})
    assert "NOT cramped" in p and "closes the hip too" in p
    assert "Do NOT prescribe a saddle move for it" in p
    with_card = _prompt({**TRI, "knee_at_tdc": 79.0, "knee_at_bdc": 160.0}, {"diagnostics": [LOWER]})
    assert "Do NOT prescribe a saddle move for it" not in with_card


def test_shorter_cranks_are_never_the_cure_for_an_open_knee():
    """Second live run: "moving to shorter cranks will bring your knee angle down"."""
    p = _prompt({**TRI, "knee_at_tdc": 79.0})
    assert "SHORTER cranks open this knee even more" in p


def test_the_chat_gives_the_open_knee_the_coachs_answer():
    """The coach said "no saddle move, check the cranks", the chat "try 3-5 mm lower"."""
    from app.services.video_analysis.biomechanics.sport_configs import reference_bands

    r = {"sport_type": "bike", "cycling_position": "triathlon", "reference_bands": reference_bands("bike", "triathlon"),
         "sport_specific_metrics": {**TRI, "knee_at_tdc": 79.0}}
    assert D.OPEN_KNEE_TOP in report_chat.directions_block(r)
    assert D.OPEN_KNEE_TOP not in report_chat.directions_block({**r, "fit_plan": {"diagnostics": [LOWER]}})


def test_the_listed_saddle_move_states_its_own_cost():
    up = _prompt({**TRI, "knee_at_bdc": 133.0}, {"diagnostics": [RAISE]})
    assert "RAISING the saddle OPENS the hip" in up and "LOWERING the saddle CLOSES" not in up
    assert "LOWERING the saddle CLOSES" in _prompt({**TRI, "knee_at_bdc": 160.0}, {"diagnostics": [LOWER]})


def test_nothing_to_fix_moves_nothing():
    assert "Under **Nothing to fix** change nothing on the bike" in _prompt({**TRI, "knee_at_bdc": 135.1})


def test_the_coach_and_the_chat_read_the_same_geometry():
    assert D.GEOMETRY_RULES in report_chat.SYSTEM
    assert D.GEOMETRY_RULES in _prompt(TRI)
    assert "WHICH WAY THINGS MOVE" not in L._build_prompt("run", 80, "B", None, [], {}, {"cadence_spm": 170})


def test_a_photo_gets_the_geometry_too():
    res = {"cycling_position": "triathlon", "angles_with_context": {
        "knee": {"label": "Knee at the top", "value": 80.0, "optimal_min": 60, "optimal_max": 72,
                 "status": "needs_work", "phase": "tdc"}}}
    assert "NOT cramped" in L._build_photo_prompt("bike", res)


def test_a_hoods_forearm_is_not_the_coachs_to_fix():
    """Off the aero bars the score, the table and the PDF leave it out (2026-09-18)."""
    s = {**TRI, "forearm_tilt_avg": -24.0}
    assert "forearm_tilt_avg" not in L._metric_statuses("bike", "road_hoods", s)
    assert L._metric_statuses("bike", "triathlon", {**s, "forearm_tilt_avg": 4.0})["forearm_tilt_avg"][0] == "bad"


def test_the_chat_knows_the_forearm_and_the_head_are_out():
    from app.services.video_analysis.biomechanics.sport_configs import reference_bands

    r = {"sport_type": "bike", "cycling_position": "triathlon", "reference_bands": reference_bands("bike", "triathlon"),
         "sport_specific_metrics": {**TRI, "forearm_tilt_avg": 4.5, "helmet_above_back": 35.0, "elbow_angle_avg": 96.0}}
    lines = report_chat.directions_block(r).splitlines()
    assert any(x.startswith("- Forearm tilt") and "OUT OF RANGE" in x for x in lines)
    assert any(x.startswith("- Helmet above the back") and "OUT OF RANGE" in x for x in lines)
    assert any(x.startswith("- Elbow") and "within tolerance" in x for x in lines)


def test_the_chat_does_not_deny_a_landing_the_plan_leads_with():
    r = {"sport_type": "run", "sport_specific_metrics": {"overstride_ratio": 0.36},
         "training_plan": {"changes": [{"key": "landing", "what": "The foot lands 0.36 leg lengths ahead of the hip"}]}}
    block = report_chat.landing_block(r)
    assert "puts the landing first" in block and "takes no points" in block
    assert report_chat.landing_block({**r, "training_plan": {"changes": []}}) is None
    assert report_chat.landing_block({**r, "score_withheld": {"reason": "quality_gate"}}) is None
    from app.api import chat
    assert "landing_block" in inspect.getsource(chat)


def test_the_landing_key_is_the_plans_own():
    from app.services.video_analysis.biomechanics import run_changes

    assert "landing" in run_changes.CHANGE_FIELDS


def test_a_bike_clip_without_a_score_gets_no_coaching(monkeypatch):
    from app.api import me
    from app.services.video_analysis import bilateral_session, runner

    assert "if recommendations and not (is_bike and score_withheld):" in inspect.getsource(runner.analyze_from_frames)
    called = []
    monkeypatch.setattr(L, "generate_recommendations", lambda *a, **k: called.append(1))
    assert bilateral_session._coach({"score_withheld": {"reason": "quality_gate"}}, "triathlon") is None
    assert not called
    assert '== "bike" and result.get("score_withheld")' in inspect.getsource(me._ensure_coaching)


def test_the_web_hides_coaching_saved_before_that():
    from pathlib import Path

    html = (Path(L.__file__).parents[2] / "static" / "index.html").read_text(encoding="utf-8")
    assert "if(rec && rec.report && !(sport==='bike' && r.score_withheld)){" in html


def test_nothing_to_fix_moves_nothing_on_the_bike():
    from app.services.video_analysis.concern_hints import drop_moves_over_nothing as drop

    head = "**Overall**\nFine.\n\n**Nothing to fix**\n- Change nothing on the bike for now.\n"
    bad = head + ("- Change one thing, then film again: raise your saddle by 3 mm to test if it helps, noting that this "
                  "will slightly close your hip angle.\n\n**Worth a look**\n- Raise the saddle 10 mm.")
    out = drop(bad)
    assert "raise your saddle" not in out and "Change nothing on the bike" in out
    assert "Film once more" in out and out.endswith("**Worth a look**\n- Raise the saddle 10 mm.")
    for fine in ("- Hold on to your current saddle height, a lower saddle would close the hip.",
                 "- Do not lower the saddle for it.",
                 "- Fine as it is; a sore neck is the sign to shorten or raise the reach.", "- Film once more from the same side."):
        assert drop(head + fine) == head + fine
    fix = "**Fix first**\n- Raise the saddle by 10 mm."
    assert drop(fix) == fix
    assert "drop_moves_over_nothing(text)" in inspect.getsource(L._coach)


def test_a_clean_bike_is_not_told_to_change_one_thing():
    steps = [{"title": "Change one thing, then film again"}]
    block = L._materiality_block("bike", "triathlon", TRI, steps)
    if "MATERIAL PROBLEMS: NONE" in block:
        assert "Change one thing" not in block and "Film once more" in block
    else:
        raise AssertionError("the fixture is no longer clean")
