"""A runner's changes: all of them, in the order of importance, each with a number.

Prod, 2026-12-09, first run clip per person: about 45% of plans led with knee
swing (heel flicks) or the arms, and the golden run_clean -- the foot landing
0.36 leg lengths ahead of the hip, heel first -- got no drill at all, because
overstride is shown but not graded and the plan ranked by how far a row sat
outside its band. Artur: every change, ranked by importance (run_changes).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.services.video_analysis import llm_recommendations as llm
from app.services.video_analysis.biomechanics import run_changes
from app.services.video_analysis.biomechanics.running_action_plan_builder import (
    build_running_action_plan,
    running_action_plan_fallback_report,
    running_action_plan_to_json,
)

GOLDEN = Path(__file__).parent / "golden"

# Everything in range, nothing about the landing off.
CLEAN = {
    "cadence_spm": 176.0, "overstride_ratio": 0.12, "foot_strike": "midfoot",
    "vertical_oscillation_m": 0.08, "trunk_lean_avg": 5.0, "knee_max": 165.0,
    "elbow_mean": 90.0, "knee_min": 85.0,
}
# Every change at once: the order must not follow the size of the deviations
# (the elbow and knee swing are the furthest out here).
ALL_OFF = {
    **CLEAN, "cadence_spm": 158.0, "trunk_lean_avg": -6.0,
    "vertical_oscillation_m": 0.125, "knee_min": 140.0, "elbow_mean": 150.0,
}


def _plan(summary, trusted=None, score=90):
    return build_running_action_plan({"score": score, "summary": summary}, trusted=trusted)


def _keys(summary, **kw):
    return [c.metric_name for c in _plan(summary, **kw).changes]


def _golden_summary(name):
    d = json.loads((GOLDEN / f"{name}.json").read_text())
    return {k[len("summary."):]: v for part in ("approx", "exact")
            for k, v in d[part].items() if k.startswith("summary.")}


def test_order_is_importance_not_deviation():
    assert _keys(ALL_OFF) == ["landing", "trunk_lean", "vertical_osc", "knee_swing", "elbow_angle"]


def test_top_three_are_the_first_three_changes():
    j = running_action_plan_to_json(_plan(ALL_OFF))
    assert [p["metric"] for p in j["top_3_priorities"]] == ["landing", "trunk_lean", "vertical_osc"]
    assert [c["rank"] for c in j["changes"]] == [1, 2, 3, 4, 5]
    assert all(c["drill"] for c in j["changes"])


def test_clean_runner_gets_no_change():
    assert _keys(CLEAN) == []


def test_arms_and_knee_swing_lead_only_when_alone():
    assert _keys({**CLEAN, "elbow_mean": 150.0}) == ["elbow_angle"]
    assert _keys({**CLEAN, "elbow_mean": 150.0, "knee_min": 140.0}) == ["knee_swing", "elbow_angle"]


def test_run_clean_golden_now_gets_the_landing_change():
    s = _golden_summary("run_clean")
    assert s["overstride_ratio"] > 0.3 and s["foot_strike"] == "heel"
    first = _plan(s).changes[0]
    assert first.metric_name == "landing"
    assert first.drill_name == "Step-rate metronome"
    cad = s["cadence_spm"]
    assert first.size == {"metric": "cadence", "from": round(cad),
                          "to": round(cad * 1.05), "unit": "spm"}
    assert f"{round(cad * 1.05)} bpm" in first.drill_instruction
    assert set(first.members) == {"overstride", "foot_strike"}


def test_overstride_alone_does_not_open_landing():
    # It grows with speed, and the clip carries none.
    assert _keys({**CLEAN, "overstride_ratio": 0.40}) == []


def test_heel_strike_alone_does_not_open_landing():
    assert _keys({**CLEAN, "foot_strike": "heel"}) == []


def test_low_cadence_alone_opens_landing_with_a_target():
    c = _plan({**CLEAN, "cadence_spm": 160.0}).changes
    assert [x.metric_name for x in c] == ["landing"]
    assert c[0].size["to"] == 168
    assert c[0].academy_slug == "running-cadence"
    # A low cadence does not show where the foot lands: the text says what was read.
    assert c[0].problem_description == "Cadence 160 steps a minute"


def test_an_implausible_cadence_is_not_coached():
    # 118 "steps a minute" is a measurement to doubt (prod, 2026-12-09).
    assert _keys({**CLEAN, "cadence_spm": 118.0}) == []
    c = _plan({**CLEAN, "cadence_spm": 118.0, "knee_max": 182.0}).changes[0]
    assert c.size is None and c.members == ["knee_contact"]


def test_straight_knee_at_contact_is_part_of_landing():
    c = _plan({**CLEAN, "knee_max": 182.0}).changes
    assert [x.metric_name for x in c] == ["landing"]
    assert c[0].members == ["knee_contact"]


def test_quick_runner_is_not_told_to_step_quicker():
    c = _plan({**CLEAN, "cadence_spm": 186.0, "overstride_ratio": 0.38,
               "foot_strike": "heel"}).changes[0]
    assert c.metric_name == "landing"
    assert c.size is None
    assert c.drill_name == "Land under the knee"
    assert "bpm" not in c.drill_instruction


def test_unknown_time_base_keeps_the_change_without_a_number():
    c = _plan({**CLEAN, "knee_max": 182.0, "time_base_uncertain": True}).changes[0]
    assert c.metric_name == "landing"
    assert c.size is None
    assert "about 5% more" in c.drill_instruction


def test_withheld_score_uses_only_trusted_readings():
    off = {**ALL_OFF, "overstride_ratio": 0.4, "foot_strike": "heel", "knee_max": 182.0}
    plan = _plan(off, trusted=run_changes.trusted_for({"reason": "quality_gate"}))
    assert [c.metric_name for c in plan.changes] == ["landing", "trunk_lean", "vertical_osc"]
    # Landing stands on the cadence alone: no knee, overstride or foot strike.
    assert plan.changes[0].members == ["cadence"]
    assert plan.trusted == ["cadence", "trunk_lean", "vertical_osc"]
    assert not any(d.metric_name in ("foot_strike", "elbow_angle", "knee_swing")
                   for d in plan.diagnostics)


def test_oblique_camera_keeps_only_the_cadence():
    plan = _plan(ALL_OFF, trusted=run_changes.trusted_for({"reason": "camera_oblique"}))
    assert [c.metric_name for c in plan.changes] == ["landing"]


@pytest.mark.parametrize("withheld, expected", [
    (None, None),
    ({"reason": "quality_gate"}, {"cadence", "trunk_lean", "vertical_osc"}),
    ({"reason": "something_new"}, {"cadence"}),
])
def test_trusted_for(withheld, expected):
    got = run_changes.trusted_for(withheld)
    assert (got if got is None else set(got)) == expected


def test_fallback_report_lists_changes_in_order():
    text = running_action_plan_fallback_report(_plan(ALL_OFF))
    top = text.split("## Top 3 Priority Actions")[1]
    assert top.index("Step-rate metronome") < top.index("Wall Lean Drill") < top.index("Bounding Drill")


# -- the coach follows the same order -------------------------------------

def _run_plan_json(summary):
    return running_action_plan_to_json(_plan(summary))


def test_materiality_states_the_ranked_changes():
    s = {**CLEAN, "cadence_spm": 160.0, "elbow_mean": 150.0}
    block = llm._materiality_block("run", None, s, None, _run_plan_json(s))
    assert "ranked by importance" in block
    assert "MATERIAL PROBLEMS: NONE" not in block
    lines = block.split("\n")
    first = next(i for i, x in enumerate(lines) if x.startswith("1. "))
    assert lines[first].startswith("1. Landing:") and "160 -> 168 spm" in lines[first]
    assert lines[first + 1].startswith("2. Elbow Angle:")
    # The cadence row is the landing change: not listed a second time.
    assert "Also outside its band" not in block or "Cadence (" not in block


def test_materiality_without_plan_is_unchanged():
    s = {**CLEAN, "cadence_spm": 150.0}
    assert llm._materiality_block("run", None, s, None) == llm._materiality_block(
        "run", None, s, None, None)
    assert "ranked by importance" not in llm._materiality_block("run", None, s, None)


def test_coach_cannot_write_nothing_to_fix_over_a_change(monkeypatch):
    queue = ["**Overall**: fine.\n\n**Nothing to fix**: all good.\n"] * 2
    prompts: list[str] = []

    def fake(system, prompt, max_tokens, tag):
        prompts.append(prompt)
        return {"text": queue.pop(0), "model": "fake"}

    monkeypatch.setattr(llm, "_complete", fake)
    s = {**CLEAN, "overstride_ratio": 0.36, "foot_strike": "heel"}
    out = llm.generate_recommendations("run", 100, "A", [], {}, s, run_plan=_run_plan_json(s))
    assert len(prompts) == 2 and "REJECTED" in prompts[1]
    assert "**Nothing to fix**" not in out["report"]
    assert "**Fix first**\n- Landing: The foot lands 0.36 leg lengths" in out["report"]


# --- What to work on: the check, the free list, the screen ------------------

def test_each_change_says_how_to_check_it():
    j = running_action_plan_to_json(_plan(ALL_OFF))
    checks = {c["key"]: c["check"]["expect"] for c in j["changes"]}
    assert checks["landing"].startswith("Film again in 3 weeks, same place and pace: cadence near 166")
    # Leaning back (-6) is below the band: the check asks for more, in degrees.
    assert "trunk lean" in checks["trunk_lean"] and "° or more" in checks["trunk_lean"]
    assert "bounce" in checks["vertical_osc"] and " cm or less" in checks["vertical_osc"]
    assert all(c["check"]["after_weeks"] for c in j["changes"])


def test_landing_check_without_a_number_names_where_the_foot_lands():
    s = _golden_summary("run_clean")
    c = run_changes.check(_plan({**s, "time_base_uncertain": True}).changes[0])
    assert "closer under the hip" in c["expect"] and "cadence near" not in c["expect"]


def _result(summary, sport="run"):
    tp = running_action_plan_to_json(_plan(summary))
    return {"sport_type": sport, "technique_score": 80, "training_plan": tp,
            "angle_statistics": {"knee": {}}}


def test_free_result_shows_what_and_how_much_but_not_the_drill():
    from app.services.result_gating import gate_free_result, gate_preview_result
    for gate in (gate_free_result, gate_preview_result):
        out = gate(_result(ALL_OFF))
        assert "training_plan" not in out
        rc = out["run_changes"]
        assert [c["key"] for c in rc] == ["landing", "trunk_lean", "vertical_osc", "knee_swing", "elbow_angle"]
        assert set(rc[0]) == {"rank", "key", "label", "what", "size"}
        assert rc[0]["size"] == {"metric": "cadence", "from": 158, "to": 166, "unit": "spm"}
        ls = out["locked"]["lock_summary"]
        # The list is on the card: no blurred "worst" beside a visible number.
        assert ls["drills"] == 5 and ls["worst"] is None


def test_nothing_to_change_is_an_answer_on_the_free_result_too():
    from app.services.result_gating import gate_free_result
    assert gate_free_result(_result(CLEAN))["run_changes"] == []


def test_a_result_without_ranked_changes_keeps_the_old_lock():
    from app.services.result_gating import gate_free_result
    r = _result(ALL_OFF)
    del r["training_plan"]["changes"]  # a report stored before 2026-12-09
    out = gate_free_result(r)
    assert "run_changes" not in out
    assert out["locked"]["lock_summary"]["worst"] is not None


def test_screen_draws_the_ranked_list():
    html = (Path(__file__).parent.parent / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "<h3>What to work on</h3>" in html and "Your drills to fix it</h3>" in html  # history keeps its own
    assert "function runChangesOf(r)" in html
    assert "track('run_changes_shown'" in html
    # The free teaser keeps the list visible while every other paid block hides.
    assert ".filter(id=>!(runFree&&id==='planBlock')&&" in html


def test_next_step_follows_the_ranked_list_not_the_score():
    # IMG_4258, 2026-12-09: 100/A, every graded row in its band, the foot 0.39
    # leg lengths in front with the heel. "Nothing to change in this stride"
    # sat under the landing change.
    from app.services.video_analysis.concern_hints import video_next_steps
    perfect = {"cadence": 100.0, "trunk_lean": 100.0}
    landing = [{"key": "landing", "label": "Landing", "check": {"after_weeks": 3}}]
    step = video_next_steps("run", None, {}, component_scores=perfect, run_changes=landing)[-1]
    assert step["title"] == "Work on the list, film again in 3 weeks"
    assert step["text"].startswith("Work on landing with the drill.")
    assert "Nothing to change" not in step["text"] and "the rest" not in step["text"]
    two = landing + [{"key": "trunk_lean", "label": "Trunk Lean"}]
    step = video_next_steps("run", None, {}, component_scores=perfect, run_changes=two)[-1]
    assert "Start with landing" in step["text"] and "the rest going alongside" in step["text"]
    none = video_next_steps("run", None, {}, component_scores=perfect, run_changes=[])[-1]
    assert none["text"].startswith("Nothing to change at this pace")
    # No ranked plan (a withheld or older result): the score decides, as before.
    old = video_next_steps("run", None, {}, component_scores=perfect)[-1]
    assert old["text"].startswith("Nothing to change in this stride")
