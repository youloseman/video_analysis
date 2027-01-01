"""No "Nothing to fix" over a red row, and every out-of-band reading is listed.

The first paid Coach Notes order (2026-10-11): triathlon clip, knee at TDC 85
(band 60-72), pelvic ratio 4.9 (band 2-4). The materiality block named both,
the model repeated both -- and headed the section "Nothing to fix", leaning on
"no rule-based issues were flagged". An athlete who came looking for room to
improve was told there was none.

So: the model gets one retry when it does that, then the section is replaced;
and a checklist of every reading outside or on the edge of its band, with what
to check, is added under the report whatever the model wrote.
"""
from __future__ import annotations

from app.services.video_analysis import concern_hints
from app.services.video_analysis import llm_recommendations as llm

# Order 2's numbers (summary fields).
ORDER_2 = {
    "knee_at_bdc": 146.0, "knee_at_tdc": 85.3, "hip_at_tdc": 55.0,
    "hip_angle_avg": 75.0, "trunk_angle_avg": 15.4, "elbow_angle_avg": 92.6,
    "shoulder_angle_avg": 91.6, "forearm_tilt_avg": 15.7, "pelvic_ratio": 4.9,
}
# Clean means inside every band, off its limits (see _edge_side), AND inside
# the Kona field: either of the others gets a "Worth a look" of its own now.
CLEAN = {**ORDER_2, "knee_at_bdc": 141.0, "knee_at_tdc": 66.0,
         "trunk_angle_avg": 22.5, "pelvic_ratio": 3.0, "forearm_tilt_avg": 22.0,
         "elbow_angle_avg": 84.0}

THE_REPORT_IT_WROTE = (
    "**Overall** — Your 15.4° trunk angle is lower than the band.\n\n"
    "**What's working** — Elbow and shoulder are locked in.\n\n"
    "**Nothing to fix** — While your TDC knee angle (85.3°) and pelvic ratio "
    "(4.9x) sit outside their optimal bands, no rule-based issues were flagged.\n\n"
    "**Next session** — Keep your upper body relaxed."
)
A_PROPER_REPORT = THE_REPORT_IT_WROTE.replace(
    "**Nothing to fix** — While", "**Fix first** — Your knee barely closes at the top; while")


def _scripted(monkeypatch, *texts):
    queue = list(texts)
    prompts: list[str] = []

    def fake(system, prompt, max_tokens, tag):
        prompts.append(prompt)
        t = queue.pop(0)
        return None if t is None else {"text": t, "model": "fake"}

    monkeypatch.setattr(llm, "_complete", fake)
    return prompts


def _gen(summary):
    return llm.generate_recommendations(
        "bike", 78, "B", [], {}, summary, cycling_position="triathlon")


def test_order_2_lists_both_red_rows_with_what_to_check():
    concerns = llm._video_concerns("bike", "triathlon", ORDER_2)
    material = {c["field"] for c in concerns if c["material"]}
    # The pelvic ratio is a reading, not a band (sport_configs.reference_bands, 2026-11-11).
    assert material == {"knee_at_tdc"}
    # The flat aero trunk and the borderline saddle are on the list too, as edges.
    edges = {c["field"] for c in concerns if not c["material"]}
    assert {"trunk_angle_avg", "knee_at_bdc"} <= edges
    section = concern_hints.worth_a_look(concerns)
    assert section.startswith("**Worth a look**")
    assert "Knee angle at the top of the stroke**: 85° vs 60-72°, outside the band" in section
    assert "short cranks" in section
    # Clearly-out readings lead.
    assert section.index("Knee angle at the top") < section.index("Trunk angle")


def test_nothing_to_fix_over_a_red_row_is_retried(monkeypatch):
    prompts = _scripted(monkeypatch, THE_REPORT_IT_WROTE, A_PROPER_REPORT)
    rec = _gen(ORDER_2)
    assert len(prompts) == 2
    assert "YOUR PREVIOUS DRAFT WAS REJECTED" in prompts[1]
    assert "Nothing to fix" not in rec["report"]
    assert "**Fix first**" in rec["report"]


def test_if_the_model_insists_the_section_becomes_the_list(monkeypatch):
    _scripted(monkeypatch, THE_REPORT_IT_WROTE, THE_REPORT_IT_WROTE)
    report = _gen(ORDER_2)["report"]
    assert "Nothing to fix" not in report
    assert "no rule-based issues were flagged" not in report
    fix = report.split("**Fix first**")[1].split("**Worth a look**")[0]
    assert "Knee angle at the top of the stroke" in fix and "Pelvic ratio" not in fix


def test_the_checklist_sits_before_the_closing_cue(monkeypatch):
    _scripted(monkeypatch, A_PROPER_REPORT)
    report = _gen(ORDER_2)["report"]
    assert report.index("**Worth a look**") < report.index("**Next session**")
    assert report.rstrip().endswith("Keep your upper body relaxed.")


def test_a_clean_position_keeps_nothing_to_fix_and_gets_no_list(monkeypatch):
    clean_report = THE_REPORT_IT_WROTE.replace(
        "While your TDC knee angle (85.3°) and pelvic ratio (4.9x) sit outside "
        "their optimal bands, no rule-based issues were flagged.", "Hold it.")
    prompts = _scripted(monkeypatch, clean_report)
    rec = _gen(CLEAN)
    assert len(prompts) == 1
    # Only the line code writes is added: when to look again (2026-12-16).
    before, check = rec["report"].split("- **Check again**: ")
    assert check.startswith(concern_hints.BIKE_CHECK_AGAIN) and "Hold it." in before
    assert "Worth a look" not in rec["report"]


def test_the_prompt_no_longer_says_an_empty_issue_list_means_no_problem():
    """The sentence the model leaned on is gone."""
    prompt = llm._build_prompt("bike", 78, "B", "triathlon", [], {}, ORDER_2)
    assert "no material problem found" not in prompt
    assert "MATERIAL PROBLEMS (" in prompt
    assert "is forbidden" in llm.SYSTEM_PROMPT


def test_photo_rows_get_the_same_hints(monkeypatch):
    res = {"score": {"overall_score": 70, "grade": "C"}, "angles_with_context": {
        "knee": {"value": 84.0, "label": "Knee", "phase": "tdc",
                 "optimal_min": 60, "optimal_max": 72, "status": "needs_work"},
        "elbow": {"value": 95.0, "label": "Elbow", "optimal_min": 75,
                  "optimal_max": 110, "status": "optimal"},
        "helmet_above_back": {"value": 27.0, "label": "Helmet above back",
                              "optimal_min": None, "optimal_max": 23.0,
                              "status": "acceptable"},
    }}
    concerns = llm._photo_concerns("bike", res)
    assert [c["field"] for c in concerns] == ["knee_at_tdc", "helmet_above_back"]
    section = concern_hints.worth_a_look(concerns)
    assert "up to 23%" in section and "short cranks" in section


# Artur's own clip (2026-10-13): 100/100, every band met, forearms at 17 --
# below every one of the 32 Kona pros -- and a report that said nothing.
MY_CLIP = {
    "knee_at_bdc": 143.2, "knee_at_tdc": 63.6, "hip_at_tdc": 49.0, "hip_angle_avg": 70.0,
    "trunk_angle_avg": 21.2, "elbow_angle_avg": 92.2, "shoulder_angle_avg": 87.0,
    "forearm_tilt_avg": 17.1, "pelvic_ratio": 3.2, "helmet_above_back": 9.6, "helmet_check": True,
    "camera_side": "right", "tracking_stability": {"framing": {"verdict": "small"}},
}


def test_on_the_80_rider_field_that_clip_is_inside_it():
    from app.services.video_analysis.biomechanics.kona_field import pro_gaps
    assert pro_gaps("triathlon", MY_CLIP) == []


def test_inside_every_band_but_outside_the_pro_field_is_still_worth_a_look(first_field_forearm):
    from app.services.video_analysis.biomechanics.kona_field import pro_gaps
    # Every band met. Since the aero bands moved to the Kona field (2026-12-11)
    # the elbow (92 of 70-95) and the forearm (17 of 15-30) sit near a limit:
    # listed, never material.
    concerns = llm._video_concerns("bike", "triathlon", MY_CLIP)
    assert {c["field"] for c in concerns} == {"elbow_angle_avg", "forearm_tilt_avg"}
    assert not any(c["material"] for c in concerns)
    gaps = pro_gaps("triathlon", MY_CLIP)
    assert [g["field"] for g in gaps] == ["forearm_tilt_avg"]
    assert gaps[0]["side"] == "low" and gaps[0]["lo"] == 18.8
    section = concern_hints.worth_a_look([], gaps)
    assert section.startswith("**Worth a look**")
    assert "Forearm tilt**: 17°, inside its band but below every one of the 32 Kona pros (19-32°, median 25°)" in section
    # The flagged helmet (9.6, no edge) is not a gap: it was never read.
    assert "Helmet" not in section
    # A field already on the concern list is not listed twice.
    both = concern_hints.worth_a_look(
        [concern_hints.concern("forearm_tilt_avg", "Forearm tilt", 17.1, 5, 30, material=False)], gaps)
    assert both.count("Forearm tilt") == 1
    # Off the aero bars there is no field to compare with.
    assert pro_gaps("road_hoods", MY_CLIP) == []


def test_a_clean_clip_still_ends_with_where_to_go():
    steps = concern_hints.video_next_steps("bike", "triathlon", MY_CLIP, [{"field": "forearm_tilt_avg",
                                           "label": "Forearm tilt", "value": 17.1, "lo": 18.8, "hi": 32.0, "median": 25.9, "n": 32}])
    assert [s["key"] for s in steps] == ["framing", "pros", "refilm"]
    assert "forearm tilt 17.1° against 18.8-32°" in steps[1]["text"]
    # A clean, well-filmed clip on a road bike keeps only the re-film step.
    assert [s["key"] for s in concern_hints.video_next_steps("bike", "road_hoods", {"camera_side": "left"})] == ["refilm"]


def test_the_coach_is_told_about_the_field_and_the_next_step(monkeypatch, first_field_forearm):
    prompts = _scripted(monkeypatch, "**Overall** — fine.\n\n**Nothing to fix** — Hold it.\n\n**Next session** — Relax.")
    rec = llm.generate_recommendations("bike", 100, "A", [], {}, MY_CLIP, cycling_position="triathlon",
                                       next_steps=[{"key": "side", "title": "Film from the non-drive side", "text": "x"}])
    p = prompts[0]
    assert "MATERIAL PROBLEMS: NONE" in p
    assert "OUTSIDE the whole Kona 2026 pro field: Forearm tilt." in p
    # The checklist states the numbers; the coach writing them too printed one
    # forearm as 15 and 15.5 (Gona, 2026-11-10).
    assert "do NOT restate them" in p and "(all 32 pros" not in p
    # The next step is code's line now, not the model's (2026-12-16).
    assert "do not write it yourself" in p and "Film from the non-drive side" not in p
    assert f"- **Check again**: {concern_hints.BIKE_CHECK_AGAIN}" in rec["report"]
    # And the checklist under the report carries the gap, before Next session.
    r = rec["report"]
    assert "**Worth a look**" in r and r.index("**Worth a look**") < r.index("**Next session**")
    look = r.split("**Worth a look**")[1]
    assert "Forearm tilt" in look and "Elbow angle" in look
    assert "Arms are close to straight" not in look, "an aero elbow at 92 is not straight"


def test_the_clip_report_has_the_block_too():
    from conftest import read_spa
    spa = read_spa()
    assert 'id="nextBlock"' in spa
    assert "renderNextSteps('nextBlock','nextList', r.next_steps||(r.quality&&r.quality.next_steps)||[])" in spa


# A Coach Notes client (2026-10-14), who asked about her seat height: every
# band met, knee at the bottom 0.3 deg under the top of 138-145 -- and the
# report "confirmed" the saddle optimal.
SEAT = {"knee_at_bdc": 144.66, "knee_at_tdc": 65.67, "hip_at_tdc": 48.55, "trunk_angle_avg": 20.39,
        "shoulder_angle_avg": 84.39, "elbow_angle_avg": 81.54, "forearm_tilt_avg": 22.72,
        "pelvic_ratio": 3.46}


def test_a_reading_at_the_limit_is_listed_and_never_called_optimal(monkeypatch):
    concerns = llm._video_concerns("bike", "triathlon", SEAT)
    edges = {c["field"]: c for c in concerns if c.get("edge")}
    at = {f for f, c in edges.items() if not c.get("near")}
    assert at == {"knee_at_bdc"}, "a flat torso on aero bars costs nothing: not an edge"
    assert edges["knee_at_bdc"]["side"] == "high" and not edges["knee_at_bdc"]["material"]
    # Within a fifth of the band of a limit: listed as near it, since 2026-11-28.
    assert set(edges) - at == {"shoulder_angle_avg"}
    section = concern_hints.worth_a_look(concerns)
    assert "145° vs 138-145°, inside the band, at its upper limit" in section
    assert "84° vs 80-105°, inside the band, near its lower limit" in section
    assert "saddle may be a touch high" in section
    prompts = _scripted(monkeypatch, "**Overall** — fine.\n\n**Nothing to fix** — Hold it.\n\n**Next session** — Relax.")
    llm.generate_recommendations("bike", 100, "A", [], {}, SEAT, cycling_position="triathlon",
                                 focus="seat height.")
    assert "AT THE LIMIT" in prompts[0] and "Knee" in prompts[0].split("AT THE LIMIT")[1]
    assert "NEVER call these optimal, confirmed" in prompts[0]


def test_degrees_in_the_prose_are_the_degrees_in_the_table():
    """Artur, 2026-12-24: the prose said "trunk 23.9°" over a table saying 24°.

    The prompt has asked for whole degrees since it was written; across 29
    reports the model wrote 109 decimals anyway. The code rounds this clip's
    own readings and leaves everything else alone: a difference ("a 0.5 degree
    change") is not a reading, and a reading whose decimal is what puts it
    outside its band keeps it, because the table keeps it too.
    """
    from app.services.video_analysis.concern_hints import whole_degrees

    readings = frozenset({23.9, 147.8, 25.1, 8.9})
    keep = frozenset({25.1})          # 25.1 against 20-25: rounds back inside
    w = lambda t: whole_degrees(t, readings, keep)  # noqa: E731
    assert w("Your trunk angle at 23.9° sits in the band") == "Your trunk angle at 24° sits in the band"
    assert w("the knee at 147.8 deg") == "the knee at 148 deg"
    assert w("a torso of 8.9 degrees") == "a torso of 9 degrees"
    assert w("25.1° is just outside") == "25.1° is just outside"        # the decimal IS the finding
    assert w("a 0.5 degree change") == "a 0.5 degree change"            # a difference, not a reading
    assert w("3.4° above the band") == "3.4° above the band"
    assert w("the 15.0-35.0° band") == "the 15-35° band"                # a decimal of nothing
    assert w("7.0-9.0 cm of bounce") == "7.0-9.0 cm of bounce"          # not degrees, not ours
    assert w("12.5 mm lower") == "12.5 mm lower" and w("7.7% less drag") == "7.7% less drag"
    # without the clip's readings nothing is touched
    assert whole_degrees("trunk 23.9°") == "trunk 23.9°"
