"""What the bike report tells a rider to do next, and when to film again.

Read on Artur's five saddle heights (2026-12-01). The direction and size of
every saddle card matched the tape; the loop around them did not:

- "at most 5 mm per step" beside "lower about 42 mm" was eight rides and
  eight clips. Now up to 10 mm goes in one move, and past that half first:
  one clip's distance to the band carries +-6 to 12 mm, the change between
  two clips of one session about 1 deg, so the second clip says the rest;
- every clip ended at "Change one thing, then film again", a clean fit
  included, under "no change is indicated". With a card the step names the
  first move; with none it says when to look again (4-6 weeks, or after a
  change to the bike, shoes or cleats, or a pain);
- the card read "Knee angle at BDC is 133 deg ... extension -- raise the
  saddle about ≈22 mm" in the app.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.services import report_pdf
from app.services.video_analysis import concern_hints
from app.services.video_analysis.biomechanics.action_plan_builder import (
    FIT_CLEAN_NOTE,
    FIT_STEP_NOTE,
    action_plan_to_json,
    build_action_plan,
)
from app.services.video_analysis.biomechanics.saddle_estimate import (
    estimate_saddle_change,
    first_step_mm,
)

GEOM = {"camera_side": "left", "thigh": 2.45, "shin": 2.43, "torso": 2.52,
        "chord_bdc": 4.57, "chord_sd": 0.03, "revolutions": 10, "measured_frames": 375}
BAND = (138.0, 145.0)
SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")


def _plan(knee):
    sm = {"knee_at_bdc": knee, "camera_side": "left",
          "saddle_estimate": estimate_saddle_change(GEOM, knee, BAND) if knee else None}
    return action_plan_to_json(build_action_plan("triathlon", {}, sm, 80, "B", []))


def _saddle(plan):
    return next(d for d in plan["diagnostics"] if d["component"] == "saddle_height")


# --- the first move ----------------------------------------------------------

@pytest.mark.parametrize("delta, step", [(8.0, None), (10.0, None), (11.0, 10), (22.0, 10),
                                         (31.1, 15), (42.0, 20), (-42.0, 20)])
def test_up_to_ten_millimetres_in_one_go_past_it_half_first(delta, step):
    direction = "raise" if delta > 0 else "lower"
    assert first_step_mm({"delta_mm": delta, "direction": direction}, direction) == step


def test_no_step_where_the_estimate_backs_no_direction():
    assert first_step_mm({"delta_mm": 30.0, "direction": "none"}, "raise") is None
    assert first_step_mm(None, "lower") is None


def test_a_big_change_names_its_first_move_and_the_clip_after_it():
    d = _saddle(_plan(166.0))
    assert d["action"] == "lower_saddle" and d["step"] == "15 mm"
    assert "make the first 15 mm" in d["reason"] and "film again" in d["reason"]
    assert "what is left" in d["reason"] and "5 mm per step" not in d["reason"]


def test_a_small_change_is_made_at_once():
    """The card fires 3 deg past the band and the millimetres run to a degree
    inside its edge (saddle_estimate.TARGET_INSET_DEG), so a card just past
    the 3 deg is about 10 mm on an adult leg and is made at once."""
    sm = {"knee_at_bdc": 134.0, "camera_side": "left",
          "saddle_estimate": {"direction": "raise", "delta_mm": 9.0, "ci_mm": 4.0}}
    d = _saddle(action_plan_to_json(build_action_plan("triathlon", {}, sm, 80, "B", [])))
    assert d["action"] == "raise_saddle" and d["step"] is None and d["amount"] == "≈9 mm (±4)"
    assert "first" not in d["reason"] and "film again" in d["reason"]


def test_the_note_under_the_cards_no_longer_caps_the_step_at_five():
    plan = _plan(166.0)
    assert FIT_STEP_NOTE in plan["fitting_sequence_note"] and "5 mm" not in FIT_STEP_NOTE


# --- when to film again ------------------------------------------------------

def _refilm(plan):
    return next(s for s in concern_hints.video_next_steps("bike", "triathlon", {}, [], fit_plan=plan)
                if s["key"] == "refilm")


def test_a_clean_fit_is_told_when_to_look_again_not_to_change_one_thing():
    plan = _plan(141.0)
    assert not plan["diagnostics"] and plan["fitting_sequence_note"] == FIT_CLEAN_NOTE
    step = _refilm(plan)
    assert step["title"] == "Film again in 4-6 weeks"
    assert "Change one thing" not in step["title"] + step["text"]
    for why in ("form changes", "shoes, cleats, saddle", "starts to hurt"):
        assert why in step["text"]


def test_a_saddle_card_makes_the_next_clip_the_first_move():
    step = _refilm(_plan(166.0))
    assert step["title"] == "Change one thing, then film again"
    assert step["text"].startswith("Lower the saddle 15 mm to start, ride on it")
    assert "how far the knee moved and what is left" in step["text"]


def test_without_a_plan_the_generic_step_stands():
    step = _refilm(None)
    assert step["title"] == "Change one thing, then film again"


def test_a_run_is_not_touched():
    step = next(s for s in concern_hints.video_next_steps("run", None, {}, [], fit_plan=None)
                if s["key"] == "refilm")
    assert "One cue at a time" in step["text"]


# --- the words ---------------------------------------------------------------

def test_the_pdf_names_the_first_move_and_drops_the_five_millimetre_steps():
    pr = report_pdf._fit_priorities(_plan(166.0))[0]
    # 166 deg on this leg: 35 mm to a degree inside the band (42 to its middle).
    assert pr["drill"].startswith("Lower saddle ≈35 mm") and "15 mm first" in pr["drill"]
    assert "5 mm steps" not in pr["drill"]
    assert pr["instruction"] and "5 mm steps" not in pr["instruction"]
    assert pr["instruction"].startswith("Lower the saddle")


def test_a_saved_report_keeps_its_old_steps_in_the_pdf():
    old = {"component": "saddle_height", "status": "needs_adjustment", "metric_name": "knee_at_bdc",
           "action": "lower_saddle", "amount": "≈23 mm (±7)", "priority": 1,
           "reason": "Overextension -- lower the saddle about ≈23 mm (±7) to bring the knee to mid-band."}
    pr = report_pdf._fit_priorities({"diagnostics": [old]})[0]
    assert "in 5 mm steps" in pr["drill"]


node = shutil.which("node")


def _fn(name: str) -> str:
    m = re.search(rf"^function {name}\(", SPA, re.M)
    depth, i, started = 0, m.start(), False
    while True:
        ch = SPA[i]
        if ch == "{":
            depth, started = depth + 1, True
        elif ch == "}":
            depth -= 1
            if started and depth == 0:
                return SPA[m.start():i + 1]
        i += 1


@pytest.mark.skipif(not node, reason="node is not installed")
def test_the_app_reads_a_card_in_the_reports_words():
    reason = _saddle(_plan(133.3))["reason"]
    old = "Insufficient extension -- raise the saddle about ≈22 mm (±12) to bring the knee to mid-band."
    script = _fn("fitText") + f"""
    console.log(JSON.stringify({{now:fitText({json.dumps(reason)}), old:fitText({json.dumps(old)}),
      med:fitText('Hip angle <45 deg carries risk')}}));"""
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=30, encoding="utf-8")
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    for text in got.values():
        assert " -- " not in text and "deg" not in text and "BDC" not in text and "about ≈" not in text
    assert got["now"].startswith("Knee angle at the bottom of the stroke is 133° (optimal 138-145°)")
    assert ". Raise the saddle" in got["now"]
    assert got["old"].startswith("Insufficient extension. Raise the saddle ≈22 mm")
    assert got["med"] == "Hip angle <45° carries risk"


def test_the_app_cleans_both_the_cards_and_the_warnings():
    assert "esc(fitText(d.reason))" in SPA and "esc(fitText(w.message))" in SPA


def test_an_angle_out_of_its_band_is_never_told_nothing_to_change():
    # The road sample (Artur 2026-12-02): elbow 131 against 145-170, scored 76,
    # "Fix first: Stem +10 mm" at the top -- and "Nothing to change on the bike
    # now" at the bottom, because the fit plan covers saddle and bars only.
    plan = _plan(141.0)
    assert not plan["diagnostics"]
    step = next(s for s in concern_hints.video_next_steps(
        "bike", "road_hoods", {}, [], fit_plan=plan,
        component_scores={"knee_bdc": 100.0, "elbow_angle": 75.5})
        if s["key"] == "refilm")
    assert step["title"] == "Change one thing, then film again"
    assert "Nothing to change" not in step["text"]
    clean = next(s for s in concern_hints.video_next_steps(
        "bike", "road_hoods", {}, [], fit_plan=plan,
        component_scores={"knee_bdc": 100.0, "elbow_angle": 100.0})
        if s["key"] == "refilm")
    assert clean["title"] == "Film again in 4-6 weeks"


def test_a_clean_run_is_told_when_to_look_again():
    clean = {"cadence": 100.0, "trunk_lean": 100.0, "phase_stability": 94.7}
    step = next(s for s in concern_hints.video_next_steps("run", None, {}, [], component_scores=clean)
                if s["key"] == "refilm")
    assert step["title"] == "Film again in 4-6 weeks" and "Change one" not in step["text"]
    off = {"cadence": 80.0, "trunk_lean": 100.0}
    step = next(s for s in concern_hints.video_next_steps("run", None, {}, [], component_scores=off)
                if s["key"] == "refilm")
    assert "One cue at a time" in step["text"]
