"""The trunk and forearm read against the marked wheel axles.

Corbin (2026-12-08) levelled his own photo on the wheel axles and read the
trunk at 25.5 deg where the report said 28: the axle line sat ~2.1 deg off the
picture's edge, and the report measured from the edge. The axles are the
reference the bands were read against (riders on the road), so once both are
marked the trunk and forearm are read against them, and the score, the plan
and the aero card follow. The joint angles never move.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from app.services.video_analysis.biomechanics import hip_over_bb as HOB
from app.services.video_analysis.biomechanics.axle_level import (
    front_up_deg,
    level_video_result,
)
from app.services.video_analysis.biomechanics.technique_scorer import score_cycling

EXAMPLE = Path(__file__).resolve().parents[1] / "content" / "examples" / "bike-road.json"
SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")


def _axles(front_up: float, facing: str, aspect: float = 1.0):
    """Wheel axles with the bike's front ``front_up`` deg above the picture's
    horizontal, for a rider facing ``facing``."""
    gx = 0.7 * aspect
    dy = math.tan(math.radians(front_up)) * gx
    if facing == "right":
        return {"RA": (0.15, 0.86), "FA": (0.85, 0.86 - dy)}
    return {"RA": (0.85, 0.86), "FA": (0.15, 0.86 - dy)}


def _block(front_up: float, facing: str):
    hip, shoulder = ((0.38, 0.375), (0.72, 0.30)) if facing == "right" else ((0.62, 0.375), (0.28, 0.30))
    pts = {"C": (0.42 if facing == "right" else 0.58, 0.80), **_axles(front_up, facing)}
    return HOB.hip_over_bb(hip, pts, aspect=1.0, shoulder=shoulder, cycling_position="triathlon")


# --- which way is up ----------------------------------------------------------

@pytest.mark.parametrize("facing", ["right", "left"])
@pytest.mark.parametrize("up", [2.1, -3.0])
def test_the_front_above_the_frame_edge_reads_the_same_whichever_way_the_rider_faces(facing, up):
    assert front_up_deg(_block(up, facing)) == pytest.approx(up, abs=0.1)


def test_no_axles_no_level():
    assert front_up_deg(HOB.hip_over_bb((0.38, 0.375), {"C": (0.42, 0.8)}, aspect=1.0,
                                        shoulder=(0.72, 0.3))) is None
    assert front_up_deg(None) is None


# --- a clip -------------------------------------------------------------------

@pytest.fixture
def clip():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def test_corbins_two_degrees_come_off_the_trunk_and_the_forearm_only(clip):
    s0 = clip["sport_specific_metrics"]
    out = level_video_result(clip, _block(2.1, "left"))
    s1 = out["sport_specific_metrics"]
    assert s1["trunk_angle_avg"] == pytest.approx(s0["trunk_angle_avg"] - 2.1, abs=0.11)
    if isinstance(s0.get("forearm_tilt_avg"), (int, float)):
        assert s1["forearm_tilt_avg"] == pytest.approx(s0["forearm_tilt_avg"] - 2.1, abs=0.11)
    for joint in ("knee_at_bdc", "knee_at_tdc", "elbow_angle_avg", "shoulder_angle_avg", "hip_angle_avg"):
        assert s1.get(joint) == s0.get(joint)
    assert out["level"]["front_up_deg"] == pytest.approx(2.1, abs=0.1)
    assert out["level"]["frame"]["trunk_angle_avg"] == pytest.approx(s0["trunk_angle_avg"], abs=0.01)
    st0, st1 = clip["angle_statistics"]["trunk_angle"], out["angle_statistics"]["trunk_angle"]
    assert st1["mean"] == pytest.approx(st0["mean"] - 2.1, abs=0.15) and st1["std"] == st0["std"]
    assert clip["sport_specific_metrics"]["trunk_angle_avg"] == s0["trunk_angle_avg"]  # not mutated


def test_the_score_and_the_plan_are_read_again_from_the_levelled_trunk(clip):
    out = level_video_result(clip, _block(-6.0, "left"))     # front well below: trunk reads steeper
    sm = out["sport_specific_metrics"]
    scoring = score_cycling(sm, out["angle_statistics"], cycling_position=out["cycling_position"])
    assert out["score_breakdown"]["trunk_angle"] == scoring["component_scores"]["trunk_angle"]
    cam = score_cycling({**sm, **out["level"]["frame"]}, out["angle_statistics"],
                        cycling_position=out["cycling_position"])
    # Only what levelling changes: the stored 89 moves by today's difference,
    # not by a knee band changed since the clip was scored (today reads 87).
    assert out["technique_score"] == clip["technique_score"] + scoring["overall_score"] - cam["overall_score"]
    assert out["fit_plan"] is not clip["fit_plan"]
    aero = sm.get("aero_estimate")
    if aero:
        assert aero["trunk_angle"] == pytest.approx(sm["trunk_angle_avg"], abs=0.06)
    assert "ai_recommendations" not in out


def test_unmarking_the_axles_puts_the_camera_reading_back(clip):
    t0 = clip["sport_specific_metrics"]["trunk_angle_avg"]
    lev = level_video_result(clip, _block(2.1, "left"))
    back = level_video_result(lev, HOB.hip_over_bb((0.62, 0.375), {"C": (0.58, 0.8)}, aspect=1.0,
                                                   shoulder=(0.28, 0.3)))
    assert back["sport_specific_metrics"]["trunk_angle_avg"] == pytest.approx(t0, abs=0.011)
    assert "level" not in back
    for k in ("technique_score", "letter_grade", "score_breakdown", "fit_plan", "next_steps"):
        assert back.get(k) == clip.get(k)
    assert "level_base" not in back


def _with_forearm_curve(clip):
    c = json.loads(json.dumps(clip))
    c.setdefault("timeline", {}).setdefault("series", {})["left_forearm_tilt"] = [20.0, None, 21.0]
    return c


def test_the_forearm_curve_is_levelled_with_the_trunks(clip):
    """The board showed the trunk against the axles and the forearm against the
    picture (2026-12-24): the curve is named by its side."""
    c = _with_forearm_curve(clip)
    lev = level_video_result(c, _block(-6.0, "left"))
    fu = lev["level"]["front_up_deg"]
    assert lev["timeline"]["series"]["left_forearm_tilt"] == pytest.approx([20.0 - fu, None, 21.0 - fu], abs=0.06)
    # levelled before the fix: the curve is still the camera's, so the next
    # marking moves it by the whole tilt
    old = json.loads(json.dumps(lev))
    old["timeline"]["series"]["left_forearm_tilt"] = [20.0, None, 21.0]
    del old["level"]["series"]
    again = level_video_result(old, _block(-3.0, "left"))
    assert again["timeline"]["series"]["left_forearm_tilt"][0] == pytest.approx(23.0, abs=0.15)


def test_marking_the_same_axles_again_changes_nothing(clip):
    lev = level_video_result(clip, _block(2.1, "left"))
    assert level_video_result(lev, _block(2.1, "left")) is lev


def test_a_level_picture_is_left_alone(clip):
    assert level_video_result(clip, _block(0.1, "left")) is clip


def test_a_run_clip_is_never_levelled(clip):
    run = {**clip, "sport_type": "run"}
    assert level_video_result(run, _block(3.0, "left")) is run


# --- what the app says ------------------------------------------------------

def test_the_crank_block_says_what_the_trunk_is_read_against():
    assert "function hobLevelTxt(res)" in SPA
    assert "The trunk and forearm are read against them too" in SPA
    assert "The video and the kinogram keep the camera" in SPA
    assert "from the trunk and forearm angles too" in SPA


def test_a_levelled_mark_draws_the_whole_report_again():
    # From the answer itself: asking for the report again waited for the coach's
    # text to be rewritten, and the old trunk stayed on screen (2026-12-24).
    assert SPA.count("if(j.relevelled){ hobRelevelled(j); return; }") == 2
    body = SPA[SPA.index("function hobRelevelled(ans){"):]
    body = body[:body.index("\n}\n")]
    assert "ans.result" in body and "/jobs/" not in body and "'result'" not in body


# --- the photo: levelled inside the re-measurement ----------------------------

def test_a_photo_with_both_axles_reads_the_trunk_against_them():
    """The front axle 2.1 deg up in the picture: trunk and forearm come out
    2.1 lower than the camera read them, the joints do not move, and the
    result says what it was levelled on."""
    pytest.importorskip("cv2")
    from tests.test_photo_corrections import _photo_bytes, _pose_result

    from app.services import photo_corrections as PC

    photo = _photo_bytes()
    blob = PC.build_pose_blob(photo, _pose_result(photo))
    crank = {"C": [0.45, 0.80]}
    rise = math.tan(math.radians(2.1)) * 0.7 * (720 / 1280)
    plain = PC.recompute_photo(photo, "bike", "triathlon", blob, [], bike_points=crank)
    axles = PC.recompute_photo(photo, "bike", "triathlon", blob, [], bike_points={
        **crank, "RA": [0.15, 0.86], "FA": [0.85, 0.86 - rise]})

    assert "level" not in plain
    assert axles["level"]["ref"] == "axles"
    assert axles["level"]["front_up_deg"] == pytest.approx(2.1, abs=0.1)
    assert axles["angles"]["trunk"] == pytest.approx(plain["angles"]["trunk"] - 2.1, abs=0.15)
    assert axles["angles"]["forearm_tilt"] == pytest.approx(
        plain["angles"]["forearm_tilt"] - 2.1, abs=0.15)
    assert axles["level"]["frame"]["trunk"] == plain["angles"]["trunk"]
    for joint in ("knee", "hip", "elbow"):
        assert axles["angles"][joint] == plain["angles"][joint]


# --- the golden position follows the axles (2026-12-26) -----------------------

def _aero_clip():
    """An aero clip held by the golden position, as the scorer files it."""
    from tests.test_report_pdf import aero_clip

    c = json.loads(json.dumps(aero_clip()))
    now = score_cycling(c["sport_specific_metrics"], c.get("angle_statistics") or {},
                        cycling_position=c["cycling_position"])
    c.update(technique_score=now["overall_score"], letter_grade=now["letter_grade"],
             score_breakdown=now["component_scores"], score_coverage=now["coverage"])
    return c


def _trunk_gap(coverage):
    return next((g for g in coverage["golden"]["gaps"] if g["field"] == "trunk_angle_avg"), None)


def test_the_golden_gaps_are_read_from_the_levelled_trunk():
    """Artur, 2026-12-26: the PDF advised "Trunk 22.4 -> 20" over a trunk that
    already read 19.4 against the axles."""
    c = _aero_clip()
    trunk = c["sport_specific_metrics"]["trunk_angle_avg"]
    assert _trunk_gap(c["score_coverage"])["value"] == pytest.approx(trunk, abs=0.06)
    up = trunk - 19.0
    out = level_video_result(c, _block(up, "left"))
    assert 15 <= out["sport_specific_metrics"]["trunk_angle_avg"] <= 20
    assert _trunk_gap(out["score_coverage"]) is None
    golden = out["score_coverage"]["golden"]
    assert "held_from" not in golden or out["technique_score"] == golden["max"]
    assert _trunk_gap(c["score_coverage"]) is not None  # not mutated
    back = level_video_result(out, HOB.hip_over_bb((0.62, 0.375), {"C": (0.58, 0.8)}, aspect=1.0,
                                                   shoulder=(0.28, 0.3)))
    assert back["score_coverage"] == c["score_coverage"]


def test_a_report_levelled_before_the_fix_prints_no_stale_trunk_advice():
    from app.services.report_pdf import render_report_html
    from app.services.video_analysis.biomechanics.axle_level import current_level

    c = _aero_clip()
    trunk = c["sport_specific_metrics"]["trunk_angle_avg"]
    old = level_video_result(c, _block(trunk - 19.0, "left"))
    old["score_coverage"]["golden"] = c["score_coverage"]["golden"]   # as stored until today
    fixed = current_level(old)
    assert _trunk_gap(fixed["score_coverage"]) is None
    assert fixed["technique_score"] == old["technique_score"]
    assert _trunk_gap(old["score_coverage"]) is not None  # read, not stored
    assert f"Trunk angle {trunk:.1f}°" not in render_report_html(old, {})
    # and a report nobody levelled is printed as it was stored
    assert current_level(c) is c
    fresh = level_video_result(c, _block(trunk - 19.0, "left"))
    assert current_level(fresh) is fresh


def test_a_report_scored_before_the_golden_rule_does_not_gain_it(clip):
    clip["score_coverage"].pop("golden", None)
    assert "golden" not in level_video_result(clip, _block(2.1, "left"))["score_coverage"]
