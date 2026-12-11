"""The knee at BDC read at the athlete's own usual foot angle (Artur 2026-12-10).

From the second bike clip of one setup on, the knee is read at the ankle
angle the athlete usually rides with (the median of their own earlier
clips), so a day with the toe pointed further down no longer reads as a
saddle that moved. The numbers: IMG_7149, Artur's comfortable 160 mm setup,
read 133.7 and "raise 22 mm"; the toe 11 deg lower than usual is 4.4 deg of
knee. A first clip stays as measured, and a reference shared across people
is never used (39% of prod verdicts moved on one).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.models.analysis import Analysis
from app.models.athlete import Athlete
from app.models.profile import Profile
from app.services.report_pdf import foot_reference_note
from app.services.video_analysis.biomechanics.knee_foot import (
    REFERENCE_CLIPS,
    apply_foot_reference,
    comparison_shift,
    foot_reference_from,
    knee_foot_shift,
)

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
RTM = "mediapipe_tasks+rtmpose_m"


def _res(ankle, *, det=RTM, position="triathlon", **extra):
    return {"kind": None, "cycling_position": position, "camera_side": "left",
            "sport_specific_metrics": {"ankle_at_bdc": ankle, "pose_detector": det, "camera_side": "left"},
            **extra}


# ---- the reference ----

def test_the_usual_foot_is_the_median_of_the_athletes_own_clips():
    ref = foot_reference_from([_res(106.0), _res(110.0), _res(107.0)], "triathlon")
    assert ref == {RTM: {"ankle": 107.0, "clips": 3}}


def test_only_the_latest_clips_make_it():
    ref = foot_reference_from([_res(100.0 + i) for i in range(9)], "triathlon")
    assert ref[RTM]["clips"] == REFERENCE_CLIPS and ref[RTM]["ankle"] == 102.0


def test_clips_that_cannot_speak_for_the_foot_are_left_out():
    left_out = [
        _res(150.0, position="road_hoods"),          # another position
        _res(150.0, score_withheld={"reason": "quality_gate"}),
        _res(150.0, kind="photo"),
        _res(150.0, camera_side="both"),             # a merged pair session
        _res(None),
        None,
    ]
    assert foot_reference_from(left_out, "triathlon") == {}
    assert foot_reference_from([*left_out, _res(108.0)], "triathlon") == {RTM: {"ankle": 108.0, "clips": 1}}


def test_each_detector_keeps_its_own_foot():
    # RTMPose reads the ankle ~11 deg below MediaPipe on prod: never mixed.
    ref = foot_reference_from([_res(106.0), _res(118.0, det="mediapipe_tasks")], "triathlon")
    assert ref[RTM]["ankle"] == 106.0 and ref["mediapipe_tasks"]["ankle"] == 118.0


# ---- reading the knee at it ----

def _summary(knee=133.7, ankle=118.0, det=RTM):
    return {"knee_at_bdc": knee, "ankle_at_bdc": ankle, "pose_detector": det, "near_side": "right"}


def test_a_toe_further_down_than_usual_reads_the_knee_where_the_usual_foot_would():
    s = _summary()
    info = apply_foot_reference(s, {RTM: {"ankle": 107.0, "clips": 3}})
    assert info == {"knee_measured": 133.7, "shift": 4.4, "ankle_now": 118.0, "ankle_usual": 107.0, "clips": 3}
    assert s["knee_at_bdc"] == pytest.approx(138.1)
    assert s["foot_reference"] is info


def test_the_near_side_key_moves_with_it_when_the_summary_has_one():
    s = {**_summary(), "right_knee_at_bdc": 133.7}
    apply_foot_reference(s, {RTM: {"ankle": 107.0, "clips": 3}})
    assert s["right_knee_at_bdc"] == pytest.approx(138.1)


@pytest.mark.parametrize("ref", [
    None, {}, {"mediapipe_tasks": {"ankle": 107.0, "clips": 3}},   # no reference for this detector
    {RTM: {"ankle": 117.0, "clips": 3}},                             # 0.4 deg: under a degree
    {RTM: {"ankle": 95.0, "clips": 3}},                              # 23 deg: a lost foot, not a foot
])
def test_nothing_moves_without_a_usable_reference(ref):
    s = _summary()
    assert apply_foot_reference(s, ref) is None
    assert s["knee_at_bdc"] == 133.7 and "foot_reference" not in s


def test_no_ankle_reading_no_change():
    s = _summary(ankle=None)
    assert apply_foot_reference(s, {RTM: {"ankle": 107.0, "clips": 3}}) is None


# ---- comparisons never take the foot out twice ----

def test_two_clips_read_at_one_usual_foot_need_no_more_shift():
    ref = 107.0
    then_raw, then_ankle, now_raw, now_ankle = 142.7, 105.7, 136.2, 117.0
    then_f, now_f = knee_foot_shift(ref, then_ankle), knee_foot_shift(ref, now_ankle)
    then_k, now_k = then_raw + then_f, now_raw + now_f
    raw_way = (now_raw - then_raw) + knee_foot_shift(then_ankle, now_ankle)
    stored_way = (now_k - then_k) + comparison_shift(then_ankle, now_ankle, then_f, now_f)
    assert stored_way == pytest.approx(raw_way, abs=0.11)


def test_a_clip_read_at_its_foot_against_an_old_raw_one():
    # The old clip predates the reference: its knee is raw (applied 0).
    assert comparison_shift(105.7, 117.0, 0.0, 4.0) == pytest.approx(0.5)
    assert comparison_shift(110.0, 110.5, 0.0, 2.0) == -2.0      # raw under a degree, the applied part still out


# ---- the report says it ----

def test_the_pdf_says_what_the_camera_measured_and_why_it_moved():
    note = foot_reference_note({"knee_measured": 133.7, "shift": 4.4, "ankle_now": 118.0, "ankle_usual": 107.0})
    assert "measured 133.7°" in note and "11° lower" in note and "bends the knee about 4.4°" in note
    assert "—" not in note and not note.endswith(".")
    assert foot_reference_note(None) is None and foot_reference_note({"shift": 1}) is None


# ---- the server picks the athlete's own clips ----

async def _row(db, user, ankle, *, at, profile=None, athlete=None, position="triathlon", sport="bike", **extra):
    db.add(Analysis(
        user_id=user.id, client_id=f"c{at}", created_at_ms=at, sport=sport, kind="video",
        profile_id=profile, athlete_id=athlete, data={},
        result={"cycling_position": position, "camera_side": "left", "score_withheld": None,
                "timeline": {"frames": list(range(50))},
                "sport_specific_metrics": {"ankle_at_bdc": ankle, "pose_detector": RTM, "camera_side": "left"},
                **extra},
    ))
    await db.commit()


async def test_the_reference_comes_from_this_setup_and_this_athlete_only(db, make_user):
    from app.main import _foot_reference

    me, other = await make_user(), await make_user()
    tt = Profile(user_id=me.id, name="TT", sport="bike", created_at_ms=1)
    road = Profile(user_id=me.id, name="Road", sport="bike", created_at_ms=1)
    theirs = Profile(user_id=other.id, name="X", sport="bike", created_at_ms=1)
    kid = Athlete(coach_user_id=me.id, name="Kid", sport="bike", created_at_ms=1)
    db.add_all([tt, road, theirs, kid])
    await db.commit()

    await _row(db, me, 106.0, at=1, profile=tt.id)
    await _row(db, me, 108.0, at=2, profile=tt.id)
    await _row(db, me, 130.0, at=3, profile=road.id)
    await _row(db, me, 131.0, at=4, profile=tt.id, athlete=kid.id)
    await _row(db, me, 132.0, at=5, profile=tt.id, position="tt_aero")
    await _row(db, me, 133.0, at=6, profile=tt.id, score_withheld={"reason": "quality_gate"})
    await _row(db, other, 140.0, at=7, profile=theirs.id)

    assert await _foot_reference(db, me, "triathlon", tt.id, None) == {RTM: {"ankle": 107.0, "clips": 2}}
    assert await _foot_reference(db, me, "triathlon", road.id, None) == {RTM: {"ankle": 130.0, "clips": 1}}
    assert await _foot_reference(db, me, "triathlon", tt.id, kid.id) == {RTM: {"ankle": 131.0, "clips": 1}}
    # Somebody else's profile id counts as none: the unfiled clips, of which there are none.
    assert await _foot_reference(db, me, "triathlon", theirs.id, None) is None
    assert await _foot_reference(db, other, "triathlon", tt.id, None) is None
    assert await _foot_reference(db, me, "road_hoods", tt.id, None) is None   # first clip there


async def test_a_first_clip_has_no_reference(db, make_user):
    from app.main import _foot_reference

    me = await make_user()
    assert await _foot_reference(db, me, "triathlon", None, None) is None


def test_the_upload_and_the_rerun_carry_it():
    import inspect

    from app import main
    from app.services.video_analysis import runner

    src = inspect.getsource(main.analyze_endpoint)
    assert "_foot_reference(" in src and '"foot_reference": foot_ref' in src
    assert "foot_reference=foot_reference" in inspect.getsource(main._process_job)
    assert 'foot_reference=params.get("foot_reference")' in inspect.getsource(main._process_recompute)
    body = inspect.getsource(runner.analyze_from_frames)
    i, j = body.index("apply_foot_reference(summary"), body.index("scoring = score_analysis(")
    assert i < j, "the knee is read at the usual foot before anything grades it"
    assert "saddle_issues(" in body[i:j]


def test_the_app_sends_where_the_clip_will_be_filed():
    i = SPA.index("function analyze(){")
    body = SPA[i:SPA.index("\nfunction ", i + 10)]
    assert "fd.append('profile_id', String(state.profileId))" in body
    assert "fd.append('athlete_id', String(state.athleteId))" in body
    assert "put('knee_foot',(s.foot_reference||{}).shift)" in SPA
    assert "tileA('Knee · bottom','knee_at_bdc',s.knee_at_bdc,kneeFootRef(s)" in SPA


# ---- the app runs the same rule ----

def _fn(name: str) -> str:
    i = SPA.index(f"function {name}(")
    return SPA[i:SPA.index("\nfunction ", i + 10)]


def _line(start: str) -> str:
    i = SPA.index(start)
    return SPA[i:SPA.index("\n", i)]


def _run(expr: str):
    src = "\n".join([
        _line("const num = "), _line("const KNEE_PER_ANKLE="), _line("const bikeVid="),
        _fn("kneeFootRaw"), _fn("kneeFootShift"), _fn("kneeFootRef"),
        f"console.log(JSON.stringify({expr}));",
    ])
    out = subprocess.run([NODE, "-e", src], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_the_app_takes_the_applied_part_back_out():
    v = "sport:'bike',kind:'video'"
    assert _run(f"kneeFootShift({{{v},trends:{{ankle:105.7}}}},{{{v},trends:{{ankle:117.0,knee_foot:4.0}}}})") == 0.5
    assert _run(f"kneeFootShift({{{v},trends:{{ankle:105.7}}}},{{{v},trends:{{ankle:117.0}}}})") == 4.5


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_the_knee_tile_says_what_was_measured():
    ref = _run("kneeFootRef({foot_reference:{knee_measured:133.7,shift:4.4,ankle_now:118,ankle_usual:107}})")
    assert ref == "measured 133.7° · toe 11° lower than in your usual clips"
    assert "higher" in _run("kneeFootRef({foot_reference:{knee_measured:140,shift:-2,ankle_now:102,ankle_usual:107}})")
    assert _run("kneeFootRef({})") is None
