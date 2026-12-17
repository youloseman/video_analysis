"""Did the saddle change work: the second clip answers the first (2026-12-17).

The report asks for a saddle move and a new clip; the next report now opens
with what came of it (services/since_last.py), asked first, because a video
cannot say whether the saddle was touched. A free report gets the outcome and
never a direction, a degree or a millimetre.
"""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.models.analysis import Analysis
from app.models.profile import Profile
from app.services.result_gating import ACCESS_FULL, ACCESS_PREVIEW, ACCESS_TEASER, gate_for_access
from app.services.since_last import MOVED_MIN_DEG, attach, build, digest, load_previous
from app.services.video_analysis.biomechanics.cycling_positions import get_cycling_reference

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")
RTM = "mediapipe_tasks+rtmpose_m"
LO, HI = get_cycling_reference("triathlon")["knee_at_bdc"]


def _card(way, amount="≈8 mm (±5)", step=None, metric="knee_at_bdc"):
    return {"component": "saddle_height", "action": f"{way}_saddle", "metric_name": metric,
            "amount": amount, "step": step}


def _res(knee, card=None, *, side="left", det=RTM, position="triathlon", ankle=107.0, crank=None, **extra):
    return {"cycling_position": position, "camera_side": side, "score_withheld": None,
            "fit_plan": {"diagnostics": [card] if card else []},
            "sport_specific_metrics": {
                "knee_at_bdc": knee, "ankle_at_bdc": ankle, "pose_detector": det,
                "saddle_estimate": {"crank_length_mm": crank, "crank_source": "given"} if crank else {}},
            **extra}


def _prev(res, cid="h1", at=1):
    d = digest(res)
    return [{**d, "id": cid, "at": at}] if d else []


HIGH = _res(HI + 6, _card("lower", "≈13 mm (±7)", "10 mm"))


# ---- the outcome ----

@pytest.mark.parametrize("now,changed,same", [
    (_res(HI - 2), "in_range", "unsure"),
    (_res(HI + 1.5), "near", "unsure"),                        # no card inside the deadband
    (_res(HI + 3, _card("lower", "≈6 mm (±5)")), "closer", "unsure"),
    (_res(HI + 5, _card("lower", "≈11 mm (±7)", "10 mm")), "not_moved", "repeat"),
    (_res(HI + 10, _card("lower", "≈22 mm (±7)", "10 mm")), "away", "unsure"),
    (_res(LO - 5, _card("raise", "≈12 mm (±7)", "10 mm")), "past", "unsure"),
])
def test_each_outcome(now, changed, same):
    b = build(_prev(HIGH), now)
    assert (b["changed"], b["same"]) == (changed, same)
    assert b["asked"] == {"direction": "lower", "mm": 10}      # the first step, not the total
    assert b["previous_id"] == "h1"


def test_a_centimetre_of_saddle_is_read_where_one_clip_could_not():
    # 1 cm is 3.5 deg of knee on Artur's bike, a third of the time under 3.
    b = build(_prev(HIGH), _res(HI + 3.6, _card("lower", "≈9 mm (±7)")))
    assert b["delta"] == -2.4 and b["changed"] == "closer"
    assert b["same"] == "repeat"                               # not moved: 2.4 deg is one reading


def test_the_compare_page_reads_it_with_the_same_floor():
    assert f"const SADDLE_MOVED_DEG={MOVED_MIN_DEG:g};" in SPA
    assert SPA.count("m.key==='knee'&&saddleMoved(A,B)?SADDLE_MOVED_DEG:m.noise") == 2


def test_a_low_saddle_reads_the_same_way_up():
    low = _res(LO - 8, _card("raise", "≈20 mm (±7)", "10 mm"))
    b = build(_prev(low), _res(LO - 4, _card("raise", "≈9 mm (±7)")))
    assert b["changed"] == "closer" and b["next"] == {"direction": "raise", "mm": 9}


def test_the_foot_is_taken_out_before_anything_is_said():
    # 4 deg straighter-to-bent, all of it the toe pointing 10 deg lower.
    now = _res(HI + 2, _card("lower"), ankle=117.0)
    b = build(_prev(HIGH), now)
    assert b["delta"] == 0.0 and b["foot_shift"] == 4.0 and b["changed"] == "not_moved"


@pytest.mark.parametrize("now", [
    _res(HI - 2, side="right"),
    _res(HI - 2, side="both"),
    _res(HI - 2, det="mediapipe_tasks"),
    _res(HI - 2, position="road_hoods"),
    _res(HI - 2, ankle=130.0),                                 # a lost foot
    _res(HI - 2, score_withheld={"reason": "quality_gate"}),
    _res(HI - 2, kind="photo"),
    _res(None),
    _res(HI - 1, _card("lower", "5mm", metric="ankle_at_bdc"), ankle=110.0, crank=None) | {"camera_side": "right"},
])
def test_clips_that_cannot_be_held_together_say_nothing(now):
    assert build(_prev(HIGH), now) is None


def test_nothing_to_answer_when_the_last_report_asked_for_nothing():
    assert build(_prev(_res(HI - 2)), _res(HI - 3)) is None
    assert build([], _res(HI - 3)) is None
    assert build(_prev(_res(HI - 1, _card("lower", "5mm", metric="ankle_at_bdc"))), _res(HI - 3)) is None


def test_another_crank_is_not_a_saddle_question():
    then = _res(HI + 6, _card("lower"), crank=172.5)
    assert build(_prev(then), _res(HI - 2, crank=165.0)) is None
    assert build(_prev(then), _res(HI - 2, crank=172.5))["changed"] == "in_range"


def test_an_unsteady_knee_answers_nothing():
    now = _res(HI - 2)
    now["sport_specific_metrics"]["diagnostics"] = {"bdc_tdc": {"steadiness": {"unsteady": True}}}
    assert build(_prev(HIGH), now) is None


def test_a_broken_digest_never_costs_the_report():
    r = _res(HI - 2)
    attach(r, [{"side": "left", "detector": RTM, "position": "triathlon", "card": {"metric": "knee_at_bdc", "mm": 5}}])
    assert "since_last" not in r


# ---- what a free reader gets ----

def test_free_gets_the_outcome_and_no_number():
    r = {**_res(HI + 3, _card("lower", "≈6 mm (±5)")), "status": "completed", "technique_score": 80}
    attach(r, _prev(HIGH))
    assert gate_for_access(r, ACCESS_FULL)["since_last"]["next"]["mm"] == 6
    for access in (ACCESS_TEASER, ACCESS_PREVIEW):
        assert gate_for_access(r, access)["since_last"] == {
            "previous_id": "h1", "previous_at": 1, "changed": "closer", "same": "unsure", "locked": True}
    assert "since_last" not in gate_for_access(_res(HI), ACCESS_TEASER)


# ---- the server's lookup ----

async def test_it_reads_this_athletes_clips_of_this_setup(db, make_user):
    me, other = await make_user(), await make_user()
    tt = Profile(user_id=me.id, name="TT", sport="bike", created_at_ms=1)
    db.add(tt)
    await db.commit()

    async def row(user, res, at, profile=None):
        db.add(Analysis(user_id=user.id, client_id=f"c{at}", created_at_ms=at, sport="bike", kind="video",
                        profile_id=profile, data={}, result=res))
        await db.commit()

    await row(me, HIGH, 1, tt.id)
    await row(me, _res(HI + 7, _card("lower")), 2)             # unfiled
    await row(me, _res(HI + 8, _card("lower"), position="road_hoods"), 3, tt.id)
    await row(me, _res(HI + 9, _card("lower"), score_withheld={"reason": "quality_gate"}), 4, tt.id)
    await row(other, _res(HI + 9, _card("lower")), 5)

    got = await load_previous(db, me, "triathlon", tt.id, None)
    assert [g["id"] for g in got] == ["c1"]
    assert got[0] == {**digest(HIGH), "id": "c1", "at": 1}     # the query reads what the result says
    assert build(got, _res(HI - 2))["changed"] == "in_range"
    assert await load_previous(db, other, "triathlon", tt.id, None) != got


def test_the_upload_and_the_rerun_carry_it():
    from app import main

    src = inspect.getsource(main.analyze_endpoint)
    assert "since_last.load_previous(" in src and '"previous_clips": previous_clips' in src
    assert "since_last.attach(safe, previous_clips)" in inspect.getsource(main._process_job)
    assert 'since_last.attach(safe, params.get("previous_clips"))' in inspect.getsource(main._process_recompute)


# ---- the app ----

def _fn(name: str) -> str:
    i = SPA.index(f"function {name}(")
    return SPA[i:SPA.index("\n}", i) + 2]


def _run(expr: str):
    num = SPA[SPA.index("const num = "):]
    src = "\n".join([num[:num.index("\n")], "const esc=s=>String(s), shortDate=()=>'Dec 12';",
                     _fn("sinceOf"), _fn("sinceText"), _fn("sinceHtml"), f"console.log(JSON.stringify({expr}));"])
    out = subprocess.run([NODE, "-e", src], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_the_block_asks_first_and_answers_after():
    b = json.dumps(build(_prev(HIGH), _res(HI + 3, _card("lower", "≈6 mm (±5)"))))
    asked = _run(f"sinceHtml({{}},{b},true)")
    assert "lower the saddle" in asked and "10 mm" in asked and "Knee at the bottom" not in asked
    done = _run(f"sinceHtml({{sinceAns:'yes'}},{b},true)")
    assert "closer, one more step" in done and "Lower it 6 mm, then film again" in done
    assert "Compare with Dec 12" in done


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_a_clip_of_the_same_day_is_not_called_by_its_date():
    s = json.dumps({"changed": "closer", "same": "unsure", "locked": True, "previous_at": 1797512000000})
    assert "changed since your last clip?" in _run(f"sinceHtml({{at:1797512000000+1700000}},{s},false)")
    assert "changed since Dec 12?" in _run(f"sinceHtml({{at:1797512000000+3*86400000}},{s},false)")


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
@pytest.mark.parametrize("changed", ["in_range", "near", "closer", "past", "away", "not_moved"])
def test_every_outcome_has_words_and_a_free_one_has_no_number(changed):
    import re

    for same in ("repeat", "unsure"):
        s = json.dumps({"changed": changed, "same": same, "locked": True, "previous_at": 1})
        for ans in ("yes", "no"):
            title, line = _run(f"sinceText({s},'{ans}')")
            for text in (title, line):
                assert text and "—" not in text and not text.endswith(".") and not re.search(r"\d", text)
            html = _run(f"sinceHtml({{sinceAns:'{ans}'}},{s},false)")
            assert "undefined" not in html and "°" not in html and " mm" not in html


def test_just_outside_says_what_the_report_says():
    from app.services.video_analysis.concern_hints import _JUST_OUTSIDE

    assert "film once more" in _JUST_OUTSIDE
    assert "Film once more before you move it again" in _fn("sinceText")


def test_it_replaces_the_compare_button_and_the_score_headline():
    assert "if(!prev||sinceOf(e)) return;" in _fn("renderCompareNext")
    assert "&&!answered ? teaserDelta(ctx) : null" in SPA
    assert SPA.index('id="sinceV"') < SPA.index('id="resultTop"')
    for host in ("sinceV", "sinceH"):
        assert f"renderSince('{host}'" in SPA
