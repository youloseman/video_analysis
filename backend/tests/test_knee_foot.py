"""Two clips' knees compared with the foot taken out (crank test 2026-12-10).

The numbers are Artur's: IMG_7144 and IMG_7145, one setup (172.5 mm cranks,
saddle 13 cm, left side), filmed a minute apart with the rider and camera
unmoved. The knee at the bottom read 142.7 and 136.2, 6.5 deg apart, and the
ankle angle 105.7 and 117.0: the toe pointed further down in the second clip.
Read raw, the pair says the saddle moved; with 0.4 deg of knee per degree of
ankle taken out it moved 2.0 deg, under the 3 deg the method can tell apart.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.services.report_pdf import changes_since, render_report_html
from app.services.video_analysis.biomechanics.knee_foot import ankle_of, knee_foot_shift
from tests.test_report_pdf_verdicts import _bike_plan

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")

KNEE = {"field": "knee_at_bdc", "label": "Knee at the bottom", "unit": "°", "band": (138, 145)}


def test_the_foot_is_worth_four_tenths_of_a_degree_of_knee():
    assert knee_foot_shift(105.7, 117.0) == 4.5
    assert knee_foot_shift(117.0, 105.7) == -4.5


def test_no_shift_without_both_ankles_or_under_a_degree():
    assert knee_foot_shift(None, 117.0) == 0.0
    assert knee_foot_shift(110.0, None) == 0.0
    assert knee_foot_shift(110.0, 112.0) == 0.0     # 0.8 deg: the raw change, to a rounding


def test_a_foot_the_model_lost_is_not_a_foot_that_moved():
    # IMG_7154: toe on the floor, ankle on the crank. A jump past 20 deg is that.
    assert knee_foot_shift(100.0, 125.0) == 0.0


def test_the_ankle_comes_from_a_video_result_only():
    assert ankle_of({"sport_specific_metrics": {"ankle_at_bdc": 117.0}}) == 117.0
    assert ankle_of({"kind": "photo", "sport_specific_metrics": {"ankle_at_bdc": 117.0}}) is None
    assert ankle_of({}) is None and ankle_of(None) is None


def test_one_unchanged_setup_is_no_longer_read_as_a_saddle_change():
    now = [{**KNEE, "value": 136.2, "status": "warn"}]
    then = [{**KNEE, "value": 142.7, "status": "good"}]
    assert changes_since(now, then)                      # raw: 6.5 deg, "moved"
    assert changes_since(now, then, knee_shift=knee_foot_shift(105.7, 117.0)) == []


def test_a_real_change_the_foot_hid_is_seen():
    # Saddle down, toe lifted: raw 2 deg (noise), the saddle's share 6.
    now = [{**KNEE, "value": 138.0, "status": "good"}]
    then = [{**KNEE, "value": 140.0, "status": "good"}]
    assert changes_since(now, then) == []
    moved = changes_since(now, then, knee_shift=-4.0)
    assert moved and moved[0]["then"] == "140°" and moved[0]["now"] == "138°"   # printed as measured


def test_other_rows_never_take_the_shift():
    row = {"field": "trunk_angle_avg", "label": "Trunk", "unit": "°", "band": (40, 55)}
    assert changes_since([{**row, "value": 45.0, "status": "good"}],
                         [{**row, "value": 47.0, "status": "good"}], knee_shift=-4.0) == []


def _pair(knee_then, ankle_then, knee_now, ankle_now):
    def res(k, a):
        r = _bike_plan()
        r["sport_specific_metrics"] = {**r["sport_specific_metrics"], "knee_at_bdc": k}
        if a is not None:
            r["sport_specific_metrics"]["ankle_at_bdc"] = a
        return r
    return res(knee_now, ankle_now), {"previous": {"filmed": "10 Dec 2026", "result": res(knee_then, ankle_then)}}


def test_the_report_since_card_reads_the_knee_without_the_foot():
    now, meta = _pair(142.7, 105.7, 136.2, 117.0)
    assert "Nothing moved beyond the method" in render_report_html(now, meta)
    now, meta = _pair(142.7, None, 136.2, None)            # clips saved before the ankle was kept
    assert "1 measurement moved" in render_report_html(now, meta)


# ---- the app: the same rule, run in node from the shipped page ----

def _fn(name: str) -> str:
    i = SPA.index(f"function {name}(")
    return SPA[i:SPA.index("\nfunction ", i + 10)]


def _line(start: str) -> str:
    i = SPA.index(start)
    return SPA[i:SPA.index("\n", i)]


def _run(expr: str):
    src = "\n".join([
        "const esc=s=>String(s);",
        _line("const num = "), _line("const KNEE_PER_ANKLE="), _line("const bikeVid="),
        _fn("kneeFootRaw"), _fn("kneeFootShift"), _fn("kneeFootNote"), _fn("distOut"), _fn("metricDelta"), _fn("cmpDbRow"),
        "const A={sport:'bike',kind:'video',trends:{knee:142.7,ankle:105.7}};",
        "const B={sport:'bike',kind:'video',trends:{knee:136.2,ankle:117.0}};",
        f"console.log(JSON.stringify({expr}));",
    ])
    out = subprocess.run([NODE, "-e", src], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_the_app_takes_the_same_shift():
    assert _run("kneeFootShift(A,B)") == 4.5
    assert _run("kneeFootShift({...A,kind:'photo'},B)") == 0
    assert _run("kneeFootShift({sport:'bike',kind:'video',trends:{knee:140}},B)") == 0


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_compare_keeps_both_readings_and_calls_the_change_noise():
    row = _run("cmpDbRow('Knee angle','°',142.7,136.2,[138,145],false,3,1,kneeFootShift(A,B))")
    assert "142.7°" in row and "136.2°" in row
    assert "within measurement error" in row
    raw = _run("cmpDbRow('Knee angle','°',142.7,136.2,[138,145],false,3,1,0)")
    assert "within measurement error" not in raw


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_compare_says_in_one_line_what_the_foot_did():
    note = _run("kneeFootNote(A,B)")
    assert note.startswith("Knee at the bottom: your toe pointed 11° further down in the After clip")
    assert "bends the knee about 4.5°" in note and "—" not in note and not note.endswith(".")
    assert "straightens" in _run("kneeFootNote(B,A)")


def test_every_comparison_of_the_knee_reads_through_it():
    for where in ("function cmpHeadline(", "function formTiles(", "function thenChanges("):
        i = SPA.index(where)
        assert "kneeFootShift(" in SPA[i:SPA.index("\nfunction ", i + 10)], where
    assert "m.key==='knee'?kneeSh:0" in SPA and "put('ankle',s.ankle_at_bdc)" in SPA


def test_the_ai_progress_read_gets_the_same_number():
    from app.services.video_analysis.llm_recommendations import _progress_data_block

    block = _progress_data_block("bike", {"score": 95, "trends": {"knee": 142.7, "ankle": 105.7}},
                                 {"score": 92, "trends": {"knee": 136.2, "ankle": 117.0}})
    assert "- Knee angle (deg): 142.7 -> 136.2" in block
    assert "foot's share taken out: -2.0 deg" in block and "11 deg further down" in block
    plain = _progress_data_block("bike", {"trends": {"knee": 142.7}}, {"trends": {"knee": 136.2}})
    assert "foot's share" not in plain
