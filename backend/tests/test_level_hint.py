"""The level hint under the bike table (Artur 2026-12-10).

Trunk and forearm are read against the picture's edge. On Artur's own
trainer the wheel axles sat 2.6 deg off it (front wheel on the floor, rear
on a direct-drive trainer). Marking both axles already re-reads them, with
the score and the plan (axle_level.py, 48c29f6), but it lived inside the
crank block. The report now asks once, under the table, and the editor opens
on the two wheel axles.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
NODE = shutil.which("node")


def _fn(name: str) -> str:
    i = SPA.index(f"function {name}(")
    return SPA[i:SPA.index("\nfunction ", i + 10)]


def _run(expr: str, *, file=True, crank=True):
    src = "\n".join([
        "const HOB_C=200, HOB_P=201, HOB_FA=202, HOB_RA=203, HOB_SN=204, HOB_ST=205;",
        f"const state={{file:{'{}' if file else 'null'}}};",
        "function hasClip(){" + _fn("hasClip").split("{", 1)[1],
        f"const auth={{tier:{repr('enthusiast') if crank else repr('starter')}}};",
        _fn("levelHintShown"), _fn("hobAxlesStatus"),
        f"console.log(JSON.stringify({expr}));",
    ])
    out = subprocess.run([NODE, "-e", src], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


RES = "{sport_type:'bike',sport_specific_metrics:{trunk_angle_avg:22}}"


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_a_bike_clip_not_yet_levelled_asks_once():
    assert _run(f"levelHintShown({RES})") is True


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
@pytest.mark.parametrize("res", [
    "{...R,level:{ref:'axles',front_up_deg:2.6}}",          # levelled already
    "{...R,hip_over_bb:{ref:'axles',tilt_deg:0.1}}",         # marked, and it was level
    "{...R,axles_marked:true}",                              # marked on a plan without the crank reading
    "{...R,sport_type:'run'}",
    "{...R,pair:true}",
    "{...R,score_withheld:{reason:'quality_gate'}}",
    "{...R,locked:{reason:'free'}}",
    "{sport_type:'bike',sport_specific_metrics:{}}",          # no trunk to level
])
def test_nothing_to_ask(res):
    assert _run(f"(()=>{{const R={RES};return levelHintShown({res});}})()") is False


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_only_where_the_axles_can_be_marked():
    assert _run(f"levelHintShown({RES})", file=False) is False       # the clip is gone from this browser
    assert _run(f"levelHintShown({RES})", crank=False) is False      # the free plan adjusts no points


@pytest.mark.skipif(NODE is None, reason="node runs the SPA's own functions")
def test_the_editor_walks_the_axles_first():
    none = _run("hobAxlesStatus({[HOB_C]:{set:true,auto:'chainring'}},false)")
    assert none.startswith("Drag FRONT onto the front wheel axle") and "where the frame meets the trainer" in none
    no_c = _run("hobAxlesStatus({[HOB_C]:{set:false},[HOB_FA]:{set:true},[HOB_RA]:{set:true}},false)")
    assert "CRANK ring" in no_c
    done = _run("hobAxlesStatus({[HOB_C]:{set:true,auto:'chainring'},[HOB_FA]:{set:true},[HOB_RA]:{set:true}},false)")
    assert "found for you" in done and "read level" in done
    for t in (none, no_c, done):
        assert "—" not in t


def test_the_hint_sits_under_the_table_and_opens_the_axles():
    i = SPA.index('<tbody id="measRows"></tbody>')
    assert SPA.index('id="levelHint"', i) - i < 200
    assert "renderTiles(tiles);\n  renderLevelHint(r);" in SPA
    assert "vedOpen('bike', b.dataset.hobMark==='axles'?{axles:true}:undefined)" in SPA
    assert 'data-hob-mark="axles"' in _fn("renderLevelHint")
    # Measure waits for both wheels in this mode; P and the saddle stay off the picture.
    assert "(ved.axles&&!wheels)" in _fn("vedStatus")
    assert "if(ved.axles) [HOB_P,HOB_SN,HOB_ST]" in _fn("vedBikeStart")
    assert "ved.axles=false" in _fn("vedClose")
