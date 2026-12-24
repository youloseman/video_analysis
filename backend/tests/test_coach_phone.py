"""The coach area on a phone, after Artur asked how it looks there (2026-12-03).

A demo squad on 390 and 360 px showed: the athlete page wider than a 360 px
screen (its menu and "Mark as new" past the edge), a bike photo's top-of-stroke
knee under "Knee BDC", "no clip 16 d" beside the score of that clip, an
attention line that read "Race in 11 days Jonas Weber no clip for 16 d", the
bottom bar lighting History or More for the Squad's own screens, and taps
smaller than a thumb.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_coach_spa import SPA, fn

CSS = (Path(__file__).resolve().parents[1] / "app" / "static" / "app.css").read_text(encoding="utf-8")
node = shutil.which("node")


def _lite() -> str:
    """renderSquadLite takes a destructured object, which fn() cannot brace-count."""
    return SPA[SPA.index("function renderSquadLite("):SPA.index("// Turning a tablet or resizing across the phone line")]


@pytest.mark.skipif(not node, reason="node is not installed")
def test_a_bike_photo_names_the_dead_centre_it_caught():
    script = (
        "const PHOTO_PHASED=new Set(['knee','hip','pelvic_ratio']);\n" + fn("photoPhase") + "\n" + fn("squadLabel") + "\n"
        "const K={key:'knee',label:'Knee BDC'}, H={key:'hip',label:'Hip TDC'};\n"
        "const top={sport:'bike',kind:'photo',phase:'tdc'}, bottom={sport:'bike',kind:'photo',trendOpt:{knee:[138,145]}},"
        " clip={sport:'bike',kind:'video'};\n"
        "console.log(JSON.stringify([squadLabel(top,K),squadLabel(top,H),squadLabel(bottom,K),squadLabel(bottom,H),"
        "squadLabel(clip,K),squadLabel(clip,H)]));"
    )
    out = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    assert out == ["Knee TDC", "Hip TDC", "Knee BDC", "Hip BDC", "Knee BDC", "Hip TDC"]
    assert "${esc(squadLabel(e,m))}" in fn("sqlTiles")
    assert 'data-l="${esc(lbl)}"' in fn("squadCell") and 'class="sq-ph"' in fn("squadCell")


def test_the_phone_squad_says_the_last_clip_age_and_one_sentence_of_attention():
    chip = fn("sqlChip")
    assert ">${age} d ago<" in chip and "no clip ${age} d" not in chip
    home = fn("renderSquadHome")
    assert 'data-line="${esc(name)}: ${tag.charAt(0).toLowerCase()+tag.slice(1)}, ${why}"' in home
    lite = _lite()
    assert "data-line=\"([^\"]*)\"" in lite and "<small>${firstAtt}</small>" in lite
    # Dates without the clock: the time pushed the date itself out of the row.
    assert "fmtWhen" not in lite and "fmtWhen" not in fn("sqlSub")


def test_an_athlete_with_no_clip_shows_a_figure_not_a_black_box():
    assert "thumbMarkup(e,''):NO_CLIP_THUMB" in _lite()
    assert '`<div class="hthumb">${NO_CLIP_THUMB}</div>`' in fn("renderSquadHome")
    assert "const NO_CLIP_THUMB='<span class=\"hthumb-none\">" in SPA


def test_the_squads_own_screens_light_the_squad_tab():
    nav = fn("syncActiveNav")
    assert "['athletes','athletedetail','batch'].includes(name)" in nav
    assert "['historydetail','savedresult'].includes(name)&&state.navSquadClip" in nav and "squadSide ? '#botHome'" in nav
    assert "state.navSquadClip=hasCoachPlan()&&e.athleteId!=null; syncActiveNav(document.body.dataset.state);" in SPA


def test_nothing_past_the_edge_at_360_and_taps_a_thumb_can_hit():
    phone = re.search(r"/\* Coach area on a phone \(2026-12-03\).*?\n\}", CSS, re.S).group(0)
    assert ".ad-more .pc-menu-list{left:auto;right:0}" in phone
    assert ".ad-clip-seen{white-space:normal;flex-wrap:wrap" in phone
    assert ".ad-racelist .p-copy{min-width:40px;min-height:40px" in phone
    assert ".cnote-cues button{min-height:40px" in phone
    assert "<span>seen ${esc(shortDate(e.reviewedAt))}</span>" in SPA


def test_the_note_card_has_no_rule_over_a_hidden_review():
    assert "#historyDetail .cr-main > .block.hidden + .block{margin-top:0;padding-top:0;border-top:0}" in CSS


def test_my_technique_is_a_house_button_not_a_browser_link():
    empty = fn("renderSquadHome")
    assert '<button type="button" class="btn-inline" onclick="state.squadMe=true;openDashboard()">My technique</button>' in empty
    assert '<a href="#" onclick="event.preventDefault();state.squadMe=true;openDashboard()">' not in empty
