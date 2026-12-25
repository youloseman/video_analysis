"""The tools under the player of a report: the editor's window and the door to
the interactive board (Artur 2026-12-24)."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.conftest import read_spa

SPA = read_spa()
STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
CSS = (STATIC / "app.css").read_text(encoding="utf-8")
WB = (STATIC / "workbench.js").read_text(encoding="utf-8")


def fn(name: str) -> str:
    i = SPA.index(f"function {name}(")
    return SPA[i:SPA.index("\nfunction ", i + 1)]


def test_both_editors_can_fill_the_screen_and_zoom():
    assert SPA.count("data-ed-full") >= 2 and SPA.count("data-ed-zoom") >= 2
    assert "Escape" in SPA[SPA.index("function edFull("):SPA.index("function edPan(") + 2500]
    assert ".is-full" in CSS


def test_every_report_has_the_door_to_the_board():
    assert 'id="boardBtnHost"' in SPA and "Open the board" in fn("renderBoardDoor")
    assert "host.innerHTML=''; if(blk) blk.classList.add('hidden')" in fn("renderBoardDoor")
    assert "!!auth.workbench" in fn("wbCanOpen")


def test_the_door_is_a_block_of_its_own_not_a_button_in_a_caption():
    """Under the player it read as one more small button beside Download."""
    assert '<div class="block hidden" id="boardBlock">' in SPA
    assert SPA.index('id="boardBlock"') < SPA.index('id="aeroBlock"')
    # Loud in the block, small beside Back on a saved report.
    assert "blk?'btn-primary':'btn-ghost btn-sm'" in fn("renderBoardDoor")
    # And a stop on the report's table of contents.
    assert "['boardBlock','Board']" in SPA
    assert "#boardBlock .board-door" in CSS


def test_back_from_the_board_is_the_report_it_was_opened_on():
    """The browser's Back used to skip the report: the board was not a place in
    the history, so Back left for whatever came before both."""
    assert "workbench:     (e) =>" in SPA
    assert "setState('workbench',{route:{id:e.id}});" in SPA
    assert "if(entry.v!=='workbench'&&window.FlappWorkbench) window.FlappWorkbench.close(true);" in SPA
    assert "if (quiet !== true) WB.back();" in WB


@pytest.mark.skipif(shutil.which("node") is None, reason="node runs the SPA's own functions")
def test_the_far_side_is_never_filled_from_a_clip_of_the_same_side():
    src = """
      const E=(id,cameraSide,at)=>({id,kind:'video',angleStats:{},sport:'bike',position:'triathlon',cameraSide,at});
      let H=[E('a','left',1),E('b','left',2)]; const loadHist=()=>H;
    """ + fn("findPairedEntry") + """
      const none=findPairedEntry('bike','triathlon','left','a'); H.push(E('c','right',0));
      console.log(JSON.stringify([none, findPairedEntry('bike','triathlon','left','a').id]));
    """
    out = subprocess.run([shutil.which("node"), "-e", src], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert json.loads(out.stdout) == [None, "c"], out.stderr
