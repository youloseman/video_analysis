"""A saved report shows the clip once: the player in the frame's place (2026-12-03).

Artur, with a screenshot of a saved report: the still frame beside Findings and
the "Annotated overlay" player under it "повторяют друг друга ... убрать просто
картинку, оставить плеер, и диапазоны Findings перенести в блок плеера справа".

While the clip is kept the player stands beside Findings and the still frame
steps aside. A photo, a gated report or a clip past its retention has no
overlay to play, so the frame is what is shown, as before.
"""

from __future__ import annotations

import re

from conftest import read_app_css, read_spa

SPA = read_spa()
CSS = read_app_css()


def _fn(name: str) -> str:
    m = re.search(r"(?:async )?function " + name + r"\(.*?\n}\n", SPA, re.S)
    assert m, f"{name} is gone"
    return m.group(0)


def test_the_player_sits_in_the_top_grid_before_findings():
    page = SPA[SPA.index('<section id="historyDetail"'):]
    top = page[page.index('<div class="result-top">'):page.index('<div id="hdBilateral">')]
    assert top.index('id="hdVideos"') < top.index('class="hd-still"') < top.index('id="hdFindings"')
    assert page.count('id="hdVideos"') == 1


def test_the_frame_steps_aside_only_when_there_is_an_overlay_to_play():
    fn = _fn("renderHistoryVideos")
    # cleared on every open, before any of the reasons to show nothing
    assert fn.index("top.classList.remove('has-overlay')") < fn.index("if(!e || e.kind!=='video'")
    # set only once the server has answered with at least one overlay
    assert fn.index("if(!sides.length) return;") < fn.index("top.classList.add('has-overlay')")
    assert ".result-top.has-overlay > .hd-still{display:none}" in CSS


def test_an_empty_slot_takes_no_room_and_paper_gets_the_frame_back():
    assert ".result-top > #hdVideos:empty{display:none}" in CSS
    assert ("@media print{.result-top.has-overlay > .hd-still{display:block}"
            ".result-top.has-overlay > #hdVideos{display:none}}") in CSS
    # no frame and no overlay: Findings takes the row; with an overlay it stays beside the player
    assert "#historyDetail .result-top:not(.has-overlay):has(#hdImgWrap.hidden) > #hdFindings{grid-column:1/-1}" in CSS
