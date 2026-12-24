"""Analyze as drawn (Analyze / AnalyzePhone boards, step 5 of the redesign).

What the port must keep honest, not how it looks:

* the GO card ticks only what capture_check measured -- the athlete found
  and, on a clip, tall enough in the frame. The board's "Side view" and
  "Camera is steady" are not checked by anything, so they are not claimed;
* "Details" closes the setup card, outside step 03, because step 03 hides for
  a photo and a photo has details too;
* the trust lines sit under the guide and keep "in the app" (the landing runs
  the ad pixel);
* the bar beside the button shows what is LEFT, and only once the server has
  said so.
"""
from __future__ import annotations

from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
SPA = (STATIC / "index.html").read_text(encoding="utf-8")
CSS = (STATIC / "app.css").read_text(encoding="utf-8")
UPLOADER = SPA[SPA.index('<section id="uploader"'):SPA.index('<section id="progress"')]


def _fn(name):
    i = SPA.index(f"function {name}(")
    return SPA[i:SPA.index("\n}\n", i)]


def test_go_ticks_only_what_the_check_measures():
    passed = _fn("capPassed")
    assert "In shot" in passed and "Big enough in the frame" in passed
    for claim in ("Side view", "steady", "Steady"):
        assert claim not in passed, f"GO claims {claim!r}, which capture_check never checks"
    card = _fn("renderCapCheck")
    assert "c.verdict==='go'" in card and "cc-ok" in card
    # The corners turn green from the same verdict.
    assert "fp.dataset.cc=c.verdict" in card
    assert '.filepreview[data-cc="go"]' in CSS


def test_details_close_the_setup_card_not_step_three():
    setup = UPLOADER[UPLOADER.index('<div class="upsetup">'):UPLOADER.index("<!-- /upsetup -->")]
    assert 'id="stepDetails"' in setup
    film = UPLOADER[UPLOADER.index('id="stepFilm"'):UPLOADER.index('id="stepWho"')]
    assert 'id="stepDetails"' not in film, "step 03 hides for a photo; Details would go with it"


def test_trust_lines_sit_under_the_guide_and_stay_scoped():
    assert UPLOADER.index('id="capguide"') < UPLOADER.index('class="trustrow"')
    assert "No ad trackers in the app" in UPLOADER
    assert "—" not in UPLOADER[UPLOADER.index('class="trustrow"'):]


def test_the_bar_shows_what_is_left_once_the_server_said_so():
    quota = _fn("renderQuota")
    assert "q.remaining/q.limit" in quota
    assert "auth&&q&&q.limit" in quota, "the bar must not show a guessed allowance"


def test_the_choices_are_named_where_they_are():
    note = _fn("scanNote")
    assert "footageFirst()?'below':'on the left'" in note
    assert "—" not in note


def test_analyze_review_2026_11_20():
    """One promise for the wait, the measured one (PostHog, 30 days: video
    median 78 s, 80th percentile 111 s); one level of folding under the setup;
    the tab bar's markup in the order it is seen; US spelling on the screen.
    Since 2026-12-05 (Artur) the screen has no lede and no "What are we
    analyzing?" head: the wait is promised once, on the button's hint."""
    assert "One side-view clip, about 1–2 minutes to a report" not in UPLOADER
    assert "20–90 seconds" not in SPA and "usually takes <b>1–2 min</b>" in SPA
    assert '<div class="ustep-details" id="stepDetails">' in UPLOADER and "<details class=\"ustep-details\"" not in UPLOADER
    bar = SPA[SPA.index('<nav class="botnav"'):SPA.index("</nav>", SPA.index('<nav class="botnav"'))]
    order = [bar.index(f'id="{i}"') for i in ("botHome", "botHistory", "botAnalyze", "botProgress", "botMore")]
    assert order == sorted(order)
    assert "body.authed #botHistory{order" not in CSS
    assert "What are we analyzing?" not in UPLOADER and "analysing" not in UPLOADER.split("<!--")[0]


def test_upload_screen_tidy_2026_12_24():
    """Artur 2026-12-24: tiles carry a name and nothing else, bike on the left
    and run on the right; the clip's reading is said once, over the button;
    a landscape clip gets a tip, not a warning."""
    tiles = UPLOADER[UPLOADER.index('id="whatSeg"'):UPLOADER.index('id="modeSeg"')]
    order = [tiles.index(f'data-what="{w}"') for w in ("bike-video", "run-video", "bike-photo", "run-photo", "swim")]
    assert order == sorted(order)
    # one exception, asked for the same day: the swim tile says what it costs
    assert tiles.count("<small") == 1 and '<small id="whatSwimNote"></small>' in tiles
    assert "'from '+notesPrice()" in _fn("syncSwimTile") and "syncSwimTile();" in _fn("renderAuth")
    assert "Files the report under" not in SPA

    note, line = _fn("scanNote"), _fn("syncSetupSummary")
    assert "From the " not in note and "state.detected=kind==='done'" in note
    assert "Auto-detected: " in line and "Change it" in line
    assert "Auto-detect side" not in line

    check = _fn("checkClip")
    assert "{s:'tip',guide:true,t:'Landscape is fine, upright is better.'}" in check
    assert ".preflight li.pf-tip{" in CSS


def test_a_hand_made_choice_is_not_called_detected():
    what = SPA[SPA.index("$('#whatSeg').addEventListener"):SPA.index("function syncWhatTiles(")]
    pos = SPA[SPA.index("$('#positionSeg').addEventListener"):SPA.index("syncPosCat();\n/* Camera-side")]
    assert "if(!autoClicking){ state.userSet.what=true; state.detected=false; }" in what
    assert pos.index("if(!autoClicking) state.detected=false;") < pos.index("readyHint();")
