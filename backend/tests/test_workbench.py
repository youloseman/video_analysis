"""The Workbench board: who may open it, and what it is served from.

Stage W0 of docs/WORKBENCH_PLAN_RU.md. Three things can ship broken here and
still look right in a browser, so each gets a test:

* the gate opening for everybody. The board is Artur's pilot -- the default is
  admin alone, and a plan check that reads "Full and up" from day one would
  hand it to every paying athlete;
* the board's script riding inside index.html after all, which is the one thing
  the separate file exists to prevent;
* the scrubbing proxy being built for anyone who asks. It is 2 s of ffmpeg and
  ~4.6 MB of a 4.8 GB volume per clip, and the URL is handed out by
  /me/analyses/{id}/overlays, so the gate has to be on the OWNER rather than on
  whoever holds the media token.
"""

from __future__ import annotations

import dataclasses
import time
import uuid

import pytest

from app.core import config as config_mod
from app.core.config import settings
from app.models.user import (
    TIER_ADMIN,
    TIER_COACH,
    TIER_ENTHUSIAST,
    TIER_FULL,
    TIER_STARTER,
    User,
    workbench_access,
)
from tests.conftest import read_app_css, read_spa


def _settings(monkeypatch, **over):
    monkeypatch.setattr(config_mod, "settings", dataclasses.replace(settings, **over))


def _user(tier: str, email: str = "a@b.c") -> User:
    return User(email=email, password_hash="x", tier=tier)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def test_the_pilot_default_is_admin_alone(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=())
    assert workbench_access(_user(TIER_ADMIN)) is True
    for tier in (TIER_STARTER, TIER_ENTHUSIAST, TIER_FULL, TIER_COACH):
        assert workbench_access(_user(tier)) is False, tier


def test_widening_to_full_and_up_is_a_setting_not_a_deploy(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("full", "coach", "admin"))
    assert workbench_access(_user(TIER_FULL)) is True
    assert workbench_access(_user(TIER_COACH)) is True
    assert workbench_access(_user(TIER_ADMIN)) is True
    # Still not the plans below it.
    assert workbench_access(_user(TIER_ENTHUSIAST)) is False
    assert workbench_access(_user(TIER_STARTER)) is False


def test_one_named_account_gets_in_without_opening_their_plan(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=("mike@fit.cc",))
    assert workbench_access(_user(TIER_ENTHUSIAST, "mike@fit.cc")) is True
    # Case and spacing come from a Railway variable typed by hand.
    assert workbench_access(_user(TIER_ENTHUSIAST, "  MIKE@fit.cc ")) is True
    assert workbench_access(_user(TIER_ENTHUSIAST, "someone@else.cc")) is False


def test_an_account_without_an_email_is_not_let_in_by_the_allowlist(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=("",))
    assert workbench_access(_user(TIER_FULL, "")) is False


def test_the_env_parser_drops_a_tier_that_is_not_one(monkeypatch):
    monkeypatch.setenv("VA_WORKBENCH_TIERS", "full, nonsense ,ADMIN")
    monkeypatch.setenv("VA_WORKBENCH_EMAILS", " A@B.c , ,d@e.f ")
    s = config_mod._load_settings()
    assert s.workbench_tiers == ("full", "admin")
    assert s.workbench_emails == ("a@b.c", "d@e.f")


# ---------------------------------------------------------------------------
# The front end
# ---------------------------------------------------------------------------

def test_the_board_code_is_not_inlined_in_the_shell():
    spa = read_spa()
    # The door is in the document...
    assert "openWorkbench" in spa
    assert 'id="workbench"' in spa
    assert "/workbench.js" in spa
    # ...the board is not. These live in workbench.js and nowhere else; if they
    # ever appear here, the file split has quietly been undone.
    assert "FlappWorkbench = {" not in spa
    assert "function zoomAt(" not in spa


def test_the_shell_carries_a_version_token_for_the_board_script():
    # Replaced per build in main._render_shell; the app refuses to append a
    # query when it still reads as the token, so a missing replacement serves
    # an unversioned (revalidating) URL rather than a broken one.
    assert 'content="__WB_V__"' in read_spa()


def test_the_board_is_styled_by_app_css_not_by_the_board_script():
    css = read_app_css()
    for cls in (".wb-stage", ".wb-canvas", ".wb-inspector", ".wb-tbl"):
        assert cls in css, cls


def test_nothing_offers_the_board_to_an_account_it_is_closed_for():
    spa = read_spa()
    # wbCanOpen is the single answer the button, the route and the open() path
    # all ask. Three call sites, one rule.
    assert spa.count("wbCanOpen(") >= 3
    assert "auth.workbench" in spa


def read_board() -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / "app" / "static" / "workbench.js").read_text(
        encoding="utf-8")


def test_the_board_script_is_valid_standalone_javascript():
    # It is loaded with a <script src>, so a stray `export` or a `const` at the
    # top level clashing with the app would only show up in a browser.
    js = read_board()
    assert js.lstrip().startswith("/*")
    assert "window.FlappWorkbench" in js
    assert "export " not in js
    # The board reads the host API and nothing else off the window.
    assert "window.FLAPP_WB" in js


# ---------------------------------------------------------------------------
# W1: the fitter's own measurements
#
# The board stopped being a viewing window here (Artur, 2026-12-24: "it should
# be a tool in a fitter's hands"). Three things in this layer are quiet enough
# to break without anybody noticing in a browser, so each gets a test.
# ---------------------------------------------------------------------------

def test_every_tool_the_rail_offers_is_one_the_board_implements():
    """The rail and the board agree on the list, in both directions.

    A button with no handler looks like a working tool that does nothing.
    """
    import re

    spa, js = read_spa(), read_board()
    rail = set(re.findall(r'class="wb-tool[^"]*" id="wbTool\w+" data-tool="(\w+)"', spa))
    assert rail == {"select", "point", "ruler", "angle", "plumb", "level", "scale", "joints"}
    # NEEDS says how many anchors each kind takes. Select is the hand and
    # joints edits the measurement itself; neither draws an object.
    needs = re.search(r"var NEEDS = \{([^}]*)\}", js).group(1)
    kinds = set(re.findall(r"(\w+):", needs))
    assert kinds == rail - {"select", "joints"}
    # Every tool answers a key, and the keys do not collide.
    keys = re.search(r"var TOOL_KEYS = \{(.*?)\};", js, re.S).group(1)
    pairs = re.findall(r"(\w+): '(\w+)'", keys)
    assert {t for _, t in pairs} == rail
    assert len({k for k, _ in pairs}) == len(pairs)


def test_a_measurement_is_stored_as_what_it_is_anchored_to():
    """The point of the whole stage: an object, not a number.

    A board that stored the millimetres it read on frame 12 would be a
    screenshot with lines on it -- the number has to be recomputed on every
    frame, which is only possible if what it is anchored to is what was saved.
    """
    js = read_board()
    assert "function objValue(" in js
    assert "function anchorXY(" in js
    # The stored shape: {j: landmarkIndex} rides the athlete, {x, y} stays put.
    assert "a.j != null" in js
    assert "function objStats(" in js


def test_lengths_and_angles_are_computed_in_aspect_corrected_units():
    """Normalized x and y carry different scales; u-space is what fixes it.

    Reading an angle straight off normalized coordinates is wrong by the
    picture's aspect ratio (on a 16:9 clip, badly), and a length taken in
    pixels would change the moment the board falls back from the 720p proxy to
    the stored 1080p clip. Both go through toU.
    """

    js = read_board()
    assert "function toU(p) { return p ? [p[0] * aspect(), p[1]] : null; }" in js
    body = js.split("function objValue(o, rec) {")[1].split("function fmtValue(")[0]
    # Every anchor in there is lifted into u-space before any arithmetic.
    assert "toU(anchorXY(a, rec))" in body
    assert "anchorXY(a, rec)[0]" not in body


def test_millimetres_are_never_invented_without_a_scale():
    """No scale set means no millimetres -- a dash, not a guess.

    Decided in the plan ("without calibration, degrees only"): a fitter who
    reads 142 mm off a board that quietly assumed a scale would move a saddle
    on it.
    """
    js = read_board()
    assert "function mmPerU(" in js
    assert "unit: 'u'" in js          # a length with no scale is not readable
    assert "if (val.unit === 'mm')" in js


def test_the_scale_line_cannot_ride_a_joint():
    """A scale anchored to the athlete would breathe with the pedal stroke.

    Every length on the board is divided by it, so it is the one object whose
    handles stay in the picture.
    """
    js = read_board()
    assert "kind !== 'scale'" in js       # placing
    assert "o.kind !== 'scale'" in js     # dragging a handle later
    # And one scale only: two would make "millimetres" mean two things at once.
    assert "x.kind !== 'scale'" in js


def test_the_board_keeps_an_undo_stack():
    js = read_board()
    assert "function undo(" in js and "function redo(" in js
    assert "UNDO_MAX" in js
    assert "e.key === 'z'" in js


def test_the_tool_layer_is_styled_by_app_css():
    css = read_app_css()
    for cls in (".wb-tool", ".wb-tools", ".wb-scalerow", ".wb-stage.is-drawing"):
        assert cls in css, cls


# ---------------------------------------------------------------------------
# W2: moving a joint from the board
# ---------------------------------------------------------------------------

def test_the_board_asks_the_server_which_joints_may_be_moved():
    """Never a list of its own.

    Which points count is the near side the report reads
    (corrections.DRAGGABLE_LANDMARKS), and the server decides it per clip. A
    board carrying its own copy would let a fitter move a far-side point that
    changes nothing, or miss one that does.
    """
    js = read_board()
    assert "'landmarks'" in js
    assert "j.draggable || []" in js
    assert "J.rounds = j.rounds_left" in js


def test_a_joint_move_is_the_same_correction_the_athletes_editor_sends():
    """One contract, two ways in.

    The server applies a constant offset per landmark to every frame and
    re-measures from the stored frames. The board posts exactly that shape --
    if it ever invents its own, the two editors drift apart and only one of
    them matches what the report says was moved.
    """
    js = read_board()
    body = js.split("async function jedApply() {")[1].split("async function jedResetServer")[0]
    for field in ("landmark:", "dx:", "dy:", "frame_idx:"):
        assert field in body, field
    assert "'corrections'" in body
    assert "method: 'POST'" in body
    # And the offsets are normalized picture units, not canvas pixels: the
    # board is zoomed, so a pixel here is not a pixel in the clip.
    assert "(vv.videoWidth * view.k)" in js
    assert "(vv.videoHeight * view.k)" in js


def test_a_re_measure_reloads_what_the_board_and_the_app_are_showing():
    """The clip was measured again, so every number on screen is stale.

    Both have to move: the board's own timeline, and the saved entry the app
    holds -- otherwise Back shows the report from before the correction.
    """
    js = read_board()
    assert "async function jedReload()" in js
    assert "WB.applyResult" in js
    assert read_spa().count("applyResult:async(e,result)=>") == 1
    # Order matters: the row takes the new result first, because the timeline
    # endpoint is built from the row.
    poll = js.split("function jedPoll(")[1]
    assert poll.index("WB.applyResult") < poll.index("await jedReload()")


def test_an_unsent_joint_move_shows_on_every_number_at_once():
    """A drag has to move the skeleton, the fitter's rulers and the angles.

    They all read pointsAt, which is where the pending offset is added -- one
    place, so nothing can be left drawing the old position.
    """
    js = read_board()
    body = js.split("function pointsAt(rec) {")[1].split("\n  }")[0]
    assert "pend[k]" in body
    assert "p[0] + d.dx" in body


def test_the_joints_panel_is_styled_and_only_up_in_joints_mode():
    assert ".wb-joints" in read_app_css()
    js = read_board()
    assert "box.classList.toggle('hidden', B.tool !== 'joints')" in js


# ---------------------------------------------------------------------------
# W3: the readings, their evidence, and the fitter's own ranges
# ---------------------------------------------------------------------------

def test_one_answer_to_which_band_a_series_is_graded_against():
    """The pairing lives with the bands, not in whoever needs it.

    Three surfaces ask it -- the evidence behind a range, a fitter's own
    range, and the timeline the board reads -- and a per-surface guess from
    the key's suffix is how two of them end up disagreeing.
    """
    from app.services.video_analysis.biomechanics.cycling_positions import (
        band_field_for,
    )

    assert band_field_for("left_knee") == "knee_at_bdc"
    assert band_field_for("right_knee") == "knee_at_bdc"
    assert band_field_for("trunk_angle") == "trunk_angle_avg"
    assert band_field_for("left_forearm_tilt") == "forearm_tilt_avg"
    assert band_field_for("nothing_like_it") is None
    # And the names it answers with are the ones the evidence is filed under.
    from app.services.video_analysis.biomechanics.band_evidence import EVIDENCE

    filed = {field for (_sport, _pos, field) in EVIDENCE}
    for key in ("left_knee", "left_hip", "trunk_angle", "left_elbow",
                "left_shoulder", "left_forearm_tilt"):
        assert band_field_for(key) in filed, key


def test_a_record_stored_before_the_pairing_still_gets_it():
    """Artur's pilot runs on clips measured before this shipped.

    The field is filled in on the way out, from the same function, so an old
    board shows the evidence and takes a fitter's range like a new one.
    """
    from app.api.me import _with_band_fields

    out = _with_band_fields({"metrics": [{"key": "left_knee", "band": [135, 154]}]})
    assert out["metrics"][0]["field"] == "knee_at_bdc"
    # Nothing to fill in: the record is handed back as it is.
    same = {"metrics": [{"key": "left_knee", "field": "knee_at_bdc"}]}
    assert _with_band_fields(same) is same
    assert _with_band_fields(None) is None
    # Whatever else a stored result holds under that name is handed back as
    # it is: this is on the read path of every saved analysis.
    odd = [1, 2]
    assert _with_band_fields(odd) is odd


def test_a_fitters_own_band_is_cleaned_before_it_is_stored():
    from app.models.coach import clean_fitter_bands

    ok = clean_fitter_bands({"triathlon": {"knee_at_bdc": [142, 148]}})
    assert ok == {"triathlon": {"knee_at_bdc": [142.0, 148.0]}}
    # A position or a reading we do not know is dropped, not refused: the
    # board sends the whole set it holds.
    assert clean_fitter_bands({"on_a_unicycle": {"knee_at_bdc": [1, 2]}}) == {}
    assert clean_fitter_bands({"triathlon": {"elbow_height": [1, 2]}}) == {}
    # A range that reads backwards, or is too narrow to grade against, is.
    for bad in ([148, 142], [-1, 10], [10, 500], [142, 142.2]):
        with pytest.raises(ValueError):
            clean_fitter_bands({"triathlon": {"knee_at_bdc": bad}})


def test_the_own_bands_endpoints_are_gated_on_the_board_not_the_coach_plan():
    """These are the board's numbers and nothing else writes them.

    Gating them on the Coach plan would open them to coaches who cannot open
    a board, and close them to the pilot.
    """
    import inspect

    from app.api import coach as coach_api

    for fn in (coach_api.get_bands, coach_api.put_bands):
        src = inspect.getsource(fn)
        assert "workbench_access(user)" in src, fn.__name__
        assert "_require_coach" not in src, fn.__name__


def test_a_reading_with_no_band_is_served_as_one():
    """Shown, never graded (cycling_positions.UNGRADED_METRICS).

    It goes in its own list rather than into ``metrics`` with a null band:
    the report's player reads ``metrics`` and every one of them is expected
    to have a band to draw against.
    """
    js = read_board()
    assert "B.tl.ungraded" in js
    assert "not graded" in js
    # The board grades it only against a range the fitter set themselves.
    assert "function effBand(" in js


def test_the_board_grades_against_the_fitters_range_and_keeps_flapps_beside_it():
    """Decided 2026-12-19: a fitter's range never silently replaces ours.

    The athlete reads a report where the fitter's range carries the fitter's
    name and Flapp's is still there; the board says the same thing by showing
    both rows.
    """
    js = read_board()
    body = js.split("function bandStatus(")[1].split("function esc(")[0]
    assert "effBand(m)" in body
    assert "m.band[0]" not in body        # never the Flapp band directly
    assert '"wb-at">Flapp ' in js         # ...which is still printed beside it
    assert "yours</span>" in js


def test_the_board_explains_a_range_from_the_apps_own_catalogue():
    """One catalogue (/bands/evidence.json), one renderer.

    A second copy of the reasoning on the board is a second answer to "why
    is this the range", and the two would drift.
    """
    js, spa = read_board(), read_spa()
    assert "WB.evidence(" in js
    assert "WB.evRow" in js
    assert spa.count("evRow, evBtn,") == 1
    assert "bandEv(sport,position,field,lo,hi)" in spa


# ---------------------------------------------------------------------------
# The Annotated layer
#
# Artur, 2026-12-24, on the board in prod: "if I press play the overlay
# freezes and stops moving with the person". It did. The Annotated layer is a
# SECOND video laid over the clip, and only the clip was ever played -- so the
# picture stood still while the frame counter, the curve and every reading ran
# on underneath it. A board that measures a frame nobody is looking at is
# worse than one that cannot play at all.
# ---------------------------------------------------------------------------

def _board_fn(js: str, name: str) -> str:
    """The body of a top-level function in the board script."""
    start = js.index("function " + name + "(")
    return js[start:js.index("\n  function ", start + 1)]


def test_the_annotated_render_moves_with_the_clip():
    js = read_board()
    # One place puts the render on the clip's frame...
    assert js.count("function syncOverlay(") == 1
    # ...and every way that frame can change goes through it. A seek that
    # forgot it is exactly the bug: the numbers move, the picture does not.
    for name in ("show", "pause", "togglePlay", "setLayer"):
        assert "syncOverlay()" in _board_fn(js, name), name
    # The clip stays the clock -- it is the measured one, and the one the
    # landmark coordinates belong to.
    assert "function vid() { return el('wbVideo'); }" in js


def test_nothing_is_drawn_over_the_annotated_render():
    """It is Flapp's render, not the frame these coordinates belong to.

    The renderer may follow the athlete with a moving window
    (video_visualizer._plan_display_crop), so a ruler drawn in the clip's
    coordinates would sit somewhere else on that picture -- and look
    deliberate. The measurements stay in the list; the Clip layer draws them.
    """
    js = read_board()
    paint = _board_fn(js, "paint")
    assert "if (B.layer === 'overlay') return;" in paint
    # ...so the tools are put away rather than left pointing at it, with the
    # reason on screen instead of a rail that quietly does nothing.
    layer = _board_fn(js, "setLayer")
    assert "b.disabled = useOverlay" in layer
    assert "WHY_NO_TOOLS" in layer
    assert "Switch to Clip to measure" in js


def test_a_page_older_than_the_board_is_told_to_reload():
    """The board's markup is in index.html; its code is fetched late.

    A tab opened before a deploy pairs an old document with a new script, and
    the new board drew into markup without a tool rail -- which is how Artur
    met W1 and W2 as "I see no tools, just the clip". The two carry the same
    stamp and the app compares them before opening anything.
    """
    js, spa = read_board(), read_spa()
    assert "var BUILD = '__WB_V__';" in js
    assert "build: BUILD" in js
    assert 'meta[name="flapp-workbench"]' in spa
    assert "window.FlappWorkbench.build" in spa
    assert "Reload the page to open the board." in spa


# ---------------------------------------------------------------------------
# The rail: a glyph, and a sentence on hover
#
# Artur, 2026-12-24: "only the names, it is not clear what these tools do."
# A rail of seven words is a quiz. Photoshop's answer, and now this one: a
# glyph that draws what the tool leaves on the picture, and a card on hover
# that says how it behaves.
# ---------------------------------------------------------------------------

def _rail(spa: str) -> str:
    return spa[spa.index('<div class="wb-tools"'):spa.index('<div class="wb-main">')]


def test_every_tool_in_the_rail_carries_a_glyph_that_exists():
    import re

    spa = read_spa()
    rail = _rail(spa)
    uses = re.findall(r'<use href="#(i-wb-[a-z]+)"/>', rail)
    # Seven tools, Joints, Undo and Redo: every button, none sharing a glyph.
    assert len(uses) == 10 and len(set(uses)) == 10
    for sym in uses:
        assert f'<symbol id="{sym}"' in spa, sym
    assert ".wb-tool .ic" in read_app_css()


def test_every_tool_says_what_it_does_on_hover():
    import re

    spa, js = read_spa(), read_board()
    rail = _rail(spa)
    buttons = re.findall(r"<button class=\"wb-tool.*?</button>", rail, re.S)
    assert len(buttons) == 10
    for b in buttons:
        assert "data-tip-title=" in b and "data-tip=" in b, b[:80]
        # A sentence, not a second label. Undo and Redo are not tools and
        # need a line, not a paragraph.
        tip = re.search(r'data-tip="([^"]+)"', b).group(1)
        assert len(tip) > (40 if "data-tool=" in b else 20), tip
    # The native title tooltip is gone: two tooltips on one button is worse
    # than none, and the browser's cannot be read by anyone in a hurry.
    assert " title=" not in rail
    # Hover, keyboard focus, and -- where there is no hover at all -- the
    # moment the tool is picked.
    assert "mouseenter" in js and "'focus'" in js
    assert "function showTip(" in js and "function hideTip(" in js
    assert "(hover: none)" in js
    assert "if (COARSE)" in _board_fn(js, "setTool")
    assert ".wb-tip{" in read_app_css()


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------

def test_the_board_opens_with_the_grid_on_and_remembers_being_turned_off():
    """A board about level, plumb and square starts with something square.

    The choice is kept per fitter, not per clip: it is a way of working, not
    part of what was drawn on this ride.
    """
    spa, js = read_spa(), read_board()
    assert '<input type="checkbox" id="wbGrid" checked>' in spa
    assert "grid: true, wantGrid: true," in js
    assert "localStorage.getItem(GRID_KEY) !== '0'" in js
    assert "B.grid = B.wantGrid = gridPref();" in js
    # And a key, as Figma has one.
    assert "e.key === 'g'" in js


def test_the_grid_is_drawn_on_the_clip_and_nowhere_else():
    """It zooms with the picture, and it is put away on the Annotated render.

    Drawn in the clip's frame over Flapp's own render -- which may follow the
    athlete with a moving window -- a ruled sheet would describe nothing.
    """
    js = read_board()
    paint = _board_fn(js, "paint")
    # After the Annotated layer has already returned, and under everything.
    assert paint.index("B.layer === 'overlay'") < paint.index("if (B.grid) paintGrid(ctx);")
    assert paint.index("if (B.grid) paintGrid(ctx);") < paint.index("paintSkeleton(ctx)")
    grid = _board_fn(js, "paintGrid")
    assert "view.k" in grid and "ctx.clip()" in grid
    layer = _board_fn(js, "setLayer")
    assert "gr.disabled = useOverlay;" in layer
    assert "B.grid = B.wantGrid;" in layer


# ---------------------------------------------------------------------------
# Serving the script
# ---------------------------------------------------------------------------

main = pytest.importorskip(
    "app.main", reason="needs the analysis stack (mediapipe/opencv)",
)

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.jobs import JOBS  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_the_board_script_is_served_and_cached_by_its_hash(client):
    r = client.get("/workbench.js")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/javascript")
    # No hash: the client cannot know the copy it holds is current.
    assert "no-cache" in r.headers["cache-control"]
    version = main._static_version("workbench.js")
    r2 = client.get(f"/workbench.js?v={version}")
    assert r2.status_code == 200
    assert "immutable" in r2.headers["cache-control"]
    # A substring, not equality: CORS adds "Origin" to Vary wherever an
    # origin list is configured, and the point here is that a shared cache
    # keys on the encoding.
    assert "accept-encoding" in r2.headers.get("vary", "").lower()


def test_the_shell_stamps_the_board_version(client):
    r = client.get("/app")
    assert r.status_code == 200
    body = r.text
    assert "__WB_V__" not in body
    assert f'content="{main._static_version("workbench.js")}"' in body


def test_the_script_carries_the_same_stamp_as_the_shell(client):
    """So the app can tell a board from an older page's board apart."""
    r = client.get("/workbench.js", headers={"accept-encoding": "identity"})
    assert r.status_code == 200
    assert f"var BUILD = '{main._static_version('workbench.js')}';" in r.text
    assert "__WB_V__" not in r.text


# ---------------------------------------------------------------------------
# The scrubbing proxy
# ---------------------------------------------------------------------------

@pytest.fixture
def stored_job(tmp_path, monkeypatch):
    """A finished job whose clip is on disk, in a throwaway uploads dir."""
    job_id = uuid.uuid4().hex[:12]
    root = tmp_path / "uploads"
    (root / job_id).mkdir(parents=True)
    (root / job_id / "input.mp4").write_bytes(b"not really a video")
    import app.core.jobs as jobs_mod
    monkeypatch.setattr(
        jobs_mod, "settings", dataclasses.replace(settings, uploads_dir=root))
    JOBS[job_id] = {
        "status": "completed", "sport": "bike", "result": {"camera_side": "left"},
        "created_at": time.time(), "token": "tok", "owner_user_id": 7,
    }
    yield job_id, root
    JOBS.pop(job_id, None)


async def _call_proxy(monkeypatch, job_id, user, *, owns=True, owner=None):
    import app.services.retention as retention_mod

    async def _owns(db, user_id, jid):
        return owns
    monkeypatch.setattr(retention_mod, "user_owns_job", _owns)

    class _DB:
        async def get(self, model, pk):
            return owner
    return await main.job_proxy(job_id, mt=None, user=user, db=_DB())


@pytest.mark.anyio
async def test_a_stranger_gets_a_404_not_a_402(stored_job, monkeypatch):
    job_id, _ = stored_job
    _settings(monkeypatch, workbench_tiers=("admin",))
    with pytest.raises(HTTPException) as e:
        await _call_proxy(monkeypatch, job_id, _user(TIER_ADMIN), owns=False)
    # 404 first: whether this clip exists is not a stranger's business.
    assert e.value.status_code == 404


@pytest.mark.anyio
async def test_an_owner_outside_the_pilot_is_refused(stored_job, monkeypatch):
    job_id, _ = stored_job
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=())
    u = _user(TIER_FULL)
    u.id = 7
    with pytest.raises(HTTPException) as e:
        await _call_proxy(monkeypatch, job_id, u, owner=u)
    assert e.value.status_code == 402


@pytest.mark.anyio
async def test_an_existing_proxy_is_served_without_rebuilding(stored_job, monkeypatch):
    job_id, root = stored_job
    (root / job_id / "proxy.mp4").write_bytes(b"already built")
    _settings(monkeypatch, workbench_tiers=("admin",))
    u = _user(TIER_ADMIN)
    u.id = 7

    def _never(*a, **k):
        raise AssertionError("rebuilt an existing proxy")
    import app.services.clip_store as cs
    monkeypatch.setattr(cs, "build_proxy", _never)

    r = await _call_proxy(monkeypatch, job_id, u, owner=u)
    assert r.media_type == "video/mp4"
    assert str(r.path).endswith("proxy.mp4")


@pytest.mark.anyio
async def test_a_clip_that_cannot_be_proxied_says_so_without_losing_the_board(
    stored_job, monkeypatch,
):
    job_id, _ = stored_job
    _settings(monkeypatch, workbench_tiers=("admin",))
    u = _user(TIER_ADMIN)
    u.id = 7
    import app.services.clip_store as cs
    monkeypatch.setattr(cs, "build_proxy", lambda *a, **k: None)
    with pytest.raises(HTTPException) as e:
        await _call_proxy(monkeypatch, job_id, u, owner=u)
    # 409, not 404: there IS a clip, there is no scrubbing copy of it, and the
    # board falls back to the stored one.
    assert e.value.status_code == 409


# ---------------------------------------------------------------------------
# build_proxy itself
# ---------------------------------------------------------------------------

def test_the_proxy_recipe_is_the_measured_one():
    from app.services import clip_store
    # Measured in Chrome 2026-12-19: 720p + GOP 5 steps a frame in 6 ms against
    # the stored clip's 103 ms. Changing these is a product decision, not a
    # tidy-up, so the numbers are pinned.
    assert clip_store.PROXY_LONG_EDGE == 1280
    assert clip_store.PROXY_GOP == 5
    assert clip_store.PROXY_CRF == 26


def test_build_proxy_returns_none_when_there_is_no_source(tmp_path):
    from app.services.clip_store import build_proxy
    assert build_proxy(tmp_path / "nope.mp4", tmp_path / "out.mp4") is None


def test_the_proxy_is_not_refused_over_a_container_frame_count(monkeypatch, tmp_path):
    """The guard that cost an afternoon, pinned.

    An iPhone clip's container claims more frames than actually decode
    (IMG_4088: 594 claimed, 570 decoded), so comparing frame counts refused a
    perfectly good proxy -- on exactly the 4K clips that need one most, and the
    board silently fell back to a clip that steps in 103 ms. The check is on
    DURATION now, and a re-encode's sub-frame drift must pass it.
    """
    from app.services import clip_store

    src, dest = tmp_path / "in.mp4", tmp_path / "out.mp4"
    src.write_bytes(b"x")
    calls = {"n": 0}

    def _run(*a, **k):
        calls["n"] += 1
        dest.with_name("out.building.mp4").write_bytes(b"encoded")
        class R:
            returncode = 0
        return R()

    monkeypatch.setattr(clip_store.subprocess, "run", _run)
    monkeypatch.setattr(clip_store.shutil, "which", lambda n: "ffmpeg")
    # 9.501667 s in, 9.492817 s out -- the real pair measured on IMG_4088.
    # Exact paths: the temporary file is "out.building.mp4", and a substring
    # test for "in" matches "building".
    monkeypatch.setattr(clip_store, "_duration_s",
                        lambda p: 9.501667 if p == src else 9.492817)
    assert clip_store.build_proxy(src, dest) == dest
    assert calls["n"] == 1

    # A proxy that really did lose frames is still refused.
    dest.unlink()
    monkeypatch.setattr(clip_store, "_duration_s",
                        lambda p: 9.5 if p == src else 7.2)
    assert clip_store.build_proxy(src, dest) is None
    assert not dest.exists()


def test_build_proxy_never_raises_on_a_file_that_is_not_a_video(tmp_path):
    from app.services.clip_store import build_proxy
    src = tmp_path / "input.mp4"
    src.write_bytes(b"not really a video")
    # ffmpeg fails, the board degrades to the stored clip, nothing raises into
    # the request.
    assert build_proxy(src, tmp_path / "proxy.mp4") is None
    assert not (tmp_path / "proxy.mp4").exists()
