"""Artur's iPhone walk, 2026-12-04: four things the capture screens get right now.

* The camera asked for 1920x1920 and an upright iPhone gave a square picture;
  the athlete, between guide lines at 20 and 80% of it, came out small. The
  picture that arrives is checked against how the phone is held, and a browser that answers the other
  way round is asked once more with the sides swapped.
* Run / Bike switch inside the camera, through the form's own tile.
* Slow motion on a run: 120 fps where the browser's camera offers it,
  otherwise the way to film it in the Camera app. Nothing is promised that
  the camera did not deliver.
* A floating Analyze that runs the real button, shown only while that button
  is ready and out of view.
"""
from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
CSS = (STATIC / "app.css").read_text(encoding="utf-8")


def _fn(name: str) -> str:
    start = HTML.index(f"function {name}(")
    return HTML[start:start + 2400]


def test_the_camera_judges_the_picture_that_arrives() -> None:
    """1920x1920 gave a square on an upright iPhone; 1080x1920 + aspectRatio
    9/16 gave LANDSCAPE (WebKit turns width/height with the phone, not the
    ratio). No ratio now, and the check reads the video element's own size."""
    ask = _fn("camAsk")
    assert "aspectRatio" not in ask, "the ratio fought the turned width/height on iOS"
    assert "height:{ideal:1920}}" not in HTML.replace(" ", ""), "the square ask is back"
    assert "width:{ideal:swap?1080:1920}" in ask and "height:{ideal:swap?1920:1080}" in ask
    stream = _fn("camStream")
    assert "camAsk(facing, swap)" in stream
    assert "await camShape($('#camView'))" in stream, "judging the track's claim, not the picture"
    assert "return camStream(facing, quiet, true)" in stream, "no second ask with the sides swapped"
    assert "track('cam_shape'" in stream, "what each phone gave must reach the data"


def test_run_or_bike_is_switched_in_the_camera_through_the_form() -> None:
    modal = HTML[HTML.index('id="camModal"'):HTML.index('id="camErr"')]
    assert re.findall(r'<button type="button" data-sport="(\w+)"', modal) == ["run", "bike"]
    sport = _fn("camSportSet")
    assert '#whatSeg [data-what="${sport}-video"]' in sport, "the form's tile must do the switching"
    assert "ph==='count' || ph==='rec'" in sport, "switching mid-recording"
    assert "dataset.sport=s" in _fn("camSportPaint")


def test_slow_motion_is_only_claimed_when_the_camera_delivers_it() -> None:
    assert 'id="camSlo"' in HTML
    toggle = _fn("camSloToggle")
    assert "fpsMax" in toggle and "CAM_SLO_MIN" in toggle
    assert "Camera app in Slo-Mo" in toggle, "no fallback when the browser caps the frame rate"
    # The label only says slow motion once the stream really runs that fast.
    assert "camState.fps>=CAM_SLO_MIN" in _fn("camSloPaint")
    assert "if(camSlo.on) v.frameRate={ideal:CAM_SLO_FPS}" in _fn("camAsk")


def test_the_floating_analyze_runs_the_real_button() -> None:
    assert '<button class="btn btn-go gofab hidden" id="goFab" type="button">Analyze</button>' in HTML
    block = HTML[HTML.index("(function goFab(){"):HTML.index("(function goFab(){") + 1600]
    assert "IntersectionObserver" in block and "btn.click()" in block
    assert "aria-disabled" in block, "shown before the clip is ready"
    assert "!!state.file &&" in block, "a guest's button is enabled with no clip picked"
    assert HTML.count("if(window.goFabPaint) window.goFabPaint();") == 2, "picking or clearing a clip must repaint it"
    assert "fab.textContent" not in block, "the long guest label made the pill cover the form"
    assert ".gobox .gofab{position:fixed;" in CSS, "loses to .gobox .btn-go{width:100%}"
