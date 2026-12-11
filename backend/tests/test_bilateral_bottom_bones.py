"""A bike pair pools its knee again, and reads it where the knee itself does.

Two bugs found on Artur's crank test (2026-12-10, 24 clips, both sides):

1. ``SideGeometry.as_dict`` left out the crank radius in pixels (from
   2026-08-29). The runner stores ``as_dict()``, the pair merge rebuilds with
   ``from_dict()``, and the radius came back as 0: no crank ruler, a torso of
   0 px, no shared scale, so every bike pair fell to one clip's knee. The
   merge tests never saw it: their fixtures were written by hand with the
   radius in.
2. With the radius back, the pooled knee (law of cosines: thigh, shin and the
   hip-to-ankle chord at the bottom) read 3.5 deg above the knee's own peak.
   The bones were a median over the whole stroke, where the image thigh reads
   1.8 % shorter and the shin 0.8 % than at the bottom, and near full
   extension every 1 % of leg is ~4 deg. Bones and chord now come from the
   same bottom-of-orbit frames: -0.6 deg on the same clips.

And the pair job never passed the rider's crank length, so a pair's saddle
millimetres assumed 172.5 whatever the profile said.
"""

from __future__ import annotations

import inspect
import math
import types
from pathlib import Path

from app.services.video_analysis.biomechanics.bilateral import (
    SideGeometry,
    combine_sides,
    knee_from_chord,
    summarize_side,
)


def _geom(side: str, radius_px: float) -> SideGeometry:
    return SideGeometry(camera_side=side, thigh=3.03, shin=2.81, torso=3.13, chord_bdc=5.38,
                        chord_sd=0.05, revolutions=10, measured_frames=212, crank_radius_px=radius_px)


def test_the_stored_geometry_keeps_its_ruler():
    g = _geom("left", 0.0612)
    assert SideGeometry.from_dict(g.as_dict()) == g


def test_two_stored_clips_still_pool_the_knee():
    left = SideGeometry.from_dict(_geom("left", 0.0612).as_dict())
    right = SideGeometry.from_dict(_geom("right", 0.0598).as_dict())
    fit = combine_sides(left, right)
    assert fit.combined and fit.knee_at_bdc is not None


def _pt(x, y):
    return types.SimpleNamespace(x=x, y=y, z=0.0, visibility=1.0)


def _clip(n=240, radius=0.06, hip=(0.5, 0.25)):
    """Ankle on a circle; the knee point sits further off the hip-ankle line
    away from the bottom, so the image thigh and shin read long at the bottom
    and short elsewhere, as the model's knee does on a real clip."""
    frames, knees = [], []
    for i in range(n):
        phase = 2 * math.pi * i / 40.0
        ax = hip[0] + radius * math.sin(phase)
        ay = hip[1] + 0.60 + radius * math.cos(phase)
        # 0.05 at the bottom (cos = 1), 0.02 at the top: a shorter thigh
        # and shin everywhere but the bottom.
        off = 0.035 + 0.015 * math.cos(phase)
        kx, ky = (hip[0] + ax) / 2 + off, (hip[1] + ay) / 2
        lms = [_pt(0.5, 0.5) for _ in range(33)]
        lms[23], lms[25], lms[27] = _pt(*hip), _pt(kx, ky), _pt(ax, ay)
        lms[11] = _pt(hip[0], hip[1] - 0.2)
        frames.append({"normalized_landmarks": lms})
        knees.append((hip, (kx, ky), (ax, ay)))
    return frames, knees


def _vector_knee(h, k, a):
    v1, v2 = (h[0] - k[0], h[1] - k[1]), (a[0] - k[0], a[1] - k[1])
    c = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def test_the_pooled_knee_is_the_knee_at_the_bottom():
    frames, pts = _clip()
    g = summarize_side(frames, "left", 1.0)
    assert g is not None
    at_bottom = _vector_knee(*pts[0])          # phase 0 = bottom of the orbit
    pooled = knee_from_chord(g.thigh, g.shin, g.chord_bdc)
    # The bottom window spans a few frames either side, where the knee is
    # already a little bent: under a degree.
    assert abs(pooled - at_bottom) < 1.0, (pooled, at_bottom)
    # Bones over the whole stroke, as before: degrees off.
    thighs = sorted(math.dist(h, k) for h, k, _ in pts)
    shins = sorted(math.dist(k, a) for _, k, a in pts)
    r = g.crank_radius_px
    whole = knee_from_chord(thighs[len(pts) // 2] / r, shins[len(pts) // 2] / r, g.chord_bdc)
    assert whole - at_bottom > 3 * abs(pooled - at_bottom), (whole, pooled, at_bottom)


def test_the_pair_job_passes_the_riders_crank():
    import pytest
    main = pytest.importorskip("app.main", reason="needs the analysis stack (mediapipe/opencv)")
    src = inspect.getsource(main._process_pair_job)
    assert "crank_length_mm=crank_length_mm" in src
    body = main.app.openapi()["paths"]["/analyze-pair"]["post"]["requestBody"]
    props = next(iter(body["content"].values()))["schema"]
    if props.get("$ref"):
        props = main.app.openapi()["components"]["schemas"][props["$ref"].rsplit("/", 1)[-1]]
    assert "crank_length_mm" in props["properties"]


def test_the_pair_form_sends_the_crank():
    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    start = html.index("postUpload('/analyze-pair'")
    block = html[html.rindex("const fd", 0, start):start]
    assert "fd.append('crank_length_mm'" in block
