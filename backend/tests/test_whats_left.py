"""What's left on a 90+ clip (SCORE_HEADROOM_PLAN B1, Artur 2026-12-01).

Half of first bike clips read 90+ and a fifth read 100; inside the A the score
does not move, so the report used to end at "nothing to fix". The block names
the next number that can: a measure not graded (what held the score at 95), a
reading at the edge of its band, the aero minutes. A free reader gets the same
lines without the numbers.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.services import result_gating
from app.services.video_analysis import whats_left as wl
from app.services.video_analysis.biomechanics import technique_scorer as ts


@pytest.fixture(autouse=True)
def _golden_corridor_off(monkeypatch):
    """This file pins its own rule on positions that are clean but not golden.
    The golden corridor a 100 asks for (Artur, 2026-12-14) is pinned in
    test_golden_position.py."""
    from app.services.video_analysis.biomechanics import golden_position

    monkeypatch.setattr(golden_position, "GOLDEN_TOP", False)

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")

# Triathlon, every graded reading inside its band; the knee at the top 71.8
# against 60-72 is at the edge (a fifth of the band is 2.4 deg).
CLEAN = {
    "near_side": "left", "left_knee_at_bdc": 141.0, "knee_at_bdc": 141.0,
    "left_knee_at_tdc": 71.8, "knee_at_tdc": 71.8,
    "trunk_angle_avg": 22.5, "elbow_angle_avg": 84.0, "shoulder_angle_avg": 92.0,
    "forearm_tilt_avg": 22.0, "frames_analyzed": 300,
    "aero_estimate": {"course": {"distance_km": 90.0, "speed_kmh": 35.0, "minutes_range": [1.1, 1.6]}},
}


def build(summary, score=None, withheld=None):
    scoring = ts.score_cycling(dict(summary), {}, "triathlon")
    if score is not None:
        scoring["overall_score"] = score
    return wl.build("bike", "triathlon", summary, scoring, withheld)


def test_a_clean_100_gets_its_next_numbers():
    block = build(CLEAN)
    assert block["score"] == 100
    kinds = [i["kind"] for i in block["items"]]
    assert kinds[:2] == ["near_limit", "aero"]
    edge = block["items"][0]
    assert edge["field"] == "knee_at_tdc" and edge["side"] == "high" and edge["unit"] == "°"
    assert block["items"][1]["minutes_range"] == [1.1, 1.6]


def test_the_ceiling_comes_first_when_a_measure_was_not_graded():
    summary = {k: v for k, v in CLEAN.items() if k not in ("left_knee_at_tdc", "knee_at_tdc")}
    block = build(summary)
    assert block["score"] == ts.PARTIAL_COVERAGE_MAX
    assert block["items"][0] == {"kind": "ceiling", "max": 95, "measures": ["knee_tdc"]}
    assert len(block["items"]) <= wl.MAX_ITEMS


def test_nothing_under_90_or_when_the_score_is_withheld():
    assert build(CLEAN, score=89) is None
    assert build(CLEAN, withheld={"reason": "camera_oblique"}) is None


def test_nothing_when_nothing_is_left():
    summary = dict(CLEAN, left_knee_at_tdc=66.0, knee_at_tdc=66.0)
    summary.pop("aero_estimate")
    assert build(summary) is None


def test_a_free_reader_gets_the_lines_without_the_numbers():
    block = build(CLEAN)
    pub = wl.public(block)
    assert pub["locked"] is True
    edge, aero = pub["items"][0], pub["items"][1]
    assert set(edge) == {"kind", "field", "label", "side"}
    assert aero == {"kind": "aero", "distance_km": 90.0, "locked": True}
    result = {"technique_score": 100, "whats_left": block, "sport_type": "bike"}
    gated = result_gating.gate_free_result(result)
    assert gated["whats_left"] == pub
    assert "71.8" not in repr(gated["whats_left"]) and "1.6" not in repr(gated["whats_left"])


def test_the_app_draws_it_on_both_paths():
    assert 'id="whatsLeft"' in SPA
    assert "function renderWhatsLeft(r)" in SPA
    # Paid/preview path, and the teaser path that returns early.
    assert SPA.count("renderWhatsLeft(r);") == 2
    assert "track('whats_left_shown'" in SPA
