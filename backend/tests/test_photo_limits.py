"""Every scored photo says what one frame cannot tell (Artur, 2026-11-28).

A rider read 99 "A, Excellent" off a frame from a ride video and had no
reason to film a clip. The grade may stand on a photo; the report has to say
what it does not cover: one moment of the stroke, no stroke-to-stroke
steadiness, angles good to a few degrees, a position at one instant. The
lines travel with the result (free readers included: it is the caveat on the
number they are shown), fill the photo banner, and close the coach's text.
"""
from __future__ import annotations

from pathlib import Path

from app.services import result_gating
from app.services.video_analysis import concern_hints, llm_recommendations
from app.services.video_analysis import photo_analyzer as pa

ROOT = Path(__file__).resolve().parents[1]
SPA = ROOT / "app" / "static" / "index.html"
CSS = ROOT / "app" / "static" / "app.css"


def test_each_sport_has_its_own_limits_in_house_style():
    bike, run = pa.photo_limits("bike"), pa.photo_limits("run")
    assert len(bike) >= 3 and len(run) >= 3
    assert any("pedal stroke" in line for line in bike)
    assert any("stride" in line for line in run)
    for line in bike + run:
        assert "—" not in line                    # no em dash
        assert not line.endswith(".")                  # list items carry no period
        assert "%" not in line                         # no promised gains
    assert pa.photo_limits("swim") == []


def test_a_scored_photo_carries_them_and_a_withheld_one_does_not():
    import inspect

    src = inspect.getsource(pa.analyze_from_pose)
    assert 'if not withheld:' in src
    assert 'response["photo_limits"] = photo_limits(sport)' in src


def test_the_free_reader_gets_them_with_the_score():
    gated = result_gating.gate_free_result({
        "sport": "bike", "score": {"overall_score": 99, "grade": "Excellent"},
        "angles": {"knee": 141.0}, "photo_limits": pa.photo_limits("bike"),
    })
    assert gated["photo_limits"] == pa.photo_limits("bike")
    assert "angles" not in gated


def test_the_coach_report_closes_on_them_before_the_cue():
    limits = pa.photo_limits("bike")
    report = "**Overall** fine.\n\n**Nothing to fix** Hold it.\n\n**Next session** Relax the shoulders."
    out = concern_hints.with_photo_limits(report, limits)
    assert f"**{concern_hints.PHOTO_LIMITS_TITLE}**" in out
    assert out.index(concern_hints.PHOTO_LIMITS_TITLE) < out.index("**Next session**")
    assert out.rstrip().endswith("Relax the shoulders.")
    assert all(f"- {line}" in out for line in limits)
    # Once: a second pass adds nothing, and no limits adds nothing.
    assert concern_hints.with_photo_limits(out, limits) == out
    assert concern_hints.with_photo_limits(report, []) == report
    # With no closing cue it goes at the end.
    assert concern_hints.with_photo_limits("**Overall** fine.", limits).startswith("**Overall** fine.\n\n**What")


def test_the_photo_coach_appends_them(monkeypatch):
    monkeypatch.setattr(llm_recommendations, "_build_photo_prompt", lambda *a: "p")
    monkeypatch.setattr(llm_recommendations, "_photo_concerns", lambda *a: [])
    monkeypatch.setattr(
        llm_recommendations, "_coach",
        lambda *a, **k: {"report": "**Overall** fine.\n\n**Next session** Relax.", "model": "t"},
    )
    out = llm_recommendations.generate_photo_recommendations(
        "run", {"photo_limits": pa.photo_limits("run"), "angles_with_context": {}},
    )
    assert concern_hints.PHOTO_LIMITS_TITLE in out["report"]
    assert out["report"].rstrip().endswith("Relax.")


def test_the_banner_lists_them_and_keeps_the_one_line_for_old_results():
    spa = SPA.read_text(encoding="utf-8")
    assert "const limits=res.photo_limits||[];" in spa
    assert '<ul class="ph-limits">${limits.map(t=>`<li>${esc(t)}</li>`).join(\'\')}</ul>' in spa
    assert "<b>Photo: one frame, approximate angles.</b>" in spa
    assert "A video measures ${sport==='bike'?'every pedal stroke':'every stride'}" in spa
    assert ".banner.ph-limit .ph-limits{" in CSS.read_text(encoding="utf-8")
