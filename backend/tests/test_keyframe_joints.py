"""The setup-change card draws the earlier angles on the later frame from four
near-side points; a missing or barely seen point means no projection at all."""
from types import SimpleNamespace

from app.services.video_analysis.biomechanics.keyframe_joints import keyframe_joints


def _lms(vis=1.0):
    return [SimpleNamespace(x=i / 100, y=i / 200, visibility=vis) for i in range(33)]


def test_near_side_picks_its_own_points():
    left = keyframe_joints(_lms(), "left")
    right = keyframe_joints(_lms(), "right")
    assert left == {"sh": [0.11, 0.055], "el": [0.13, 0.065], "wr": [0.15, 0.075], "hip": [0.23, 0.115]}
    assert right["hip"] == [0.24, 0.12]


def test_lists_work_like_landmark_objects():
    lms = [[i / 100, i / 200, 0.0, 0.9] for i in range(33)]
    assert keyframe_joints(lms, "left")["el"] == [0.13, 0.065]


def test_no_projection_without_a_side_or_a_clear_point():
    assert keyframe_joints(_lms(), None) is None
    assert keyframe_joints(_lms(), "unknown") is None
    assert keyframe_joints(None, "left") is None
    assert keyframe_joints(_lms(vis=0.1), "left") is None
    lms = _lms()
    lms[23] = SimpleNamespace(x=float("nan"), y=0.5, visibility=1.0)
    assert keyframe_joints(lms, "left") is None


def test_spa_offers_the_card_only_on_full_plans():
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "sport==='bike'&&hasFullPlan()?chgCtaHtml()" in html
    assert "async function buildChangeCard" in html
