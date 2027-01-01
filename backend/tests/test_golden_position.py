"""A 100 is the golden position, not merely nothing wrong (golden_position.py).

Artur, 2026-12-14: "Нужно балл 100 практически никому не давать, может 2%":
the top of the scale asks for the golden corridor, set from the middle half
(Q1-Q3) of the Kona pros with a wider flat end for the torso. Outside it a clean clip keeps its A and loses points by how far it sits.
"""

from __future__ import annotations

import pytest

from app.services.video_analysis import whats_left
from app.services.video_analysis.biomechanics import golden_position as gp
from app.services.video_analysis.biomechanics.technique_scorer import score_cycling

# Artur's IMG_7138 (test_borderline_score.CLEAN): every row in its band, 100 today.
CLEAN = {
    "frames_analyzed": 534, "camera_side": "right", "near_side": "right",
    "knee_at_bdc": 138.78, "knee_at_tdc": 65.42, "hip_at_tdc": 52.41, "hip_at_bdc": 88.77,
    "ankle_at_bdc": 113.1, "trunk_angle_avg": 23.65, "elbow_angle_avg": 92.5,
    "shoulder_angle_avg": 85.23, "forearm_tilt_avg": 16.4, "hip_angle_avg": 70.21,
    "pelvic_ratio": 2.97, "pose_detector": "mediapipe_tasks+rtmpose_m", "helmet_above_back": 18.8,
}
# The same rider in a pro's position: inside every golden corridor.
GOLDEN = dict(CLEAN, trunk_angle_avg=22.0, elbow_angle_avg=82.0, forearm_tilt_avg=25.0,
              helmet_above_back=16.0)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(gp, "GOLDEN_TOP", True)


def test_off_changes_nothing(monkeypatch):
    monkeypatch.setattr(gp, "GOLDEN_TOP", False)
    out = score_cycling(dict(CLEAN), {}, "triathlon")
    assert out["overall_score"] == 100 and "golden" not in out["coverage"]


def test_the_golden_position_reads_100(on):
    out = score_cycling(dict(GOLDEN), {}, "triathlon")
    assert out["overall_score"] == 100
    assert out["coverage"]["golden"]["golden"] is True


def test_every_row_in_band_is_no_longer_enough(on):
    # elbow 4.5 over 88, forearm 4.6 under 21 (0.5 each): 4.55 points,
    # rounded up to 5.
    out = score_cycling(dict(CLEAN), {}, "triathlon")
    assert out["overall_score"] == 95 and out["letter_grade"] == "A"
    g = out["coverage"]["golden"]
    assert g["golden"] is False and g["held_from"] == 100 and g["max"] == 95
    # The costliest gap first: the forearm (2.3 points) just ahead of the elbow (2.25).
    assert [x["field"] for x in g["gaps"][:2]] == ["forearm_tilt_avg", "elbow_angle_avg"]


def test_just_outside_is_99_not_100(on):
    out = score_cycling(dict(GOLDEN, trunk_angle_avg=24.4), {}, "triathlon")
    assert out["overall_score"] == 99


def test_far_outside_keeps_the_a(on):
    # The corridor alone never takes an A away: that is red and amber's job.
    a = gp.assess("triathlon", {"trunk_angle_avg": 30, "helmet_above_back": 30, "shoulder_angle_avg": 104,
                                "elbow_angle_avg": 70, "forearm_tilt_avg": 15})
    assert a["max"] == gp.GOLDEN_FLOOR == 90


def test_a_helmet_not_read_leaves_the_corridor(on):
    """Artur, 2026-12-14: no helmet seen, or none worn, is left out, not held against."""
    out = score_cycling(dict(GOLDEN, helmet_above_back=None), {}, "triathlon")
    g = out["coverage"]["golden"]
    assert out["overall_score"] == 100 and g["golden"] is True and g["missing"] == []


def test_too_flat_is_not_golden(on):
    out = score_cycling(dict(GOLDEN, trunk_angle_avg=12.0), {}, "triathlon")
    g = out["coverage"]["golden"]
    assert out["overall_score"] == 97 and g["gaps"][0]["side"] == "low" and g["gaps"][0]["target"] == 15.0


def test_flatter_than_most_pros_still_reads_100(on):
    """The pros' middle half starts at 19 deg; the corridor starts at 15, so a
    rider at 16 loses nothing for it (Artur, 2026-12-30)."""
    out = score_cycling(dict(GOLDEN, trunk_angle_avg=16.0), {}, "triathlon")
    assert out["overall_score"] == 100 and out["coverage"]["golden"]["golden"] is True


def test_a_lower_score_is_never_raised(on):
    out = score_cycling(dict(CLEAN, knee_at_bdc=136.1), {}, "triathlon")   # Borderline: 95
    assert out["overall_score"] == 95


def test_casual_has_no_corridor(on):
    assert gp.assess("casual", {}) is None
    assert gp.apply(100, "casual", {}) == (100, None)


def test_road_asks_for_the_racing_end_of_the_trunk_band(on):
    a = gp.assess("road_drops", {"trunk_angle_avg": 31.0})
    assert a["max"] == 97 and a["gaps"][0]["target"] == 28.0


def test_the_median_kona_pro_is_golden():
    """The corridor is the pros' middle half, so their median position passes."""
    from app.services.video_analysis.biomechanics.kona_field import KONA_PRO_FIELD

    med = {k: v["median"] for k, v in KONA_PRO_FIELD.items()}
    assert gp.assess("triathlon", med)["golden"] is True


def test_whats_left_names_the_gap_and_hides_it_from_free_readers(on):
    out = score_cycling(dict(CLEAN), {}, "triathlon")
    block = whats_left.build("bike", "triathlon", dict(CLEAN), out, None)
    first = block["items"][0]
    assert first["kind"] == "golden" and first["gaps"][0]["value"] == 16.4
    free = whats_left.public(block)["items"][0]
    assert free["kind"] == "golden" and "value" not in free["gaps"][0]


def test_the_photo_holds_to_the_same_corridor(on):
    from app.services.video_analysis.photo_analyzer import _score_photo_angles

    ranges = {"trunk": (20, 25), "shoulder": (80, 105), "elbow": (70, 95), "forearm_tilt": (15, 35),
              "helmet_above_back": (0, 23)}
    angles = {"trunk": 24.0, "shoulder": 88.0, "elbow": 84.0, "forearm_tilt": 31.0, "helmet_above_back": 16.0}
    out = _score_photo_angles(angles, ranges, "bike", cycling_position="triathlon")
    assert out["overall_score"] == 98 and out["golden"]["gaps"][0]["field"] == "forearm_tilt_avg"


def test_the_pdf_says_why_the_score_stops(on):
    from app.services.report_pdf import golden_note

    out = score_cycling(dict(CLEAN), {}, "triathlon")
    note = golden_note({"score_coverage": out["coverage"]}, out["overall_score"])
    assert note.startswith("The score stops at 95: every row is in range")
    assert "Elbow angle 92.5°, up to 88°" in note and "—" not in note
    assert golden_note({"score_coverage": score_cycling(dict(GOLDEN), {}, "triathlon")["coverage"]}, 100) is None


def test_only_aero_positions_are_said_to_come_from_the_pros():
    """There is no pro field for road: its corridor is the band's racing end."""
    from app.services.report_pdf import golden_note

    held = {"golden": False, "max": 97, "held_from": 100, "missing": [],
            "gaps": [{"label": "Trunk angle", "value": 31.0, "target": 28.0, "side": "high", "unit": "°"}]}
    result = {"score_coverage": {"golden": held}}
    aero = golden_note({**result, "cycling_position": "tt_aero"}, 97)
    road = golden_note({**result, "cycling_position": "road_drops"}, 97)
    assert "set from the Kona pros" in aero
    assert "the racing end of your ranges" in road and "Kona" not in road


def test_a_free_result_names_the_gaps_without_the_numbers():
    from app.services.result_gating import gate_free_result

    cov = {"measures_total": 9, "golden": {"golden": False, "max": 90, "held_from": 95, "missing": [],
           "gaps": [{"field": "trunk_angle_avg", "label": "Trunk angle", "value": 22.4, "target": 20.0,
                     "side": "high", "off": 2.4, "unit": "°"}]}}
    golden = gate_free_result({"score_coverage": cov, "technique_score": 90})["score_coverage"]["golden"]
    assert golden["gaps"] == [{"field": "trunk_angle_avg", "label": "Trunk angle", "side": "high"}]
    assert golden["max"] == 90 and golden["held_from"] == 95
    assert cov["golden"]["gaps"][0]["value"] == 22.4   # the stored one is untouched


def test_the_score_card_says_why_a_table_of_100s_reads_90():
    """Artur, 2026-12-26: the reason stood in "Near the limits", far below the number."""
    from pathlib import Path

    spa = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    fn = spa[spa.index("function goldenLine("):spa.index("function coverageLine(")]
    assert "Not golden yet" in fn and "goldenHeld(cov, score)" in fn
    assert "g.held_from && score===g.max" in spa and "100 is the golden position" in spa
    assert ".value" not in fn, "the free card carries this line: no numbers"
    assert "goldenLine(cov, score)" in spa
