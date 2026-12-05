"""An A on a run: every measure graded, nothing red, and never from one photo.

Twenty-eight run clips and thirty-eight run photos were read on 2026-11-29.
Every scored clip came back an A -- one filmed as the WRONG example among
them, and one whose arm swing scored 19 of 100 -- and thirty-one photos came
back Excellent. Three leaks, three rules.
"""

from __future__ import annotations

import pytest

from app.services import report_pdf
from app.services.video_analysis import photo_analyzer as pa
from app.services.video_analysis.biomechanics import technique_scorer as ts

SPA = (
    __import__("pathlib").Path(__file__).resolve().parents[1]
    / "app" / "static" / "index.html"
).read_text(encoding="utf-8")


def _summary(**over) -> dict:
    base = {
        "trunk_lean_avg": 5.0, "cadence_spm": 180, "vertical_oscillation_m": 0.08,
        "biomechanics": {"phase_portraits": {"overall_stability_score": 100.0}},
    }
    base.update(over)
    return base


def _angles(knee_max=160.0, knee_min=70.0, elbow=85.0) -> dict:
    return {"knee": {"p95": knee_max, "p05": knee_min}, "elbow": {"mean": elbow}}


def test_a_clean_complete_run_still_scores_100():
    out = ts.score_running(_summary(), _angles())
    assert out["overall_score"] == 100 and out["letter_grade"] == "A"
    assert "capped_by" not in out["coverage"] and "ceiling" not in out["coverage"]


# --- rule 1: nothing red ----------------------------------------------------

def test_one_red_row_holds_a_run_at_b():
    """The arm carried at 125 deg: the table shows it red, the mean said 90."""
    out = ts.score_running(_summary(), _angles(elbow=125.0))
    assert out["coverage"]["capped_by"] == ["elbow_swing"]
    assert out["overall_score"] == ts.GRADE_A_MIN - 1 and out["letter_grade"] == "B"


def test_a_knee_that_does_not_fold_is_red_too():
    out = ts.score_running(_summary(), _angles(knee_min=128.0))
    assert "knee_swing" in out["coverage"]["capped_by"]
    assert out["letter_grade"] != "A"


def test_an_amber_row_holds_nothing_back():
    """Three degrees past the band is the table's amber, not its red."""
    out = ts.score_running(_summary(), _angles(elbow=103.0))
    assert "capped_by" not in out["coverage"]
    assert out["letter_grade"] == "A"


def test_the_good_side_of_a_one_sided_band_is_never_red():
    """A knee more bent at contact than the band, a faster cadence than it, a
    deeper fold: outside the band on paper, full marks by design."""
    out = ts.score_running(
        _summary(cadence_spm=215), _angles(knee_max=130.0, knee_min=45.0, elbow=45.0),
    )
    assert "capped_by" not in out["coverage"]
    assert out["overall_score"] == 100


def test_a_score_already_below_a_is_left_alone():
    out = ts.score_running(
        _summary(trunk_lean_avg=25.0, cadence_spm=140), _angles(elbow=125.0),
    )
    assert out["overall_score"] < ts.GRADE_A_MIN - 1
    assert "capped_by" not in out["coverage"]


# --- rule 2: every measure graded -------------------------------------------

def test_the_run_ceiling_is_one_point_under_an_a():
    assert ts.RUN_PARTIAL_COVERAGE_MAX == ts.GRADE_A_MIN - 1


def test_a_run_with_a_measure_not_graded_stops_under_an_a():
    """Slow motion: cadence is assumed, not measured, so it is not graded."""
    out = ts.score_running(_summary(slow_motion_factor=4), _angles())
    assert "cadence" in out["coverage"]["missing"]
    assert out["overall_score"] == 89 and out["letter_grade"] == "B"
    assert out["coverage"]["ceiling"] == {"max": 89, "because": ["cadence"]}


def test_a_run_too_short_for_stride_stability_stops_under_an_a():
    summary = _summary(biomechanics={"phase_portraits": {"overall_stability_score": None}})
    out = ts.score_running(summary, _angles())
    assert out["coverage"]["ceiling"] == {"max": 89, "because": ["phase_stability"]}
    assert out["letter_grade"] == "B"


def test_a_ride_keeps_its_ceiling_of_95():
    assert ts.PARTIAL_COVERAGE_MAX == 95
    cov = {"missing": ["knee_tdc"]}
    assert ts.apply_coverage_ceiling(100, cov) == 95
    assert cov["ceiling"]["max"] == 95


# --- one photo: no ceiling of its own (2026-12-05) ---------------------------

def test_a_run_photo_has_no_ceiling_of_its_own():
    """From 2026-11-29 a run photo stopped at 89. Artur, 2026-12-05, on a clean
    landing frame read 89 Good: a photo must not score low as a rule; a fault
    that was found is what holds a grade."""
    import inspect

    assert not hasattr(pa, "RUN_PHOTO_MAX") and not hasattr(pa, "_hold_run_photo")
    assert "one_frame" not in inspect.getsource(pa)


def test_a_clean_run_frame_keeps_its_a():
    angles = {"knee": 150.0, "hip": 150.0, "trunk": 5.0}
    bands = {"knee": (140.0, 170.0), "hip": (138.0, 165.0), "trunk": (-2.0, 10.0)}
    sc = pa._score_photo_angles(angles, bands, "run", None)
    assert sc["overall_score"] == 100 and sc["grade"] == "Excellent"
    assert "ceiling" not in sc and "red_rows" not in sc


def test_a_red_row_is_what_holds_a_run_photo_under_an_a():
    angles = {"knee": 150.0, "hip": 122.0, "trunk": 5.0}
    bands = {"knee": (140.0, 170.0), "hip": (138.0, 165.0), "trunk": (-2.0, 10.0)}
    sc = pa._score_photo_angles(angles, bands, "run", None)
    assert sc["red_rows"] == ["hip"]
    assert sc["overall_score"] <= 89 and sc["grade"] != "Excellent"


# --- the small things: the shin graded from vertical (2026-12-05) ------------
#
# Without the ceiling 26 of 52 touchdown frames read exactly 100: every shin
# down to -10 deg was free. Artur: narrow the range or take points for the
# small things. The shin at touchdown is the one reading with a direction.

def _touchdown(shin):
    angles = {"knee": 160.0, "hip": 152.0, "trunk": 4.0, "ankle": 90.0, "shin": shin}
    bands = {**pa._get_running_optimal_ranges("initial_contact", phased_knee=True),
             "shin": pa._RUN_SHIN_BAND}
    return pa._score_photo_angles(
        angles, bands, "run", {**pa.PHOTO_RUNNING_WEIGHTS, "shin": pa._RUN_SHIN_WEIGHT},
    )


@pytest.mark.parametrize("shin", [0.0, 0.5, 8.0, 20.0])
def test_a_shin_at_vertical_or_forward_keeps_full_marks(shin):
    sc = _touchdown(shin)
    assert sc["per_angle"]["shin"]["score"] == 100 and sc["overall_score"] == 100


def test_each_degree_back_costs_a_little_inside_the_range():
    scores = [_touchdown(v)["overall_score"] for v in (0.0, -3.0, -5.0, -8.0, -10.0)]
    assert scores == sorted(scores, reverse=True) and len(set(scores)) == len(scores)
    assert _touchdown(-5.0)["per_angle"]["shin"]["score"] == 95
    assert _touchdown(-10.0)["per_angle"]["shin"]["score"] == 90
    # Small things, small points: the edge of the range is still an A.
    assert _touchdown(-10.0)["overall_score"] == 95
    assert "red_rows" not in _touchdown(-10.0)


def test_the_shin_has_no_step_at_the_edge_of_its_range():
    values = [v / 10.0 for v in range(0, -260, -1)]
    points = [pa._run_shin_points(v) for v in values]
    assert all(a - b in (0, 1) for a, b in zip(points, points[1:]))
    assert points[-1] == pa._RUN_SHIN_FLOOR


def test_only_the_shin_is_graded_inside_its_range():
    # Knee, hip, trunk and ankle have no direction inside their bands on one
    # frame: anywhere in the band is full marks, as before.
    sc = _touchdown(0.0)
    assert {k: v["score"] for k, v in sc["per_angle"].items()} == {
        "knee": 100, "trunk": 100, "hip": 100, "ankle": 100, "shin": 100}


# --- every surface says why -------------------------------------------------

def test_the_pdf_says_which_ceiling():
    run = report_pdf.ceiling_note({"max": 89, "because": ["cadence"]})
    bike = report_pdf.ceiling_note({"max": 95, "because": ["knee_tdc"]})
    assert "stops at 89" in run and "an A is every measure graded" in run
    assert "stops at 95" in bike and "a 100 is every measure graded" in bike


def test_the_pdf_names_the_red_row_on_a_run():
    result = {
        "sport_type": "run",
        "score_breakdown": {"elbow_swing": 19.0, "cadence": 100.0},
        "score_coverage": {"capped_by": ["elbow_swing"]},
    }
    notes = report_pdf._score_notes(result, 89)
    assert any("Arm swing" in n and "an A has nothing red" in n for n in notes)


@pytest.mark.parametrize("text", [
    "A needs every measure graded",
    # a run photo saved while it was held at 89 still explains itself
    "A needs a clip",
    "film a clip for the full score",
    "'an A'} is every measure graded and in range",
])
def test_the_app_says_why(text):
    assert text in SPA
