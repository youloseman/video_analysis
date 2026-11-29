"""The two run measures with no band: stride stability and stride shape.

A fast runner with every reading in range scored 94 (2026-11-29). The six
points were three defects, not technique:

* the hip angle is an interior angle, so extension past the trunk line folded
  back under 180 and 74 deg of travel read as 34 -- the range-of-motion
  penalty then cut the hip's stability by a quarter;
* cycles were cut on knee maxima, two per stride, so half strides were
  averaged into the curve compared with the reference;
* that reference is one curve at an easy pace, and it took points for the deep
  swing fold the knee-in-swing measure grades at full marks.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from app.services.video_analysis.biomechanics import phase_portrait as pp
from app.services.video_analysis.biomechanics.landmarks import FrameAnalysis
from app.services.video_analysis.biomechanics.running_analyzer import (
    RUNNING_ANGLES,
    RunningAnalyzer,
    _thigh_side,
)
from app.services.video_analysis.biomechanics.technique_scorer import (
    RUNNING_WEIGHTS,
    score_running,
)

FPS = 30.0
STRIDE = 18  # frames, the clip's own


def _point(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=0.0, visibility=1.0)


def _frame(thigh_deg: float, forward: float) -> tuple[list, float]:
    """Landmarks for a runner whose near (right) thigh is ``thigh_deg`` ahead
    of vertical (negative = behind), trunk upright, travelling ``forward``.
    Returns the landmarks and the interior shoulder-hip-knee angle."""
    lm = [_point(0.5, 0.5) for _ in range(33)]
    sh_i, hp_i, kn_i = RUNNING_ANGLES["right"]["hip"]
    lm[hp_i] = _point(0.5, 0.5)
    lm[sh_i] = _point(0.5, 0.3)
    rad = math.radians(thigh_deg)
    lm[kn_i] = _point(0.5 + forward * 0.2 * math.sin(rad), 0.5 + 0.2 * math.cos(rad))
    return lm, 180.0 - abs(thigh_deg)


def _analyzer(thighs: list[float], forward: float = 1.0) -> RunningAnalyzer:
    a = RunningAnalyzer(fps=FPS)
    a.camera_side = "right"
    for i, thigh in enumerate(thighs):
        lm, interior = _frame(thigh, forward)
        a.add_frame_result(FrameAnalysis(
            timestamp_ms=i * 1000.0 / FPS,
            angles={"hip": interior},
            visibility={"hip": 1.0},
            extra_metrics={
                "_hip_cross": _thigh_side(lm, *RUNNING_ANGLES["right"]["hip"]),
                "_forward_sign": forward,
            },
        ))
    return a


def _swing(n: int = 90) -> list[float]:
    """A thigh swinging 40 deg ahead of the trunk line to 30 deg behind it."""
    return [5.0 + 35.0 * math.sin(2 * math.pi * i / STRIDE) for i in range(n)]


@pytest.mark.parametrize("forward", [1.0, -1.0])
def test_hip_extension_reads_past_180_whichever_way_the_runner_faces(forward):
    thighs = _swing()
    series = _analyzer(thighs, forward).unfolded_hip_series()
    assert series is not None
    for thigh, value in zip(thighs, series):
        assert value == pytest.approx(180.0 - thigh, abs=1e-6)
    # The whole swing, not its reflection.
    assert max(series) - min(series) == pytest.approx(70.0, abs=2.0)
    folded = [180.0 - abs(t) for t in thighs]
    assert max(folded) - min(folded) < 50.0


def test_no_direction_of_travel_means_no_unfolded_series():
    a = _analyzer(_swing())
    for fr in a.frame_results:
        fr.extra_metrics["_forward_sign"] = 0.0
    assert a.unfolded_hip_series() is None


def test_a_missing_point_is_a_gap_not_a_guess():
    a = _analyzer(_swing())
    a.frame_results[5].extra_metrics["_hip_cross"] = float("nan")
    series = a.unfolded_hip_series()
    assert math.isnan(series[5])
    assert not math.isnan(series[6])


def test_the_hip_range_is_read_off_the_unfolded_series():
    """Same runner, same frames: folded, the hip's range came out under the
    45 deg a runner is expected to show, and was penalised for it."""
    thighs = _swing(120)
    t = [i / FPS for i in range(len(thighs))]
    folded = {"hip": [180.0 - abs(x) for x in thighs], "knee": [150.0] * len(thighs)}
    unfolded = [180.0 - x for x in thighs]
    before = pp.compute_phase_portraits(folded, t, "run")["joints"]["hip"]
    after = pp.compute_phase_portraits(
        folded, t, "run", series_override={"hip": unfolded},
    )["joints"]["hip"]
    assert before["angle_range"] < pp.EXPECTED_ROM["run"]["hip"]
    assert after["angle_range"] == pytest.approx(70.0, abs=2.0)


def test_an_override_of_the_wrong_length_is_ignored():
    thighs = _swing(60)
    t = [i / FPS for i in range(len(thighs))]
    series = {"hip": [180.0 - abs(x) for x in thighs]}
    out = pp.compute_phase_portraits(series, t, "run", series_override={"hip": [1.0, 2.0]})
    assert out["joints"]["hip"]["angle_range"] < 50.0


def _knee(n: int) -> list[float]:
    """A runner's knee: straight at contact, straight again at toe-off, folded
    in swing. Two near-equal maxima per stride -- what peak detection cut on."""
    one = [155, 158, 155, 152, 151, 154, 155, 150, 138, 118, 96, 76, 64, 62, 72, 91, 113, 135]
    return [float(one[i % STRIDE]) for i in range(n)]


def test_cycles_are_cut_on_contacts_not_on_knee_maxima():
    n = 110
    t = [i / FPS for i in range(n)]
    series = {"knee": _knee(n), "hip": [150.0 + 10 * math.sin(i) for i in range(n)]}
    starts = list(range(0, n, STRIDE))
    out = pp.compute_phase_portraits(series, t, "run", cycle_starts=starts)
    for joint in ("knee", "hip"):
        j = out["joints"][joint]
        assert j["cycles_from"] == "contacts"
        assert {c["end_idx"] - c["start_idx"] for c in j["cycles"]} == {STRIDE}


def test_a_missed_contact_is_dropped_not_averaged_as_a_long_stride():
    t = np.arange(120) / FPS
    starts = [0, 18, 36, 72, 90, 108]  # the contact at 54 was missed
    cycles = pp._cycles_from_starts(starts, t)
    assert [(c["start_idx"], c["end_idx"]) for c in cycles] == [
        (0, 18), (18, 36), (72, 90), (90, 108),
    ]


@pytest.mark.parametrize("starts", [None, [], [10], [10, 28]])
def test_too_few_contacts_fall_back_to_peak_detection(starts):
    n = 110
    t = [i / FPS for i in range(n)]
    out = pp.compute_phase_portraits({"knee": _knee(n)}, t, "run", cycle_starts=starts)
    assert out["joints"]["knee"]["cycles_from"] == "peaks"


def test_bike_is_untouched():
    n = 120
    t = [i / FPS for i in range(n)]
    series = {"left_knee": [110.0 + 35 * math.sin(2 * math.pi * i / 20) for i in range(n)]}
    out = pp.compute_phase_portraits(series, t, "bike", camera_side="left")
    assert out["joints"]["left_knee"]["cycles_from"] == "peaks"


# --- steadiness: how alike the strides are ---------------------------------

def _strides(fold: list[float], straight: list[float]) -> tuple[np.ndarray, list[dict]]:
    """One stride per (fold, straight) pair: the knee straight at contact,
    folded to ``fold`` in swing."""
    series: list[float] = []
    cycles = []
    for lo, hi in zip(fold, straight):
        start = len(series)
        series += [lo + (hi - lo) * (0.5 + 0.5 * math.cos(2 * math.pi * i / STRIDE))
                   for i in range(STRIDE)]
        cycles.append({"start_idx": start, "end_idx": start + STRIDE})
    series.append(straight[-1])
    return np.array(series), cycles


def test_identical_strides_are_steady():
    series, cycles = _strides([65.0] * 6, [155.0] * 6)
    out = pp.stride_steadiness(series, cycles)
    assert out["strides"] == 6
    assert out["variation_deg"] == 0.0
    assert out["score"] == 100.0


def test_a_stride_that_wanders_loses_points_for_it():
    steady, c1 = _strides([65, 66, 64, 65, 66, 64], [155, 156, 154, 155, 156, 154])
    loose, c2 = _strides([55, 75, 60, 78, 52, 70], [150, 160, 148, 162, 152, 158])
    a, b = pp.stride_steadiness(steady, c1), pp.stride_steadiness(loose, c2)
    assert a["variation_deg"] < pp.STEADINESS_FLOOR_DEG and a["score"] == 100.0
    assert b["variation_deg"] > 5 and b["score"] < a["score"] - 20


def test_the_score_does_not_depend_on_how_fast_the_legs_turn():
    """What the hull-area score measured: the same stride at a higher cadence
    scored lower. Steadiness reads positions, so it cannot."""
    series, cycles = _strides([60, 62, 61, 63], [155, 154, 156, 155])
    slow = pp.stride_steadiness(np.repeat(series, 2), [
        {"start_idx": c["start_idx"] * 2, "end_idx": c["end_idx"] * 2} for c in cycles
    ])
    assert slow["variation_deg"] == pp.stride_steadiness(series, cycles)["variation_deg"]


def test_two_strides_are_not_enough_to_call_it_steady():
    series, cycles = _strides([65.0, 65.0], [155.0, 155.0])
    assert pp.stride_steadiness(series, cycles) is None


def test_a_stride_full_of_gaps_is_not_read():
    series, cycles = _strides([65.0] * 4, [155.0] * 4)
    series[cycles[1]["start_idx"]:cycles[1]["start_idx"] + 9] = np.nan
    assert pp.stride_steadiness(series, cycles)["strides"] == 3


def test_a_run_without_contact_cut_strides_has_no_stability_score():
    """Peak-cut cycles are half strides as often as not; a spread across them
    would grade the cutting."""
    n = 110
    t = [i / FPS for i in range(n)]
    out = pp.compute_phase_portraits({"knee": _knee(n)}, t, "run")
    assert out["joints"]["knee"]["stability_score"] is None
    assert out["overall_stability_score"] is None


def test_a_run_cut_on_contacts_is_scored_on_its_steadiness():
    n = 110
    t = [i / FPS for i in range(n)]
    out = pp.compute_phase_portraits(
        {"knee": _knee(n)}, t, "run", cycle_starts=list(range(0, n, STRIDE)),
    )
    knee = out["joints"]["knee"]
    assert knee["steadiness"]["strides"] >= 5
    assert knee["stability_score"] == knee["steadiness"]["score"] == 100.0
    assert out["overall_stability_score"] == 100.0


def test_a_ride_keeps_its_own_stability_score():
    n = 120
    t = [i / FPS for i in range(n)]
    series = {"left_knee": [110.0 + 35 * math.sin(2 * math.pi * i / 20) for i in range(n)]}
    knee = pp.compute_phase_portraits(series, t, "bike", camera_side="left")["joints"]["left_knee"]
    assert knee["steadiness"] is None
    assert knee["stability_score"] is not None


# --- the score -------------------------------------------------------------

def _summary(similarity: float) -> dict:
    return {
        "trunk_lean_avg": 5.0, "cadence_spm": 180, "vertical_oscillation_m": 0.08,
        "biomechanics": {
            "phase_portraits": {"overall_stability_score": 95.0},
            "waveform": {"overall_similarity_score": similarity},
        },
    }


_ANGLES = {"knee": {"p95": 155.0, "p05": 70.0}, "elbow": {"mean": 85.0}}


def test_stride_shape_is_shown_not_scored():
    assert "waveform_similarity" not in RUNNING_WEIGHTS
    low = score_running(_summary(20.0), _ANGLES)
    high = score_running(_summary(100.0), _ANGLES)
    assert low["overall_score"] == high["overall_score"]
    assert "waveform_similarity" not in low["component_scores"]
    assert low["coverage"]["measures_total"] == len(RUNNING_WEIGHTS)


def test_run_weights_sum_to_one():
    assert sum(RUNNING_WEIGHTS.values()) == pytest.approx(1.0)


def test_a_runner_in_range_with_a_steady_stride_is_not_held_at_94():
    """The clip's own readings after the fix: everything in range, stability 95."""
    assert score_running(_summary(47.0), _ANGLES)["overall_score"] >= 99
