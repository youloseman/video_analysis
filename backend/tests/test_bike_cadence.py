"""Bike cadence: timed from the same BDC/TDC extremes the knee is read on,
shown in rpm and never graded (Artur 2026-12-06). A clip whose clock is wrong
(slow motion) or with too few strokes gets no number at all."""
from __future__ import annotations

import math

import numpy as np

from app.services.video_analysis.biomechanics.cycling_analyzer import CyclingAnalyzer, shown_cadence


def _analyzer(fps: float, period: float, n: int, stride: int = 1) -> CyclingAnalyzer:
    series = [105.0 + 40.0 * math.sin(2 * math.pi * i / period) for i in range(n)]
    an = CyclingAnalyzer(fps=fps, frame_aspect=9 / 16)
    an._near_side = "right"
    an.camera_side = "right"
    an.right_knee_angles = list(series)
    an.left_knee_angles = [float("nan")] * n
    an.angle_history["right_knee"] = list(series)
    an.angle_timestamps = [i * stride / fps for i in range(n)]
    return an


def _peaks(an: CyclingAnalyzer) -> dict:
    arr = np.array(an.angle_history["right_knee"], dtype=float)
    return an._bdc_tdc_from_peaks(arr, raw_valid=~np.isnan(arr))


def test_cadence_from_the_stroke_period():
    # 40 frames a revolution at 60 fps = 1.5 Hz = 90 rpm
    assert abs(_peaks(_analyzer(60.0, 40.0, 400))["cadence_rpm"] - 90.0) < 1.0


def test_cadence_uses_the_series_own_rate_on_decimated_clips():
    # sampled every 4th frame of a 60 fps clip: 10 samples a revolution is still 90 rpm
    assert abs(_peaks(_analyzer(60.0, 10.0, 120, stride=4))["cadence_rpm"] - 90.0) < 1.0


def test_a_rider_cadence_is_shown_rounded():
    assert shown_cadence(89.6, 8) == 90


def test_slow_motion_cadence_is_dropped():
    # an 8x slow-motion clip read off its own clock: ~11 rpm, not a rider's cadence
    assert shown_cadence(11.2, 8) is None
    assert shown_cadence(160.0, 8) is None


def test_two_strokes_are_not_enough():
    assert shown_cadence(90.0, 2) is None
    assert shown_cadence(None, 9) is None


def test_pdf_lists_cadence_as_not_graded():
    from app.services.review_pdf import metric_rows
    rows = metric_rows({"sport_specific_metrics": {"cadence_rpm": 84}, "cycling_position": "tt_aero"})
    row = next(r for r in rows if r["field"] == "cadence_rpm")
    assert row["band"] is None and row["status"] == "info" and "not graded" in row["noband"]


def test_pdf_ends_with_the_app_store_code():
    from app.services.report_pdf import APP_STORE_URL, app_qr_block
    block = app_qr_block()
    assert APP_STORE_URL in block and "<svg" in block and "Flapp for iPhone" in block
