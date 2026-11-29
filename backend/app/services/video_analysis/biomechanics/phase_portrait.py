"""Module 2: Phase portraits (angle vs angular velocity).

Computes angular velocity via central differences, detects gait cycles
via peak detection, and measures movement stability via ConvexHull area
on the phase portrait (angle, angular_velocity) scatter.

Smaller hull area = more consistent/stable movement pattern.
"""

from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

# Joints to analyze per sport
SPORT_JOINTS = {
    "run": ["knee", "hip"],  # Unprefixed: near-side only (set by running_analyzer)
    "bike": ["left_knee", "right_knee", "left_hip", "right_hip", "left_ankle", "right_ankle"],
    "swim": ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow"],
}

# Minimum data points for meaningful phase portrait
MIN_POINTS = 15

# Minimum cycles for stability scoring
MIN_CYCLES = 2

# Expected ROM per joint per sport (degrees) for ROM penalty
# Sources: Bini et al. 2011, Novacheck 1998, Fonda & Sarabon 2012
EXPECTED_ROM = {
    "run": {
        "knee": 80, "hip": 45,  # Unprefixed: near-side only
    },
    "bike": {
        "left_knee": 70, "right_knee": 70,
        "left_hip": 40, "right_hip": 40,
        "left_ankle": 30, "right_ankle": 30,
    },
    "swim": {
        "left_shoulder": 160, "right_shoulder": 160,
        "left_elbow": 90, "right_elbow": 90,
    },
}


def _compute_angular_velocity(angles: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Compute angular velocity using central differences.

    Returns array of same length (endpoints use forward/backward difference).
    Units: degrees/second. NaN values in angles propagate to velocity.
    """
    n = len(angles)
    velocity = np.full(n, np.nan)

    if n < 3:
        return velocity

    # Central differences for interior points
    for i in range(1, n - 1):
        dt = timestamps[i + 1] - timestamps[i - 1]
        if dt > 0 and not (np.isnan(angles[i + 1]) or np.isnan(angles[i - 1])):
            velocity[i] = (angles[i + 1] - angles[i - 1]) / dt

    # Forward difference for first point
    dt0 = timestamps[1] - timestamps[0]
    if dt0 > 0 and not (np.isnan(angles[0]) or np.isnan(angles[1])):
        velocity[0] = (angles[1] - angles[0]) / dt0

    # Backward difference for last point
    dtn = timestamps[-1] - timestamps[-2]
    if dtn > 0 and not (np.isnan(angles[-1]) or np.isnan(angles[-2])):
        velocity[-1] = (angles[-1] - angles[-2]) / dtn

    return velocity


def peak_velocities(velocity: np.ndarray) -> tuple[float | None, float | None]:
    """Robust peak angular speeds: ``(extension_dps, flexion_dps)``, both >= 0.

    Extension is the joint opening (angle increasing, positive velocity);
    flexion is it closing. Both come back as positive magnitudes because
    "how fast" is the question and the sign is already in the name.

    Percentiles, not min/max. A peak over hundreds of frames is a
    single-sample statistic, so one mistracked frame sets it -- always in the
    alarming direction. This is the same lesson ``compute_angle_statistics``
    already writes down for p05/p95 on the angles themselves, applied to the
    derivative, where a lone bad frame does far more damage: differentiating
    turns a one-frame position error into a large spurious velocity.

    Returns ``(None, None)`` when there is not enough valid velocity to speak.
    """
    valid = velocity[~np.isnan(velocity)]
    if valid.size < MIN_POINTS:
        return None, None
    extension = float(np.percentile(valid, 95))
    flexion = float(np.percentile(valid, 5))
    return (
        round(max(0.0, extension), 1),
        round(max(0.0, -flexion), 1),
    )


def _detect_cycles(angles: np.ndarray, timestamps: np.ndarray) -> list[dict[str, Any]]:
    """Detect movement cycles using peak detection on the angle signal.

    NaN-safe: filters out NaN before peak detection, maps indices back.
    Returns list of cycle dicts with start/end indices and timestamps.
    """
    from scipy.signal import find_peaks

    # Filter out NaN for peak detection
    valid_mask = ~np.isnan(angles)
    valid_angles = angles[valid_mask]
    valid_indices = np.where(valid_mask)[0]

    if len(valid_angles) < MIN_POINTS:
        return []

    # Find peaks (maxima in angle signal = e.g., knee extension peaks)
    # Distance: at least 5 samples between peaks to avoid false positives
    prominence = max(5.0, np.nanstd(valid_angles) * 0.5)
    peaks, properties = find_peaks(valid_angles, distance=5, prominence=prominence)

    if len(peaks) < MIN_CYCLES:
        # Try with lower prominence
        peaks, properties = find_peaks(valid_angles, distance=4, prominence=prominence * 0.5)

    # Map peak indices back to original array coordinates
    original_peaks = valid_indices[peaks]

    cycles = []
    for i in range(len(original_peaks) - 1):
        start_idx = int(original_peaks[i])
        end_idx = int(original_peaks[i + 1])
        cycles.append({
            "start_idx": start_idx,
            "end_idx": end_idx,
            "start_time": float(timestamps[start_idx]),
            "end_time": float(timestamps[end_idx]),
            "duration": float(timestamps[end_idx] - timestamps[start_idx]),
        })

    return cycles


# A stride cut on contacts is kept when its length is within this share of the
# median: one missed contact makes a cycle twice as long, and that is two
# strides, not a slow one.
STRIDE_LENGTH_TOLERANCE = 0.35


def _cycles_from_starts(
    starts: list[int], timestamps: np.ndarray,
) -> list[dict[str, Any]]:
    """Cycles between consecutive stride starts (near-foot contacts).

    Empty when fewer than MIN_CYCLES plausible strides remain; the caller then
    falls back to peak detection.
    """
    n = len(timestamps)
    frames = sorted({int(s) for s in starts if 0 <= int(s) < n})
    if len(frames) < MIN_CYCLES + 1:
        return []
    lengths = np.diff(frames)
    median = float(np.median(lengths))
    if median <= 0:
        return []
    cycles = []
    for start_idx, end_idx in zip(frames[:-1], frames[1:]):
        if abs((end_idx - start_idx) - median) > STRIDE_LENGTH_TOLERANCE * median:
            continue
        cycles.append({
            "start_idx": start_idx,
            "end_idx": end_idx,
            "start_time": float(timestamps[start_idx]),
            "end_time": float(timestamps[end_idx]),
            "duration": float(timestamps[end_idx] - timestamps[start_idx]),
        })
    return cycles if len(cycles) >= MIN_CYCLES else []


# --- stride-to-stride steadiness (running) ---------------------------------
#
# What "stride stability" is graded on for a run. It used to be the hull area
# of the phase portrait over the range squared, and that is a function of how
# FAST the joint cycles, not of how alike the cycles are: a clean sinusoid
# scores 100 - (pi * omega / 8), about 96 at running cadence whatever the
# runner does. Once the hip's range was read in full (unfolded_hip_series)
# five real clips scored 94.9 to 95.8 -- one point off for everybody.
#
# This is the thing the name says: each stride, cut contact to contact, has a
# most-flexed and a most-extended position of the joint, and the spread of
# those across strides is how far the runner's stride wanders. The extremes
# rather than the whole curve, because a cut that lands one frame early shifts
# the curve by 20 deg where the knee is moving fastest and by nothing where it
# turns around.
#
# Strides needed before a spread means anything.
MIN_STRIDES_FOR_STEADINESS = 3
# A stride with more of its frames missing than this is not read.
MAX_STRIDE_GAP_SHARE = 0.2
# Spread the instrument makes by itself: full marks up to here.
STEADINESS_FLOOR_DEG = 2.0
# Points lost per degree of spread past the floor.
STEADINESS_SLOPE = 8.0


def stride_steadiness(
    angles: np.ndarray, cycles: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Spread of a joint's two extremes across strides, in degrees.

    None with fewer than MIN_STRIDES_FOR_STEADINESS readable strides.
    """
    lows: list[float] = []
    highs: list[float] = []
    for cycle in cycles:
        segment = angles[cycle["start_idx"]:cycle["end_idx"] + 1]
        if len(segment) < 4:
            continue
        finite = np.isfinite(segment)
        if 1.0 - finite.mean() > MAX_STRIDE_GAP_SHARE:
            continue
        lows.append(float(np.min(segment[finite])))
        highs.append(float(np.max(segment[finite])))
    if len(lows) < MIN_STRIDES_FOR_STEADINESS:
        return None
    low_sd = float(np.std(lows, ddof=1))
    high_sd = float(np.std(highs, ddof=1))
    variation = (low_sd + high_sd) / 2.0
    return {
        "strides": len(lows),
        "variation_deg": round(variation, 1),
        "flexed_sd_deg": round(low_sd, 1),
        "extended_sd_deg": round(high_sd, 1),
        "score": steadiness_score(variation),
    }


def steadiness_score(variation_deg: float) -> float:
    """0-100 from the stride-to-stride spread: full marks inside the
    instrument's own spread, STEADINESS_SLOPE points a degree past it."""
    over = max(0.0, variation_deg - STEADINESS_FLOOR_DEG)
    return round(max(0.0, 100.0 - over * STEADINESS_SLOPE), 1)


def _compute_hull_area(angles: np.ndarray, velocities: np.ndarray) -> float:
    """Compute ConvexHull area of the phase portrait scatter.

    Returns area in (degrees * degrees/second) units.
    Returns 0 if hull computation fails (e.g., collinear points).
    """
    from scipy.spatial import ConvexHull

    points = np.column_stack([angles, velocities])

    # Remove duplicates and NaN
    valid = ~(np.isnan(points).any(axis=1))
    points = points[valid]

    if len(points) < 4:
        return 0.0

    # Check for degeneracy (all points collinear)
    if np.std(points[:, 0]) < 1e-6 or np.std(points[:, 1]) < 1e-6:
        return 0.0

    try:
        hull = ConvexHull(points)
        return float(hull.volume)  # In 2D, volume = area
    except Exception:
        return 0.0


def _hull_area_to_score(
    area: float, angle_range: float,
    joint_name: str = "", sport_type: str = "run",
) -> float:
    """Convert hull area to stability score (0-100).

    Normalized by angle range to make scores comparable across joints.
    Smaller area = higher score (more stable pattern).
    Applies ROM penalty if observed ROM is below expected for the joint/sport.
    """
    if angle_range < 1.0:
        return 50.0  # Can't judge stability with no movement

    # Normalize area by angle_range^2 to get a dimensionless measure
    normalized = area / (angle_range ** 2)

    # Empirical mapping: normalized area of ~50 = decent, ~200+ = poor
    # Score: 100 at normalized=0, decreasing to 0
    score = max(0.0, 100.0 - normalized * 0.5)

    # ROM penalty: if joint shows less ROM than expected, discount the score
    expected_rom = EXPECTED_ROM.get(sport_type, {}).get(joint_name, 0)
    if expected_rom > 0:
        rom_factor = min(1.0, angle_range / expected_rom)
        score = score * rom_factor

    return round(score, 1)


def _get_joints_for_sport(sport_type: str, camera_side: str | None) -> list[str]:
    """Get joints to analyze, ordered near-side first for side-view sports."""
    base_joints = SPORT_JOINTS.get(sport_type, SPORT_JOINTS["run"])
    # Running: unprefixed keys, no reordering needed
    if sport_type in ("swim", "run") or not camera_side:
        return base_joints

    # Bike: reorder near-side first, then far-side
    near = camera_side
    far = "right" if near == "left" else "left"
    near_joints = [j for j in base_joints if j.startswith(near)]
    far_joints = [j for j in base_joints if j.startswith(far)]
    midline = [j for j in base_joints if not j.startswith("left") and not j.startswith("right")]
    return near_joints + midline + far_joints


def compute_phase_portraits(
    angle_history: dict[str, list[float]],
    timestamps: list[float],
    sport_type: str,
    camera_side: str | None = None,
    *,
    series_override: dict[str, list[float]] | None = None,
    cycle_starts: list[int] | None = None,
) -> dict[str, Any]:
    """Compute phase portraits for sport-relevant joints.

    Args:
        angle_history: Filtered angle time-series (from Butterworth).
        timestamps: Time in seconds for each frame.
        sport_type: 'run', 'bike', or 'swim'.
        camera_side: 'left' or 'right' -- side facing camera (for tagging).
        series_override: Filtered series to read INSTEAD of angle_history for
            the named joints. Running passes the hip unfolded through 180 deg
            (RunningAnalyzer.unfolded_hip_series), so range and repeatability
            see the whole swing of the thigh, not its reflection.
        cycle_starts: Frames where a stride starts (near-foot contacts). When
            they give at least MIN_CYCLES plausible strides, every joint is cut
            on them; otherwise each joint keeps its own peak detection.

    Returns:
        Dict with per-joint phase portrait data and overall stability score.
    """
    joints = _get_joints_for_sport(sport_type, camera_side)
    ts = np.array(timestamps, dtype=np.float64)
    overrides = series_override or {}
    stride_cycles = _cycles_from_starts(cycle_starts, ts) if cycle_starts else []

    joint_results: dict[str, Any] = {}
    stability_scores: list[float] = []

    for joint in joints:
        series = overrides.get(joint)
        if series is None or len(series) != len(angle_history.get(joint, [])):
            series = angle_history.get(joint)
        if series is None or len(series) < MIN_POINTS:
            continue

        angles = np.array(series, dtype=np.float64)

        # Ensure same length as timestamps
        min_len = min(len(angles), len(ts))
        angles = angles[:min_len]
        t = ts[:min_len]

        # Compute angular velocity
        velocity = _compute_angular_velocity(angles, t)

        # Cycles: the stride's own contacts when the caller has them, else
        # this joint's peaks.
        cycles = [c for c in stride_cycles if c["end_idx"] < min_len]
        cycles_from = "contacts"
        if len(cycles) < MIN_CYCLES:
            cycles = _detect_cycles(angles, t)
            cycles_from = "peaks"

        # Skip joints with 0 cycles (far-side noisy data, no meaningful pattern)
        if len(cycles) == 0:
            logger.info("PHASE_PORTRAIT_SKIP", joint=joint, reason="0_cycles")
            continue

        # Compute hull area for stability
        hull_area = _compute_hull_area(angles, velocity)
        valid_angles = angles[~np.isnan(angles)]
        angle_range = float(np.max(valid_angles) - np.min(valid_angles)) if len(valid_angles) > 0 else 0.0
        steadiness = None
        if sport_type == "run":
            # A run is graded on how alike its strides are, and only strides
            # cut on contacts can say (see stride_steadiness). No such strides,
            # no score: the scorer then reports the measure as not graded.
            steadiness = (
                stride_steadiness(angles, cycles) if cycles_from == "contacts" else None
            )
            stability = steadiness["score"] if steadiness else None
        else:
            stability = _hull_area_to_score(
                hull_area, angle_range, joint_name=joint, sport_type=sport_type,
            )
        if stability is not None:
            stability_scores.append(stability)

        # Downsample data points for JSON (keep max 200 points, skip NaN)
        step = max(1, len(angles) // 200)
        data_points = [
            {"angle": round(float(angles[i]), 1), "velocity": round(float(velocity[i]), 1)}
            for i in range(0, len(angles), step)
            if not (np.isnan(angles[i]) or np.isnan(velocity[i]))
        ]

        valid_velocity = velocity[~np.isnan(velocity)]
        vel_range = float(np.max(valid_velocity) - np.min(valid_velocity)) if len(valid_velocity) > 0 else 0.0

        # Tag near/far side for side-view sports
        if sport_type == "run":
            # Running uses unprefixed keys -- always near-side, always reliable
            side = "near"
            reliable = True
        elif camera_side and sport_type == "bike":
            side = "near" if joint.startswith(camera_side) else "far"
            reliable = side == "near"
        else:
            side = "both"
            reliable = True

        peak_ext, peak_flex = peak_velocities(velocity)

        joint_results[joint] = {
            "data_points": data_points,
            "hull_area": round(hull_area, 1),
            "stability_score": stability,
            "steadiness": steadiness,
            "cycles": cycles,
            "cycles_from": cycles_from,
            "angle_range": round(angle_range, 1),
            "velocity_range": round(vel_range, 1),
            # How fast the joint opens and closes (deg/s). Already implied by
            # the portrait's vertical extent, but that was only ever surfaced
            # as a range -- these are the numbers a coach reads.
            "peak_extension_velocity": peak_ext,
            "peak_flexion_velocity": peak_flex,
            "side": side,
            "reliable": reliable,
        }

    # Zero detected cycles means nothing was measured: report None and let
    # the scorer skip the component. The old neutral 50.0 let 12% of the
    # rubric be "measured" by an invented value -- against the contract the
    # rest of this family keeps (absence over phantom).
    overall_stability = (
        round(float(np.mean(stability_scores)), 1) if stability_scores else None
    )

    logger.info(
        "PHASE_PORTRAIT_DEBUG",
        sport=sport_type,
        camera_side=camera_side,
        joints_analyzed=len(joint_results),
        overall_stability=overall_stability,
    )

    return {
        "joints": joint_results,
        "overall_stability_score": overall_stability,
    }


def summary_peak_velocities(
    phase_data: dict[str, Any] | None,
    sport_type: str,
    camera_side: str | None,
) -> dict[str, Any]:
    """Lift the near-side knee's peak speeds out for the summary.

    The knee, because it is the fastest joint a side view measures well and
    the one both sports are read from: in running the late-swing extension
    speed is the hamstring's loading rate, and on a bike how evenly the knee
    opens and closes is what "smooth pedalling" means.

    Deliberately NOT graded against a band. Two reasons, both real:

    * Angular velocity is **speed-dependent**. The published figures come from
      lab runs at a stated pace, and this pipeline does not know how fast the
      athlete was going. A band would be a verdict on their pace.
    * It is also **filter-dependent**. Every low-pass attenuates a derivative,
      and this pipeline's angle cutoff is a fixed constant whose value has
      never been validated end to end (see ``butterworth_filter``). The number
      is comparable to the athlete's own previous clip on the same settings,
      and not to a textbook.

    Returns ``{}`` when the joint was not analysed, so a caller can treat the
    metric as absent rather than zero.
    """
    joints = (phase_data or {}).get("joints") or {}
    key = "knee" if sport_type == "run" else f"{camera_side or 'left'}_knee"
    data = joints.get(key)
    if not isinstance(data, dict):
        return {}
    extension = data.get("peak_extension_velocity")
    flexion = data.get("peak_flexion_velocity")
    if extension is None and flexion is None:
        return {}
    out: dict[str, Any] = {}
    if extension is not None:
        out["knee_extension_velocity_dps"] = extension
    if flexion is not None:
        out["knee_flexion_velocity_dps"] = flexion
    # Says out loud that this is a self-comparison, not a benchmark. The UI and
    # the coach prompt both key off it rather than restating the argument.
    out["knee_velocity_relative"] = True
    return out
