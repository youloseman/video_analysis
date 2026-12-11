"""Cycling bike fit analysis module.

Analyzes pedal stroke phases, knee angles at BDC/TDC, trunk position,
and saddle height. Adapted from MEDIAPIPE_PROJECT_ANALYSIS.md section 16.2.
"""

import math
from collections import Counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import structlog

from app.services.video_analysis.biomechanics.angle_calculator import (
    SPORT_LANDMARK_VISIBILITY,
    calculate_angle_2d,
    calculate_forearm_tilt_2d,
    calculate_head_alignment_2d,
    calculate_segment_to_vertical,
)
from app.services.video_analysis.biomechanics.base_analyzer import SportAnalyzer
from app.services.video_analysis.biomechanics.cycling_positions import (
    get_cycling_reference,
    knee_bdc_high_margin,
    knee_bdc_steadiness,
    saddle_fit_score,
    saddle_verdict,
    get_position_label,
)
from app.services.video_analysis.biomechanics.landmarks import FrameAnalysis

logger = structlog.get_logger()

NAN = float("nan")

# Ankle (knee-ankle-foot interior) angle at BDC. The recreational
# reference curve (bike_reference.json) sits at ~109 deg (SD ~9) at the
# bottom of the stroke. A markedly larger angle means the foot is
# plantarflexed -- toe pointing down -- which lengthens the effective
# leg and can make knee_at_bdc read as correctly-set while the saddle
# is actually too high. We flag toe-down past ~mean+1.8*SD so the saddle
# assessment can be caveated rather than trusted as exact.
ANKLE_BDC_PLANTARFLEXION_DEG = 125.0
# Plausibility envelope for a sampled ankle-at-BDC value; readings
# outside this are tracking noise, not a real foot angle.
_ANKLE_BDC_BOUNDS = (60.0, 170.0)
# Torso-thigh angle at the top and bottom of the stroke. TT riders close to
# ~40 at TDC and a casual rider opens past 130 at BDC; outside these the
# sample is a tracking artefact.
_HIP_TDC_BOUNDS = (20.0, 110.0)
_HIP_BDC_BOUNDS = (60.0, 160.0)

# --- Pedalling style -------------------------------------------------------
#
# Read from the ankle angle's DISTRIBUTION across the clip, never from where in
# the stroke a given frame sits: reading crank position off this landmark was
# measured and abandoned (it is far too noisy frame-to-frame). A median over
# hundreds of frames is a different statistic from a single frame's angle, and
# it is the one that survives the noise.
#
# The zone edges come off the same anchor as the plantarflexion flag above --
# the recreational reference curve, ~109 deg at BDC with SD ~9 -- so toe-down
# starts where that flag already fires (mean + 1.8 SD) and heel-down is its
# mirror (mean - 1.8 SD). One anchor, two thresholds, no second opinion about
# what neutral means.
ANKLE_HEEL_DOWN_MAX_DEG = 93.0
ANKLE_TOE_DOWN_MIN_DEG = ANKLE_BDC_PLANTARFLEXION_DEG      # 125.0
# A style needs most of the stroke to agree before it is a style rather than a
# tendency. Below this the foot is called neutral.
_STYLE_DOMINANT_SHARE = 0.5
# Spread (p90-p10) past which the foot is working through the stroke rather
# than holding an angle -- "ankling" in fitting language.
_ANKLING_SPREAD_DEG = 25.0
# How much of the clip has to yield a plausible ankle angle before any of this
# is reported. Below it the honest answer is that the foot was not readable.
_STYLE_MIN_READABLE_SHARE = 0.6
_STYLE_MIN_FRAMES = 40


def _shares_to_percent(shares: dict[str, float]) -> dict[str, int]:
    """Fractions -> whole percents that add to 100.

    Rounding three shares independently gives 99 or 101 often enough to be
    noticed under a bar; the remainder goes to the largest zone, which is the
    one whose single percent moves least in relative terms.
    """
    pct = {k: int(round(v * 100)) for k, v in shares.items()}
    drift = 100 - sum(pct.values())
    if drift and pct:
        biggest = max(pct, key=lambda k: pct[k])
        pct[biggest] += drift
    return pct

# Indices used to assess camera-side reliability per frame (shoulders+hips).
_CAMERA_SIDE_INDICES = (11, 12, 23, 24)
# How many frames to consider for the quality-vote window.
CAMERA_SIDE_EARLY_WINDOW = 30
# How many top-quality frames to vote with.
CAMERA_SIDE_TOP_K = 5
# Minimum quality score for a frame to qualify as a voter.
CAMERA_SIDE_MIN_QUALITY = 0.3


def _frame_quality_score(frame_result: dict[str, Any]) -> float:
    """0..1 score of how trustworthy a frame's camera-side signal is.

    Higher when shoulders+hips have high MediaPipe visibility AND none
    of their (x, y, z) coordinates are NaN. Quality voting picks the
    highest-scoring frames within an early window so ``camera_side``
    isn't pinned by a glitched frame[0].
    """
    wl = frame_result.get("world_landmarks") or []
    if len(wl) < max(_CAMERA_SIDE_INDICES) + 1:
        return 0.0

    visibilities: list[float] = []
    nan_count = 0
    for idx in _CAMERA_SIDE_INDICES:
        lm = wl[idx]
        visibilities.append(float(getattr(lm, "visibility", 0.0)))
        for axis in ("x", "y", "z"):
            v = getattr(lm, axis, math.nan)
            if not isinstance(v, (int, float)) or math.isnan(v):
                nan_count += 1

    if not visibilities:
        return 0.0
    avg_vis = sum(visibilities) / len(visibilities)
    nan_penalty = nan_count / (len(_CAMERA_SIDE_INDICES) * 3)
    return max(0.0, avg_vis * (1.0 - nan_penalty))


def determine_locked_camera_side(
    frame_results: list[dict[str, Any]],
    k: int = CAMERA_SIDE_TOP_K,
    early_window: int = CAMERA_SIDE_EARLY_WINDOW,
) -> tuple[str, dict[str, Any]]:
    """Pick the camera-facing side from the top-K quality frames.

    More robust than voting on frame[0] alone because:
      - frame[0] can be a MediaPipe initialization glitch.
      - Z noise on a single frame can flip the result.
      - Multiple frames vote, majority wins (tie -> "left" alphabetic).

    Returns ``(side, meta)`` where ``meta`` carries the votes used,
    average quality, and a fallback flag for diagnostics.
    """
    candidates = frame_results[:early_window]
    scored: list[tuple[int, float]] = [
        (i, _frame_quality_score(fr)) for i, fr in enumerate(candidates)
    ]
    # Stable sort by descending quality, frame index breaks ties.
    scored.sort(key=lambda x: (-x[1], x[0]))
    top = [
        (candidates[i], score)
        for i, score in scored[:k]
        if score >= CAMERA_SIDE_MIN_QUALITY
    ]

    if not top:
        return "left", {
            "votes": [],
            "fallback": True,
            "fallback_reason": "no_quality_frames",
            "quality_frames_used": 0,
            "avg_quality": 0.0,
        }

    votes: list[str] = []
    for fr, _score in top:
        wl = fr["world_landmarks"]
        try:
            l_z = (wl[11].z + wl[23].z) / 2.0
            r_z = (wl[12].z + wl[24].z) / 2.0
        except (IndexError, AttributeError):
            continue
        if math.isnan(l_z) or math.isnan(r_z):
            continue
        votes.append("left" if l_z < r_z else "right")

    if not votes:
        return "left", {
            "votes": [],
            "fallback": True,
            "fallback_reason": "no_valid_z",
            "quality_frames_used": len(top),
            "avg_quality": round(
                sum(s for _, s in top) / max(len(top), 1), 3
            ),
        }

    counts = Counter(votes)
    # Sorted by count desc, then alphabetic (deterministic tiebreak).
    side = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[0][0]
    return side, {
        "votes": votes,
        "fallback": False,
        "quality_frames_used": len(top),
        "avg_quality": round(sum(s for _, s in top) / len(top), 3),
    }


def _strip_z(lm: Any) -> SimpleNamespace:
    """Project a landmark onto the sagittal (x, y) plane.

    Defense-in-depth: today the four cycling angle functions ignore z,
    but a future change to any of them would silently leak depth noise
    into the bike pipeline if we passed raw 3D landmarks through. By
    pinning z to 0 here we guarantee the cycling computation is strictly
    2D regardless of upstream landmark contents.
    """
    return SimpleNamespace(
        x=lm.x,
        y=lm.y,
        z=0.0,
        visibility=getattr(lm, "visibility", 1.0),
    )


def _image_plane(lm: Any, aspect: float) -> SimpleNamespace:
    """A normalized landmark in true image proportions (x scaled by W/H).

    Normalized coordinates are fractions of DIFFERENT axes -- x of the
    width, y of the height -- so an angle computed on them directly is
    stretched by the frame's aspect ratio (a portrait clip nearly doubles
    every vertical distance). Rescaling x by W/H restores the geometry the
    camera actually recorded, the same one the overlay draws.
    """
    x, y = lm.x, lm.y
    return SimpleNamespace(
        x=x if x is None else x * aspect,
        y=y,
        z=0.0,
        visibility=getattr(lm, "visibility", 1.0),
    )


# How the trunk angle is read, stamped on every result
# (diagnostics.trunk_angle_method.method) so a stored report says which
# formula its number came from. Until 2026-11-17 the top of the segment was
# a 0.7 shoulder / 0.3 ear blend meant to approximate C7 ("blended_c7");
# results stored before that carry that name.
TRUNK_METHOD = "shoulder_hip"


# Cadence is shown, not graded. 40-140 rpm covers every rider on a trainer or
# a climb; outside it the clip's clock is wrong (slow motion) or the strokes
# were miscounted, and no number is better than a wrong one.
CADENCE_RPM_RANGE = (40.0, 140.0)
MIN_CADENCE_STROKES = 3


def shown_cadence(rpm: float | None, strokes: int | None) -> int | None:
    """The cadence the report prints, or None when there is nothing honest to print."""
    if rpm is None or (strokes or 0) < MIN_CADENCE_STROKES:
        return None
    if not CADENCE_RPM_RANGE[0] <= rpm <= CADENCE_RPM_RANGE[1]:
        return None
    return round(float(rpm))


def trunk_issue(trunk_avg: float, reference: dict[str, Any], cycling_position: str | None) -> dict[str, Any] | None:
    """The trunk's own line in the issue list, or None inside its margins.
    Also read again when the trunk is levelled on the wheel axles
    (axle_level.py)."""
    opt_min, opt_max = reference["trunk_angle"]
    label = get_position_label(cycling_position)
    if trunk_avg < opt_min - 5:
        return {
            "type": "trunk_too_aggressive",
            "severity": "info",
            "value": f"{trunk_avg:.0f} deg",
            "recommendation": f"Very aggressive trunk position ({trunk_avg:.0f} deg). May cause discomfort. Optimal for {label}: {opt_min}-{opt_max} deg.",
        }
    if trunk_avg > opt_max + 10:
        return {
            "type": "trunk_too_upright",
            "severity": "info",
            "value": f"{trunk_avg:.0f} deg",
            "recommendation": f"Trunk is quite upright ({trunk_avg:.0f} deg). Less aerodynamic. Optimal for {label}: {opt_min}-{opt_max} deg.",
        }
    return None

class CyclingAnalyzer(SportAnalyzer):
    """Analyzer for cycling bike fit technique."""

    def __init__(
        self,
        fps: float = 30.0,
        cycling_position: str | None = None,
        frame_aspect: float | None = None,
    ):
        super().__init__(sport_type="bike", fps=fps)
        self.cycling_position = cycling_position
        # Which detector measured the frames (runner sets it); it decides
        # whether the non-drive knee margin applies (cycling_positions).
        self.pose_detector: str | None = None
        self.reference = get_cycling_reference(cycling_position)
        # Width/height of the video frame. When known, every angle is
        # computed from the IMAGE landmarks in true image proportions --
        # the same skeleton the overlay draws -- instead of MediaPipe's
        # model-space "world" skeleton. The world skeleton is a fitted 3D
        # guess whose knee at BDC read 8 deg TOO STRAIGHT filmed from the
        # rider's left and 8 deg TOO BENT filmed from the right on the
        # same fit (160 vs 139 reported for a rider whose image angles
        # were 152/147) -- a view-direction artifact the athlete sees as
        # a different verdict per side. Without the aspect the old world
        # path is kept: angles on unscaled normalized coordinates would
        # be stretched by the aspect ratio, which is worse than the bias.
        self.frame_aspect = frame_aspect
        self.trunk_angles: list[float] = []
        # Raw per-frame knee series, kept as the FALLBACK for BDC/TDC. The
        # reported extremes come from ``angle_history`` instead -- see
        # :meth:`_knee_series`.
        self.left_knee_angles: list[float] = []
        self.right_knee_angles: list[float] = []
        # Per-side BDC/TDC estimation diagnostics (method + stroke count),
        # populated by _get_bdc_tdc_angles for surfacing in the summary.
        self._bdc_tdc_diag: dict[str, dict[str, Any]] = {}
        self.left_head_scores: list[float] = []
        self.right_head_scores: list[float] = []
        self._min_vis = SPORT_LANDMARK_VISIBILITY.get("bike", 0.45)
        self._analyzer_warnings: list[str] = []
        # Per-frame shoulder visibility behind the trunk reading, reported in
        # summary["diagnostics"]["trunk_angle_method"].
        self._shoulder_visibilities: list[float] = []
        # Locked on the first analyze_frame call. Bike side-view doesn't
        # physically flip during a recording, so picking the camera-facing
        # side once and reusing it removes a class of mid-clip side-flip
        # bugs. compute_summary syncs self.camera_side to this value so
        # downstream consumers (visualizer, summary) see what was actually
        # computed even if pipeline's per-frame vote majority disagrees.
        self._near_side: str | None = None

    def analyze_frame(
        self,
        world_landmarks: Any,
        normalized_landmarks: Any,
        timestamp_ms: float,
        gated_sides: set[str] | frozenset[str] | None = None,
    ) -> FrameAnalysis:
        """Analyze a single cycling frame.

        Strict 2D sagittal-plane analysis, on the IMAGE landmarks in true
        image proportions when the frame aspect is known (see
        ``_image_plane`` and the constructor note -- the world skeleton
        carries an opposite-signed per-view bias the athlete reads as a
        different bike fit per camera side). Only the camera-facing side
        is computed; the far side's keys are emitted as NaN so the
        FrameAnalysis shape stays stable for any downstream consumer
        that iterates angle keys.
        """
        mv = self._min_vis

        # Lock the near-side decision on the first frame. (Depth vote --
        # this is the one place the world landmarks' z is the evidence.)
        if self._near_side is None:
            try:
                self._near_side = self.detect_camera_side(world_landmarks)
            except (IndexError, AttributeError):
                self._near_side = "left"
        near = self._near_side

        if self.frame_aspect and normalized_landmarks is not None:
            wl = [_image_plane(lm, self.frame_aspect) for lm in normalized_landmarks]
        else:
            # Legacy path (aspect unknown): world projected to z=0.
            wl = [_strip_z(lm) for lm in world_landmarks]

        # Compute only the near-side joint angles. Far-side keys stay
        # NaN -- the data is unreliable in side-view (occluded by torso)
        # and consuming it has historically been a source of noise.
        if near == "left":
            knee, knee_vis = calculate_angle_2d(wl, 23, 25, 27, mv)
            hip, hip_vis = calculate_angle_2d(wl, 11, 23, 25, mv)
            ankle, ankle_vis = calculate_angle_2d(wl, 25, 27, 31, mv)
            shoulder, shoulder_vis = calculate_angle_2d(wl, 13, 11, 23, mv)
            elbow, elbow_vis = calculate_angle_2d(wl, 11, 13, 15, mv)
            forearm_tilt, forearm_vis = calculate_forearm_tilt_2d(wl, 13, 15, mv)
            head, _head_vis = calculate_head_alignment_2d(wl, 11, 23, 7, min_visibility=mv)
            trunk_angle = self._compute_trunk_angle(wl, "left", mv)
            left_knee, right_knee = knee, NAN
            left_hip, right_hip = hip, NAN
            left_ankle, right_ankle = ankle, NAN
            left_shoulder, right_shoulder = shoulder, NAN
            left_elbow, right_elbow = elbow, NAN
            left_forearm_tilt, right_forearm_tilt = forearm_tilt, NAN
            left_head, right_head = head, NAN
            left_knee_vis, right_knee_vis = knee_vis, NAN
            left_hip_vis, right_hip_vis = hip_vis, NAN
            left_ankle_vis, right_ankle_vis = ankle_vis, NAN
            left_shoulder_vis, right_shoulder_vis = shoulder_vis, NAN
            left_elbow_vis, right_elbow_vis = elbow_vis, NAN
            left_forearm_vis, right_forearm_vis = forearm_vis, NAN
        else:
            knee, knee_vis = calculate_angle_2d(wl, 24, 26, 28, mv)
            hip, hip_vis = calculate_angle_2d(wl, 12, 24, 26, mv)
            ankle, ankle_vis = calculate_angle_2d(wl, 26, 28, 32, mv)
            shoulder, shoulder_vis = calculate_angle_2d(wl, 14, 12, 24, mv)
            elbow, elbow_vis = calculate_angle_2d(wl, 12, 14, 16, mv)
            forearm_tilt, forearm_vis = calculate_forearm_tilt_2d(wl, 14, 16, mv)
            head, _head_vis = calculate_head_alignment_2d(wl, 12, 24, 8, min_visibility=mv)
            trunk_angle = self._compute_trunk_angle(wl, "right", mv)
            left_knee, right_knee = NAN, knee
            left_hip, right_hip = NAN, hip
            left_ankle, right_ankle = NAN, ankle
            left_shoulder, right_shoulder = NAN, shoulder
            left_elbow, right_elbow = NAN, elbow
            left_forearm_tilt, right_forearm_tilt = NAN, forearm_tilt
            left_head, right_head = NAN, head
            left_knee_vis, right_knee_vis = NAN, knee_vis
            left_hip_vis, right_hip_vis = NAN, hip_vis
            left_ankle_vis, right_ankle_vis = NAN, ankle_vis
            left_shoulder_vis, right_shoulder_vis = NAN, shoulder_vis
            left_elbow_vis, right_elbow_vis = NAN, elbow_vis
            left_forearm_vis, right_forearm_vis = NAN, forearm_vis

        self.trunk_angles.append(trunk_angle)
        if gated_sides and near in gated_sides:
            # The identity gate excluded this frame's near leg: its DISPLAY
            # points are a prediction carried for the overlay, and no leg
            # angle may be measured off a prediction. Arm and trunk angles
            # stand -- the gate never touches those landmarks.
            if near == "left":
                left_knee = left_hip = left_ankle = NAN
            else:
                right_knee = right_hip = right_ankle = NAN

        self.left_knee_angles.append(left_knee)
        self.right_knee_angles.append(right_knee)
        self.left_head_scores.append(left_head)
        self.right_head_scores.append(right_head)

        frame = FrameAnalysis(
            timestamp_ms=timestamp_ms,
            angles={
                "left_knee": left_knee,
                "right_knee": right_knee,
                "left_hip": left_hip,
                "right_hip": right_hip,
                "left_ankle": left_ankle,
                "right_ankle": right_ankle,
                "left_shoulder": left_shoulder,
                "right_shoulder": right_shoulder,
                "left_elbow": left_elbow,
                "right_elbow": right_elbow,
                "left_forearm_tilt": left_forearm_tilt,
                "right_forearm_tilt": right_forearm_tilt,
                "trunk_angle": trunk_angle,
            },
            visibility={
                "left_knee": left_knee_vis,
                "right_knee": right_knee_vis,
                "left_hip": left_hip_vis,
                "right_hip": right_hip_vis,
                "left_ankle": left_ankle_vis,
                "right_ankle": right_ankle_vis,
                "left_shoulder": left_shoulder_vis,
                "right_shoulder": right_shoulder_vis,
                "left_elbow": left_elbow_vis,
                "right_elbow": right_elbow_vis,
                "left_forearm_tilt": left_forearm_vis,
                "right_forearm_tilt": right_forearm_vis,
            },
            extra_metrics={
                "left_head_alignment": left_head,
                "right_head_alignment": right_head,
            },
        )
        return frame

    def _compute_trunk_angle(
        self, wl: list[Any], near: str, min_visibility: float,
    ) -> float:
        """Bike trunk angle: the near shoulder -> hip line against horizontal.

        The same line a photo is read on (photo_analyzer) and the Kona pro
        field was measured on (scripts/field_study), so a clip, a still and
        the field compare like with like.

        Until 2026-11-17 the top of the line was a 0.7 shoulder / 0.3 ear
        blend, meant to approximate C7. The ear is on the head, not the
        spine, so the trunk followed the head: one rider, one back, read
        10.6 deg with the head down and 16.5 with it up (13.4 and 15.7 on
        this line), and a time-trial rider whose marker-to-marker back angle
        was 20 deg read 8.9 -- "outside the whole pro field" by formula alone,
        since the field never had the blend. On aero bars the head hangs
        below the shoulders, so the blend pulled exactly the positions the
        field exists for.

        Still below a fitter's marker reading by a few degrees (the model's
        shoulder sits under the acromion and its hip forward of the
        trochanter); that gap is the model's convention and is not corrected
        here.
        """
        sh_idx, hip_idx = (11, 23) if near == "left" else (12, 24)
        self._shoulder_visibilities.append(
            float(getattr(wl[sh_idx], "visibility", 1.0)))
        angle_from_vertical = calculate_segment_to_vertical(
            wl, sh_idx, hip_idx, min_visibility,
        )
        if math.isnan(angle_from_vertical):
            return float("nan")
        return 90.0 - angle_from_vertical

    def _bdc_tdc_from_peaks(
        self, arr: np.ndarray, raw_valid: np.ndarray | None = None,
    ) -> dict[str, float] | None:
        """Per-revolution BDC/TDC from peak/valley detection.

        Each pedal revolution produces one knee-extension peak (BDC)
        and one knee-flexion valley (TDC). Detecting them with
        ``scipy.find_peaks`` and taking the median across revolutions
        is robust to outlier frames and -- unlike a fixed percentile --
        unbiased by how long the knee dwells near each extreme. It also
        yields stroke-to-stroke variability, which the percentile
        method cannot.

        NaN gaps are linearly interpolated only to keep the signal
        continuous for peak finding; detected peaks landing on an
        interpolated (originally-NaN) sample are discarded so reported
        values always come from real measurements.

        Returns ``None`` when fewer than two clean revolutions are
        detected, so the caller can fall back to the percentile method
        on short / irregular clips.
        """
        from scipy.signal import find_peaks

        n = len(arr)
        if n < 5:
            return None
        idx = np.arange(n)
        mask = ~np.isnan(arr)
        # The series arriving here has already been low-passed IN PLACE by
        # the angle Butterworth, which interpolates short NaN gaps -- so its
        # own NaN mask can no longer see them, and the identity gate's
        # exclusions cluster exactly at TDC, where the valleys are found.
        # ``raw_valid`` is the mask of the index-aligned RAW accumulator: a
        # peak or valley standing on a frame that was never measured is
        # discarded, whatever the filtered series says.
        if raw_valid is not None and len(raw_valid) == n:
            mask = mask & raw_valid
        if int(mask.sum()) < 5:
            return None

        # Interpolate NaN gaps for a continuous signal.
        filled = arr.astype(np.float64).copy()
        filled[~mask] = np.interp(idx[~mask], idx[mask], arr[mask])

        valid_vals = arr[mask]
        rng = float(np.percentile(valid_vals, 95) - np.percentile(valid_vals, 5))
        # Prominence floor of 8 deg rejects noise wobble; a real pedal
        # stroke spans ~60-80 deg of knee ROM so this never suppresses a
        # genuine revolution.
        prominence = max(8.0, 0.25 * rng)
        # Minimum spacing ~0.4 s between same-type extremes caps the
        # implied cadence at ~150 rpm and prevents double-counting a
        # single revolution. Floor of 3 frames guards very low fps. The
        # seconds are the SERIES' seconds: adaptive sampling decimates long
        # clips (stride 2 past 15 s, 4 past 30 s), and spacing computed from
        # the nominal video fps then demands 1.6 s between revolutions --
        # at 90 rpm that suppresses most of them and keeps only the tallest
        # peaks, biasing BDC up (toward "saddle too high") and TDC down.
        distance = max(3, int(round(self.get_effective_fps() * 0.4)))

        bdc_idx, _ = find_peaks(filled, distance=distance, prominence=prominence)
        tdc_idx, _ = find_peaks(-filled, distance=distance, prominence=prominence)
        bdc_idx = [int(i) for i in bdc_idx if mask[i]]
        tdc_idx = [int(i) for i in tdc_idx if mask[i]]
        if len(bdc_idx) < 2 or len(tdc_idx) < 2:
            return None

        bdc_vals = arr[bdc_idx]
        tdc_vals = arr[tdc_idx]
        # Cadence from the same extremes: one BDC and one TDC per revolution,
        # so the median gap between like extremes is one revolution. A peak
        # dropped on an unmeasured frame doubles one gap; the median shrugs it
        # off. In the series' own seconds (see ``distance`` above).
        gaps = [float(g) for g in np.diff(bdc_idx)] + [float(g) for g in np.diff(tdc_idx)]
        period = float(np.median(gaps)) if gaps else 0.0
        cadence = 60.0 * self.get_effective_fps() / period if period > 0 else None
        return {
            "bdc": float(np.median(bdc_vals)),
            "tdc": float(np.median(tdc_vals)),
            "bdc_std": float(np.std(bdc_vals)),
            "tdc_std": float(np.std(tdc_vals)),
            "n_strokes": float(min(len(bdc_idx), len(tdc_idx))),
            # Real (non-interpolated) frame indices of the BDC extrema,
            # so the caller can sample other joint angles (e.g. ankle)
            # at the bottom of the pedal stroke.
            "bdc_indices": bdc_idx,
            "bdc_values": [float(v) for v in bdc_vals],
            # ...and of the TDC extrema, where the hip is most closed.
            "tdc_indices": tdc_idx,
            "cadence_rpm": cadence,
        }

    def _knee_series(self, side: str) -> list[float]:
        """The knee series BDC/TDC are read off, for one side.

        ``angle_history`` is the canonical series: ``run_advanced_biomechanics``
        low-passes it in place before ``compute_summary`` runs, and every other
        graded metric here (elbow, shoulder, hip, forearm) is a mean over it --
        as is the per-frame number the overlay video prints on the rider's knee.

        Reading BDC/TDC off the raw ``left/right_knee_angles`` accumulator
        instead used to make the knee the one metric in the report computed on a
        different signal from the one shown, and peak-picking is exactly where
        that bites: an unfiltered valley is the true movement plus whatever
        noise happened to point down on that frame, so the reported TDC sat
        BELOW every value the overlay ever displayed. Measured on the repo's
        bike clip: TDC 64.5 deg raw vs 65.7 deg filtered, BDC 148.2 vs 145.5 --
        and BDC is what the saddle-height verdict is read from.

        Falls back to the raw accumulator when ``angle_history`` has nothing for
        this side, which is what happens on a clip too short for the advanced
        pipeline to run at all.
        """
        filtered = self.angle_history.get(f"{side}_knee") or []
        return list(filtered) if len(filtered) >= 5 else getattr(
            self, f"{side}_knee_angles", [],
        )

    def _get_bdc_tdc_angles(self) -> dict[str, float]:
        """Estimate BDC (max extension) and TDC (max flexion) knee angles.

        BDC = bottom dead center = maximum knee extension (highest angle)
        TDC = top dead center = maximum knee flexion (lowest angle)

        Reads the filtered knee series (see :meth:`_knee_series`) so the
        reported extremes agree with the overlay and with every other angle in
        the summary.

        Primary method: per-revolution peak/valley detection (see
        :meth:`_bdc_tdc_from_peaks`). Falls back to the 95th/5th
        percentile when too few clean revolutions are detected, which
        preserves the previous behaviour on short / irregular clips.

        NaN-safe + physiological outlier protection (30-170 deg range).
        Records per-side estimation method, stroke count and BDC/TDC
        variability in ``self._bdc_tdc_diag`` for the summary.
        """
        result: dict[str, float] = {}
        self._bdc_tdc_diag = {}
        for side in ("left", "right"):
            angles = self._knee_series(side)
            if len(angles) < 5:
                continue
            arr = np.array(angles, dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            # Physiological bounds: knee angle 30-170 deg in cycling
            valid = valid[(valid >= 30) & (valid <= 170)]
            if len(valid) < 5:
                continue

            # Validity of the RAW per-frame accumulator, index-aligned with
            # angle_history: where the identity gate refused to measure, the
            # raw value is NaN even after the filter has smoothed over it.
            raw = np.array(
                getattr(self, f"{side}_knee_angles", []), dtype=np.float64,
            )
            raw_valid = ~np.isnan(raw) if len(raw) == len(arr) else None

            peaks = self._bdc_tdc_from_peaks(arr, raw_valid=raw_valid)
            if peaks is not None:
                bdc_val = peaks["bdc"]
                tdc_val = peaks["tdc"]
                method = "peaks"
            else:
                bdc_val = float(np.percentile(valid, 95))
                tdc_val = float(np.percentile(valid, 5))
                method = "percentile"

            # Sanity: TDC should be < 100 deg (knee flexed at top of pedal stroke)
            if tdc_val > 100:
                # Percentile path can retry a less-extreme percentile;
                # the peak median is already robust, so just flag it.
                if method == "percentile":
                    tdc_val = float(np.percentile(valid, 10))
                if tdc_val > 100:
                    logger.warning("TDC_OUTLIER", side=side, tdc=tdc_val, method=method)
                    self._record_knee_outlier_warning()
                    continue  # Data too corrupted for this side

            # Sanity: BDC should be > 110 deg (knee extended at bottom)
            if bdc_val < 110:
                logger.warning("BDC_OUTLIER", side=side, bdc=bdc_val, method=method)
                self._record_knee_outlier_warning()
                continue

            result[f"{side}_knee_at_bdc"] = bdc_val
            result[f"{side}_knee_at_tdc"] = tdc_val
            diag: dict[str, Any] = {"method": method}
            if peaks is not None:
                diag["pedal_strokes"] = int(peaks["n_strokes"])
                if peaks.get("cadence_rpm") is not None:
                    diag["cadence_rpm"] = peaks["cadence_rpm"]
                diag["bdc_variability_deg"] = round(peaks["bdc_std"], 1)
                diag["tdc_variability_deg"] = round(peaks["tdc_std"], 1)
                steady = knee_bdc_steadiness(peaks.get("bdc_values"))
                if steady:
                    diag["steadiness"] = steady
                result[f"{side}_bdc_variability_deg"] = round(peaks["bdc_std"], 1)
                # Ankle (foot) angle at the bottom of the stroke. Sampled
                # at the same real BDC frames the knee peaks landed on, so
                # it reflects foot posture exactly when the leg is most
                # extended -- the point where toe-pointing masks saddle
                # height. Only available on the peak path (the percentile
                # fallback has no per-stroke indices).
                ankle_at_bdc = self._ankle_at_bdc(side, peaks["bdc_indices"])
                if ankle_at_bdc is not None:
                    diag["ankle_at_bdc"] = round(ankle_at_bdc, 1)
                    if ankle_at_bdc > ANKLE_BDC_PLANTARFLEXION_DEG:
                        diag["plantarflexion_at_bdc"] = True
                        result[f"{side}_plantarflexion_at_bdc"] = True
                        self._record_plantarflexion_warning()
                # The hip at both ends of the stroke, on the same frames.
                # The closed value at TDC is the one every hip band in
                # cycling_positions describes (Retul's "hip closed"), and
                # the one the 45 deg medical floor is about. The stroke MEAN
                # -- hip_angle_avg -- was what used to be graded against
                # those bands: on a road rider it sits around 85-90, so the
                # check could only ever read "open, fine" and the floor was
                # unreachable. Measured on the 17 Sep pairs: min 61-65 /
                # mean 87-89 on hoods, min 49-54 / mean 74-82 in drops.
                hip_tdc, hip_method = self._hip_closed(
                    side, peaks["tdc_indices"], peaks["bdc_indices"],
                )
                hip_bdc = self._series_at(f"{side}_hip", peaks["bdc_indices"], _HIP_BDC_BOUNDS)
                if hip_tdc is not None:
                    result[f"{side}_hip_at_tdc"] = hip_tdc
                    diag["hip_tdc_method"] = hip_method
                if hip_bdc is not None:
                    result[f"{side}_hip_at_bdc"] = hip_bdc
                # The frames themselves, for the player's stroke markers
                # (see ``timeline``). Kept on the diag only -- the summary
                # copies its fields by name, so these never reach the report.
                diag["bdc_indices"] = list(peaks["bdc_indices"])
                diag["tdc_indices"] = list(peaks["tdc_indices"])
            self._bdc_tdc_diag[side] = diag
        return result

    def _hip_closed(
        self, side: str, tdc_indices: list[int], bdc_indices: list[int],
    ) -> tuple[float | None, str | None]:
        """The hip where it closes most: per stroke, the lowest value of the
        hip series between the two BDCs around a TDC; the median of those.

        The knee bends most a little before the hip closes most: the thigh is
        still rising toward the torso for another 70-100 ms. Sampled on the
        knee's TDC frames, the hip read a median 3.2 deg above its real
        minimum on 356 production clips (p10 1.7, p90 4.9), and on Artur's
        crank test (2026-12-10) going to a 12.5 mm shorter crank opened the
        real minimum +2.0 deg but the TDC sample only +1.1. Every closed-hip band
        (Retul "hip closed", the 45 deg floor) describes the minimum.

        Strokes whose window holds another TDC (a BDC peak was dropped) are
        skipped. Under two full strokes it falls back to the knee's TDC
        frames, said in ``hip_tdc_method``.
        """
        series = self.angle_history.get(f"{side}_hip")
        if not series:
            return None, None
        lo, hi = _HIP_TDC_BOUNDS
        bdc = sorted(bdc_indices)
        tdc = sorted(tdc_indices)
        lows: list[float] = []
        for t in tdc:
            before = [b for b in bdc if b < t]
            after = [b for b in bdc if b > t]
            if not before or not after:
                continue
            a, b = before[-1], after[0]
            if any(a < o < b for o in tdc if o != t):
                continue
            window = [v for v in series[a:b + 1]
                      if not math.isnan(v) and lo <= v <= hi]
            if len(window) >= 3:
                lows.append(min(window))
        if len(lows) >= 2:
            val = float(np.median(lows))
            if lo <= val <= hi:
                return val, "minimum"
        val = self._series_at(f"{side}_hip", tdc_indices, _HIP_TDC_BOUNDS)
        return (val, "knee_tdc") if val is not None else (None, None)

    def _series_at(
        self, key: str, indices: list[int], bounds: tuple[float, float],
    ) -> float | None:
        """Median of one ``angle_history`` series over the given frames.

        ``None`` when the series was never measured, every sample is NaN, or
        the median falls outside ``bounds`` (tracking noise, not a joint).
        """
        series = self.angle_history.get(key)
        if not series:
            return None
        n = len(series)
        samples = [series[i] for i in indices if 0 <= i < n and not math.isnan(series[i])]
        if not samples:
            return None
        val = float(np.median(samples))
        return val if bounds[0] <= val <= bounds[1] else None

    def _ankle_at_bdc(
        self, side: str, bdc_indices: list[int],
    ) -> float | None:
        """Median ankle interior angle across the BDC frames for a side.

        Reads the per-frame ankle series accumulated in ``angle_history``
        (aligned 1:1 with the knee series since both are appended once per
        frame in :meth:`analyze_frame`). Returns ``None`` when the ankle
        was never measured, every BDC sample is NaN, or the result falls
        outside :data:`_ANKLE_BDC_BOUNDS` (tracking noise, not a foot).
        """
        ankle_series = self.angle_history.get(f"{side}_ankle")
        if not ankle_series:
            return None
        n = len(ankle_series)
        samples = [
            ankle_series[i]
            for i in bdc_indices
            if 0 <= i < n and not math.isnan(ankle_series[i])
        ]
        if not samples:
            return None
        val = float(np.median(samples))
        lo, hi = _ANKLE_BDC_BOUNDS
        if val < lo or val > hi:
            return None
        return val

    def _pedaling_style(self, side: str) -> dict[str, Any] | None:
        """How the foot is carried through the stroke, plus where it spends it.

        Returns ``None`` rather than a guess when too little of the clip gave a
        plausible ankle angle -- this is the noisiest landmark on a side view,
        and a style label is the kind of specific-sounding claim that is worst
        when it is wrong.
        """
        series = self.angle_history.get(f"{side}_ankle") or []
        if len(series) < _STYLE_MIN_FRAMES:
            return None
        lo, hi = _ANKLE_BDC_BOUNDS
        vals = [v for v in series if not math.isnan(v) and lo <= v <= hi]
        readable = len(vals) / len(series)
        if len(vals) < _STYLE_MIN_FRAMES or readable < _STYLE_MIN_READABLE_SHARE:
            return None

        arr = np.array(vals, dtype=float)
        n = len(vals)
        heel = float(np.sum(arr < ANKLE_HEEL_DOWN_MAX_DEG)) / n
        toe = float(np.sum(arr > ANKLE_TOE_DOWN_MIN_DEG)) / n
        neutral = 1.0 - heel - toe
        spread = float(np.percentile(arr, 90) - np.percentile(arr, 10))

        if toe >= _STYLE_DOMINANT_SHARE:
            style, label = "toe_down", "Toe-down"
        elif heel >= _STYLE_DOMINANT_SHARE:
            style, label = "heel_down", "Heel-down"
        elif spread >= _ANKLING_SPREAD_DEG:
            style, label = "ankling", "Ankling"
        else:
            style, label = "neutral", "Neutral"
        return {
            "style": style,
            "label": label,
            "median_deg": round(float(np.median(arr)), 1),
            "spread_deg": round(spread, 1),
            # Where the foot spent the stroke. Rounded to whole percent and
            # forced to sum to 100 by giving the remainder to the largest zone,
            # so three numbers under a bar chart never read 99.
            "time_in_zone": _shares_to_percent(
                {"heel_down": heel, "neutral": neutral, "toe_down": toe},
            ),
            "readable_pct": round(readable * 100),
        }

    def _record_plantarflexion_warning(self) -> None:
        """Append a deduplicated user-facing plantarflexion caveat."""
        msg = (
            "Your foot points down (toes low) at the bottom of the pedal "
            "stroke. This stretches the leg and can make the saddle look "
            "correctly set when it is actually too high -- re-check saddle "
            "height with a flatter foot before trusting the knee-angle reading."
        )
        if msg not in self._analyzer_warnings:
            self._analyzer_warnings.append(msg)

    def _record_knee_outlier_warning(self) -> None:
        """Append a deduplicated user-facing warning for BDC/TDC outliers."""
        msg = (
            "Knee angle range looks unusual for pedal stroke detection -- "
            "saddle height assessment may be less reliable. Make sure the full "
            "leg is visible and the camera is stable at hip height."
        )
        if msg not in self._analyzer_warnings:
            self._analyzer_warnings.append(msg)

    def _assess_saddle_height(self, knee_at_bdc: float) -> str:
        """Assess saddle height based on knee angle at BDC."""
        opt_min, opt_max = self.reference["knee_at_bdc"]
        return saddle_verdict(knee_at_bdc, opt_min, opt_max,
                              knee_bdc_high_margin(self.camera_side, self.pose_detector))

    def _saddle_fit_score(self, knee_at_bdc: float) -> float:
        """saddle_fit on a ramp, in step with _assess_saddle_height."""
        opt_min, opt_max = self.reference["knee_at_bdc"]
        return round(saddle_fit_score(knee_at_bdc, opt_min, opt_max,
                                      knee_bdc_high_margin(self.camera_side, self.pose_detector)), 2)

    def _nan_safe_mean(self, values: list[float]) -> float | None:
        """Compute mean ignoring NaN values. Returns None if no valid values."""
        if not values:
            return None
        arr = np.array(values, dtype=np.float64)
        valid = arr[~np.isnan(arr)]
        return float(np.mean(valid)) if len(valid) > 0 else None

    # ------------------------------------------------------------------
    # Plausibility envelopes for compute_summary -- mirror the bounds in
    # action_plan_builder._IMPLAUSIBLE_BOUNDS so the analyzer never emits
    # a phantom-zero (or impossibly extreme) numeric metric. "Absent =
    # no card" is the convention shared with the swim pipeline.
    # ------------------------------------------------------------------
    _SUMMARY_BOUNDS: dict[str, tuple[float, float]] = {
        "knee_at_bdc":      (90.0, 175.0),
        "knee_at_tdc":      (30.0, 110.0),
        "trunk_angle_avg":  (5.0,  80.0),
        "elbow_angle_avg":  (60.0, 180.0),
        "shoulder_angle_avg": (50.0, 150.0),
        "hip_angle_avg":    (25.0, 100.0),
        "hip_at_tdc":       (20.0, 110.0),
        "hip_at_bdc":       (60.0, 160.0),
        "pelvic_ratio":     (1.0,  8.0),
        "forearm_tilt_avg": (-30.0, 45.0),
    }

    def _set_if_plausible(
        self, summary: dict[str, Any], key: str, value: float | None,
    ) -> None:
        """Write a metric to the summary only if it is plausible.

        ``None`` and out-of-envelope readings are not written under their
        own key -- downstream consumers (action plan builder, technique
        scorer) treat absence as "no measurement", which is what we want
        when the upstream computation failed or produced noise. An
        out-of-envelope reading is not dropped silently, though: it is
        recorded under ``outside_envelope`` with the value that failed, so
        the report can say "not measured -- read 212 deg" instead of
        showing nothing where a card used to be.
        """
        if value is None:
            return
        if isinstance(value, float) and np.isnan(value):
            return
        bounds = self._SUMMARY_BOUNDS.get(key)
        if bounds is not None:
            lo, hi = bounds
            if value < lo or value > hi:
                summary.setdefault("outside_envelope", {})[key] = round(float(value), 2)
                return
        summary[key] = round(float(value), 2)

    def compute_summary(self) -> dict[str, Any]:
        """Aggregate cycling metrics (bike fit report).

        Uses near-side (camera-facing) angles for primary metrics.
        Far-side data is unreliable in side-view cycling video.

        Numeric metrics are *omitted* from the summary when the
        upstream computation failed or the reading is biomechanically
        implausible -- that absence is the signal to the action plan
        builder and front-end to suppress the related card.
        """
        if not self.frame_results:
            return {}

        # Force camera_side to whatever analyze_frame actually computed.
        # The pipeline's per-frame vote may pick a different side from
        # the analyzer's first-frame lock; if so, the angle_history only
        # has values under self._near_side, so we must report that side
        # for the summary/visualizer to read non-NaN data.
        if self._near_side is not None and self.camera_side != self._near_side:
            logger.info(
                "BIKE_NEAR_SIDE_OVERRIDE",
                pipeline_vote=self.camera_side,
                analyzer_locked=self._near_side,
            )
            self.camera_side = self._near_side

        near = self.get_near_side_prefix()
        far = self.get_far_side_prefix()

        bdc_tdc = self._get_bdc_tdc_angles()

        # Trunk angle (NaN-safe). None if no valid frames.
        trunk_vals = [v for v in self.trunk_angles if not np.isnan(v)]
        trunk_avg: float | None = (
            float(np.mean(trunk_vals)) if trunk_vals else None
        )

        # Near-side elbow (primary metric); fall back to far side only
        # when the near side has no measurement.
        near_elbow_vals = self.angle_history.get(f"{near}_elbow", [])
        far_elbow_vals = self.angle_history.get(f"{far}_elbow", [])
        near_elbow_avg = self._nan_safe_mean(near_elbow_vals)
        far_elbow_avg = self._nan_safe_mean(far_elbow_vals)
        elbow_avg = near_elbow_avg if near_elbow_avg is not None else far_elbow_avg

        # Near-side shoulder angle
        near_shoulder_vals = self.angle_history.get(f"{near}_shoulder", [])
        shoulder_avg = self._nan_safe_mean(near_shoulder_vals)

        # Near-side forearm tilt
        near_forearm_vals = self.angle_history.get(f"{near}_forearm_tilt", [])
        forearm_tilt_avg = self._nan_safe_mean(near_forearm_vals)

        # Head alignment (from per-frame accumulator, not angle_history)
        head_scores = self.left_head_scores if near == "left" else self.right_head_scores
        head_alignment_avg = self._nan_safe_mean(head_scores)

        # Near-side hip angle
        near_hip_vals = self.angle_history.get(f"{near}_hip", [])
        hip_avg = self._nan_safe_mean(near_hip_vals)

        # Pelvic ratio (derived: mean hip / trunk avg). Both inputs must
        # be real measurements -- a phantom 0 in either would corrupt
        # the ratio.
        pelvic_ratio: float | None = None
        if hip_avg is not None and trunk_avg is not None and trunk_avg >= 5:
            pelvic_ratio = hip_avg / trunk_avg

        # Near-side BDC for saddle assessment (primary). _assess_saddle_height
        # already returns "insufficient_data" when the input is falsy.
        near_bdc = bdc_tdc.get(f"{near}_knee_at_bdc")
        far_bdc = bdc_tdc.get(f"{far}_knee_at_bdc")
        bdc_for_assessment = near_bdc if near_bdc else far_bdc
        # A knee that reads far apart from stroke to stroke is not a reading
        # to move a saddle on (cycling_positions.knee_bdc_steadiness).
        if ((self._bdc_tdc_diag.get(near) or {}).get("steadiness") or {}).get("unsteady"):
            bdc_for_assessment = None
        saddle_assessment = (
            self._assess_saddle_height(bdc_for_assessment)
            if bdc_for_assessment else "insufficient_data"
        )

        # Position archetype detection -- needs all four angles. Skip
        # when any is missing rather than feeding 0.0 sentinels in (the
        # detector's own NaN/zero guard would reject anyway, but being
        # explicit here keeps the intent obvious).
        from app.services.video_analysis.biomechanics.cycling_positions import detect_position_archetype
        archetype = None
        if (
            shoulder_avg is not None
            and elbow_avg is not None
            and trunk_avg is not None
            and hip_avg is not None
        ):
            archetype = detect_position_archetype(
                shoulder_angle=shoulder_avg,
                elbow_angle=elbow_avg,
                trunk_angle=trunk_avg,
                hip_angle=hip_avg,
                cycling_position=self.cycling_position,
            )

        # Build summary -- numeric metrics are written only when both
        # present and within their plausibility envelope.
        summary: dict[str, Any] = {
            "saddle_height_assessment": saddle_assessment,
            "saddle_fit_score": (
                self._saddle_fit_score(bdc_for_assessment) if bdc_for_assessment else None
            ),
            "position_archetype": archetype,
            "frames_analyzed": len(self.frame_results),
            # Unilateral focus info
            "camera_side": self.camera_side,
            "near_side": near,
            "camera_side_label": near.capitalize() if near else "Left",
        }

        # Near-side knee BDC/TDC (backward-compat keys consumed by the
        # action plan builder and technique scorer).
        self._set_if_plausible(summary, "knee_at_bdc", bdc_tdc.get(f"{near}_knee_at_bdc"))
        self._set_if_plausible(summary, "knee_at_tdc", bdc_tdc.get(f"{near}_knee_at_tdc"))
        # The hip at the top of the stroke is what the hip bands describe;
        # the mean (hip_angle_avg, above) stays as an unbanded reading.
        self._set_if_plausible(summary, "hip_at_tdc", bdc_tdc.get(f"{near}_hip_at_tdc"))
        self._set_if_plausible(summary, "hip_at_bdc", bdc_tdc.get(f"{near}_hip_at_bdc"))

        # BDC/TDC estimation diagnostics for the near (analysed) side:
        # which method produced the values, how many pedal revolutions
        # backed them, and the stroke-to-stroke BDC variability. High
        # variability (e.g. > 8 deg) flags an inconsistent pedal stroke
        # or noisy tracking, letting the frontend/LLM caveat the saddle
        # assessment instead of treating a single number as exact.
        near_diag = self._bdc_tdc_diag.get(near)
        if near_diag:
            bdc_tdc_diag: dict[str, Any] = {
                "method": near_diag.get("method"),
                "pedal_strokes": near_diag.get("pedal_strokes"),
                "bdc_variability_deg": near_diag.get("bdc_variability_deg"),
                "tdc_variability_deg": near_diag.get("tdc_variability_deg"),
            }
            if near_diag.get("steadiness"):
                bdc_tdc_diag["steadiness"] = near_diag["steadiness"]
            if near_diag.get("hip_tdc_method"):
                bdc_tdc_diag["hip_tdc_method"] = near_diag["hip_tdc_method"]
            # Pedalling cadence, shown and never graded (Artur 2026-12-06: a
            # competitor's report leads with it, riders look for it). Three
            # revolutions at least, and only a cadence a rider pedals: a
            # slow-motion clip reads 10-20 rpm off its own clock and is dropped
            # here rather than reported as a crawl.
            rpm = shown_cadence(near_diag.get("cadence_rpm"), near_diag.get("pedal_strokes"))
            if rpm is not None:
                summary["cadence_rpm"] = rpm
            # Foot posture at BDC -- present only when measurable on the
            # peak path. plantarflexion_at_bdc lowers confidence in the
            # saddle-height assessment (toe-down inflates knee extension).
            if "ankle_at_bdc" in near_diag:
                bdc_tdc_diag["ankle_at_bdc"] = near_diag["ankle_at_bdc"]
                # Also surface as a top-level metric so the card system
                # renders it like any other angle (Foot @ BDC) -- makes
                # the saddle-height foot signal observable, not a hidden
                # pass/fail flag.
                summary["ankle_at_bdc"] = near_diag["ankle_at_bdc"]
            if near_diag.get("plantarflexion_at_bdc"):
                bdc_tdc_diag["plantarflexion_at_bdc"] = True
            summary.setdefault("diagnostics", {})["bdc_tdc"] = bdc_tdc_diag

        # How the foot is carried through the stroke. Absent, not guessed, when
        # the ankle was not readable for enough of the clip.
        near = self.camera_side or "left"
        style = self._pedaling_style(near)
        if style:
            summary["pedaling_style"] = style
        self._set_if_plausible(summary, "trunk_angle_avg", trunk_avg)

        # Relative aero read-out from the (plausible) trunk angle. Only
        # surfaces for road/TT/tri positions; None otherwise. This is a
        # qualitative CdA *zone* + drag/watt delta, never an absolute
        # CdA -- see aero_estimator.py for the methodology and caveats.
        aero_trunk = summary.get("trunk_angle_avg")
        if aero_trunk is not None:
            from app.services.video_analysis.biomechanics.aero_estimator import (
                estimate_aero,
            )
            aero = estimate_aero(
                aero_trunk,
                self.cycling_position,
                optimal_trunk_band=self.reference.get("trunk_angle"),
                # The head lever is added by the runner from the helmet
                # reading (aero_estimator.with_helmet_lever).
                elbow_angle=elbow_avg,
                elbow_optimal_band=self.reference.get("elbow_angle"),
            )
            if aero is not None:
                summary["aero_estimate"] = aero

        self._set_if_plausible(summary, "elbow_angle_avg", elbow_avg)
        self._set_if_plausible(summary, "shoulder_angle_avg", shoulder_avg)
        self._set_if_plausible(summary, "forearm_tilt_avg", forearm_tilt_avg)
        self._set_if_plausible(summary, "hip_angle_avg", hip_avg)
        self._set_if_plausible(summary, "pelvic_ratio", pelvic_ratio)

        # Head alignment is a 0-100 score -- structurally bounded, no
        # plausibility filter needed; only omit when no data at all.
        if head_alignment_avg is not None and not np.isnan(head_alignment_avg):
            summary["head_alignment_avg"] = round(float(head_alignment_avg), 2)

        if self._analyzer_warnings:
            existing = summary.get("analysis_warnings", [])
            summary["analysis_warnings"] = existing + list(self._analyzer_warnings)

        # Which formula the trunk number came from (TRUNK_METHOD), so a
        # stored report can be told from one made with the old ear blend.
        if self._shoulder_visibilities:
            summary.setdefault("diagnostics", {})["trunk_angle_method"] = {
                "method": TRUNK_METHOD,
                "avg_shoulder_visibility": round(
                    float(np.mean(self._shoulder_visibilities)), 3),
            }

        return summary

    def detect_issues(self) -> list[dict[str, Any]]:
        """Detect cycling/bike fit issues using near-side angles only."""
        issues: list[dict[str, Any]] = []
        if not self.frame_results:
            return issues

        near = self.get_near_side_prefix()
        bdc_tdc = self._get_bdc_tdc_angles()

        # Saddle height issues (near-side only -- far side unreliable)
        bdc_key = f"{near}_knee_at_bdc"
        if bdc_key in bdc_tdc:
            bdc_val = bdc_tdc[bdc_key]
            opt_min, opt_max = self.reference["knee_at_bdc"]
            verdict = self._assess_saddle_height(bdc_val)
            if verdict == "too_low":
                issues.append({
                    "type": "saddle_too_low",
                    "severity": "warning",
                    "value": f"Knee at BDC: {bdc_val:.0f} deg",
                    "recommendation": f"Saddle may be too low. Knee at BDC is {bdc_val:.0f} deg (optimal: {opt_min}-{opt_max} deg).",
                })
            elif verdict == "too_high":
                issues.append({
                    "type": "saddle_too_high",
                    "severity": "warning",
                    "value": f"Knee at BDC: {bdc_val:.0f} deg",
                    "recommendation": f"Saddle may be too high. Knee at BDC is {bdc_val:.0f} deg (optimal: {opt_min}-{opt_max} deg).",
                })

        # Trunk position (NaN-safe)
        trunk_vals = [v for v in self.trunk_angles if not np.isnan(v)]
        if trunk_vals:
            issue = trunk_issue(float(np.mean(trunk_vals)), self.reference, self.cycling_position)
            if issue:
                issues.append(issue)

        return issues
