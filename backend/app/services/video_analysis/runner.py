"""Reusable side-view analysis service (running + cycling).

Extracted from the Milestone-1 CLI so both the CLI (scripts/analyze_local.py)
and the FastAPI service (app/main.py) share one proven code path. Mirrors the
Motus ``VideoAnalysisPipeline.process_video`` side-view path:

    build_detector -> extract frames (CLAHE + detect) -> stabilize_landmarks
    -> [persist frames]                                   (run_analysis)
    -> determine_locked_camera_side -> landmark quality
    -> analyze_frame loop -> finalize_camera_side -> run_advanced_biomechanics
    -> compute_summary / detect_issues / compute_angle_statistics
    -> quality gate -> score_analysis -> (optional) overlay video
                                                          (analyze_from_frames)

The seam between the two halves is the only place the pipeline touches pixels
for MEASUREMENT: everything after ``stabilize_landmarks`` is a function of the
landmark frames (the video is re-read only to draw on). That is what lets a
stored set of frames be re-analysed -- with an athlete's corrections applied --
without a second MediaPipe pass, and what lets the whole measuring half be
tested on synthetic frames with no model installed.

Helper functions are copied verbatim from Motus ``pipeline.py`` -- copied,
not rewritten, to keep the numeric behaviour identical.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import structlog

from app.core.config import settings
from app.services.video_analysis.pipeline import SPORT_SAMPLE_RATES
from app.services.video_analysis.detectors import (
    PoseDetector,
    build_detector,
    build_rescue_detector,
    build_still_detector,
)
from app.services.video_analysis.biomechanics.advanced_pipeline import (
    run_advanced_biomechanics,
)
from app.services.video_analysis.biomechanics.bilateral import summarize_side
from app.services.video_analysis.biomechanics.leg_appearance import describe_legs
from app.services.video_analysis.biomechanics.confidence_scorer import (
    assess_tracking_stability,
    compute_analysis_confidence,
)
from app.services.video_analysis.biomechanics.cycling_analyzer import (
    CyclingAnalyzer,
    determine_locked_camera_side,
)
from app.services.video_analysis.biomechanics.landmark_stabilizer import (
    stabilize_landmarks,
)
from app.services.video_analysis.biomechanics.quality_gate import (
    evaluate_quality_gate,
)
from app.services.video_analysis.biomechanics.kona_field import pro_field
from app.services.video_analysis.biomechanics.sport_configs import reference_bands
from app.services.video_analysis.biomechanics.running_analyzer import (
    RunningAnalyzer,
)
from app.services.video_analysis.biomechanics.tracking_diagnostics import (
    compute_framing,
    compute_near_side_cues,
)
from app.services.video_analysis.biomechanics.runner_path import (
    FollowWindow,
    plan_follow,
    trace_runner,
)
from app.services.video_analysis.biomechanics.technique_scorer import (
    score_analysis,
)

logger = structlog.get_logger()

VALID_POSITIONS = {"road_hoods", "road_drops", "tt_aero", "triathlon", "casual"}
DEFAULT_BIKE_POSITION = "road_hoods"

# Cap the long edge of frames fed to MediaPipe. Pose landmarks come back
# normalized (0-1), so 720p-class input yields the same pose as 4K for a
# properly-framed athlete while running detection far faster on big phone
# clips. The overlay/keyframe re-read the ORIGINAL video, so output quality
# is unaffected.
DETECT_MAX_LONG_EDGE = 1280
# Pictures kept from a bike clip for the lost-rider check (about 0.2 MB each).
PROBE_FRAMES = 64

# How many times the NEAR leg's identity track may be re-seeded before the
# athlete is told. A re-seed means the leg was unidentifiable for long enough
# that the track had to accept whatever the model said next, so the series past
# that point may be describing the other leg -- unlike a blanked frame, which
# only costs a measurement. Bike only; see
# landmark_stabilizer._gate_leg_identity_breaks.
LEG_IDENTITY_RESEED_WARN = 3

# Running at 60 fps loses the legs where 30 fps holds them (measured
# 2026-10-20, docs in memory flapp-60fps-run): six treadmill clips of one
# runner, the SAME detections, scored 5 of 6 when every second frame was used
# and 0 of 6 at the full rate -- the leg-identity resolver's frame-counted
# constants were tuned on 30 fps footage. Until that is fixed at the root, a
# run clip whose legs come out unstable at this rate or above is DETECTED again
# on every second frame, and kept that way if that holds. Re-detection, not a
# second pass over the frames already found: taking every second detection of
# the 60 fps pass came out worse still (instability 1.45-1.55 against 0.05-0.12
# for detecting at 30) -- it is the detector's tracking at the full rate that
# loses the legs, not what is done with its output. It costs a second
# detection, only on the clips that need it.
RUN_HALF_RATE_MIN_FPS = 50.0

# Ground contact plus flight time is one step, and cadence says how long a
# step is. Of 23 run clips analysed at 30 fps on prod none missed by more than
# 14 %; of 11 at 60 fps three missed by 38-46 % and two of those were shown.
# Past this the three numbers contradict each other and we cannot tell which
# is wrong, so contact and flight are not shown.
RUN_TIMING_TOLERANCE = 0.20


def _leg_identity_unstable(ctx: dict[str, Any]) -> bool:
    return bool(((ctx.get("leg_identity") or {}).get("stability") or {}).get("unstable"))


def _check_run_timing(summary: dict[str, Any], issues: list[dict[str, Any]]) -> str | None:
    """Withhold ground contact and flight time when they do not add up to a
    step. Returns the warning to show, or None when they agree (or are not
    all there to compare). Cadence stays: it is measured from the whole
    stride series, contact and flight from single events."""
    cad = summary.get("cadence_spm")
    gct = summary.get("ground_contact_ms")
    flight = summary.get("flight_time_ms")
    try:
        cad, gct, flight = float(cad), float(gct), float(flight)
    except (TypeError, ValueError):
        return None
    if not (cad > 0 and math.isfinite(gct) and math.isfinite(flight)):
        return None
    step = 60000.0 / cad
    err = (gct + flight - step) / step
    if abs(err) <= RUN_TIMING_TOLERANCE:
        return None
    summary["timing_withheld"] = {
        "ground_contact_ms": round(gct), "flight_time_ms": round(flight),
        "step_ms": round(step), "mismatch_pct": round(err * 100),
    }
    summary["ground_contact_ms"] = None
    summary["flight_time_ms"] = None
    issues[:] = [i for i in issues if i.get("type") != "prolonged_ground_contact"]
    logger.info("RUN_TIMING_WITHHELD", **summary["timing_withheld"])
    return (
        f"Ground contact and flight time are not shown: on this clip they add up "
        f"to {round(gct + flight)} ms, but your cadence puts one step at "
        f"{round(step)} ms. When the three disagree by this much one of them is "
        f"wrong and the clip cannot say which. Cadence is measured over the whole "
        f"run and is kept."
    )


# ===========================================================================
# Helpers copied verbatim from Motus pipeline.py (module-level, no DB/LLM).
# ===========================================================================

# Body regions by MediaPipe landmark indices.
UPPER_BODY_INDICES = [11, 12, 13, 14, 15, 16]  # shoulders, elbows, wrists
CORE_INDICES = [23, 24]                         # hips
HEAD_INDICES = [0]                              # nose
UPPER_BODY_NEAR_SIDE = {"left": [11, 13, 15], "right": [12, 14, 16]}
LOWER_BODY_BILATERAL = [25, 26, 27, 28]         # left+right knees+ankles
LOWER_BODY_NEAR_SIDE_LEFT = [25, 27]            # left knee + left ankle
LOWER_BODY_NEAR_SIDE_RIGHT = [26, 28]           # right knee + right ankle


def _withhold_aero_next_zone(
    summary: dict[str, Any], mobility_fit: dict[str, Any] | None,
) -> None:
    """One choke point for "get lower": when the rider's own screens say the
    range is not there, the aero card's next_zone -- the "flatten toward X°,
    save ~NW" half -- is withheld everywhere at once (the coach prompt and
    the frontend both read this dict), instead of the report showing an aero
    card that argues with the mobility card and delegating the contradiction
    to the LLM. Mutates ``summary`` in place."""
    aero = summary.get("aero_estimate")
    if (
        isinstance(aero, dict)
        and aero.get("next_zone") is not None
        and (mobility_fit or {}).get("within") is False
    ):
        aero["next_zone"] = None
        aero["next_zone_withheld"] = "mobility_limited"


def _hold_torso_for_saddle(
    summary: dict[str, Any], fit_plan: dict[str, Any] | None, position: str | None,
) -> None:
    """Saddle before torso: with a saddle card in the plan, the aero card
    does not also ask for a lower torso (aero_estimator.hold_torso) -- the
    saddle change moves the torso by itself. Mutates ``summary``."""
    if any(d.get("component") == "saddle_height" and d.get("status") == "needs_adjustment"
           for d in (fit_plan or {}).get("diagnostics") or []):
        from app.services.video_analysis.biomechanics.aero_estimator import hold_torso
        summary["aero_estimate"] = hold_torso(summary.get("aero_estimate"), "saddle_first", position)


def _tracked_ratio(
    detected: int, video_info: dict[str, Any], sampling_meta: dict[str, Any],
) -> float | None:
    """Share of the frames handed to the detector that had a pose in them.

    ``sampling_meta`` records the sampling STRIDE, not the number of frames it
    produced, so the denominator is reconstructed from the clip length and that
    stride. Returns None rather than a guess when either is missing -- a wrong
    ratio here would tell an athlete their clip was half empty when it was not.
    """
    try:
        total = float(video_info.get("frame_count") or 0)
        stride = float(sampling_meta.get("sample_rate") or 0)
    except (TypeError, ValueError):
        return None
    if total <= 0 or stride <= 0:
        return None
    sampled = total / stride
    if sampled < 1:
        return None
    return min(1.0, detected / sampled)


def _compute_unknown_gait_phase_pct_run(analyzer: Any) -> float | None:
    """Fraction (0-100) of frames whose gait phase is ``unknown``.

    Returns ``None`` when no frame results are available so the gate can
    skip the criterion rather than treat the absence as a "0%" success.
    """
    frame_results = getattr(analyzer, "frame_results", None)
    if not frame_results:
        return None
    unknown = sum(
        1 for fr in frame_results
        if fr.extra_metrics.get("gait_phase") == "unknown"
    )
    total = max(len(frame_results), 1)
    return round(unknown / total * 100, 1)


def _compute_landmark_quality(
    raw_frame_data: list[dict],
    sport_type: str,
    camera_view: str | None = None,
    camera_side: str | None = None,
) -> dict[str, Any]:
    """Assess landmark detection quality by body region.

    For unilateral side-view sports (bike side-view, run side-view) the
    lower-body region is computed against the camera-side knee + ankle
    only (2 indices). For bilateral sports the 4-index AND-gate is used.
    On a bike the arms are read on the camera side too: the torso hides the
    far arm, so asking for both read 0% on clips whose near arm was clear.
    """
    if not raw_frame_data:
        return {
            "overall_pct": 0,
            "regions": {},
            "upper_body_detection_ratio": 0.0,
            "lower_body_detection_ratio": 0.0,
            "lower_body_measurement_basis": "bilateral",
            "lower_body_indices_used": LOWER_BODY_BILATERAL,
            "confidence": "none",
        }

    is_side_view = camera_view in (None, "side")
    is_unilateral_sport = sport_type in ("bike", "run")
    upper_body_indices = UPPER_BODY_INDICES

    if is_unilateral_sport and is_side_view and camera_side in ("left", "right"):
        if camera_side == "left":
            lower_body_indices = LOWER_BODY_NEAR_SIDE_LEFT
        else:
            lower_body_indices = LOWER_BODY_NEAR_SIDE_RIGHT
        measurement_basis = "unilateral"
        if sport_type == "bike":
            upper_body_indices = UPPER_BODY_NEAR_SIDE[camera_side]
    else:
        lower_body_indices = LOWER_BODY_BILATERAL
        measurement_basis = "bilateral"
        if is_unilateral_sport and is_side_view and camera_side is None:
            logger.warning(
                "LANDMARK_QUALITY_FALLBACK_BILATERAL",
                sport=sport_type,
                camera_view=camera_view,
                reason=(
                    "camera_side is None on unilateral sport -- "
                    "falling back to bilateral measurement"
                ),
            )

    threshold = 0.3  # minimum visibility to count as "detected"
    total = len(raw_frame_data)

    def region_pct(indices: list[int]) -> float:
        count = 0
        for frame in raw_frame_data:
            wl = frame["world_landmarks"]
            try:
                if all(wl[i].visibility >= threshold for i in indices):
                    count += 1
            except (IndexError, AttributeError):
                pass
        return round(count / total * 100, 1) if total > 0 else 0.0

    regions = {
        "upper_body": region_pct(upper_body_indices),
        "core": region_pct(CORE_INDICES),
        "lower_body": region_pct(lower_body_indices),
        "head": region_pct(HEAD_INDICES),
    }

    overall = round(sum(regions.values()) / len(regions), 1)

    if sport_type == "swim":
        critical = regions["upper_body"]
    elif sport_type == "bike":
        critical = (regions["upper_body"] + regions["lower_body"]) / 2
    else:
        critical = overall

    if critical >= 60:
        confidence = "high"
    elif critical >= 30:
        confidence = "medium"
    else:
        confidence = "low"

    upper_body_pct = regions.get("upper_body", 0.0)
    lower_body_pct = regions.get("lower_body", 0.0)
    lower_body_ratio = round(lower_body_pct / 100.0, 3)

    return {
        "overall_pct": overall,
        "regions": regions,
        "upper_body_detection_ratio": round(upper_body_pct / 100.0, 3),
        "lower_body_detection_ratio": lower_body_ratio,
        "lower_body_measurement_basis": measurement_basis,
        "lower_body_indices_used": lower_body_indices,
        "confidence": confidence,
    }


def _detect_skeleton_jumps(raw_frame_data: list[dict]) -> int:
    """Count frames where the skeleton likely jumped to a different person."""
    jump_count = 0
    prev_hip: tuple[float, float] | None = None
    JUMP_THRESHOLD = 0.3  # 30% of frame in normalized coords

    for frame in raw_frame_data:
        nl = frame["normalized_landmarks"]
        try:
            hip_x = (nl[23].x + nl[24].x) / 2
            hip_y = (nl[23].y + nl[24].y) / 2
        except (IndexError, AttributeError):
            prev_hip = None
            continue

        if prev_hip is not None:
            dx = abs(hip_x - prev_hip[0])
            dy = abs(hip_y - prev_hip[1])
            if dx > JUMP_THRESHOLD or dy > JUMP_THRESHOLD:
                jump_count += 1
        prev_hip = (hip_x, hip_y)

    return jump_count


def _build_quality_warnings(
    landmark_quality: dict, sport_type: str, skeleton_jumps: int,
) -> list[str]:
    """Generate user-facing quality warnings based on landmark detection."""
    warnings: list[str] = []
    regions = landmark_quality.get("regions", {})

    if landmark_quality["confidence"] == "low":
        warnings.append(
            "Low landmark detection quality. The body may be too far away "
            "or partially occluded. For best results, film from the side "
            "at 3-5 meters with the full body in frame."
        )

    if regions.get("head", 100) < 30:
        warnings.append(
            "Head position not reliably detected. "
            "Head position metric may be inaccurate."
        )

    if skeleton_jumps > 3:
        warnings.append(
            "Multiple people may be visible in the video. "
            "Analysis accuracy is reduced. Film with only one person in frame."
        )

    return warnings


def _ordinal(n: int) -> str:
    """1 -> '1st', 2 -> '2nd', 4 -> '4th'. Used in the sampling notice."""
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


# Progress reporting. ``progress(phase, fraction)`` is called as the analysis
# moves: ``phase`` is one of PHASES, ``fraction`` is 0..1 inside that phase or
# None when the phase has no countable unit. Detection is the only phase with
# a unit (frames), and it is also 70-80% of the wall clock -- which is why a
# static "detecting pose..." sentence for a minute read as a hang. The caller
# (main.py) turns this into a sentence and a percentage on the job; here it is
# only ever called through _report(), which swallows anything the callback
# raises: a progress bar must never fail a measurement.
ProgressFn = Callable[[str, "float | None"], None]
PHASES = ("detect", "stabilize", "measure", "visuals", "coach")


def _report(progress: ProgressFn | None, phase: str, fraction: float | None) -> None:
    if progress is None:
        return
    try:
        progress(phase, fraction)
    except Exception as e:  # noqa: BLE001 -- a UI hook has no say in the run
        logger.warning("PROGRESS_HOOK_FAILED", phase=phase, err=str(e))


def extract_frames(
    video_path: str, sport_type: str, fps: float, detector: PoseDetector,
    meta: dict[str, Any] | None = None,
    progress: ProgressFn | None = None,
    min_sample_rate: int = 1,
    follow: FollowWindow | None = None,
    probes: list[tuple[int, bytes]] | None = None,
) -> list[dict[str, Any]]:
    """Iterate the video, CLAHE-enhance each sampled frame, run detection.

    Copied from Motus ``pipeline._iterate_video_frames`` (side-view path).
    ``sample_rate`` for run/bike is 1; adaptive sampling raises it on long
    clips to stay under ``settings.max_analysis_frames``.

    ``meta`` (optional, filled in place) reports the sampling actually used.
    That matters downstream: raising the stride throws away frames, and the
    time-based metrics (cadence, ground contact, flight time) are measured in
    frames -- at stride 4 their resolution drops fourfold. The caller turns this
    into a user-facing caveat rather than reporting a decimated cadence as if it
    were measured at full rate.
    """
    # ``min_sample_rate``: a floor on the stride, for the run's half-rate
    # re-detection (see RUN_HALF_RATE_MIN_FPS).
    # ``probes``: filled with (frame_idx, jpeg) of a few dozen frames as the
    # detector saw them, for the bike's lost-rider check.
    # ``follow``: look only through this window, from the source pixels. The
    # frames come back at the window's scale, for the stabiliser, and the caller
    # puts them back on the whole picture (see biomechanics/runner_path.py).
    base_sample_rate = max(SPORT_SAMPLE_RATES.get(sport_type, 3), int(min_sample_rate or 1))
    sample_rate = base_sample_rate
    if meta is not None:
        # Which detector measured these frames. A knee from MediaPipe alone and
        # one placed by RTMPose differ by up to 5-8 deg on the far side of a
        # bike, so a comparison across the switch must be able to tell.
        meta["pose_detector"] = getattr(detector, "name", None)

    cap = cv2.VideoCapture(video_path)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    # max(0, ...) for the same reason as get_video_info: a stream-written
    # container can report -1 frames, and -1 here would poison the sampling
    # maths and the duration in sampling_meta.
    total_video_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or fps

    max_analysis_frames = settings.max_analysis_frames
    expected_frames = (
        total_video_frames / sample_rate if sample_rate > 0 else total_video_frames
    )
    if expected_frames > max_analysis_frames and total_video_frames > 0:
        # NEAREST integer stride, not the truncation this used to do and not a
        # round-up either. Both of the obvious readings are wrong here, in
        # opposite directions:
        #
        #   int()  truncates, so any clip under twice the budget gets stride 1
        #          and is analysed WHOLE -- 899 frames against a 450 budget is
        #          200% of it, roughly 90 s of detection, and the cap it was
        #          supposed to enforce simply did not apply.
        #   ceil() never exceeds the budget, but buys that by halving the
        #          temporal resolution the moment the clip passes 450 frames.
        #          A 30 fps run clip of 17 s would drop to 15 fps effective --
        #          ground contact resolution from 33 ms to 67 ms -- to save CPU
        #          we were 12% over. Timing accuracy is the product; CPU is a
        #          bill. Trading the first for the second by default is
        #          backwards.
        #
        # Nearest keeps full resolution up to 1.5x the budget (675 frames = 22 s
        # at 30 fps, well past the 5-15 s the guide asks for) and bounds the
        # worst overshoot at 50% instead of 200%. Clips past that point are
        # already outside our own capture guidance and already carry the
        # "timing metrics get coarser on long clips" notice, so decimating them
        # is what the product has been telling people happens.
        #
        # floor(x + 0.5) rather than round(): round() is banker's rounding and
        # sends exactly 2.5 to 2, which is the one case where the tie should go
        # to the coarser stride.
        nearest = math.floor(total_video_frames / max_analysis_frames + 0.5)
        sample_rate = max(sample_rate, nearest)
        logger.info(
            "ADAPTIVE_SAMPLING",
            sport=sport_type,
            original_expected=int(expected_frames),
            adjusted_sample_rate=sample_rate,
            target_frames=max_analysis_frames,
        )

    # CLAHE for adaptive contrast enhancement (per-frame, before MediaPipe).
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    frame_idx = 0
    frame_results: list[dict[str, Any]] = []
    total_sampled = 0
    total_detected = 0
    # What the loop will sample, for the fraction. Unknown (stream-written
    # container reporting 0 frames) -> fraction stays None and the UI keeps
    # the sentence without a number rather than showing a bar that lies.
    expected_sampled = (
        math.ceil(total_video_frames / sample_rate) if total_video_frames > 0 else 0
    )
    probe_every = max(1, expected_sampled // PROBE_FRAMES) if expected_sampled else 15
    _report(progress, "detect", 0.0 if expected_sampled else None)
    # The decoder's own clock, first and last frame: the header's rate can be
    # wrong (see decoded_fps below).
    first_ms: float | None = None
    last_ms: float | None = None

    while cap.isOpened():
        if frame_idx % sample_rate != 0:
            # Frames that are not used are still decoded (later frames are
            # predicted from them) but never converted to BGR: grab() skips the
            # colour conversion read() pays on every frame -- a real share of the
            # cost on 4K clips, and the frames that ARE used come out identical.
            if not cap.grab():
                break
            last_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if first_ms is None:
                first_ms = last_ms
            frame_idx += 1
            continue
        success, frame = cap.read()
        if not success:
            break
        last_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
        if first_ms is None:
            first_ms = last_ms

        total_sampled += 1
        timestamp_ms = (frame_idx / video_fps) * 1000.0

        if follow is not None:
            _ox, _oy = follow.origin(frame_idx)
            frame = frame[_oy:_oy + follow.size, _ox:_ox + follow.size]

        # Downscale oversized frames before detection (normalized landmarks =>
        # pose is unchanged at 720p, but 4K detection is much slower). CLAHE
        # then runs on the smaller frame too. Stored frame_width/height stay
        # the original resolution; the overlay re-reads the source video.
        longest = max(frame.shape[0], frame.shape[1])
        if longest > DETECT_MAX_LONG_EDGE:
            s = DETECT_MAX_LONG_EDGE / float(longest)
            frame = cv2.resize(
                frame,
                (int(round(frame.shape[1] * s)), int(round(frame.shape[0] * s))),
                interpolation=cv2.INTER_AREA,
            )

        # Enhance contrast with CLAHE before detection.
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        frame = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        if probes is not None and (total_sampled - 1) % probe_every == 0 and len(probes) < 2 * PROBE_FRAMES:
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                probes.append((frame_idx, jpeg.tobytes()))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        detector_frame = detector.detect(rgb, int(timestamp_ms))

        if detector_frame is not None:
            total_detected += 1
            record = {
                "world_landmarks": detector_frame.world_landmarks,
                "normalized_landmarks": detector_frame.normalized_landmarks,
                "timestamp_ms": timestamp_ms,
                "frame_idx": frame_idx,
                "frame_width": frame_width,
                "frame_height": frame_height,
            }
            if sport_type == "run":
                # Take each leg's appearance while the picture is still here.
                # Identity on a run side view is decided at the crossings,
                # where geometry cannot separate the legs and pixels can --
                # see biomechanics/leg_appearance.py. A kilobyte a frame, and
                # no second decode. Run only: the bike resolver runs in a
                # blank-don't-correct mode where the far leg is half invented,
                # and it is not asking this question.
                record["leg_patches"] = describe_legs(
                    frame, detector_frame.normalized_landmarks,
                )
            if follow is not None:
                record["normalized_landmarks"] = follow.to_zoom(
                    detector_frame.normalized_landmarks, frame_idx,
                )
                record["frame_width"] = record["frame_height"] = follow.size
            frame_results.append(record)

        frame_idx += 1
        if total_sampled % 8 == 0:
            _report(
                progress, "detect",
                min(1.0, total_sampled / expected_sampled) if expected_sampled else None,
            )

    cap.release()
    header_fps = video_fps
    real_fps = decoded_fps(frame_idx, first_ms, last_ms, video_fps)
    if real_fps is not None:
        # Timing downstream reads these, never the detector's own clock, which
        # keeps the header's spacing so the tracker runs as it always has.
        k = video_fps / real_fps
        for rec in frame_results:
            rec["timestamp_ms"] *= k
        logger.info("FPS_FROM_DECODER", header_fps=round(video_fps, 3), decoded_fps=round(real_fps, 3),
                    header_frames=total_video_frames, decoded_frames=frame_idx)
        video_fps = real_fps
        total_video_frames = frame_idx
    # The RTMPose refiner settles the bike's leg labels once the whole clip is
    # in (rtmpose_refiner.CLIP_LABEL_SPORTS), rewriting the frames above in place.
    _finish = getattr(detector, "finish", None)
    if callable(_finish):
        _labels = _finish()
        if meta is not None and isinstance(_labels, dict):
            meta["clip_labels"] = _labels

    logger.info(
        "FRAME_EXTRACTION",
        sport=sport_type,
        video_frames=frame_idx,
        video_fps=round(video_fps, 1),
        sample_rate=sample_rate,
        sampled=total_sampled,
        detected=total_detected,
        accepted=len(frame_results),
    )
    if meta is not None:
        meta.update({
            "sampled": total_sampled,
            "sample_rate": sample_rate,
            "base_sample_rate": base_sample_rate,
            "effective_fps": round(video_fps / sample_rate, 1) if sample_rate else None,
            "video_fps": round(video_fps, 1),
            "duration_s": (
                round(total_video_frames / video_fps, 1)
                if video_fps and total_video_frames else None
            ),
            # True once the clip was long enough to force a coarser stride than
            # this sport's baseline -- i.e. timing resolution was traded away.
            "downsampled": sample_rate > base_sample_rate,
        })
        if real_fps is not None:
            meta["fps_from_header"] = round(header_fps, 3)
            meta["decoded_fps"] = real_fps
            meta["decoded_frames"] = frame_idx
    if len(frame_results) < 30:
        logger.warning(
            "LOW_FRAME_COUNT",
            accepted=len(frame_results),
            hint="Video may be too short. Recommend 5+ seconds.",
        )
    return frame_results


# A header off by less than this is rounding, not an edit list.
DECODED_FPS_TOLERANCE = 0.005


def decoded_fps(frames: int, first_ms: float | None, last_ms: float | None,
                header_fps: float) -> float | None:
    """The frame rate the frames actually decode at, when the header misstates it.

    A clip trimmed in the iPhone's Photos app keeps the frames it cut and an
    edit list that hides them: the header then counts them and spreads the
    shorter play time over all of them. IMG_4091 says 707 frames at 27.93 fps
    and decodes as 655 at 29.98; IMG_4088 57.5 for 60; IMG_4004 58.2 for 60.
    Every time-based number (cadence, contact, flight) was that much low.
    None when the header is right, or the clock cannot be read.
    """
    if frames < 10 or first_ms is None or last_ms is None or last_ms <= first_ms or header_fps <= 0:
        return None
    real = (frames - 1) / ((last_ms - first_ms) / 1000.0)
    if not 5.0 <= real <= 300.0 or abs(real - header_fps) / header_fps <= DECODED_FPS_TOLERANCE:
        return None
    return real


# ===========================================================================
# Driver
# ===========================================================================

def get_video_info(video_path: str) -> dict[str, float]:
    """FPS / frame-count / duration via cv2 (no ffprobe needed for MVP)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    # max(0, ...): a stream-written container (MediaRecorder's webm) has no
    # frame count in its header and some decoders report -1 for it. `or 0`
    # does not catch -1, and a negative count would ride into the capture
    # report as a negative duration. Zero is the honest value: every consumer
    # already treats it as "unknown" rather than as a measurement.
    frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    return {"fps": float(fps), "frame_count": float(frame_count), "duration": duration}


def _second_look_if_lost(
    video_path: str, frames: list[dict[str, Any]], meta: dict[str, Any],
    fps: float, frame_count: int, progress: ProgressFn | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], FollowWindow | None]:
    """Run only: if the detector lost the runner, detect again through a window
    that follows him. The second pass stands only if it holds him for longer, and
    it can never cost the first: whatever is left lost is the gate's to withhold.
    """
    first = trace_runner(frames, fps)
    if first is None:
        return frames, meta, None
    meta["runner_path"] = first.summary()
    if not first.lost:
        return frames, meta, None
    follow = plan_follow(
        first, frame_count, fps,
        int(frames[0].get("frame_width") or 0), int(frames[0].get("frame_height") or 0),
    )
    if follow is None:
        return frames, meta, None
    second_meta: dict[str, Any] = {}
    try:
        detector = build_detector("run", None)
        try:
            second = extract_frames(
                video_path, "run", fps, detector, meta=second_meta,
                progress=progress, follow=follow,
            )
        finally:
            detector.close()
        again = trace_runner(second, fps) if second else None
    except Exception as e:  # noqa: BLE001 -- the first pass is still a result
        logger.warning("RUN_SECOND_LOOK_FAILED", err=str(e))
        return frames, meta, None
    kept = again is not None and int(again.on_runner.sum()) > int(first.on_runner.sum())
    logger.info(
        "RUN_SECOND_LOOK", first=first.summary(), kept=kept, window_px=follow.size,
        second=again.summary() if again is not None else None,
    )
    if not kept:
        return frames, meta, None
    second_meta["runner_path"] = again.summary()
    second_meta["second_look"] = {"window_px": follow.size, "first_pass": first.summary()}
    return second, second_meta, follow


def _rescue_if_rider_lost(
    video_path: str, frames: list[dict[str, Any]], meta: dict[str, Any],
    fps: float, probes: list[tuple[int, bytes]], progress: ProgressFn | None,
    tracked: tuple[list[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bike only: if MediaPipe lost the rider or stood off his body, read the
    clip again without it (detectors/rider_track.py). The second reading stands
    only if it is right on more of the checked pictures, and a failure here can
    never cost the first. ``tracked``: that second reading, when it has already
    been made (_read_bike_clip)."""
    detector = build_rescue_detector()
    if detector is None or not probes:
        return frames, meta
    from app.services.video_analysis.detectors.rider_track import rider_lost

    try:
        session = detector.inner.session
        first = rider_lost(session, probes, frames)
        if not first["lost"]:
            logger.info("BIKE_RIDER_CHECK", **first)
            return frames, meta
        if tracked is not None:
            again, again_meta = tracked
        else:
            again_meta = {}
            again = extract_frames(video_path, "bike", fps, detector, meta=again_meta, progress=progress)
        second = rider_lost(session, probes, again) if again else None
    except Exception as e:  # noqa: BLE001 -- the first pass is still a result
        logger.warning("BIKE_RESCUE_FAILED", err=str(e))
        return frames, meta
    finally:
        detector.close()
    kept = second is not None and (
        second["seen"] - second["off"] - second["unread"] > first["seen"] - first["off"] - first["unread"])
    logger.info("BIKE_RESCUE", kept=kept, first=first, second=second,
                frames_first=len(frames), frames_second=len(again))
    if not kept:
        return frames, meta
    again_meta["rider_rescue"] = {"checked": first["seen"], "off": first["off"], "unread": first["unread"]}
    return again, again_meta


def _read_bike_clip(
    video_path: str, fps: float, progress: ProgressFn | None,
) -> tuple[tuple[list[dict[str, Any]], dict[str, Any]] | None,
           tuple[list[dict[str, Any]], dict[str, Any]] | None]:
    """Bike: RTMPose follows the rider, MediaPipe judges the camera angle.

    Returns ``(reading, tracked)``. ``reading`` is None when the tracker is off
    or in doubt about this clip (rider_track.tracker_doubt, or a camera that was
    not side-on): the caller then reads it the MediaPipe way. ``tracked`` is what
    the tracker saw, for the lost-rider check: the whole of it when the rider was
    merely out of the picture for much of the clip, no frames when the doubt is
    whom it followed or from where, so that it cannot come back that way.
    Never raises.
    """
    detector = build_rescue_detector() if settings.video_finder else None
    if detector is None:
        return None, None
    from app.services.video_analysis.detectors.rider_track import camera_view_from, tracker_doubt

    meta: dict[str, Any] = {}
    probes: list[tuple[int, bytes]] = []
    frames: list[dict[str, Any]] = []
    view: dict[str, Any] | None = None
    try:
        try:
            frames = extract_frames(
                video_path, "bike", fps, detector, meta=meta, progress=progress, probes=probes)
        finally:
            detector.close()
        doubt = tracker_doubt(frames, int(meta.get("sampled") or 0))
        if doubt is None:
            still = build_still_detector()

            def read(rgb: np.ndarray) -> Any:
                seen = still.detect(rgb)
                return seen.world_landmarks if seen is not None else None

            try:
                view = camera_view_from(probes, frames, read)
            finally:
                still.close()
            if view["ratio"] is not None and view["view"] != "side":
                doubt = "camera_view"
    except Exception as e:  # noqa: BLE001 -- the MediaPipe way is still there
        logger.warning("BIKE_TRACKER_FAILED", err=str(e))
        return None, None
    logger.info("BIKE_TRACKER", doubt=doubt, frames=len(frames), sampled=meta.get("sampled"), view=view)
    if doubt is not None:
        return None, (frames if doubt == "few_frames" else [], meta)
    meta["camera_view"] = view
    return (frames, meta), None


def _json_safe(obj: Any) -> Any:
    """Recursively make a structure JSON-serializable and NaN-free.

    NaN convention: a missing/gated measurement is NaN upstream; here it
    becomes ``null`` (never 0) so downstream consumers can tell "no data"
    from a real zero.
    """
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, bool) or obj is None:
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (int, str)):
        return obj
    return str(obj)


def _apply_camera_side_override(
    detected: str | None,
    lock_meta: dict[str, Any] | None,
    override: str | None,
    sport_type: str,
) -> tuple[str | None, dict[str, Any]]:
    """Let the rider's stated camera side replace the depth vote (bike only).

    The rider knows which side they filmed from; when they say so, the depth
    vote only gets to DISAGREE in the log. ``user_set`` in the lock meta lets
    the result say the side was chosen, not detected, and ``fallback: False``
    keeps downstream quality gates from discounting a side the user asserted.
    Anything other than a clean "left"/"right" on a bike clip leaves the
    detection untouched -- run clips see both legs, so a side override there
    would claim a certainty the sport doesn't have.
    """
    if override not in ("left", "right") or sport_type != "bike":
        return detected, (lock_meta or {})
    meta = dict(lock_meta or {})
    conflict = None
    if detected != override:
        votes = [v for v in (meta.get("votes") or []) if v in ("left", "right")]
        against = sum(1 for v in votes if v != override)
        # Confident = the vote was not a fallback and (nearly) every frame
        # that voted said the other side. Measured on the one pair we have:
        # with the slots swapped, both clips voted 5 of 5 against the slot.
        confident = (
            not meta.get("fallback")
            and len(votes) >= 3
            and against >= max(3, math.ceil(0.8 * len(votes)))
        )
        conflict = {
            "detected": detected, "user": override,
            "votes_against": against, "votes": len(votes),
            "confident": confident,
        }
        logger.info("CAMERA_SIDE_OVERRIDDEN", **conflict)
    return override, {
        **meta,
        "user_set": True, "votes": [override], "fallback": False,
        # What the footage said when it disagreed with the rider. The
        # two-sided job reads this to catch clips put in the wrong slots --
        # a clip analysed as the wrong side measures the far leg, which is
        # not a worse answer but a different question, silently.
        "conflict": conflict,
    }


def run_analysis(
    video_path: str, sport_type: str, cycling_position: str | None,
    overlay_path: str | None = None, recommendations: bool = True,
    hide_angle_values: bool = False, kinogram: bool = True,
    athlete_height_cm: float | None = None,
    focus: str | None = None,
    mobility_profile: dict[str, Any] | None = None,
    camera_side_override: str | None = None,
    frames_store: str | Path | None = None,
    crank_length_mm: float | None = None,
    progress: ProgressFn | None = None,
    overlay_done: Callable[[str | None], None] | None = None,
    trim_long: bool = False,
    foot_reference: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reproduce the proven Motus side-view path and return a result dict.

    ``trim_long``: a clip long enough to be thinned is first cut, IN PLACE, to
    its best window and read at full rate (see ``clip_window``). Only for a
    file the job owns; never for a local or golden clip.

    Detection + stabilization happen here; everything measured after that is
    :func:`analyze_from_frames`, which this hands the stabilized frames to.

    ``frames_store``: where to write the stabilized frames (see
    ``landmark_store``). They are what a later re-analysis -- an athlete
    correcting a mis-placed joint -- starts from, and they are only ever
    available if they were written now: the frames live in this call and
    nowhere else. A write failure is logged and never fails the analysis.

    If ``overlay_path`` is given, also render an annotated overlay video
    (skeleton + angle arcs/labels + score badge) to that path.

    ``hide_angle_values`` (free-tier teaser): render the keyframe/overlay with
    the skeleton visible but the numeric angle labels masked + a watermark.

    ``kinogram`` (running only): compose the five ALTIS stride positions into
    one image. Costs a partial second decode of the video, and the gate strips
    it from a free response anyway, so callers serving a teaser pass False
    rather than render something nobody will see.

    ``athlete_height_cm`` (running only): the athlete's standing height, when
    they have told us. It is the one real-world length a side view ever gets,
    and it is what turns image fractions into honest centimetres -- see
    ``RunningAnalyzer._lock_body_scale``. Omitted, the analysis falls back to a
    population-average torso and says so in the result.

    ``mobility_profile`` (cycling only): the rider's off-bike range, from
    ``biomechanics.mobility``. Every fit window in the app is a statement about
    a bike; this is the only one that is a statement about the rider, and what
    it buys is the difference between "you could go lower" and "you could go
    lower if your hips went there".
    """
    camera_angle = None   # side view only in Milestone 1
    camera_view = None    # None == side view (implicit default in Motus)

    trimmed: dict[str, Any] | None = None
    if trim_long:
        from app.services.video_analysis.clip_window import trim_long_clip

        trimmed = trim_long_clip(video_path)

    # Step 1: video info (fps) via cv2.
    video_info = get_video_info(video_path)
    fps = video_info["fps"]
    logger.info("VIDEO_INFO", fps=round(fps, 1), **{
        "frames": int(video_info["frame_count"]),
        "duration_s": round(video_info["duration"], 1),
    })

    # Step 2: detector + frame extraction (blocking).
    reading = tracked = None
    if sport_type == "bike":
        reading, tracked = _read_bike_clip(video_path, fps, progress)
    if reading is not None:
        raw_frame_data, sampling_meta = reading
    else:
        detector = build_detector(sport_type, camera_angle)
        sampling_meta = {}
        probes: list[tuple[int, bytes]] | None = (
            [] if sport_type == "bike" and settings.video_rescue and "bike" in settings.rtmpose_sports else None)
        try:
            raw_frame_data = extract_frames(
                video_path, sport_type, fps, detector, meta=sampling_meta,
                progress=progress, probes=probes,
            )
        finally:
            detector.close()
        if probes is not None:
            raw_frame_data, sampling_meta = _rescue_if_rider_lost(
                video_path, raw_frame_data, sampling_meta, fps, probes, progress, tracked,
            )
    reading = tracked = None

    if not raw_frame_data:
        return {
            "status": "failed",
            "error_message": (
                "No pose landmarks detected in the clip. Ensure the full "
                "body is visible, well-lit, and filmed from the side."
            ),
        }
    if sampling_meta.get("decoded_fps"):
        # The header misstated the rate (an edit list): everything after this
        # -- stabiliser, second look, half-rate pass, every timing metric --
        # runs on the rate the frames decode at.
        fps = float(sampling_meta["decoded_fps"])
        n = int(sampling_meta["decoded_frames"])
        video_info = {**video_info, "fps": fps, "frame_count": float(n), "duration": n / fps}

    # Step 2a: did the detector stay on the runner? Reads the raw landmarks: the
    # stabiliser below would smooth a jump into a glide.
    follow: FollowWindow | None = None
    if sport_type == "run":
        raw_frame_data, sampling_meta, follow = _second_look_if_lost(
            video_path, raw_frame_data, sampling_meta, fps,
            int(video_info["frame_count"]), progress,
        )

    # Step 2b: stabilize (visibility gate + flip fix + smooth).
    # The smoothing filters must see the rate the SAMPLED series actually
    # has: on long clips adaptive sampling raises the stride (e.g. every
    # 4th frame of a 60 fps clip -> a 15 Hz series). Feeding the raw video
    # fps in would make One Euro over-smooth (skeleton lags the athlete)
    # and would place the Butterworth cutoff relative to a Nyquist the
    # series doesn't have.
    stabilizer_ctx: dict[str, Any] = {}
    _stride = max(1, int(sampling_meta.get("sample_rate") or 1))
    _report(progress, "stabilize", None)
    stabilize_landmarks(
        raw_frame_data, sport_type, camera_angle, fps=fps / _stride,
        context=stabilizer_ctx, camera_view=camera_view,
    )
    if (sport_type == "run" and fps / _stride >= RUN_HALF_RATE_MIN_FPS
            and _leg_identity_unstable(stabilizer_ctx)):
        _half_meta: dict[str, Any] = {}
        _half_detector = build_detector(sport_type, camera_angle)
        try:
            _half = extract_frames(
                video_path, sport_type, fps, _half_detector, meta=_half_meta,
                progress=progress, min_sample_rate=_stride * 2, follow=follow,
            )
        finally:
            _half_detector.close()
        _half_ctx: dict[str, Any] = {}
        if _half:
            stabilize_landmarks(
                _half, sport_type, camera_angle,
                fps=fps / max(1, int(_half_meta.get("sample_rate") or _stride * 2)),
                context=_half_ctx, camera_view=camera_view,
            )
        _inst = lambda c: (((c.get("leg_identity") or {}).get("stability") or {}).get("instability"))  # noqa: E731
        _kept = bool(_half) and not _leg_identity_unstable(_half_ctx)
        logger.info(
            "RUN_HALF_RATE_FALLBACK", full_fps=round(fps / _stride, 1),
            instability_full=_inst(stabilizer_ctx), instability_half=_inst(_half_ctx),
            kept=_kept,
        )
        if _kept:
            _from = round(fps / _stride, 1)
            _half_meta["half_rate_fallback"] = {
                "from_fps": _from,
                "instability_full": _inst(stabilizer_ctx),
                "instability_half": _inst(_half_ctx),
            }
            _half_meta["downsampled"] = True
            for _key in ("runner_path", "second_look"):
                if _key in sampling_meta:
                    _half_meta[_key] = sampling_meta[_key]
            raw_frame_data, stabilizer_ctx = _half, _half_ctx
            sampling_meta.clear()
            sampling_meta.update(_half_meta)

    if follow is not None:
        follow.restore(raw_frame_data)
    if trimmed:
        # Set after every pass that rebuilds sampling_meta, and before the
        # store, so a re-measure with joint corrections still says it.
        sampling_meta["trimmed"] = trimmed

    # The frames as measured -- post-stabilization, so a re-analysis starts
    # from resolved leg identities and gated gaps, and does not run the
    # smoothing pass a second time over an already-smoothed series.
    if frames_store:
        try:
            from app.services.video_analysis.landmark_store import save_frames

            save_frames(
                frames_store, raw_frame_data,
                meta=_json_safe({
                    "sport_type": sport_type,
                    "cycling_position": cycling_position,
                    "camera_side_override": camera_side_override,
                    "video_info": video_info,
                    "sampling_meta": sampling_meta,
                    "stabilizer_ctx": stabilizer_ctx,
                }),
            )
        except Exception as e:  # noqa: BLE001 -- a store must never lose a run
            logger.warning("FRAMES_STORE_FAILED", path=str(frames_store), err=str(e))

    return analyze_from_frames(
        raw_frame_data, video_path, sport_type, cycling_position,
        video_info=video_info, sampling_meta=sampling_meta,
        stabilizer_ctx=stabilizer_ctx,
        overlay_path=overlay_path, recommendations=recommendations,
        hide_angle_values=hide_angle_values, kinogram=kinogram,
        athlete_height_cm=athlete_height_cm, focus=focus,
        mobility_profile=mobility_profile,
        camera_side_override=camera_side_override,
        crank_length_mm=crank_length_mm,
        progress=progress,
        overlay_done=overlay_done,
        foot_reference=foot_reference,
    )


def analyze_from_frames(
    raw_frame_data: list[dict[str, Any]],
    video_path: str,
    sport_type: str,
    cycling_position: str | None,
    *,
    video_info: dict[str, Any],
    sampling_meta: dict[str, Any] | None = None,
    stabilizer_ctx: dict[str, Any] | None = None,
    overlay_path: str | None = None,
    recommendations: bool = True,
    hide_angle_values: bool = False,
    kinogram: bool = True,
    athlete_height_cm: float | None = None,
    focus: str | None = None,
    mobility_profile: dict[str, Any] | None = None,
    camera_side_override: str | None = None,
    corrections: list[dict[str, Any]] | None = None,
    crank_length_mm: float | None = None,
    progress: ProgressFn | None = None,
    overlay_done: Callable[[str | None], None] | None = None,
    foot_reference: dict[str, dict[str, Any]] | None = None,
    picture_level: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything the report says, from STABILIZED landmark frames.

    ``picture_level`` (bike only) runs this for its PICTURES: the overlay, the
    keyframe and the kinogram of a report whose trunk and forearm were read
    against the marked axles afterwards. ``front_up_deg`` comes off those two
    lines before anything is drawn, and ``technique_score``/``letter_grade``
    are the report's, printed instead of this run's. Only the pictures of the
    returned result mean anything (main._draw_on_axles).

    ``foot_reference`` (bike only): the athlete's usual ankle at BDC per
    detector, from their own earlier clips (knee_foot.foot_reference_from).
    The knee at BDC is read at that foot angle before anything grades it.

    ``overlay_done``: return the result WITHOUT waiting for the overlay video
    and call this with its path (None if it failed) when the render ends --
    always exactly once when an overlay was asked for. The report is ready
    long before the video (12 s on a 1080p clip, ~40 s on 4K), and an athlete
    waiting for numbers should not wait for the video too. Without it the
    render is joined before returning, as before.

    ``crank_length_mm`` (cycling only): the rider's crank, the one length a
    side view of a bike carries. It scales the saddle estimate; omitted, the
    172.5 mm default is used and the result says it was assumed.

    The measuring half of :func:`run_analysis`, split off so it can run
    without the detector: on frames a previous analysis stored, on frames an
    athlete has corrected, and on synthetic frames in a test. The pixels are
    read only to draw (keyframe, overlay, kinogram, camera-motion), and each of
    those is wrapped so a missing or expired video costs the picture, never
    the numbers.

    ``raw_frame_data`` must be what ``stabilize_landmarks`` produced -- this
    does not stabilize, and running it on raw detector output would skip the
    leg-identity resolution and the gating every metric here assumes.

    ``video_info`` is the ``get_video_info`` dict of the clip the frames came
    from; ``sampling_meta`` and ``stabilizer_ctx`` are the extraction and
    stabilization diagnostics, which the quality reporting reads. All three
    are persisted alongside the frames for exactly this call.

    ``corrections``: the athlete's joint adjustments that were applied to these
    frames before the call (see ``biomechanics.corrections``). Not applied
    here -- only echoed into the result, so a report built on adjusted points
    says so.
    """
    camera_angle = None   # side view only in Milestone 1
    camera_view = None    # None == side view (implicit default in Motus)
    fps = float(video_info["fps"])
    sampling_meta = sampling_meta or {}
    stabilizer_ctx = stabilizer_ctx or {}

    # Step 2b: early camera-side lock (bike + run side-view are unilateral).
    early_camera_side, early_lock_meta = determine_locked_camera_side(raw_frame_data)
    early_camera_side, early_lock_meta = _apply_camera_side_override(
        early_camera_side, early_lock_meta, camera_side_override, sport_type,
    )
    camera_side_for_quality = (
        None if early_lock_meta.get("fallback") else early_camera_side
    )
    logger.info(
        "EARLY_CAMERA_SIDE_LOCK",
        side=early_camera_side,
        fallback=early_lock_meta.get("fallback"),
        fallback_reason=early_lock_meta.get("fallback_reason"),
    )

    # Step 2c: landmark quality + warnings.
    landmark_quality = _compute_landmark_quality(
        raw_frame_data, sport_type,
        camera_view=camera_view, camera_side=camera_side_for_quality,
    )
    skeleton_jumps = _detect_skeleton_jumps(raw_frame_data)
    quality_warnings = _build_quality_warnings(
        landmark_quality, sport_type, skeleton_jumps,
    )
    # The rider said one side and the footage says the other. The rider's
    # word still stands (a single-clip form where they chose it), but not in
    # silence: every near-side number below is of the leg they named, and if
    # that is the far leg the report is about the wrong leg.
    side_conflict = early_lock_meta.get("conflict")
    if side_conflict and side_conflict.get("confident"):
        quality_warnings.insert(0, (
            f"You set the camera side to {side_conflict['user']}, but the footage "
            f"reads as filmed from the {side_conflict['detected']} "
            f"({side_conflict['votes_against']} of {side_conflict['votes']} frames "
            f"agree). Every near-side number here assumes the {side_conflict['user']} "
            f"leg is nearest the camera -- if it is not, re-run with Auto-detect."
        ))

    # Reduce this clip to the geometry a two-sided merge needs, while the
    # stabilized frames are still here. A side view measures one leg, so a
    # complete fit takes two clips -- and merging them needs bone lengths and
    # the crank circle, which no downstream stage keeps.
    bilateral_geometry = None
    if sport_type == "bike" and raw_frame_data:
        _side = early_camera_side if early_camera_side in ("left", "right") else None
        _w = raw_frame_data[0].get("frame_width")
        _h = raw_frame_data[0].get("frame_height")
        if _side and _w and _h:
            _geom = summarize_side(raw_frame_data, _side, _w / _h)
            bilateral_geometry = _geom.as_dict() if _geom else None
            logger.info(
                "BILATERAL_GEOMETRY", side=_side,
                reduced=bilateral_geometry is not None,
                revolutions=None if not _geom else _geom.revolutions,
            )

    _report(progress, "measure", None)
    # Step 3: analyzer.
    is_bike = sport_type == "bike"
    if is_bike:
        # Frame aspect switches the analyzer's angles onto the image
        # landmarks -- the skeleton the overlay draws -- instead of the
        # world skeleton, whose per-view bias read the same fit ~8 deg
        # too straight from the left and ~8 deg too bent from the right.
        _fw = raw_frame_data[0].get("frame_width") if raw_frame_data else None
        _fh = raw_frame_data[0].get("frame_height") if raw_frame_data else None
        analyzer: Any = CyclingAnalyzer(
            fps=fps,
            cycling_position=cycling_position,
            frame_aspect=(_fw / _fh) if _fw and _fh else None,
        )
        analyzer.pose_detector = sampling_meta.get("pose_detector")
        # Bike side-view never physically flips: lock the side up front so
        # analyze_frame sees a stable camera_side from the first call.
        locked_side = (
            early_camera_side
            if early_camera_side in ("left", "right")
            else (early_lock_meta["votes"][0]
                  if early_lock_meta.get("votes") else "left")
        )
        analyzer.camera_side = locked_side
        analyzer.camera_side_votes = [locked_side]
        if hasattr(analyzer, "_near_side"):
            analyzer._near_side = locked_side
    else:
        # Same switch as the bike's: angles on the image, not the world skeleton.
        _fw = raw_frame_data[0].get("frame_width") if raw_frame_data else None
        _fh = raw_frame_data[0].get("frame_height") if raw_frame_data else None
        analyzer = RunningAnalyzer(
            fps=fps, height_cm=athlete_height_cm,
            frame_aspect=(_fw / _fh) if _fw and _fh else None,
        )
        # Vote the camera side over the WHOLE clip BEFORE measuring anything.
        # The vote itself is unchanged (same per-frame test, same majority and
        # tie rule as finalize_camera_side) -- it just happens up front now.
        # Previously the loop ran with a side seeded from the first 30 frames
        # and finalize_camera_side then overwrote it with this majority, so a
        # clip where the two disagreed reported angles measured off one leg
        # under a skeleton drawn on the other.
        analyzer.camera_side_votes = [
            vote
            for fd in raw_frame_data
            if (vote := analyzer.detect_camera_side(fd["world_landmarks"]))
            is not None
        ]
        analyzer.finalize_camera_side()

    # Step 3a: per-frame analysis (bike and run both run with a locked side).
    for fd in raw_frame_data:
        _kwargs: dict[str, Any] = {}
        if is_bike and fd.get("leg_gate_filled"):
            # These frames' near-leg display points are gate predictions;
            # the analyzer must not measure leg angles off them.
            _kwargs["gated_sides"] = fd["leg_gate_filled"]
        frame_result = analyzer.analyze_frame(
            fd["world_landmarks"], fd["normalized_landmarks"], fd["timestamp_ms"],
            **_kwargs,
        )
        analyzer.add_frame_result(frame_result)

    logger.info("CAMERA_SIDE", side=analyzer.camera_side)

    # Tracking stability: how firmly did the model hold left/right identity?
    # Backlit / silhouette clips make MediaPipe re-assign limbs frame to
    # frame; every signal below sits near 0 on a clean clip. Bike measures
    # none of them (side pre-locked, anti-flip and the leg pass are off),
    # so its dict carries None/0 values the scorer skips.
    side_disagreement_pct = None
    if not is_bike and analyzer.camera_side_votes:
        _votes = [v for v in analyzer.camera_side_votes if v in ("left", "right")]
        if _votes:
            _n_dis = sum(1 for v in _votes if v != analyzer.camera_side)
            side_disagreement_pct = round(_n_dis / len(_votes) * 100, 1)
    # Framing + near/far cues. DIAGNOSTIC ONLY for now: recorded and logged so
    # the cues can be checked against clips whose near side is known before
    # they are allowed to decide anything. Never let a failure here stop an
    # analysis that otherwise succeeded.
    framing: dict[str, Any] = {}
    near_cues: dict[str, Any] = {}
    try:
        _fw = raw_frame_data[0].get("frame_width") or 0
        _fh = raw_frame_data[0].get("frame_height") or 0
        _scale = (
            min(1.0, DETECT_MAX_LONG_EDGE / float(max(_fw, _fh)))
            if max(_fw, _fh) else 1.0
        )
        # A second look saw the runner through a window, so the pixels he got
        # are the window's: the source's, unless the window itself was capped.
        _window = ((sampling_meta or {}).get("second_look") or {}).get("window_px")
        if _window:
            _scale = min(1.0, DETECT_MAX_LONG_EDGE / float(_window))
        framing = compute_framing(raw_frame_data, detect_height_px=_fh * _scale, sport=sport_type)
        if not is_bike:
            near_cues = compute_near_side_cues(raw_frame_data)
        logger.info("CAPTURE_FRAMING", **framing)
        if near_cues:
            logger.info(
                "NEAR_SIDE_CUES", chosen=analyzer.camera_side,
                **{k: v for k, v in near_cues.items() if k != "cue_votes"},
            )
    except Exception as e:  # noqa: BLE001
        logger.warning("TRACKING_DIAGNOSTICS_FAILED", err=str(e))

    tracking_stability = {
        "side_vote_disagreement_pct": side_disagreement_pct,
        "flip_pct": stabilizer_ctx.get("flip_pct"),
        "flips_corrected": stabilizer_ctx.get("flips_corrected"),
        "leg_swap_pct": stabilizer_ctx.get("leg_swap_pct"),
        "leg_swaps_corrected": stabilizer_ctx.get("leg_swaps_corrected"),
        "leg_collapse_pct": stabilizer_ctx.get("leg_collapse_pct"),
        # Run only: how the whole-clip identity resolution went -- crossings
        # found, the share of links decided by hysteresis rather than
        # evidence, and whether each segment's naming had cues behind it.
        # This is the RESULT-quality signal; leg_swap_pct above stays the
        # INPUT-noise signal, and gates should read the one they mean.
        "leg_identity": stabilizer_ctx.get("leg_identity"),
        # Bike only: frames where a leg left its own track and was declined
        # rather than corrected. See landmark_stabilizer._gate_leg_identity_breaks.
        "leg_identity_gate": stabilizer_ctx.get("leg_identity_gate"),
        "framing": framing or None,
        "near_side_cues": near_cues or None,
        # Run only: whether the skeleton stayed on the runner at all, and
        # whether it took a second look to keep it there.
        "runner_path": (sampling_meta or {}).get("runner_path"),
        "second_look": (sampling_meta or {}).get("second_look"),
    }
    logger.info(
        "TRACKING_STABILITY",
        **{k: v for k, v in tracking_stability.items()
           if k not in ("framing", "near_side_cues", "runner_path", "second_look")},
    )
    # Read the NEAR leg only. The far leg is expected to be a mess on a side
    # view -- its median deviation is 3.5x the near leg's -- and it is neither
    # drawn nor measured, so warning on its numbers would be crying wolf about
    # a landmark nothing depends on.
    _gate = tracking_stability.get("leg_identity_gate") or {}
    _near_reseeds = (_gate.get("reseeds") or {}).get(early_camera_side or "", 0)
    if _near_reseeds >= LEG_IDENTITY_RESEED_WARN:
        # Blanked frames are the mechanism working: a few blinks cost a few
        # measurements. A RE-SEED is different -- it means identity was lost
        # for long enough that the track had to accept whatever the model said,
        # so from there the series may be describing the other leg.
        quality_warnings.append(
            "The pose model lost track of which leg is which several times on "
            "this clip, for long enough that we could not recover it. Frames we "
            "could not identify were left unmeasured rather than guessed, so "
            "some knee readings are based on less of the clip than usual. "
            "Filming from a little in front of or behind square-on, with the "
            "whole drivetrain visible, separates the two legs best."
        )
    # Running: did the legs keep their identity through the clip? The gait
    # answers it -- the ankles swap vertical order twice per stride and no
    # oftener, so the excess counts the times the labels traded legs. Two
    # rounds of work cut this a long way and did not end it, and no further
    # fix could be validated (a structural repair would only ever be scored by
    # a structural metric). So when the clip is one of the bad ones, the
    # report says so instead of presenting a skeleton that visibly jumps and
    # per-leg numbers spliced from both legs.
    _stability = (
        (stabilizer_ctx.get("leg_identity") or {}).get("stability") or {}
    )
    if sport_type == "run" and _stability.get("unstable"):
        quality_warnings.append(
            "On this clip the pose model kept swapping which leg is which: "
            "measured against the stride itself, the legs traded places about "
            f"{int(_stability.get('excess_crossings') or 0)} times more than "
            "running allows. The skeleton will visibly jump between legs, and "
            "any single-leg number here is mixed from both, so read the "
            "left/right detail with caution. Filming square-on to the athlete, "
            "with the whole body in frame and the legs well lit, is what "
            "separates them best."
        )

    if assess_tracking_stability(tracking_stability) == "severe":
        # This warning renders as an amber banner in the UI and travels to
        # the free tier too (quality_warnings are never gated) -- the
        # confidence factor alone would only reach paid results.
        #
        # State the SYMPTOM and offer causes. The first version asserted
        # backlight, which read as wrong to an athlete who had filmed a
        # cleanly-lit track -- there the cause was distance, not light.
        quality_warnings.append(
            "Skeleton tracking was unstable on this clip: the pose model "
            "could not reliably tell the left and right legs apart, so "
            "cadence, stride and angle metrics may be unreliable. The usual "
            "causes are the athlete being small in the frame (film closer or "
            "zoom in), the body reading as a dark silhouette (keep the light "
            "behind the camera), or a view almost exactly side-on (a few "
            "degrees of angle helps separate the legs)."
        )
    if framing.get("verdict") == "tiny":
        px = framing.get("subject_height_px")
        quality_warnings.append(
            f"The athlete is small in the frame (about {px} pixels tall in "
            "the image we analyze). At that size the two legs are only a few "
            "pixels apart for much of the stride, which is what makes the "
            "skeleton jump between them. Filling more of the frame -- filming "
            "closer, or zooming in so the athlete spans most of the height -- "
            "does more for accuracy than any other change."
        )

    # Step 3b: advanced biomechanics (must not crash the run).
    biomechanics_data = None
    advanced_failed = False
    try:
        biomechanics_data = run_advanced_biomechanics(analyzer, sport_type)
    except Exception as e:  # noqa: BLE001
        advanced_failed = True
        logger.warning("ADVANCED_BIOMECHANICS_FAILED", err=str(e))

    # Step 3c: summaries.
    summary = analyzer.compute_summary()
    # Which detector measured these frames, on the summary itself because the
    # scorer, the fit plan and the bands read it before `sampling` is attached.
    summary["pose_detector"] = sampling_meta.get("pose_detector")
    issues = analyzer.detect_issues()
    angle_stats = analyzer.compute_angle_statistics()
    if sport_type == "run":
        _timing_warning = _check_run_timing(summary, issues)
        if _timing_warning:
            quality_warnings.append(_timing_warning)
    if advanced_failed:
        # Degrading loudly, like overlay_failed does: without this flag the
        # angles stay unfiltered, the biomechanics block is simply absent,
        # and neither confidence nor coverage reflected it -- only a log
        # line knew. The warning also rides analysis_warnings into the
        # confidence scorer.
        summary["advanced_biomechanics_failed"] = True
        summary.setdefault("analysis_warnings", []).append(
            "Advanced biomechanics failed on this clip; angle series are "
            "unfiltered and phase/waveform components are absent."
        )
    if biomechanics_data:
        summary["biomechanics"] = biomechanics_data
        # How fast the near knee opens and closes. Already computed inside the
        # phase portrait and used only for a hull area until now; lifted here
        # so it reaches the report as a metric. Ungraded on purpose -- see
        # phase_portrait.summary_peak_velocities for why a band would be a
        # verdict on the athlete's pace rather than their technique.
        try:
            from app.services.video_analysis.biomechanics.phase_portrait import (
                summary_peak_velocities,
            )

            summary.update(summary_peak_velocities(
                biomechanics_data.get("phase_portraits"),
                sport_type, analyzer.camera_side,
            ))
        except Exception as e:  # noqa: BLE001 -- a metric must not break the run
            logger.warning("PEAK_VELOCITY_LIFT_FAILED", err=str(e))

    # Helmet above the top of the back -- the photo report's reading, so a
    # photo and a clip of one rider agree about the head (video_helmet.py).
    # Replaces the old "head position" score in the clip's rubric; measured
    # before scoring because the scorer grades it.
    if is_bike:
        try:
            from app.services.video_analysis.video_helmet import measure_clip_helmet

            from app.services.video_analysis.biomechanics.cycling_positions import (
                AERO_POSITIONS,
            )

            clip_helmet = measure_clip_helmet(video_path, raw_frame_data, analyzer.camera_side)
            if clip_helmet and cycling_position in AERO_POSITIONS:
                summary["helmet_above_back"] = clip_helmet["value"]
                summary["helmet_check"] = clip_helmet["check"]
                summary["helmet_samples"] = clip_helmet["values"]
            elif clip_helmet:
                # Off aero bars the helmet is out of the report (2026-11-13; the
                # photo's reasons, photo_analyzer.analyze_from_pose): no road
                # target, a Kona aero-helmet field to compare with, and "head
                # down" is no advice on the road. Kept where no surface reads it.
                summary["helmet_research"] = {
                    "value": clip_helmet["value"], "check": clip_helmet["check"],
                }
        except Exception as e:  # noqa: BLE001 -- a metric must not break the run
            logger.warning("CLIP_HELMET_FAILED", err=str(e))
        # The aero read-out's head lever, from the helmet just measured.
        from app.services.video_analysis.biomechanics.aero_estimator import with_helmet_lever
        if summary.get("aero_estimate"):
            summary["aero_estimate"] = with_helmet_lever(
                summary["aero_estimate"], summary.get("helmet_above_back"),
                summary.get("helmet_check"), cycling_position,
            )

    # Numbers no body can produce leave the report before anything grades,
    # lists or draws them (plausibility.py) -- the quality gate below then
    # sees a dropped knee as missing, which is what it is.
    from app.services.video_analysis.biomechanics.plausibility import (
        drop_implausible,
        implausible_warning,
        looks_aero_on_road,
        position_mismatch,
    )
    implausible = drop_implausible(
        sport_type, cycling_position if is_bike else None, summary, angle_stats,
        analyzer.angle_history, analyzer.camera_side,
        framing_verdict=framing.get("verdict"),
    )
    if implausible:
        summary["implausible"] = implausible
        quality_warnings.append(implausible_warning(implausible))
        logger.info("IMPLAUSIBLE_DROPPED", fields=[d["field"] for d in implausible])
    mismatch = position_mismatch(cycling_position, summary) if is_bike else None
    if mismatch:
        quality_warnings.append(mismatch)
    aero_on_road = looks_aero_on_road(cycling_position, summary) if is_bike else None
    if aero_on_road:
        quality_warnings.append(aero_on_road)

    # Step 4: partial-analysis quality gate.
    max_valid_frames = max(
        (
            s.get("valid_frames", 0)
            for s in angle_stats.values()
            if isinstance(s, dict) and isinstance(s.get("valid_frames"), int)
        ),
        default=0,
    )
    if sport_type == "run":
        gate_unknown_pct = _compute_unknown_gait_phase_pct_run(analyzer)
        lower_body_ratio = landmark_quality.get("lower_body_detection_ratio")
        bdc_present = tdc_present = None
    else:  # bike side-view
        gate_unknown_pct = None
        lower_body_ratio = landmark_quality.get("lower_body_detection_ratio")
        bdc_present = summary.get("knee_at_bdc") is not None
        tdc_present = summary.get("knee_at_tdc") is not None

    quality_gate_result = evaluate_quality_gate(
        unknown_phase_pct=gate_unknown_pct,
        angle_statistics=angle_stats,
        valid_frames=max_valid_frames,
        frames_processed=len(raw_frame_data),
        camera_angle=camera_angle,
        upper_body_detection_ratio=None,
        sport=sport_type,
        camera_view=camera_view,
        lower_body_detection_ratio=lower_body_ratio,
        cycling_position=cycling_position if is_bike else None,
        bdc_present=bdc_present,
        tdc_present=tdc_present,
        # Legs found, but attached to the wrong one. No nan_pct can see this,
        # which is why the gate had no way to fire on it -- see criterion 7.
        leg_identity_unstable=(
            bool(_stability.get("unstable")) if sport_type == "run" else None
        ),
        # The skeleton left the runner and even a second look did not keep it
        # on him: what follows was partly measured on something else.
        runner_lost=(
            bool(((sampling_meta or {}).get("runner_path") or {}).get("lost"))
            if sport_type == "run" else None
        ),
    )

    # Whether this clip gets a number at all.
    #
    # The gate already decides "the capture limited this measurement"; this is
    # the consequence of saying so. A partial analysis used to carry a full
    # score with a banner over it, which put a caveat and a number in the same
    # card and let the reader pick. They pick the number.
    #
    # Everything else survives: the angles, the findings, the plan, the
    # capture report that says how to refilm. What is withheld is the single
    # figure that summarises them, because that is the one this clip has not
    # earned.
    # Was the camera square-on to the movement? Computed here, before the
    # score, because a run filmed well off side-on is not graded (below).
    from app.services.video_analysis.biomechanics.camera_view import (
        detect_camera_view,
        run_camera_oblique,
    )

    try:
        # The tracker's landmarks carry no depth, so its clips were judged on
        # MediaPipe's while they were read (_read_bike_clip).
        camera_view_result = sampling_meta.get("camera_view") or detect_camera_view(raw_frame_data)
    except Exception as e:  # noqa: BLE001 -- a diagnostic, never fatal
        logger.warning("CAMERA_VIEW_FAILED", err=str(e))
        camera_view_result = None

    score_withheld: dict[str, Any] | None = None
    if quality_gate_result.get("triggered"):
        score_withheld = {
            "reason": "quality_gate",
            "detail": (
                (quality_gate_result.get("reasons") or [None])[0]
                or "The capture quality limited this measurement."
            ),
        }
    elif mismatch:
        # Measured right, graded against the wrong position: no number.
        score_withheld = {"reason": "position_mismatch", "detail": mismatch}
    elif sport_type == "run" and run_camera_oblique(camera_view_result):
        # Filmed well off side-on (camera_view.RUN_OBLIQUE_YAW_DEG): every
        # joint angle is a projection of a movement partly toward the lens.
        # Until 2026-11-07 the quality gate caught these only because MediaPipe
        # swapped the legs on them; RTMPose does not, and a 40 deg treadmill
        # clip scored 92/A. No correction (flapp-no-oblique-correction): no score.
        score_withheld = {
            "reason": "camera_oblique",
            "detail": (
                "The camera was well off side-on: we could see you turned toward "
                "it, so the knee, hip and foot angles are a mix of side and front "
                "views and would come out wrong. Point the phone straight across "
                "the treadmill or track, square to your side."
            ),
            "yaw_deg": (camera_view_result or {}).get("yaw_deg"),
        }
    elif sport_type == "bike":
        # The knee at the bottom of the stroke is a quarter of the score, and
        # averaging without it can only flatter the clip that lost it
        # (legs_unread.py). The torso and arms keep their angles and cards.
        from app.services.video_analysis.biomechanics.legs_unread import (
            REASON as LEGS_UNREAD,
        )
        from app.services.video_analysis.biomechanics.legs_unread import (
            upper_issues,
            withheld_for,
        )

        score_withheld = withheld_for(summary)
        if score_withheld:
            issues = upper_issues(issues)
            logger.info("SCORE_WITHHELD", reason=LEGS_UNREAD)

    # Step 4b: the knee at BDC at this athlete's usual foot angle (Artur
    # 2026-12-10, knee_foot.apply_foot_reference). Here, after the quality
    # checks have read what the camera saw and before the score, the fit plan
    # and the saddle millimetres, so all of them read one number. Not on a
    # withheld clip: its points are the ones in doubt.
    if sport_type == "bike" and foot_reference and not score_withheld:
        from app.services.video_analysis.biomechanics.knee_foot import apply_foot_reference

        applied = apply_foot_reference(summary, foot_reference)
        if applied:
            issues = [i for i in issues if i.get("type") not in ("saddle_too_low", "saddle_too_high")]
            issues.extend(analyzer.saddle_issues(summary["knee_at_bdc"]))
            logger.info("FOOT_REFERENCE_APPLIED", **applied)

    # Step 5: score.
    #
    # It is always COMPUTED -- the fit plan and the drill builder rank their
    # advice against it, and they still have work to do on a bad clip. Whether
    # it is SHOWN is a different question, answered by ``score_withheld``.
    scoring = score_analysis(
        sport_type, summary, angle_stats,
        # Passed rather than left for the scorer to find: `summary` does not
        # carry tracking_stability yet at this point (it is filled in below,
        # with the rest of the enrichment), so a lookup there finds nothing.
        leg_identity_unstable=(
            bool(_stability.get("unstable")) if sport_type == "run" else None
        ),
        cycling_position=cycling_position,
        landmark_quality=landmark_quality,
    )

    # Enrich the summary the same way the pipeline persists it.
    summary["camera_side"] = analyzer.camera_side
    # Which leg faces the camera decides where two metrics are measured from.
    # Overstride and foot strike are sampled off the NEAR-side ankle at the
    # moment it lands; get the side wrong and both are read from a leg in
    # mid-swing, which does not produce a missing number, it produces a
    # confident wrong one. Measured on a treadmill clip whose near side the
    # cues could not agree on: overstride read 0.39-0.62 leg-lengths, well into
    # "overstriding" territory, from a runner whose foot lands under them.
    #
    # The cues already vote on this and already record when they conflict. That
    # verdict has been diagnostic-only, deliberately, until it had been checked
    # against clips whose near side is known -- and it still does not get to
    # DECIDE the side here. It only gets to say "then do not publish the two
    # numbers that hang on it", which is the same plausibility gating every
    # other metric in this file already has.
    # Withheld when the cues actively point at the OTHER leg, not merely when
    # they cannot agree. Balanced cues are no evidence of a problem, and
    # treating them as one silenced a clip whose side was right: IMG_3979,
    # confirmed near side RIGHT, where three of four cues said right and a
    # ballot-counting tie called it conflicted anyway.
    _suggested = (near_cues or {}).get("suggested_near_side")
    if not is_bike and _suggested and _suggested != analyzer.camera_side:
        withheld = [k for k in (
            "overstride_ratio", "overstride_ratio_estimated",
            "overstride_ratio_contacts", "foot_strike",
            "foot_strike_angle_deg", "foot_strike_estimated",
            "foot_strike_contacts",
        ) if summary.pop(k, None) is not None]
        if withheld:
            quality_warnings.append(
                "The depth, size and visibility cues point at the opposite leg "
                "from the one this analysis measured. Overstride and "
                "foot-strike pattern are read from the near-side foot as it "
                "lands, so they are withheld rather than reported from a leg "
                "that may be the far one. Filming a few degrees off square, "
                "rather than exactly side-on, separates the two legs."
            )
            logger.info(
                "NEAR_SIDE_DISAGREEMENT", chosen=analyzer.camera_side,
                cues_suggest=_suggested,
                score=(near_cues or {}).get("near_side_score"),
                withheld=withheld,
            )

    summary["landmark_quality"] = landmark_quality
    summary["quality_warnings"] = quality_warnings
    summary["tracking_stability"] = tracking_stability
    summary["quality_gate"] = quality_gate_result
    summary["sampling"] = sampling_meta
    if sampling_meta.get("trimmed"):
        from app.services.video_analysis.clip_window import trimmed_note

        summary["clip_trimmed"] = trimmed_note(sampling_meta["trimmed"])
    # A long clip is analyzed end to end, but at a coarser stride -- so the
    # frame-counted metrics (cadence, ground contact, flight time) lose
    # resolution. Report that instead of presenting them as full-rate measures.
    if sampling_meta.get("downsampled"):
        summary["sampling_degraded"] = (
            f"This clip is {sampling_meta.get('duration_s')}s, so we analyzed "
            f"every {_ordinal(sampling_meta['sample_rate'])} frame "
            f"(~{sampling_meta.get('effective_fps')} fps effective). Cadence, "
            f"ground contact and flight time are measured in frames, so they "
            f"are coarser than usual."
        )
    if sampling_meta.get("half_rate_fallback"):
        # Not the clip's length this time: the full rate lost the legs.
        summary["sampling_degraded"] = (
            f"At {sampling_meta['half_rate_fallback']['from_fps']:.0f} fps the pose "
            f"model kept losing track of which leg is which on this clip; using "
            f"every second frame (~{sampling_meta.get('effective_fps')} fps) it "
            f"held them, so this report is built from that. Ground contact and "
            f"flight time are measured in frames, so they are coarser than usual."
        )

    # An ordered account of what the RECORDING cost the measurement, with the
    # numbers and the fix. Everything it reads is already computed above; what
    # it adds is priority and an action, which two sentences of prose fired at
    # the extreme of each scale could not carry. Built last so it can see the
    # summary's own verdicts (slow motion, decimation).
    # Did the person holding the phone move? Running only: the harm being
    # measured is contamination of vertical oscillation, which is a running
    # metric, and a rider on a trainer does not have one. Measured and
    # reported, never compensated for -- no clip yet seen actually has a
    # moving camera, so a compensator would be fixing an undemonstrated
    # problem. See camera_motion.py.
    camera_motion = None
    if sport_type == "run":
        try:
            from app.services.video_analysis.camera_motion import (
                estimate_camera_motion,
            )

            hip_y = getattr(analyzer, "norm_hip_y_history", None) or []
            hip_amp = None
            if len(hip_y) >= 10:
                _arr = np.array(hip_y, dtype=float)
                _arr = _arr[np.isfinite(_arr)]
                if _arr.size >= 10:
                    hip_amp = float(
                        np.percentile(_arr, 95) - np.percentile(_arr, 5)
                    )
            camera_motion = estimate_camera_motion(
                video_path, raw_frame_data, hip_amplitude_norm=hip_amp,
            )
            if camera_motion:
                summary["camera_motion"] = camera_motion
        except Exception as e:  # noqa: BLE001 -- a diagnostic, never fatal
            logger.warning("CAMERA_MOTION_FAILED", err=str(e))

    try:
        from app.services.video_analysis.capture_report import build_capture_report

        # Was the camera actually square-on to the movement? Measured before
        # the score (camera_view_result above); reported here.
        summary["camera_view"] = camera_view_result

        summary["capture_report"] = build_capture_report(
            sport_type=sport_type,
            camera_view=summary.get("camera_view"),
            duration_s=video_info.get("duration"),
            frame_width=raw_frame_data[0].get("frame_width"),
            frame_height=raw_frame_data[0].get("frame_height"),
            framing=framing or None,
            tracking_stability=tracking_stability,
            time_base_uncertain=summary.get("time_base_uncertain"),
            # Decimated for the frame budget -> "trim the clip". A half-rate
            # fallback is not about length, and that advice would be wrong.
            sampling_degraded=(
                None if sampling_meta.get("half_rate_fallback")
                else summary.get("sampling_degraded")
            ),
            camera_motion=camera_motion,
            # Frames with a pose in them over frames looked at. A clip can run
            # ten seconds with the athlete findable in four of them, and every
            # stride metric is built from the four. The denominator is derived
            # rather than read: sampling_meta records the STRIDE, not how many
            # frames it ended up handing to the detector.
            tracked_ratio=_tracked_ratio(
                len(raw_frame_data), video_info, sampling_meta,
            ),
            # Slow motion stretches the picture, not the stride: at 8x, twelve
            # seconds of playback holds a second and a half of running.
            slow_motion_factor=summary.get("slow_motion_factor"),
            # Bike: which side of the bike the camera was on, and whether a
            # pedal circle survived it -- the drive side rarely yields one.
            camera_side=analyzer.camera_side if is_bike else None,
            pedal_circle=bilateral_geometry,
        )
        logger.info(
            "CAPTURE_REPORT",
            verdict=summary["capture_report"]["verdict"],
            problems=summary["capture_report"]["problem_count"],
        )
    except Exception as e:  # noqa: BLE001 -- a caveat must never break the run
        logger.warning("CAPTURE_REPORT_FAILED", err=str(e))

    # Soft confidence tier (high/medium/low) -- informational, hides nothing.
    # Butterworth meta exists for bike + run side-view (swim above-water keeps
    # One Euro -> None, which the scorer handles). phase_diagnostics is
    # swim-only -> omitted here,
    # so Factor 5 stays dormant for run/bike. Warnings from the analyzer and the
    # quality gate are merged for scoring only (each keeps its own UI panel).
    try:
        merged_warnings = list(summary.get("analysis_warnings") or []) + list(quality_warnings)
        summary["analysis_confidence"] = compute_analysis_confidence(
            angle_statistics=angle_stats,
            frames_processed=len(raw_frame_data),
            butterworth_meta=stabilizer_ctx.get("butterworth_meta"),
            analysis_warnings=merged_warnings,
            landmark_quality=landmark_quality,
            tracking_stability=tracking_stability,
            near_side=analyzer.camera_side if is_bike else None,
        )
    except Exception as e:  # noqa: BLE001 -- confidence must never break the run
        logger.warning("ANALYSIS_CONFIDENCE_FAILED", err=str(e))

    _report(progress, "visuals", None)
    # Step 6: annotated visuals. Always render a compact keyframe (a single
    # annotated frame for the history record); render the full overlay video
    # only when requested. Wrapped so a rendering failure never kills the result.
    overlay_video_path = None
    overlay_render: threading.Thread | None = None
    overlay_out: dict[str, Any] = {}
    keyframe_base64 = None
    keyframe_free_base64 = None
    timeline = None
    # The badge on every picture. A withheld score is None, and it prints "not
    # scored".
    badge_score, badge_grade = (None, "") if score_withheld else (
        scoring["overall_score"] if scoring.get("overall_score") is not None else 0,
        scoring.get("letter_grade") or "--",
    )
    if picture_level:
        from app.services.video_analysis.biomechanics.axle_level import level_for_drawing

        level_for_drawing(analyzer, angle_stats, summary,
                          float(picture_level.get("front_up_deg") or 0.0))
        badge_score = picture_level.get("technique_score")
        badge_grade = picture_level.get("letter_grade") or ""
    try:
        from app.services.video_analysis.video_visualizer import VideoVisualizer
        _base = Path(overlay_path) if overlay_path else Path(video_path)
        visualizer = VideoVisualizer(
            video_path=video_path,
            fps=fps,
            frame_data_list=raw_frame_data,
            analyzer=analyzer,
            sport_type=sport_type,
            cycling_position=cycling_position,
            output_dir=str(_base.resolve().parent),
            analysis_id=(_base.stem if overlay_path else "keyframe"),
            # Same rule as the two kinogram call sites below: a withheld
            # score is None, and the badge prints "not scored". This one was
            # missed, and the keyframes of the swapped-slot pair read
            # "100/100 · A" over a result whose score was withheld.
            technique_score=badge_score,
            letter_grade=badge_grade,
            angle_stats=angle_stats,
            summary=summary,
            # Always drawn WITH its numbers. Rendering the teaser's copy as the
            # only copy is what made a paid unlock hand back the same picture:
            # the angles had been burned out of the one frame we stored, and
            # the clip they could have been redrawn from is gone in 6 hours.
            hide_angle_values=False,
        )
        # The per-frame record the player reads (see ``timeline``). Built off
        # the visualizer's own callout list and phase sequence, so what the
        # page can scrub to is exactly what the overlay drew. Its own guard:
        # a still that failed to render must not cost the curve, and vice
        # versa.
        try:
            from app.services.video_analysis.timeline import build_timeline

            timeline = build_timeline(
                analyzer=analyzer,
                frame_data=raw_frame_data,
                sport_type=sport_type,
                video_info=video_info,
                label_configs=visualizer.label_configs,
                material_keys=visualizer._material_keys,
                phase_sequence=visualizer._phase_sequence,
                cycle_numbers=visualizer._cycle_numbers,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("TIMELINE_FAILED", err=str(e))
        keyframe_base64 = visualizer.render_keyframe()
        if getattr(visualizer, "keyframe_crop", None):
            summary["keyframe_crop"] = visualizer.keyframe_crop
        if keyframe_base64 is not None and sport_type == "bike":
            from app.services.video_analysis.biomechanics.keyframe_joints import keyframe_joints
            kj = keyframe_joints(getattr(visualizer, "keyframe_landmarks", None), summary.get("near_side"))
            if kj:
                summary["keyframe_joints"] = kj
        if keyframe_base64 is None:
            # Loud like overlay_failed: a null image with no flag reads as
            # "there was never supposed to be one".
            summary["keyframe_failed"] = True
        if hide_angle_values:
            # The copy a free reader is served: same frame, numbers withheld,
            # watermarked. A second draw on a frame already decoded and already
            # in memory -- far cheaper than being unable to sell the report
            # afterwards. The gate swaps this one in; see result_gating.
            visualizer.hide_angle_values = True
            visualizer.teaser_watermark = True
            keyframe_free_base64 = visualizer.render_keyframe()
            visualizer.hide_angle_values = False
            visualizer.teaser_watermark = False
        if overlay_path:
            # Rendered on its own thread while the kinogram, the action plan
            # and the coach (a network call of several seconds) run here, and
            # joined before the result is assembled. It was the longest step
            # after pose detection and everything after it waited for it; the
            # render is mostly cv2/PIL/numpy and an ffmpeg process, which leave
            # the GIL. Nothing below touches the visualizer, and it reads
            # ``summary`` only through .get().
            def _render_overlay() -> None:
                path = None
                try:
                    path = visualizer.generate()
                except Exception as e:  # noqa: BLE001 -- same rule as VISUALS_FAILED
                    logger.warning("OVERLAY_FAILED", err=str(e))
                overlay_out["path"] = path
                if overlay_done is not None:
                    logger.info("OVERLAY_DONE", path=path)
                    overlay_done(path)

            overlay_render = threading.Thread(
                target=_render_overlay, name="overlay-render", daemon=True,
            )
            overlay_render.start()
    except Exception as e:  # noqa: BLE001
        logger.warning("VISUALS_FAILED", err=str(e))

    # Step 6b: the kinogram -- the five ALTIS stride positions in one image.
    # Running only (the positions are defined off the gait cycle) and wrapped
    # like every other visual: an artifact worth having, never worth failing an
    # analysis for.
    kinogram_base64 = None
    kinogram_meta = None
    if kinogram and sport_type == "run":
        try:
            from app.services.video_analysis.kinogram import build_run_kinogram

            kinogram_base64, kinogram_meta = build_run_kinogram(
                video_path, analyzer, raw_frame_data,
                # The kinogram inherits the report's own verdict on this clip:
                # when the stride could not be timed or the legs could not be
                # told apart, there is nothing to draw five honest positions
                # from. See kinogram.stride_trust_block.
                summary=summary,
                tracking_stability=tracking_stability,
                technique_score=badge_score,
                letter_grade=badge_grade,
                # Always drawn with its numbers: the gate withholds the
                # kinogram from free readers entirely (it is not in
                # _SAFE_KEYS), so a number-free copy would be a picture
                # nobody is ever shown -- and the only copy a buyer could
                # later be given.
                hide_values=False,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("KINOGRAM_FAILED", err=str(e))
    elif kinogram and is_bike:
        # The bike's kinogram: one pedal revolution, six positions at +/-45
        # degrees around TDC and BDC -- timed off the crank period the
        # stabilizer already measured, never off a per-frame crank angle
        # (measured too noisy to use). Same contract as run: a bonus
        # artifact, never worth failing an analysis for.
        try:
            from app.services.video_analysis.kinogram import build_bike_kinogram

            _gate_ctx = stabilizer_ctx.get("leg_identity_gate") or {}
            _near = analyzer.camera_side or ""
            kinogram_base64, kinogram_meta = build_bike_kinogram(
                video_path, raw_frame_data,
                camera_side=_near,
                cycle_frames=_gate_ctx.get("cycle_frames"),
                knee_series=analyzer.angle_history.get(f"{_near}_knee"),
                hip_series=analyzer.angle_history.get(f"{_near}_hip"),
                ankle_series=analyzer.angle_history.get(f"{_near}_ankle"),
                technique_score=badge_score,
                letter_grade=badge_grade,
                # Always drawn with its numbers: the gate withholds the
                # kinogram from free readers entirely (it is not in
                # _SAFE_KEYS), so a number-free copy would be a picture
                # nobody is ever shown -- and the only copy a buyer could
                # later be given.
                hide_values=False,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("KINOGRAM_FAILED", err=str(e), sport="bike")

    # Step 6c: the rider's action plan. A runner's is drills to practise; a
    # rider's is adjustments to make to the bike -- component, current value,
    # target, how far to move it, what it costs. Same intent ("what do I do
    # now"), different shape, so it gets its own key and no renderer has to
    # guess which one it received.
    #
    # Built BEFORE the coaching call on purpose: the prose is handed these
    # adjustments so the two halves of the report cannot disagree about which
    # way the saddle should go.
    fit_plan = None
    mobility_fit = None
    if is_bike:
        # The saddle change in millimetres, from the crank circle the clip
        # already measured (see saddle_estimate). Into the summary BEFORE the
        # plan is built, so the plan's amount and the coach's prose carry the
        # same number. Its own guard: an estimate must never cost the plan.
        try:
            from app.services.video_analysis.biomechanics.cycling_positions import (
                get_cycling_reference,
            )
            from app.services.video_analysis.biomechanics.saddle_estimate import (
                estimate_saddle_change,
            )

            _bdc_diag = (summary.get("diagnostics") or {}).get("bdc_tdc") or {}
            # No millimetres off an unsteady knee (knee_bdc_steadiness).
            _est = None if (_bdc_diag.get("steadiness") or {}).get("unsteady") else estimate_saddle_change(
                bilateral_geometry, summary.get("knee_at_bdc"),
                get_cycling_reference(cycling_position)["knee_at_bdc"],
                crank_length_mm,
                # The robust spread when there is one: a plain SD let one
                # misread stroke in ten widen the +- to 35 mm (IMG_5569).
                bdc_variability_deg=(_bdc_diag.get("steadiness") or {}).get("spread_deg",
                                                                            _bdc_diag.get("bdc_variability_deg")),
                camera_side=analyzer.camera_side,
                pose_detector=summary.get("pose_detector"),
            )
            if _est:
                summary["saddle_estimate"] = _est
                logger.info("SADDLE_ESTIMATE", **{k: v for k, v in _est.items() if k != "basis"})
        except Exception as e:  # noqa: BLE001
            logger.warning("SADDLE_ESTIMATE_FAILED", err=str(e))
        try:
            from app.services.video_analysis.biomechanics.action_plan_builder import (
                action_plan_to_json,
                build_action_plan,
            )
            from app.services.video_analysis.biomechanics.mobility import (
                assess_position,
            )
            mobility_fit = assess_position(
                mobility_profile, cycling_position or "road_hoods",
            )
            _withhold_aero_next_zone(summary, mobility_fit)
            fit_plan = action_plan_to_json(build_action_plan(
                position=cycling_position or "road_hoods",
                angle_statistics=angle_stats,
                sport_specific_metrics=summary,
                technique_score=scoring.get("overall_score") or 0,
                letter_grade=scoring.get("letter_grade") or "--",
                detected_issues=issues,
                mobility_fit=mobility_fit,
                crank_length_mm=crank_length_mm,
            ))
        except Exception as e:  # noqa: BLE001
            logger.warning("FIT_PLAN_FAILED", err=str(e))
        _hold_torso_for_saddle(summary, fit_plan, cycling_position)
        # No score, no fit plan. The plan is advice read off the same
        # measurements the gate just refused to score: Artur's uncut 52 s clip
        # (IMG_7140, 2026-12-10: sitting up, getting off, a hand over the lens)
        # was "Not scored" above a card telling him to lower the pad stack for
        # a trunk of 41 deg. A wrong change is worse than none; the withheld
        # banner says what to film instead. A clip that only lost its legs
        # keeps the cards for the torso and arms (legs_unread.plan_for).
        from app.services.video_analysis.biomechanics.legs_unread import (
            hold_torso_for,
            plan_for,
        )

        fit_plan = plan_for(score_withheld, fit_plan)
        hold_torso_for(score_withheld, summary, cycling_position)

    # Step 7 (Milestone 5): LLM coaching recommendations. Skips gracefully when
    # no API key is configured or the call fails -- never blocks the result.
    # Where to go from this clip, whatever the score (concern_hints). Built
    # before the coach writes, so the coach can name the first step.
    from app.services.video_analysis import concern_hints
    from app.services.video_analysis.biomechanics.kona_field import pro_gaps
    # A 90+ clip: the next number that can still move (whats_left.py).
    from app.services.video_analysis import whats_left
    whats_left_block = whats_left.build(
        sport_type, cycling_position if is_bike else None, summary, scoring, score_withheld,
    )

    # Structured training plan (running only, deterministic -- no LLM): every
    # change, in the order of importance (run_changes), each with a drill. Built
    # before the coach writes so the prose follows the same order rather than
    # picking its own, and limited to the readings a withheld score still
    # trusts. Wrapped so a builder error never kills the result.
    training_plan = None
    if sport_type == "run":
        try:
            from app.services.video_analysis.biomechanics.run_changes import trusted_for
            from app.services.video_analysis.biomechanics.running_action_plan_builder import (
                build_running_action_plan,
                running_action_plan_to_json,
            )
            plan = build_running_action_plan({
                "score": scoring.get("overall_score") or 0,
                "summary": summary,
            }, trusted=trusted_for(score_withheld))
            training_plan = running_action_plan_to_json(plan)
        except Exception as e:  # noqa: BLE001
            logger.warning("TRAINING_PLAN_FAILED", err=str(e))
    # After the plan: a run's last step reads the ranked changes, so a 100
    # whose landing is still off (overstride is shown, not graded) is not told
    # "Nothing to change in this stride" under the change that says otherwise.
    next_steps = concern_hints.video_next_steps(
        sport_type, cycling_position if is_bike else None, summary,
        pro_gaps(cycling_position, summary) if is_bike else [],
        fit_plan=fit_plan, component_scores=scoring.get("component_scores"),
        run_changes=(training_plan or {}).get("changes"),
        withheld=bool(score_withheld),
        withheld_reason=(score_withheld or {}).get("reason"),
        borderline=((scoring.get("coverage") or {}).get("borderline") or {}).get("because"),
    )

    ai_recommendations = None
    # A bike clip with no score gets no coaching, like a withheld photo: the
    # plan above is already dropped, and the prose went on telling that rider to
    # move the pads and take out spacers (IMG_7140 again, 2026-12-15). A run
    # keeps its coach: its plan holds only the readings the gate still trusts.
    if recommendations and not (is_bike and score_withheld):
        _report(progress, "coach", None)
        from app.services.video_analysis.llm_recommendations import (
            generate_recommendations,
        )
        ai_recommendations = generate_recommendations(
            sport_type=sport_type,
            # The coach never sees a withheld score. Handed the computed one,
            # it opened a "Not scored" report with "Technique 97/100" (run_test,
            # 2026-10-22): the prompt's WITHHELD branch only fires on None.
            technique_score=None if score_withheld else scoring.get("overall_score"),
            letter_grade=None if score_withheld else scoring.get("letter_grade"),
            detected_issues=issues,
            angle_statistics=angle_stats,
            sport_specific_metrics=summary,
            cycling_position=cycling_position if is_bike else None,
            fit_plan=fit_plan,
            focus=focus,
            next_steps=next_steps,
            run_plan=training_plan,
        )

    overlay_pending = False
    if overlay_render is not None and overlay_done is not None:
        # The caller hears about the file from the render thread itself; the
        # path is the one the visualizer writes to, promised not yet true.
        overlay_pending = True
        overlay_video_path = str(Path(overlay_path).resolve().with_suffix(".mp4"))
    elif overlay_render is not None:
        overlay_render.join()
        overlay_video_path = overlay_out.get("path")
        logger.info("OVERLAY_DONE", path=overlay_video_path)
    elif overlay_path and overlay_done is not None:
        # Asked for, never started (the visuals failed before the render):
        # the caller is still waiting to be told, so tell it.
        overlay_done(None)

    from app.services.video_analysis.biomechanics.legs_unread import graded_bands

    return {
        "status": "completed",
        "sport_type": sport_type,
        "cycling_position": cycling_position if is_bike else None,
        "camera_side": analyzer.camera_side,
        # Present only when a stated side disagreed with the footage; the
        # two-sided job reads `confident` to swap or refuse (see main.py).
        "camera_side_conflict": early_lock_meta.get("conflict"),
        "frames_analyzed": len(raw_frame_data),
        # Withheld, not zeroed and not hidden by the client: when the gate
        # fired we are saying the clip could not be measured properly, and a
        # number is the one thing a reader takes from a page regardless of
        # what is written around it. IMG_4262 is why -- 46.8% of frames with
        # the legs confused, and after the honest exclusions the four
        # measures left all happened to be good, so it read 100/100. Every
        # caveat in the report was true and none of them was going to win an
        # argument with a 100.
        "technique_score": None if score_withheld else scoring.get("overall_score"),
        "letter_grade": None if score_withheld else scoring.get("letter_grade"),
        "score_withheld": score_withheld,
        "score_breakdown": scoring.get("component_scores"),
        # What the score was computed from. The weighted average renormalises
        # over whatever was measurable, so without this a number from five
        # measures is indistinguishable from one built on nine.
        "score_coverage": scoring.get("coverage"),
        "quality_gate_triggered": bool(quality_gate_result.get("triggered")),
        "overlay_video_path": overlay_video_path,
        # True while the video is still rendering (see ``overlay_done``).
        "overlay_pending": overlay_pending,
        # The frame-by-frame record behind the overlay -- the skeleton, the
        # angle curves, the phases and the events -- for the player to scrub,
        # step and graph. Paid by construction: absent from the free
        # allowlist. See ``timeline``.
        "timeline": timeline,
        "keyframe_base64": keyframe_base64,
        # The number-free copy for readers who have not paid. Present only when
        # one was asked for; the gate serves it *as* ``keyframe_base64`` and
        # never lets this key itself out. See result_gating._trim.
        "keyframe_free_base64": keyframe_free_base64,
        "kinogram_base64": kinogram_base64,
        "kinogram": kinogram_meta,
        "ai_recommendations": ai_recommendations,
        # Echoed back so the report can show the question above its answer --
        # a reply to something you cannot see yourself having asked is hard to
        # judge.
        "focus": focus,
        "training_plan": training_plan,
        "fit_plan": fit_plan,
        # Whether the position they rode is one their off-bike range supports.
        # None when they have not done the screens -- no data is not a verdict.
        "mobility_fit": mobility_fit,
        "angle_statistics": angle_stats,
        "detected_issues": issues,
        "sport_specific_metrics": summary,
        # Geometry for merging this clip with one of the other side. Cheap to
        # carry, and it has to be produced HERE: it needs the stabilized frames
        # and the crank circle, neither of which survives into the result.
        # None on run clips and on bike clips too broken to reduce.
        "bilateral_geometry": bilateral_geometry,
        # The bands the report grades against, and who decided them. Served
        # rather than duplicated in the client: a target the athlete cannot
        # trace is a target they have to take on faith, and the client's own
        # copy of these ranges is exactly the arrangement that lets two halves
        # of the product disagree about what "good" is.
        # Legs that were not read have no band to be read against.
        "reference_bands": graded_bands(score_withheld, reference_bands(
            sport_type, cycling_position if is_bike else None,
            camera_side=analyzer.camera_side if is_bike else None,
            pose_detector=summary.get("pose_detector") if is_bike else None,
        )),
        # Where the Kona pros sat (kona_field.py): shown beside the bands on
        # aero positions, graded against nowhere. None off the aero bars.
        "pro_field": pro_field(cycling_position) if is_bike else None,
        # Where to go from here, whatever the score (concern_hints.video_next_steps).
        "next_steps": next_steps,
        # On a 90+ clip, what is left to gain: a measure not graded, a reading
        # at the edge of its band, aero minutes (whats_left.py). Free readers
        # get it without the numbers (result_gating._trim).
        "whats_left": whats_left_block,
        # The athlete's own adjustments to the joint points these numbers were
        # read from, when there are any. Carried on the result so no reader
        # can take an adjusted measurement for an automatic one.
        "corrections": list(corrections) if corrections else None,
    }
