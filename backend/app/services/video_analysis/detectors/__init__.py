"""Pose-detector subsystem.

Public API:
    PoseDetector              -- abstract base class
    DetectorConfig            -- sport + camera config passed to __init__
    DetectorLandmark          -- per-landmark (x, y, z, visibility) record
    DetectorFrame             -- one frame's detection result
    MediaPipePoseDetector     -- the default implementation
    build_detector            -- factory used by the pipeline
    POSE_CONNECTIONS          -- BlazePose-33 bone pairs (for visualisation)
"""

from app.services.video_analysis.detectors.base import (
    BLAZEPOSE_LANDMARK_COUNT,
    DetectorConfig,
    DetectorFrame,
    DetectorLandmark,
    POSE_CONNECTIONS,
    PoseDetector,
)
from app.services.video_analysis.detectors.mediapipe_detector import (
    MediaPipePoseDetector,
)


def build_detector(
    sport_type: str,
    camera_angle: str | None = None,
) -> PoseDetector:
    """Factory that returns the detector appropriate for the given sport.

    :class:`MediaPipePoseDetector`, wrapped in RTMPose-m refinement for the
    sports listed in ``VA_RTMPOSE_SPORTS`` (see rtmpose_refiner.py). The
    pipeline call-sites never know which they got; ``name`` says.
    """
    from app.services.video_analysis.detectors.mediapipe_detector import (
        DEFAULT_CONFIDENCE_TABLE,
        mediapipe_confidence,
    )

    confidence = mediapipe_confidence(
        DEFAULT_CONFIDENCE_TABLE, sport_type, camera_angle
    )
    config = DetectorConfig(
        sport=sport_type,
        camera_angle=camera_angle,
        min_detection_confidence=confidence,
        min_presence_confidence=confidence,
        min_tracking_confidence=confidence,
    )
    from app.services.video_analysis.detectors.rtmpose_refiner import maybe_refine

    return maybe_refine(MediaPipePoseDetector(config), sport_type)


def build_rescue_detector() -> PoseDetector | None:
    """The bike's detector without MediaPipe (see rider_track.py), or None when
    RTMPose is off, missing or does not load. Never raises."""
    from app.core.config import settings
    from app.services.video_analysis.detectors.rider_track import READ_PADDING, RiderTracker
    from app.services.video_analysis.detectors.rtmpose_refiner import RTMPoseRefiner, load_session

    if not settings.video_rescue or "bike" not in settings.rtmpose_sports:
        return None
    if not settings.rtmpose_model_path.is_file():
        return None
    try:
        session = load_session(settings.rtmpose_model_path)
    except Exception:  # noqa: BLE001 -- maybe_refine has already said so
        return None
    tracker = RiderTracker(DetectorConfig("bike", None, 0.0, 0.0, 0.0), session)
    return RTMPoseRefiner(tracker, session, box_padding=READ_PADDING)


def build_still_detector() -> PoseDetector:
    """MediaPipe alone, looking at separate pictures of a bike clip."""
    from app.services.video_analysis.detectors.mediapipe_detector import (
        DEFAULT_CONFIDENCE_TABLE,
        mediapipe_confidence,
    )

    c = mediapipe_confidence(DEFAULT_CONFIDENCE_TABLE, "bike", None)
    return MediaPipePoseDetector(DetectorConfig("bike", None, c, c, c), still=True)


__all__ = [
    "BLAZEPOSE_LANDMARK_COUNT",
    "POSE_CONNECTIONS",
    "DetectorConfig",
    "DetectorFrame",
    "DetectorLandmark",
    "MediaPipePoseDetector",
    "PoseDetector",
    "build_detector",
    "build_rescue_detector",
    "build_still_detector",
]
