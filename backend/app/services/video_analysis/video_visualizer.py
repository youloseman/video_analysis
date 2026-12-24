"""Overlay video generator -- skeleton + angle annotations on every frame.

Reads the original video, draws skeleton bones and angle labels per frame
using the pre-computed analysis data, then re-encodes to web-safe H.264 MP4
via ffmpeg.
"""

import bisect
import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import structlog

from app.services.video_analysis import overlay_style
from app.services.video_analysis.biomechanics.base_analyzer import SportAnalyzer
from app.services.video_analysis.pipeline import (
    ARC_TRIPLETS,
    MIN_OVERLAY_VISIBILITY,
    SPORT_SAMPLE_RATES,
    VideoAnalysisPipeline,
    build_skeleton_geometry,
    landmarks_to_pixels,
)


def _status_for_cfg(cfg: dict[str, Any], value: float) -> str:
    """The colour zone for one callout, honouring a one-sided band.

    A label config may say ``open_ok``: past the top of its band the joint is
    not wrong, only more open than the reference (the bike hip -- see
    ``_get_angle_display_config``). Everything else is the shared symmetric
    rule, so the overlay colours what the score card and the coach notes do.
    """
    # No band on this position (the drops elbow and shoulder,
    # cycling_positions.UNGRADED_METRICS): drawn, not judged.
    if not cfg.get("optimal"):
        return "muted"
    opt_min, opt_max = cfg["optimal"]
    if cfg.get("open_ok") and value is not None and value > opt_max:
        return "good"
    # ``closed_ok``: past the BOTTOM of the band is a choice, not a fault (the
    # aero-bar shoulder) -- amber at most, never red.
    if cfg.get("closed_ok") and value is not None and value < opt_min:
        return "warn"
    return overlay_style.status_for(value, opt_min, opt_max)


# Phase colors (BGR for OpenCV). Warm = propulsive, cool = setup, gray = unknown.
SWIM_PHASE_COLORS: dict[str, tuple[int, int, int]] = {
    "entry":    (200, 200, 100),   # cyan-ish
    "catch":    (50, 200, 50),     # green
    "pull":     (50, 150, 255),    # orange
    "push":     (50, 50, 255),     # red
    "recovery": (180, 130, 80),    # muted blue
    "unknown":  (128, 128, 128),   # gray
}
SWIM_PHASE_LABELS: dict[str, str] = {
    "entry": "ENTRY", "catch": "CATCH", "pull": "PULL",
    "push": "PUSH", "recovery": "RECOVERY", "unknown": "UNKNOWN",
}

# Running gait phases (BGR for OpenCV). Warm = stance (foot on ground),
# cool = swing (foot in air), gray = unknown. The 8 raw GaitPhase values
# collapse into a stance/swing colour family so the timeline and legend
# stay readable while still surfacing the finer phase in the corner badge.
RUN_PHASE_COLORS: dict[str, tuple[int, int, int]] = {
    # Stance (warm)
    "initial_contact":  (50, 200, 255),   # amber
    "loading_response": (50, 170, 255),   # orange
    "midstance":        (50, 120, 240),   # deep orange
    "terminal_stance":  (60, 90, 235),    # red-orange
    "pre_swing":        (60, 60, 230),    # red
    # Swing (cool)
    "initial_swing":    (230, 170, 60),   # blue
    "mid_swing":        (210, 140, 50),   # deep blue
    "terminal_swing":   (200, 190, 90),   # teal
    "unknown":          (128, 128, 128),  # gray
}
RUN_PHASE_LABELS: dict[str, str] = {
    "initial_contact": "CONTACT", "loading_response": "LOADING",
    "midstance": "MIDSTANCE", "terminal_stance": "TOE-OFF PREP",
    "pre_swing": "TOE-OFF", "initial_swing": "SWING (early)",
    "mid_swing": "SWING (mid)", "terminal_swing": "SWING (late)",
    "unknown": "UNKNOWN",
}
# Phases where the foot is on the ground -- used to count strides (each
# new stance run after a swing = one stride of the near leg).
_RUN_STANCE_PHASES = frozenset({
    "initial_contact", "loading_response", "midstance",
    "terminal_stance", "pre_swing",
})

# Optional brand watermark, burned into the top-right of every overlay frame.
# Disabled by default for this standalone app. To brand the output, drop a
# transparent PNG at the path below and set WATERMARK_ENABLED = True. The Motus
# watermark asset is intentionally NOT bundled here.
# How far the bike keyframe's near knee may sit from the report's knee_at_bdc.
# The BDC read is a median over revolutions, so an honest bottom frame lands
# within a degree or two of it; 133 against 139.7 is the leg drawn wrong.
_KEYFRAME_KNEE_TOL = 3.0
# Within the tolerance, a frame this close is taken first: 139 on the picture
# over 141 in the table read as two measurements (Gona, 2026-11-10).
_KEYFRAME_KNEE_NEAR = 1.0
# ...and how far the frame's TRUNK chip may read from the clip's trunk angle.
# The torso moves through the stroke, so the frame that leads the report has
# to be one that shows the number the report is built on.
_KEYFRAME_TRUNK_TOL = 2.0

WATERMARK_ENABLED = False
WATERMARK_OPACITY = 0.9                       # global blend strength on top of the PNG's own alpha
WATERMARK_PATH = Path(__file__).parent / "assets" / "watermark.png"
WATERMARK_HEIGHT_FRAC = 0.10                  # target mark height as a fraction of video height
WATERMARK_MIN_H = 40
WATERMARK_MAX_H = 110
# Cache of the BGRA watermark resized per target height (videos in a batch
# share a size, so this is effectively a single resize).
_watermark_cache: dict[int, "np.ndarray | None"] = {}

logger = structlog.get_logger()

# --- display crop ----------------------------------------------------------
#
# An athlete filling a tenth of the frame gets an overlay whose chips are wider
# than they are tall, over a picture that is mostly sky and empty ground. The
# numbers are right and the artifact is unreadable, which for the one thing an
# athlete actually shows people is most of its value gone.
#
# So the overlay is FRAMED for display. Three rules, each with a reason:
#
# * It happens BEFORE the annotation is drawn, not after. Chip sizes scale with
#   the frame they are drawn on, so cropping afterwards would keep them huge and
#   then cut them off; cropping first makes them proportional to the athlete.
# * It follows HORIZONTALLY ONLY. Vertical oscillation is the rise and fall of
#   the hips in the frame -- a window that chased them vertically would remove
#   the very thing the number underneath the video is reporting, and the video
#   would visibly disagree with the report.
# * It changes nothing measured. Every landmark, angle and metric is computed
#   before this runs, on the whole frame. This is framing, not analysis -- which
#   is what makes it safe, and is exactly why the same idea was rejected for the
#   analysis path, where it moved vertical oscillation by 36%.
CROP_ENABLED = True
# Only bother when the athlete is genuinely lost in the frame. Above this share
# of the height the overlay is already legible and cropping would just throw
# away context the athlete filmed on purpose.
CROP_TRIGGER_FRAC = 0.45
# Height of the window as a multiple of the athlete's full-clip vertical
# extent -- which already includes their bounce, since it is measured across
# every frame. The margin is what keeps a swinging arm or trailing foot inside.
CROP_HEIGHT_MULT = 1.9
# Seconds the window takes to follow. Long enough that it drifts rather than
# jerks, short enough not to lag a runner crossing the frame.
CROP_FOLLOW_S = 0.7


class _FfmpegPipe:
    """Drawn BGR frames into ffmpeg's stdin, out as web-safe H.264 MP4.

    The overlay used to be written twice: an XVID AVI through OpenCV (6 s of
    a 25 s render on a 503-frame clip), then decoded and re-encoded to H.264
    by ffmpeg after the last frame (another ~3 s, nothing else happening).
    Piped, x264 runs in its own process while the next frames are drawn, and
    the intermediate AVI -- and its generation of compression loss -- is gone.
    Same output settings as before: libx264 fast, CRF 23, yuv420p, faststart,
    capped by ``_even_target_dims``.

    The VideoWriter surface the loop uses: ``isOpened``, ``write``, and a
    ``release`` that returns whether the file is good.
    """

    TIMEOUT_S = 300

    def __init__(self, path: str, fps: float, w: int, h: int, out_w: int, out_h: int) -> None:
        import tempfile

        self._path = path
        self._w, self._h = w, h
        self._broken = False
        # stderr to a file, not a pipe: a chatty ffmpeg filling an unread
        # stderr pipe would block, and then so would our writes to stdin.
        self._err = tempfile.TemporaryFile()
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{float(fps):.6g}",
            "-i", "-",
            "-vf", f"scale={out_w}:{out_h}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an",
            path,
        ]
        try:
            self._proc: subprocess.Popen | None = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err,
            )
        except OSError as e:
            logger.error("ffmpeg could not start", err=str(e))
            self._proc = None

    def isOpened(self) -> bool:  # noqa: N802 -- the cv2.VideoWriter name
        return self._proc is not None and self._proc.poll() is None

    def write(self, frame: Any) -> None:
        if self._broken or self._proc is None or self._proc.stdin is None:
            return
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except (BrokenPipeError, OSError):
            # ffmpeg died; release() reports why. Keep the loop cheap.
            self._broken = True

    def release(self) -> bool:
        if self._proc is None:
            return False
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    self._broken = True
            code = self._proc.wait(timeout=self.TIMEOUT_S)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
            logger.error("ffmpeg timed out", seconds=self.TIMEOUT_S)
            return False
        finally:
            self._err.seek(0)
            stderr = self._err.read().decode("utf-8", "replace")
            self._err.close()
        if code != 0 or self._broken:
            logger.error("ffmpeg encode failed", returncode=code, stderr=stderr[:500])
            return False
        return True


class VideoVisualizer:
    """Generates an overlay video with skeleton + biomechanical annotations."""

    def __init__(
        self,
        video_path: str,
        frame_data_list: list[dict[str, Any]],
        analyzer: SportAnalyzer,
        sport_type: str,
        cycling_position: str | None,
        output_dir: str,
        analysis_id: int,
        technique_score: int | None,
        letter_grade: str,
        angle_stats: dict[str, Any] | None = None,
        summary: dict[str, Any] | None = None,
        hide_angle_values: bool = False,
        annotation_level: str = "material",
        fps: float | None = None,
    ):
        # The rate the analysis timed the clip at. It can differ from the
        # header (an edit list, runner.decoded_fps), and the player maps frame
        # numbers to seconds with the analysis's rate, so the overlay is
        # written at that rate too.
        self.fps = fps
        self.video_path = video_path
        self.frame_data_list = frame_data_list
        self.analyzer = analyzer
        self.sport_type = sport_type
        self.cycling_position = cycling_position
        self.output_dir = output_dir
        self.analysis_id = analysis_id
        self.technique_score = technique_score
        self.letter_grade = letter_grade
        self.angle_stats = angle_stats or {}
        self.summary = summary or {}
        # Teaser mode (free tier): draw the skeleton + arcs + callout markers,
        # but replace the numeric angle value with a lock glyph. The athlete
        # sees the tech works and where the joints are measured -- the numbers
        # themselves are the paid unlock. When on, we also burn a text
        # watermark so free output can't be passed off as a full report.
        self.hide_angle_values = hide_angle_values
        self.teaser_watermark = hide_angle_values

        # Build frame index mapping: video_frame_idx -> analyzed_frame_index
        self.sample_rate = SPORT_SAMPLE_RATES.get(sport_type, 1)
        self._frame_index_map: dict[int, int] = {}
        for i, fd in enumerate(frame_data_list):
            self._frame_index_map[fd["frame_idx"]] = i
        # Sorted video-frame indices of analyzed frames, for bisecting the
        # neighbours of an un-analyzed frame (adaptive sampling stride > 1).
        self._analyzed_video_indices: list[int] = sorted(self._frame_index_map)

        # Camera side for near/far skeleton coloring
        self.camera_side = self.summary.get("camera_side") if sport_type in ("run", "bike") else None

        # Pre-build label display config (reuse pipeline logic)
        pipeline = VideoAnalysisPipeline()
        self.label_configs = pipeline._get_angle_display_config(
            sport_type, summary, None,
            cycling_position=cycling_position,
        )
        # Which joints get a numbered callout. "material" annotates only the
        # ones this clip actually has something to say about; "all" is the old
        # behaviour, every joint on every frame. Default is material because a
        # frame carrying six chips is read as decoration -- the table below the
        # video is where every number lives, and it is not competing for the
        # athlete's attention with their own footage.
        self.annotation_level = annotation_level
        self._material_keys = self._pick_material_keys()

        # Phase overlay (swim + run): pre-compute per-frame phase sequence and
        # a cycle counter (swim = strokes, run = strides). Sport-specific config
        # (which extra_metrics key holds the phase, the colour/label maps, and
        # what boundary starts a new cycle) is selected here so the per-frame
        # draw path stays sport-agnostic.
        self._phase_sequence: list[str] = []
        self._cycle_numbers: list[int] = []   # stroke# (swim) or stride# (run)
        self._total_cycles: int = 0
        self._timeline_cache: np.ndarray | None = None
        self._phase_colors: dict[str, tuple[int, int, int]] = {}
        self._phase_labels: dict[str, str] = {}
        self._phase_legend_order: list[str] = []
        self._cycle_noun: str = "Cycle"

        if sport_type == "swim":
            self._phase_colors = SWIM_PHASE_COLORS
            self._phase_labels = SWIM_PHASE_LABELS
            self._phase_legend_order = ["entry", "catch", "pull", "push", "recovery"]
            self._cycle_noun = "Stroke"
        elif sport_type == "run":
            self._phase_colors = RUN_PHASE_COLORS
            self._phase_labels = RUN_PHASE_LABELS
            # Legend uses coarse stance/swing families, not all 8 raw phases.
            self._phase_legend_order = ["midstance", "pre_swing", "mid_swing"]
            # "Step", not "stride": the gait phase reads "a foot is down" for
            # EITHER foot (see landmark_stabilizer / the gait-phase fix), so
            # each new stance is one step of either leg -- 26 of them in 12 s
            # is 130/min, half a cadence, which is what a step count is.
            # A stride is two of these.
            self._cycle_noun = "Step"

        if sport_type in ("swim", "run") and hasattr(analyzer, "frame_results"):
            phase_key = "stroke_phase" if sport_type == "swim" else "gait_phase"
            cycle_count = 0
            prev_phase = ""
            prev_in_stance = False
            # Debounce the stance/swing state for stride counting: a state must
            # persist for MIN_RUN_STATE_FRAMES before it counts, so single-frame
            # phase flicker (a lone stance frame in a swing run) doesn't inflate
            # the stride count. Without this an 8 s clip counts 100+ "strides".
            MIN_RUN_STATE_FRAMES = 3
            stance_streak = swing_streak = 0
            for fr in analyzer.frame_results:
                phase = fr.extra_metrics.get(phase_key, "unknown")
                self._phase_sequence.append(phase)
                if sport_type == "swim":
                    # New stroke on entry into the "entry" phase.
                    if prev_phase != "entry" and phase == "entry":
                        cycle_count += 1
                else:
                    # Debounced swing->stance transition = one stride (foot lands).
                    raw_stance = phase in _RUN_STANCE_PHASES
                    if raw_stance:
                        stance_streak += 1
                        swing_streak = 0
                    else:
                        swing_streak += 1
                        stance_streak = 0
                    if not prev_in_stance and stance_streak >= MIN_RUN_STATE_FRAMES:
                        cycle_count += 1
                        prev_in_stance = True
                    elif prev_in_stance and swing_streak >= MIN_RUN_STATE_FRAMES:
                        prev_in_stance = False
                self._cycle_numbers.append(cycle_count)
                prev_phase = phase
            self._total_cycles = cycle_count

        # Arc triplets for this sport
        self.arc_triplets = ARC_TRIPLETS.get(sport_type, {})

    def _plan_display_crop(
        self, width: int, height: int, fps: float,
    ) -> dict[str, Any] | None:
        """A window that follows the athlete sideways, fixed vertically.

        Returns None when the clip does not need it -- an athlete already
        filling the frame, or too few landmarks to place a window honestly.
        See the module notes above for why this is display-only.
        """
        if not CROP_ENABLED or width <= 0 or height <= 0:
            return None

        xs_mid: list[float] = []
        tops: list[float] = []
        bottoms: list[float] = []
        for fd in self.frame_data_list:
            lms = fd.get("normalized_landmarks")
            if not lms:
                continue
            xs = [lm.x for lm in lms
                  if (getattr(lm, "visibility", 0) or 0) >= 0.3
                  and lm.x is not None and not math.isnan(lm.x)]
            ys = [lm.y for lm in lms
                  if (getattr(lm, "visibility", 0) or 0) >= 0.3
                  and lm.y is not None and not math.isnan(lm.y)]
            if len(xs) < 4 or len(ys) < 4:
                continue
            xs_mid.append((min(xs) + max(xs)) / 2.0)
            tops.append(min(ys))
            bottoms.append(max(ys))
        if len(xs_mid) < 5:
            return None

        # The athlete's full-clip vertical extent -- their bounce is already
        # inside it, because it is measured over every frame.
        top, bottom = min(tops), max(bottoms)
        extent = bottom - top
        if extent <= 0.01 or extent >= CROP_TRIGGER_FRAC:
            return None

        crop_h = min(1.0, extent * CROP_HEIGHT_MULT)
        crop_h_px = max(64, int(round(crop_h * height)))
        crop_w_px = min(width, max(64, int(round(crop_h_px * width / height))))
        if crop_h_px >= height and crop_w_px >= width:
            return None

        # Fixed vertically, centred on the athlete's whole-clip band.
        centre_y = (top + bottom) / 2.0
        y0 = int(round(centre_y * height - crop_h_px / 2))
        y0 = max(0, min(y0, height - crop_h_px))

        # Horizontally: one x per ANALYZED frame, smoothed, then read per video
        # frame through the same nearest-analyzed mapping the skeleton uses.
        span = max(3, int(round(CROP_FOLLOW_S * fps / max(1, self.sample_rate))))
        arr = np.array(xs_mid, dtype=np.float64)
        kernel = np.ones(span) / span
        smooth = np.convolve(
            np.pad(arr, (span, span), mode="edge"), kernel, mode="same",
        )[span:-span]

        xs_px: list[int] = []
        for cx in smooth:
            x0 = int(round(cx * width - crop_w_px / 2))
            xs_px.append(max(0, min(x0, width - crop_w_px)))

        logger.info(
            "OVERLAY_CROP",
            athlete_frac=round(extent, 3),
            crop=f"{crop_w_px}x{crop_h_px}",
            source=f"{width}x{height}",
            athlete_now=round(extent * height / crop_h_px, 2),
        )
        return {"xs": xs_px, "y0": y0, "w": crop_w_px, "h": crop_h_px}

    def generate(self) -> str | None:
        """Generate overlay video. Returns path to MP4 or None on failure."""
        if not self.frame_data_list:
            logger.warning("No frame data -- skipping overlay video")
            return None

        import cv2

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            logger.error("Cannot open video for overlay generation", path=self.video_path)
            return None

        fps = self.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Frame the athlete for display before anything is drawn (see the
        # module notes). Everything below writes at the CROP's size when one
        # applies, so the annotation is scaled to the athlete rather than to
        # the sky above them.
        crop = None
        try:
            crop = self._plan_display_crop(width, height, fps)
        except Exception as e:  # noqa: BLE001 -- framing must never lose a render
            logger.warning("OVERLAY_CROP_FAILED", err=str(e))
        draw_w = crop["w"] if crop else width
        draw_h = crop["h"] if crop else height

        # Output paths
        os.makedirs(self.output_dir, exist_ok=True)
        final_mp4 = os.path.join(self.output_dir, f"{self.analysis_id}.mp4")

        # With ffmpeg: drawn frames go straight into ffmpeg's stdin and come
        # out as web-safe H.264 (see _FfmpegPipe). Without ffmpeg (common on
        # dev machines): write the MP4 directly via OpenCV's mp4v muxer --
        # plays in VLC/most players. Install ffmpeg and re-run for
        # browser-safe H.264 + faststart.
        self._use_ffmpeg = shutil.which("ffmpeg") is not None

        # What the encode will do to every drawn pixel (1.0 without ffmpeg,
        # where the mp4v writer's output IS the delivered clip). The skeleton
        # stroke is chosen against this rather than against draw_w: a display
        # crop makes the drawing surface SMALLER while the encoder shrinks it
        # further, and scaling the stroke to the surface let both effects land
        # on the athlete as a hairline.
        #
        # The overlay is now DRAWN at the size it is delivered at: the crop is
        # shrunk to the encode target first and the annotation painted on
        # that, so the render is 1.0 and nothing downstream resizes it. Drawing
        # on the full-resolution crop and letting ffmpeg shrink it cost every
        # per-pixel step 4-5x on 4K clips (a 4K crop is ~4.6 MP, the delivered
        # clip 0.9) -- the overlay was 56 s of a 106 s 4K analysis. It also
        # made 4K overlays look different from 1080p ones: chip and stroke
        # sizes are clamped against the surface, so the big surface then
        # shrunk carried smaller labels. Now every clip gets the same picture.
        render_w, render_h = draw_w, draw_h
        if self._use_ffmpeg:
            # The encode target follows what is DRAWN -- the crop when one
            # applies -- or the source aspect would be stretched.
            render_w, render_h = self._even_target_dims(draw_w, draw_h)
        kx = render_w / draw_w if draw_w else 1.0
        ky = render_h / draw_h if draw_h else 1.0
        out_scale = 1.0
        if self._use_ffmpeg:
            writer = _FfmpegPipe(final_mp4, fps, render_w, render_h, render_w, render_h)
        else:
            logger.warning("ffmpeg not found -- writing MP4 directly via OpenCV (mp4v)")
            writer = cv2.VideoWriter(final_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (render_w, render_h))
        writer_target = final_mp4

        if not writer.isOpened():
            logger.error("Cannot create VideoWriter", path=writer_target)
            cap.release()
            return None

        # Phase overlay (swim + run): cache timeline bar once (saves ~0.5 ms
        # per frame vs rebuilding).
        if self._phase_sequence:
            self._timeline_cache = self._build_phase_timeline(render_w)
            self._overlay_fps = fps

        # Track the last resolvable pose (frames past the final analyzed one
        # keep drawing it, so the overlay doesn't vanish on the tail).
        last_analyzed_idx: int | None = None
        last_landmarks: list[Any] | None = None
        video_frame_idx = 0
        frames_written = 0

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # Rotation/orientation metadata can make the decoded frame size
            # differ from the reported CAP_PROP dims. The writer needs an exact
            # (width, height) match or it silently drops frames and produces an
            # empty/corrupt file -- resize the odd frame to keep the video valid.
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))

            # Resolve the pose for this video frame (exact hit, or an
            # interpolated skeleton between two analyzed frames).
            analyzed_idx, landmarks = self._pose_for_video_frame(video_frame_idx)
            if analyzed_idx is not None:
                last_analyzed_idx = analyzed_idx
                last_landmarks = landmarks

            # Frame for display BEFORE drawing, so the annotation is scaled to
            # the athlete rather than to the whole picture. The window follows
            # sideways and is fixed vertically -- see the module notes.
            crop_offset = (0, 0)
            if crop:
                _ai = last_analyzed_idx if last_analyzed_idx is not None else 0
                _x0 = crop["xs"][min(_ai, len(crop["xs"]) - 1)]
                _y0 = crop["y0"]
                frame = frame[_y0:_y0 + crop["h"], _x0:_x0 + crop["w"]]
                crop_offset = (_x0, _y0)
            if frame.shape[1] != render_w or frame.shape[0] != render_h:
                # INTER_AREA: the filter for shrinking. A copy either way, so
                # the crop above no longer needs its own.
                frame = cv2.resize(frame, (render_w, render_h), interpolation=cv2.INTER_AREA)
            else:
                frame = frame.copy()

            # Draw overlay if we have landmark data. The chip layer is painted
            # with PIL and returns a NEW array -- rebind rather than assume
            # in-place mutation.
            if last_analyzed_idx is not None:
                frame = self._draw_frame_overlay(
                    cv2, frame, last_analyzed_idx, render_w, render_h,
                    landmarks_override=last_landmarks,
                    # Landmarks are normalized to the whole source frame: the
                    # source and the crop origin, both in render pixels.
                    source_dims=(width * kx, height * ky),
                    crop_offset=(crop_offset[0] * kx, crop_offset[1] * ky),
                    out_scale=out_scale,
                )

            # Brand watermark on every frame (even un-analyzed ones)
            if WATERMARK_ENABLED:
                self._draw_watermark(cv2, frame, render_w, render_h)

            if frame.shape[1] != render_w or frame.shape[0] != render_h:
                # A raw pipe has no container to resync on: one frame of the
                # wrong size shears every frame after it.
                frame = cv2.resize(frame, (render_w, render_h))
            writer.write(frame)
            frames_written += 1
            video_frame_idx += 1

        cap.release()
        encoded = writer.release()

        if frames_written == 0:
            logger.warning("No frames written to overlay video")
            self._cleanup_file(final_mp4)
            return None
        if encoded is False:
            self._cleanup_file(final_mp4)
            return None

        logger.info(
            "Overlay video generated",
            analysis_id=self.analysis_id,
            frames=frames_written,
            path=final_mp4,
        )
        return final_mp4

    def render_keyframe(self, max_width: int = 720, quality: int = 82) -> str | None:
        """Render ONE representative annotated frame as a small JPEG data URI.

        Used for the history thumbnail -- a single frame with skeleton + angle
        labels + score badge, so we can keep a visual record without storing the
        whole overlay video. Returns None on any failure (never blocks analysis).
        """
        if not self.frame_data_list:
            return None
        import base64

        import cv2

        best_idx = self._pick_keyframe_idx()
        # The landmarks of the frame delivered, for the setup-change card's
        # projected lines (biomechanics/keyframe_joints.py). Both sides: the
        # runner keeps the near one.
        self.keyframe_landmarks = self.frame_data_list[best_idx].get("normalized_landmarks")

        try:
            from app.services.video_analysis.frame_read import frame_for

            cap = cv2.VideoCapture(self.video_path)
            # By timestamp, not by frame number: the index seek is not exact on
            # long-GOP phone footage and does not say so, and this picture is
            # the one the whole report is read from (frame_read.py).
            frame = frame_for(cv2, cap, self.frame_data_list[best_idx])
            cap.release()
            if frame is None:
                return None
            h, w = frame.shape[:2]
            self.keyframe_crop = self._keyframe_crop(best_idx) if h > w else None
            # Drawn full-size, delivered at max_width -- tell the renderer, or
            # the stroke it picks is for a frame nobody will see at this size.
            frame = self._draw_frame_overlay(
                cv2, frame, best_idx, w, h,
                out_scale=min(1.0, max_width / w) if w else 1.0,
            )
            if w > max_width:
                nh = int(round(h * max_width / w))
                frame = cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                return None
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
        except Exception as e:  # noqa: BLE001
            logger.warning("KEYFRAME_FAILED", err=str(e))
            return None

    # The rows of a portrait keyframe the report cuts it to: the rider, a
    # quarter of their height above, 15 % below (on a bike that reaches the
    # ground under the pedal). Gona's PDF (2026-11-10) spent over half the
    # picture on a gym ceiling. The stored frame is untouched; the PDF cuts.
    KEYFRAME_CROP_ABOVE = 0.25
    KEYFRAME_CROP_BELOW = 0.15

    def _keyframe_crop(self, idx: int) -> list[float] | None:
        """[top, bottom] as fractions of the frame height, or None when the cut
        would save little. A top under 10 % is left at 0, so the score badge is
        kept whole or cut away whole, never halved."""
        ys = []
        for lm in self.frame_data_list[idx].get("normalized_landmarks") or []:
            y, vis = getattr(lm, "y", None), getattr(lm, "visibility", 1.0)
            if isinstance(y, (int, float)) and math.isfinite(y) and (vis or 0) >= 0.3:
                ys.append(float(y))
        if len(ys) < 8:
            return None
        top, bottom = min(ys), max(ys)
        tall = bottom - top
        if tall <= 0.05:
            return None
        y0 = top - self.KEYFRAME_CROP_ABOVE * tall
        y1 = bottom + self.KEYFRAME_CROP_BELOW * tall
        y0 = 0.0 if y0 < 0.10 else y0
        y1 = 1.0 if y1 > 0.92 else y1
        if y1 - y0 > 0.85:
            return None
        return [round(y0, 3), round(y1, 3)]

    def _pick_keyframe_idx(self) -> int:
        """The frame the keyframe still is drawn from.

        Readable means DRAWABLE first: this still leads the results page, and
        a frame whose near leg was identity-gated (blanked or display-filled
        from a prediction) renders with the leg missing or misplaced --
        visibility alone cannot see that, because the gate deliberately
        leaves visibility untouched. So a candidate must carry a finite,
        ungated near-side leg before visibility gets a vote.
        """
        n = len(self.frame_data_list)
        if self.sport_type == "bike":
            # Every frame of the middle of the clip: picking a bike frame is
            # landmark arithmetic, no decoding, and 21 samples left the
            # knee-agreement check below a handful of frames to choose from.
            cand = list(range(int(n * 0.15), int(n * 0.85)))
        else:
            cand = list(range(int(n * 0.30), int(n * 0.70)))
        cand = [i for i in cand if 0 <= i < n] or [n // 2]

        side_leg = {
            "left": (23, 25, 27, 29, 31), "right": (24, 26, 28, 30, 32),
        }.get(self.camera_side or "", (23, 24, 25, 26, 27, 28))

        def leg_drawable(fd: dict) -> bool:
            if fd.get("leg_gate_filled"):
                return False
            for idx in side_leg:
                lm = fd["normalized_landmarks"][idx]
                x = getattr(lm, "x", None)
                if x is None or (isinstance(x, float) and math.isnan(x)):
                    return False
            return True

        drawable = [i for i in cand if leg_drawable(self.frame_data_list[i])]
        pool = drawable or cand

        if self.sport_type == "bike":
            # Prefer a BDC-phase frame: leg extended, foot planted on the
            # pedal -- the classic fit-photo pose, and the phase where the
            # foot cluster tracks best (the kinogram's tiles, which the
            # athlete called perfectly placed, are picked at these events;
            # mid-stroke and TDC frames are where the foot drifts).
            ankle_idx = {"left": 27, "right": 28}.get(self.camera_side or "")
            if ankle_idx is not None:
                ys = []
                for i in pool:
                    lm = self.frame_data_list[i]["normalized_landmarks"][ankle_idx]
                    y = getattr(lm, "y", None)
                    if y is not None and not (
                        isinstance(y, float) and math.isnan(y)
                    ):
                        ys.append((y, i))
                if len(ys) >= 5:
                    ys.sort(reverse=True)          # image y grows downward
                    pool = [i for _, i in ys[:max(3, len(ys) // 5)]]
                # ... and of those, one whose knee reads what the report
                # says. The lowest ankle is also where a misplaced ankle
                # lands: a subscriber's clip (2026-10-14) led its report with
                # the leg drawn between his two legs, knee 133 on the picture
                # against knee_at_bdc 139.7 in the table. An ungated frame can
                # still be wrong (MediaPipe swapping legs mid-stroke); a frame
                # that agrees with the measured number is the one that shows
                # it.
                target = self.summary.get("knee_at_bdc")
                if isinstance(target, (int, float)) and not math.isnan(target):
                    scored = sorted(
                        (abs(k - target), i) for i in pool
                        if (k := self._near_knee_deg(i)) is not None
                    )
                    if scored:
                        near = [i for d, i in scored if d <= _KEYFRAME_KNEE_NEAR]
                        close = [i for d, i in scored if d <= _KEYFRAME_KNEE_TOL]
                        pool = near or close or [scored[0][1]]
                # ...and of THOSE, one whose trunk chip reads what the report
                # reads. The cover of Artur's own report (2026-12-24) led with
                # TRUNK 28 over a document built on 25.1: the torso moves
                # through the stroke, and a reader sees the big number on the
                # picture long before the small print that explains it. The
                # knee still decides first -- it is the saddle verdict -- and
                # this only narrows what the knee left.
                t_target = self.summary.get("trunk_angle_avg")
                trunk = ((getattr(self, "analyzer", None) and
                          getattr(self.analyzer, "angle_history", None)) or {}).get("trunk_angle")
                if isinstance(t_target, (int, float)) and not math.isnan(t_target) and trunk:
                    t_scored = sorted(
                        (abs(float(v) - t_target), i) for i in pool
                        if i < len(trunk) and isinstance(v := trunk[i], (int, float))
                        and not math.isnan(v)
                    )
                    if t_scored:
                        pool = [i for d, i in t_scored if d <= _KEYFRAME_TRUNK_TOL] or [t_scored[0][1]]

        if self.sport_type == "run":
            pool = self._chips_agree_with_clip(pool)

        best_idx, best_vis = pool[0], -1.0
        for i in pool:
            lms = self.frame_data_list[i]["normalized_landmarks"]
            vis = sum(
                getattr(lm, "visibility", 0.5) for lm in lms
            ) / max(1, len(lms))
            if vis > best_vis:
                best_vis, best_idx = vis, i
        return best_idx

    def _chips_agree_with_clip(self, pool: list[int]) -> list[int]:
        """The frames whose chips read no worse than the clip's own typical value.

        A stride swings through every angle. A 94/A clip (IMG_4258, 2026-11-06) led
        with TRUNK -5 and ELBOW 76 in red over a whole-clip trunk and elbow in range,
        because the frame was picked for visibility alone. Bike has the same rule,
        for the knee, above. It chooses among frames and moves no measurement.
        """
        history = getattr(getattr(self, "analyzer", None), "angle_history", None) or {}
        material = getattr(self, "_material_keys", None)
        rank = {"good": 0, "warn": 1, "bad": 2}
        checks = []
        for cfg in getattr(self, "label_configs", None) or []:
            series = history.get(cfg["key"])
            if not series or (material is not None and cfg["key"] not in material):
                continue
            values = [v for v in series if v is not None and not math.isnan(v)]
            if values:
                typical = sorted(values)[len(values) // 2]
                checks.append((cfg, series, rank.get(_status_for_cfg(cfg, typical), 0)))
        if not checks:
            return pool

        def worse_than_clip(i: int) -> int:
            total = 0
            for cfg, series, allowed in checks:
                v = series[i] if i < len(series) else None
                if v is None or math.isnan(v):
                    total += 1  # a dash where a number should be
                else:
                    total += max(0, rank.get(_status_for_cfg(cfg, v), 0) - allowed)
            return total

        cost = {i: worse_than_clip(i) for i in pool}
        least = min(cost.values())
        return [i for i in pool if cost[i] == least]

    def _near_knee_deg(self, i: int) -> float | None:
        """The near knee the keyframe PRINTS on one frame.

        That is the analyzer's filtered series -- the one knee_at_bdc is read
        from -- not the raw landmarks: on a Coach Notes client's clip
        (2026-10-14) the picker chose a frame whose landmarks read 142.3,
        within 3 deg of knee_at_bdc 144.7, while the label printed 137.8 from
        the series; she had asked about her saddle. The landmarks (in true
        image proportions) are the fallback when no series is to hand.
        """
        hip_i, knee_i, ankle_i = {"left": (23, 25, 27), "right": (24, 26, 28)}.get(
            self.camera_side or "", (None, None, None))
        if hip_i is None:
            return None
        analyzer = getattr(self, "analyzer", None)
        series = (getattr(analyzer, "angle_history", None) or {}).get(f"{self.camera_side}_knee")
        if series is not None and i < len(series):
            v = series[i]
            if isinstance(v, (int, float)) and not math.isnan(v):
                return float(v)
        fd = self.frame_data_list[i]
        lms = fd["normalized_landmarks"]
        pts = []
        for idx in (hip_i, knee_i, ankle_i):
            x, y = getattr(lms[idx], "x", None), getattr(lms[idx], "y", None)
            if x is None or y is None or math.isnan(x) or math.isnan(y):
                return None
            pts.append((x, y))
        aspect = (fd.get("frame_width") or 1) / (fd.get("frame_height") or 1)
        (hx, hy), (kx, ky), (ax, ay) = pts
        v1 = ((hx - kx) * aspect, hy - ky)
        v2 = ((ax - kx) * aspect, ay - ky)
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-9 or n2 < 1e-9:
            return None
        cosv = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        return math.degrees(math.acos(cosv))

    def _pose_for_video_frame(
        self, video_frame_idx: int,
    ) -> tuple[int | None, list[Any] | None]:
        """Resolve the pose to draw on a given video frame.

        Returns ``(analyzed_idx, landmarks)``: ``analyzed_idx`` is the
        temporally nearest analyzed frame (its angles/phase drive the labels)
        and ``landmarks`` are the positions the skeleton is drawn at.

        At stride 1 every video frame is an exact hit. When adaptive sampling
        raised the stride, frames between two analyzed ones get a linearly
        interpolated skeleton -- holding the previous pose instead leaves the
        skeleton visibly trailing the athlete (worst on real-speed 60 fps
        clips, where one stride step is a lot of motion).
        """
        idxs = self._analyzed_video_indices
        if not idxs:
            return None, None
        pos = bisect.bisect_right(idxs, video_frame_idx) - 1
        if pos < 0:
            return None, None  # before the first analyzed frame

        v0 = idxs[pos]
        a0 = self._frame_index_map[v0]
        if v0 == video_frame_idx or pos + 1 >= len(idxs):
            # Exact hit, or past the last analyzed frame (hold it).
            return a0, self.frame_data_list[a0]["normalized_landmarks"]

        v1 = idxs[pos + 1]
        a1 = self._frame_index_map[v1]
        t = (video_frame_idx - v0) / float(v1 - v0)
        nearest_idx = a0 if t < 0.5 else a1

        def _finite(v: Any) -> bool:
            return isinstance(v, (int, float)) and not (
                isinstance(v, float) and math.isnan(v)
            )

        lms0 = self.frame_data_list[a0]["normalized_landmarks"]
        lms1 = self.frame_data_list[a1]["normalized_landmarks"]
        blended: list[Any] = []
        for lm0, lm1 in zip(lms0, lms1):
            if not (_finite(lm0.x) and _finite(lm0.y)
                    and _finite(lm1.x) and _finite(lm1.y)):
                # A gated (NaN) end: snap to the temporally closer pose --
                # blending with NaN would erase the landmark for the whole gap.
                blended.append(lm0 if t < 0.5 else lm1)
                continue
            vis0 = getattr(lm0, "visibility", 1.0)
            vis1 = getattr(lm1, "visibility", 1.0)
            blended.append(SimpleNamespace(
                x=lm0.x + (lm1.x - lm0.x) * t,
                y=lm0.y + (lm1.y - lm0.y) * t,
                z=lm0.z if t < 0.5 else lm1.z,
                # min(): a landmark unreliable at either end stays hidden for
                # the whole gap rather than popping in halfway through.
                visibility=min(
                    vis0 if vis0 is not None else 1.0,
                    vis1 if vis1 is not None else 1.0,
                ),
            ))
        return nearest_idx, blended

    def _draw_frame_overlay(
        self, cv2_mod: Any, frame: Any, analyzed_idx: int, width: int, height: int,
        landmarks_override: list[Any] | None = None,
        source_dims: tuple[int, int] | None = None,
        crop_offset: tuple[int, int] = (0, 0),
        out_scale: float = 1.0,
    ) -> Any:
        """Draw skeleton + angle labels on a single frame.

        Returns the annotated frame. The chip/text layer is painted with PIL, so
        a NEW array comes back -- callers must use the return value rather than
        relying on in-place mutation.

        ``width``/``height`` are the SURFACE being drawn on, which is what every
        chip position and type size is scaled against. When that surface is a
        crop of the source (see the display-crop notes), ``source_dims`` and
        ``crop_offset`` say where it came from, so the landmarks -- which are
        normalized against the WHOLE frame -- land in the right place on it.

        ``out_scale`` is the resize this render will be put through downstream
        (the ffmpeg encode, the keyframe's shrink to ``max_width``). The
        skeleton stroke is pre-divided by it so the delivered weight is the same
        whichever path drew it -- see ``overlay_style.skeleton_weights``.

        ``landmarks_override`` lets the video path draw the skeleton at
        interpolated positions (between two analyzed frames) while the labels,
        angles and phase still come from ``analyzed_idx``.
        """
        normalized_lms = (
            landmarks_override
            if landmarks_override is not None
            else self.frame_data_list[analyzed_idx]["normalized_landmarks"]
        )

        # Convert to pixel coordinates with visibility (NaN-safe -- see helper).
        # Normalized against the SOURCE frame, then shifted into the surface
        # being drawn on, which is the same thing when nothing was cropped.
        src_w, src_h = source_dims or (width, height)
        pixel_coords = landmarks_to_pixels(
            normalized_lms, src_w, src_h, offset=crop_offset,
        )

        # -- 1. Skeleton bones (near-side only for bike/run) --
        _segments, _dots = build_skeleton_geometry(
            pixel_coords, self.sport_type, self.camera_side,
        )

        # Neon skeleton (shared style). The glow runs on the clip as well as on
        # the still: it is what makes the skeleton read as neon rather than as
        # hairlines, and building it small (see overlay_style) brought the cost
        # to a few ms a frame. The still and the video are the same picture of
        # the same rider -- them looking like two different products was a bug.
        _sk = max(1.0, min(2.2, width / 900))
        _line_w, _dot_r = overlay_style.skeleton_weights(
            width, height, out_scale=out_scale,
        )
        overlay_style.draw_glow_skeleton(
            cv2_mod, frame, _segments, _dots,
            glow=True, line_w=_line_w, dot_r=_dot_r,
        )
        chips = overlay_style.ChipLayer(frame)

        # Header first so it reserves the top strip (chips get nudged clear of it).
        _sport_labels = {"run": "RUN", "bike": "BIKE", "swim": "SWIM"}
        # A withheld score is None here, and the badge says so: this frame
        # is the one part of the report that travels on its own, and a
        # "100/100 · A" stamped on a clip the analysis declined to score
        # outlives every warning that explained why. That is what the
        # keyframes of a pair analysed on the wrong legs carried.
        _score = self.technique_score
        if _score is None:
            _score_txt, _grade_txt, _hdr_status = "not scored", "", "warn"
        else:
            _score_txt, _grade_txt = f"{_score}/100", self.letter_grade
            _hdr_status = (
                "good" if _score >= 75 else "warn" if _score >= 60 else "bad"
            )
        _title = (
            "AERODYNAMIC PROFILE"
            if (self.sport_type == "bike"
                and self.cycling_position in ("tt_aero", "triathlon"))
            else ("CYCLING PROFILE" if self.sport_type == "bike" else "RUNNING PROFILE")
        )
        _pad = int(max(10, height * 0.018))
        chips.header(
            (_pad, _pad), _sport_labels.get(self.sport_type, self.sport_type.upper()),
            _score_txt, _grade_txt, _hdr_status,
            right_text=_title, frame_w=width, scale=_sk,
        )

        # -- 2. Angle arcs + labels --
        if len(pixel_coords) > 25:
            # Get per-frame angle values from analyzer's angle_history
            frame_angles = self._get_frame_angles(analyzed_idx)

            # Body size reference for adaptive scaling
            s11x, s11y, _ = pixel_coords[11]
            h23x, h23y, _ = pixel_coords[23]
            body_height_px = abs(s11y - h23y)
            offset_px = max(70, int(body_height_px * 0.5))

            offset_vectors = {
                "left":       (-offset_px, 0),
                "right":      (offset_px, 0),
                "up":         (0, -offset_px),
                "down":       (0, offset_px),
                "up-left":    (-offset_px, -int(offset_px * 0.7)),
                "up-right":   (offset_px, -int(offset_px * 0.7)),
                "down-left":  (-offset_px, int(offset_px * 0.7)),
                "down-right": (offset_px, int(offset_px * 0.7)),
            }

            for cfg in self.label_configs:
                # Quiet joints keep their skeleton but lose the arc and the
                # callout -- see _pick_material_keys.
                if not self._annotates(str(cfg["key"])):
                    continue
                # Use per-frame angle value (not mean)
                angle_val = frame_angles.get(cfg["key"])
                unread = angle_val is None or np.isnan(angle_val)

                lm_idx = cfg["idx"]
                if lm_idx >= len(pixel_coords):
                    continue

                _, _, lm_vis = pixel_coords[lm_idx]
                if lm_vis < MIN_OVERLAY_VISIBILITY:
                    continue

                if unread:
                    # The joint is drawn but its angle was refused on this
                    # frame (a gated landmark, e.g. the knee at a leg
                    # crossing). Dropping the chip made it blink on and off
                    # through every crossing (IMG_5455, 2026-11-01); a muted
                    # dash keeps it in place without inventing a number.
                    dx, dy = offset_vectors.get(cfg["offset_dir"], (offset_px, 0))
                    jx, jy, _ = pixel_coords[lm_idx]
                    lx = max(5, min(width - 5, jx + dx))
                    ly = max(20, min(height - 20, jy + dy))
                    overlay_style.draw_leader(cv2_mod, frame, (jx, jy), (lx, ly), overlay_style.INK_SOFT)
                    chips.metric_chip((lx, ly), str(cfg["name"]).upper(), "—",
                                      "muted", scale=_sk, align="right" if dx < 0 else "left")
                    continue

                status = self._knee_phase_status(cfg, analyzed_idx)
                if status is None:
                    status = _status_for_cfg(cfg, angle_val)
                status_rgb = overlay_style.STATUS_COLORS.get(
                    status, overlay_style.INK_SOFT,
                )
                # arc still wants BGR
                color = (status_rgb[2], status_rgb[1], status_rgb[0])

                # Draw angle arc
                triplet = self.arc_triplets.get(cfg["key"])
                if triplet:
                    VideoAnalysisPipeline._draw_angle_arc(
                        cv2_mod, frame, pixel_coords, *triplet,
                        color, body_height_px,
                    )

                # Leader line + neon chip
                jx, jy, _ = pixel_coords[lm_idx]
                dx, dy = offset_vectors.get(cfg["offset_dir"], (offset_px, 0))
                align = "right" if dx < 0 else "left"
                lx = max(5, min(width - 5, jx + dx))
                ly = max(20, min(height - 20, jy + dy))

                # Teaser: mask the number (skeleton + which joint stays visible,
                # the measured value is locked behind an upgrade).
                if self.hide_angle_values:
                    value_txt, status = "LOCKED", "muted"
                    status_rgb = overlay_style.INK_SOFT
                else:
                    value_txt = f"{angle_val:.0f}°"

                overlay_style.draw_leader(cv2_mod, frame, (jx, jy), (lx, ly), status_rgb)
                chips.metric_chip((lx, ly), str(cfg["name"]).upper(), value_txt,
                                  status, scale=_sk, align=align)

        # -- 2b. No head chip (bike) --
        # The per-frame "HEAD POSITION n/100" chip drew the ear-under-the-
        # joint-line score every aero rider passed. Its replacement, helmet
        # above the top of the back, is one reading per clip off a few
        # silhouette frames (video_helmet.py) and lives in the report; there is
        # no per-frame outline to draw it from. 2026-10-12.
        #
        # No pelvic-ratio chip either. It is a ratio of two pelvis landmarks the
        # model places by inference, drawn beside a hip that already carries a
        # chip; on the frame it read as a second, unexplained verdict about the
        # same joint. The number stays in the report's tiles and the score.
        # Artur's call, 2026-09-17.

        # -- 3. (header is staged on `chips` up top and painted in the flush below) --

        # -- 4. Phase overlay (swim + run): phase label, cycle counter,
        #       timeline, legend. Driven by sport-specific config set in __init__.
        #       The phase label + counter are meaningful on a single frame; the
        #       timeline bar + legend need a moving marker, so they only draw on
        #       the video (guarded by _timeline_cache, built in generate()).
        if self._phase_sequence and analyzed_idx < len(self._phase_sequence):
            idx = analyzed_idx
            phase = self._phase_sequence[idx]
            cycle = self._cycle_numbers[idx]
            self._draw_phase_label(cv2_mod, frame, phase, width)
            self._draw_cycle_counter(cv2_mod, frame, cycle, width)
            self._draw_phase_timeline(cv2_mod, frame, idx, width, height)
            if self._timeline_cache is not None and \
                    analyzed_idx < int(getattr(self, "_overlay_fps", 30) * 2):
                self._draw_phase_legend(cv2_mod, frame, width, height)

        # -- 5. Branding / free-tier teaser --
        chips.brand(
            (width - _pad, height - _pad), "FLAPP",
            "FREE" if self.teaser_watermark else "", scale=_sk,
        )

        # -- 6. Paint the header + all chips in a single PIL pass --
        return chips.flush()

    # The bike knee has two bands, one per end of the stroke, and none in
    # between: 110 deg on the way up is neither a saddle too low nor a crank
    # too long, yet coloured against the bottom band it was red on every frame
    # but a few (Artur, 2026-11-11). So the chip takes a colour only near a
    # stroke's bottom or top -- within a twelfth of a revolution of it, about
    # 30 deg of crank -- and the colour of that stroke's reading, so it does
    # not flicker across the window. Everywhere else it is a plain white chip.
    _KNEE_PHASE_WINDOW_OF_CYCLE = 1 / 12
    _PLAIN = "plain"

    def _knee_phase_status(self, cfg: dict[str, Any], analyzed_idx: int) -> str | None:
        """The bike knee's colour on this frame, or None for every other joint."""
        key = str(cfg["key"])
        if self.sport_type != "bike" or not key.endswith("_knee"):
            return None
        phases = getattr(self, "_knee_phases", None)
        if phases is None:
            phases = self._knee_phases = self._build_knee_phases(key, cfg["optimal"])
        hit = phases.get(analyzed_idx)
        if hit is None:
            return self._PLAIN
        band, value = hit
        if value is None or not np.isfinite(value):
            return self._PLAIN
        return overlay_style.status_for(value, *band)

    def _build_knee_phases(
        self, key: str, bdc_band: tuple[float, float],
    ) -> dict[int, tuple[tuple[float, float], float | None]]:
        side = key.split("_")[0]
        diag = (getattr(self.analyzer, "_bdc_tdc_diag", None) or {}).get(side) or {}
        bdc, tdc = list(diag.get("bdc_indices") or []), list(diag.get("tdc_indices") or [])
        if len(bdc) < 2:
            return {}
        values = self.analyzer.angle_history.get(key) or []
        from app.services.video_analysis.biomechanics.cycling_positions import (
            get_cycling_reference,
        )

        tdc_band = tuple(get_cycling_reference(self.cycling_position)["knee_at_tdc"])
        cycle = float(np.median(np.diff(sorted(bdc))))
        w = max(1, int(round(cycle * self._KNEE_PHASE_WINDOW_OF_CYCLE)))
        out: dict[int, tuple[tuple[float, float], float | None]] = {}
        for events, band in ((bdc, tuple(bdc_band)), (tdc, tdc_band)):
            for i in events:
                v = values[i] if 0 <= i < len(values) else None
                for j in range(i - w, i + w + 1):
                    out[j] = (band, v)
        return out

    # Share of a clip's readable frames that must sit outside the reference
    # band before a joint earns a callout of its own. Well under half: a fault
    # that shows up in a quarter of the stride is still a fault, but a joint
    # that only grazes the band on a handful of frames is noise.
    _MATERIAL_FRAME_SHARE = 0.25
    # Always annotated, per sport. These carry the score -- knee extension is
    # the headline number of a bike fit and trunk lean of a running stride --
    # so their absence would read as "not measured" rather than as "fine".
    # The bike adds the hip: a rider asked where it was, and on a fit the hip
    # is the number that decides whether a low position is one the body can
    # hold. Not on the run: there the hip is phase-dependent (it reads ~180
    # with the thigh under the body whatever the runner does), and a chip
    # that is green at every stance and meaningless in between says nothing.
    _HEADLINE_KEYS = {"bike": ("knee", "trunk", "hip"), "run": ("knee", "trunk")}
    # On aero bars the elbow is the cockpit's own number (pads, stack,
    # extensions all move it), and a rider changing the front end should see
    # it on the video, not only in the table (Artur, 2026-12-11).
    _AERO_HEADLINE_EXTRA = ("elbow",)
    # Ceiling on joint callouts per frame. Four labelled joints over a moving
    # body is about what a person can read; past that the frame is decoration.
    # Aero bars get one more, so the elbow does not take the only free slot.
    _MAX_CALLOUTS = 4
    _MAX_CALLOUTS_AERO = 5

    def _is_aero(self) -> bool:
        if self.sport_type != "bike":
            return False
        from app.services.video_analysis.biomechanics.cycling_positions import AERO_POSITIONS
        return getattr(self, "cycling_position", None) in AERO_POSITIONS

    def _pick_material_keys(self) -> set[str]:
        """Joints whose readings this clip actually has something to say about.

        Decided once, over the whole clip, rather than per frame: a chip that
        blinks in and out as a value crosses its band mid-stride is harder to
        read than one that never appears at all.
        """
        keys = {str(cfg["key"]) for cfg in self.label_configs}
        if self.annotation_level == "all":
            return keys

        headline = self._HEADLINE_KEYS.get(self.sport_type, self._HEADLINE_KEYS["run"])
        max_callouts = self._MAX_CALLOUTS
        if self._is_aero():
            headline = headline + self._AERO_HEADLINE_EXTRA
            max_callouts = self._MAX_CALLOUTS_AERO

        def is_headline(key: str) -> bool:
            # Match on whole words, so "trunk" catches both the bike's
            # trunk_angle and the run's trunk_lean, and "knee" catches
            # left_knee / right_knee without also catching a hypothetical
            # kneecap_something.
            parts = key.split("_")
            return any(h in parts for h in headline)

        material = {k for k in keys if is_headline(k)}
        scored: list[tuple[float, float, str]] = []
        for cfg in self.label_configs:
            key = str(cfg["key"])
            # No band, no verdict: an ungraded reading is never material.
            if key in material or not cfg.get("optimal"):
                continue
            values = self.analyzer.angle_history.get(key) or []
            readable = flagged = bad = 0
            for val in values:
                if val is None or np.isnan(val):
                    continue
                readable += 1
                status = _status_for_cfg(cfg, val)
                if status != "good":
                    flagged += 1
                if status == "bad":
                    bad += 1
            if readable and flagged / readable >= self._MATERIAL_FRAME_SHARE:
                scored.append((bad / readable, flagged / readable, key))

        # Worst first, so the cap drops the mildest rather than whichever the
        # config happened to list last.
        for _, _, key in sorted(scored, reverse=True):
            if len(material) >= max_callouts:
                break
            material.add(key)

        # A sport whose config names neither a knee nor a trunk would otherwise
        # render bare.
        if not material:
            material = keys

        # The two bike callouts that aren't joint angles carry their own
        # clip-level verdicts, so they are judged on those rather than on a
        # frame count.
        if self.sport_type == "bike":
            pelvic = self.summary.get("pelvic_ratio")
            if isinstance(pelvic, (int, float)) and pelvic > 0:
                from app.services.video_analysis.biomechanics.cycling_positions import (
                    get_cycling_reference,
                )
                p_min, p_max = get_cycling_reference(self.cycling_position)["pelvic_ratio"]
                if overlay_style.status_for(pelvic, p_min, p_max, min_margin=0.3) != "good":
                    material.add("pelvic_ratio")
        return material

    def _annotates(self, key: str) -> bool:
        return self.annotation_level == "all" or key in self._material_keys

    def _get_frame_angles(self, analyzed_idx: int) -> dict[str, float]:
        """Get angle values for a specific analyzed frame index."""
        result: dict[str, float] = {}
        for angle_name, values in self.analyzer.angle_history.items():
            if analyzed_idx < len(values):
                result[angle_name] = values[analyzed_idx]
        # Also include trunk_lean / trunk_angle from frame_results
        if analyzed_idx < len(self.analyzer.frame_results):
            fr = self.analyzer.frame_results[analyzed_idx]
            if "trunk_angle" in fr.angles:
                result["trunk_angle"] = fr.angles["trunk_angle"]
            if "trunk_lean" in fr.angles:
                result["trunk_lean"] = fr.angles["trunk_lean"]
        return result

    @staticmethod
    def _get_watermark(cv2_mod: Any, target_h: int) -> "np.ndarray | None":
        """Load the brand watermark (BGRA), resized to target_h. Cached.

        Returns None if the asset is missing or unreadable -- watermarking
        is best-effort and must never break video generation.
        """
        if target_h in _watermark_cache:
            return _watermark_cache[target_h]

        mark: "np.ndarray | None" = None
        try:
            raw = cv2_mod.imread(str(WATERMARK_PATH), cv2_mod.IMREAD_UNCHANGED)
            if raw is not None:
                # Ensure a 4-channel BGRA image.
                if raw.ndim == 3 and raw.shape[2] == 3:
                    raw = cv2_mod.cvtColor(raw, cv2_mod.COLOR_BGR2BGRA)
                if raw.ndim == 3 and raw.shape[2] == 4:
                    h, w = raw.shape[:2]
                    scale = target_h / float(h)
                    target_w = max(1, int(round(w * scale)))
                    mark = cv2_mod.resize(
                        raw, (target_w, target_h), interpolation=cv2_mod.INTER_AREA,
                    )
            else:
                logger.warning("Watermark asset not found", path=str(WATERMARK_PATH))
        except Exception as e:
            logger.warning("Watermark load failed", err=str(e))

        _watermark_cache[target_h] = mark
        return mark

    def _draw_text_watermark(
        self, cv2_mod: Any, frame: Any, width: int, height: int,
    ) -> None:
        """Burn a small 'FLAPP · FREE' text mark bottom-right.

        Asset-free (unlike the PNG lockup) so it always renders. Used for the
        free-tier teaser so its output is visibly a free sample.
        """
        text = "FLAPP - FREE"
        font = cv2_mod.FONT_HERSHEY_SIMPLEX
        scale = max(0.4, min(0.7, width / 1400))
        thick = 1 if scale < 0.55 else 2
        (tw, th), _ = cv2_mod.getTextSize(text, font, scale, thick)
        pad = int(max(8, height * 0.015))
        x = width - tw - pad
        y = height - pad
        if x < 0 or y - th < 0:
            return
        # Subtle drop shadow for legibility on any background, then the mark.
        cv2_mod.putText(frame, text, (x + 1, y + 1), font, scale, (0, 0, 0), thick + 1, cv2_mod.LINE_AA)
        cv2_mod.putText(frame, text, (x, y), font, scale, (255, 255, 255), thick, cv2_mod.LINE_AA)

    def _draw_watermark(
        self, cv2_mod: Any, frame: Any, width: int, height: int,
    ) -> None:
        """Composite the (optional) brand lockup into the top-right corner.

        Alpha-blends the rasterized logo (with its own transparency) onto
        the frame, scaled relative to the video so it reads on phone clips
        and 4K alike. No-op if the asset can't be loaded or won't fit.
        """
        target_h = int(min(WATERMARK_MAX_H, max(WATERMARK_MIN_H, height * WATERMARK_HEIGHT_FRAC)))
        mark = VideoVisualizer._get_watermark(cv2_mod, target_h)
        if mark is None:
            return

        mh, mw = mark.shape[:2]
        pad = int(max(10, height * 0.02))
        x = width - mw - pad
        y = pad
        if x < 0 or y < 0 or x + mw > width or y + mh > height:
            return  # frame too small for the mark at this size

        roi = frame[y:y + mh, x:x + mw].astype(np.float32)
        mark_bgr = mark[:, :, :3].astype(np.float32)
        alpha = (mark[:, :, 3:4].astype(np.float32) / 255.0) * WATERMARK_OPACITY
        blended = mark_bgr * alpha + roi * (1.0 - alpha)
        frame[y:y + mh, x:x + mw] = blended.astype(np.uint8)

    # --- Phase overlay helpers (swim + run) ---

    def _draw_phase_label(
        self, cv2_mod: Any, frame: Any, phase: str, width: int,
    ) -> None:
        """Large colored badge in the top-right corner showing the current phase.

        Shares the top strip with the score header, which is drawn from the
        left. On a narrow frame -- which the display crop makes routine -- the
        two want the same pixels, and this one used a fixed type size, so
        "MIDSTANCE" ended up printed through the header as "IDSTANCE". It now
        scales with the frame and drops below the header rather than into it.
        """
        color = self._phase_colors.get(phase, self._phase_colors.get("unknown", (128, 128, 128)))
        label = self._phase_labels.get(phase, "UNKNOWN")
        font = cv2_mod.FONT_HERSHEY_SIMPLEX
        scale = max(0.42, min(0.7, width / 900 * 0.7))
        thick = 2 if scale > 0.55 else 1
        (tw, th), _ = cv2_mod.getTextSize(label, font, scale, thick)
        pad = 8
        x = max(2, width - tw - pad * 2 - 10)
        # The header owns the left of the strip. When the badge would reach
        # into it, take the row underneath instead of overlapping.
        y = 10 if x > width * 0.45 else 10 + self._header_band_px(frame.shape[0])
        self._phase_badge_bottom = y + th + pad * 2
        overlay = frame.copy()
        cv2_mod.rectangle(overlay, (x, y), (x + tw + pad * 2, y + th + pad * 2), color, -1)
        cv2_mod.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2_mod.putText(
            frame, label, (x + pad, y + th + pad),
            font, scale, (255, 255, 255), thick, cv2_mod.LINE_AA,
        )

    @staticmethod
    def _header_band_px(height: int) -> int:
        """Vertical room the score header occupies, mirroring ChipLayer.header.

        Duplicated arithmetic rather than a shared constant because the header
        is staged through the chip layer and painted later -- there is nothing
        to ask at the time the badge needs to know.
        """
        return int(max(10, height * 0.018)) + 43

    def _draw_cycle_counter(
        self, cv2_mod: Any, frame: Any, cycle_num: int, width: int,
    ) -> None:
        """Small 'Stroke/Stride N of M' text below the phase label."""
        if self._total_cycles < 1:
            return
        text = f"{self._cycle_noun} {cycle_num} of {self._total_cycles}"
        font = cv2_mod.FONT_HERSHEY_SIMPLEX
        scale = max(0.32, min(0.45, width / 900 * 0.45))
        thick = 1
        (tw, _th), _ = cv2_mod.getTextSize(text, font, scale, thick)
        x = max(2, width - tw - 18 - 10)
        # Sits under whatever row the phase badge ended up on.
        y = getattr(self, "_phase_badge_bottom", 45) + 12
        cv2_mod.putText(
            frame, text, (x, y),
            font, scale, (200, 200, 200), thick, cv2_mod.LINE_AA,
        )

    def _build_phase_timeline(self, width: int) -> np.ndarray:
        """Pre-render the phase timeline bar once (called from generate)."""
        margin = 12
        bar_w = width - 2 * margin
        bar_h = 28
        bar = np.zeros((bar_h, bar_w, 3), dtype=np.uint8)
        n = len(self._phase_sequence)
        if n == 0:
            return bar
        for i, phase in enumerate(self._phase_sequence):
            x0 = int(i * bar_w / n)
            x1 = int((i + 1) * bar_w / n)
            color = self._phase_colors.get(phase, self._phase_colors.get("unknown", (128, 128, 128)))
            bar[:, x0:x1] = color
        return bar

    def _draw_phase_timeline(
        self, cv2_mod: Any, frame: Any, analyzed_idx: int, width: int, height: int,
    ) -> None:
        """Blit the cached timeline bar at the bottom + draw a current-time marker."""
        if self._timeline_cache is None:
            return
        margin = 12
        bar_h = self._timeline_cache.shape[0]
        bar_w = self._timeline_cache.shape[1]
        y0 = height - bar_h - margin
        y1 = y0 + bar_h
        x0 = margin
        x1 = x0 + bar_w
        if y0 < 0 or x1 > width:
            return
        # Alpha-blend the bar (70% bar, 30% original)
        roi = frame[y0:y1, x0:x1]
        cv2_mod.addWeighted(self._timeline_cache, 0.7, roi, 0.3, 0, roi)
        frame[y0:y1, x0:x1] = roi
        # Border
        cv2_mod.rectangle(frame, (x0, y0), (x1, y1), (60, 60, 60), 1)
        # Marker
        n = len(self._phase_sequence)
        if n > 0:
            marker_x = x0 + int(analyzed_idx * bar_w / n)
            cv2_mod.line(frame, (marker_x, y0 - 2), (marker_x, y1 + 2), (255, 255, 255), 2)

    # Legend swatch labels. For run the timeline collapses 8 phases into a
    # stance/swing read, so the legend uses coarse family labels rather than
    # the finer per-phase badge text.
    _LEGEND_LABEL_OVERRIDE: dict[str, str] = {
        "midstance": "STANCE", "pre_swing": "TOE-OFF", "mid_swing": "SWING",
    }

    def _draw_phase_legend(
        self, cv2_mod: Any, frame: Any, width: int, height: int,
    ) -> None:
        """Compact phase legend above the timeline bar. Only shown for first 2 seconds."""
        phases = self._phase_legend_order
        if not phases:
            return
        font = cv2_mod.FONT_HERSHEY_SIMPLEX
        scale = 0.35
        thick = 1
        swatch = 10
        gap = 6
        x = 14
        y = height - 28 - 12 - 22  # above the timeline bar
        for phase in phases:
            color = self._phase_colors[phase]
            label = self._LEGEND_LABEL_OVERRIDE.get(phase, self._phase_labels[phase])
            cv2_mod.rectangle(frame, (x, y), (x + swatch, y + swatch), color, -1)
            cv2_mod.putText(
                frame, label, (x + swatch + 3, y + swatch - 1),
                font, scale, (180, 180, 180), thick, cv2_mod.LINE_AA,
            )
            (tw, _), _ = cv2_mod.getTextSize(label, font, scale, thick)
            x += swatch + 3 + tw + gap

    @staticmethod
    def _even_target_dims(
        width: int, height: int, max_long: int = 1280,
    ) -> tuple[int, int]:
        """Downscale (never upscale) so the long edge is <= max_long, both even.

        Overlay clips are for phone viewing, not archival -- capping at ~720p
        keeps the download small and the ffmpeg re-encode fast. The forced-even
        dimensions also satisfy libx264 + yuv420p: odd width/height (common in
        landscape clips from editors/social apps, e.g. 1918x1078) would abort
        the encode and silently drop the overlay.
        """
        if width <= 0 or height <= 0:
            return max(2, width), max(2, height)
        scale = min(1.0, max_long / float(max(width, height)))
        w = int(round(width * scale)) & ~1   # round down to even
        h = int(round(height * scale)) & ~1
        return max(2, w), max(2, h)

    @staticmethod
    def _cleanup_file(path: str) -> None:
        """Remove a file, ignoring errors."""
        try:
            if os.path.exists(path):
                os.remove(path)
        except Exception:
            logger.debug("Temp file cleanup failed", path=path, exc_info=True)
