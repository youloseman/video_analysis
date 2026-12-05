"""Shared visual style for the analysis overlay (photo keyframe + video).

One place for the "Aerodynamic profile" look: neon skeleton with a soft glow,
dark rounded label chips with a TTF value, leader lines, and the header bar.

Both renderers (``video_visualizer._draw_frame_overlay`` and
``photo_analyzer._generate_photo_thumbnail``) call into here so the two paths
cannot drift apart visually.

Conventions
-----------
* OpenCV frames are **BGR** numpy arrays; PIL works in **RGB**. Helpers take and
  return BGR frames and convert internally, so callers never deal with it.
* Colors in this module are declared **RGB** (design-friendly) and converted with
  :func:`_bgr` where OpenCV needs them.
* Text uses a bundled TTF (``assets/fonts``) -- the deploy image
  (python:3.11-slim) ships no system fonts, so a bundled file is the only way
  PIL text renders in production.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

# --- assets ---------------------------------------------------------------
_FONT_DIR = Path(__file__).resolve().parent.parent.parent / "assets" / "fonts"
FONT_REGULAR = _FONT_DIR / "DejaVuSans.ttf"
FONT_BOLD = _FONT_DIR / "DejaVuSans-Bold.ttf"

# --- palette (RGB) --------------------------------------------------------
# The skeleton is the neon green with its soft glow -- Artur's call after
# seeing the accent-blue version (13 Sep 2026): the green is the product's
# signature on footage and it is what the landing's hero video shows. The
# chips follow the Instrument "over footage" rule instead: a solid card with
# a border in ink or its status line, never a transparent label.
NEON = (61, 255, 110)          # skeleton line / joint fill
NEON_DIM = (30, 190, 80)       # the glow underlay
ACCENT = (36, 87, 197)         # the UI accent, kept for callers that want it
HALO = (14, 17, 22)            # under leaders and behind the corrected-joint ring
# status/good/warn/bad as text · line · tint -- each text AA on its own tint
GOOD_TEXT, GOOD_LINE, GOOD_TINT = (20, 83, 42), (46, 125, 58), (213, 235, 217)
WARN_TEXT, WARN_LINE, WARN_TINT = (107, 78, 6), (183, 121, 31), (247, 234, 200)
BAD_TEXT, BAD_LINE, BAD_TINT = (126, 22, 17), (197, 34, 31), (246, 217, 214)
AMBER = WARN_LINE              # legacy names for the two warning shades
ROSE = BAD_LINE
CHIP_BG = (255, 255, 255)      # a chip is a solid white card
CHIP_EDGE = (20, 24, 31)       # bordered in ink/1 unless a status line takes over
CHIP_DARK = (20, 24, 31)       # the header badge and title plates stay dark
INK = (20, 24, 31)             # chip label text (ink/1)
INK_SOFT = (91, 100, 112)      # secondary text (ink/3)
INK_INVERSE = (242, 244, 247)  # text on the dark badge
LEADER = (255, 255, 255)       # leader line, over a halo
SHADOW = (20, 24, 31)          # shadow/on-footage: 0 2 6 at ~28%

# Shapes drawn on the footage -- arcs, rings, the header value -- take the
# status LINE. Text on a chip takes the status TEXT (AA on the chip's tint).
STATUS_COLORS = {"good": GOOD_LINE, "warn": WARN_LINE, "bad": BAD_LINE, "muted": INK_SOFT}
STATUS_TEXT = {"good": GOOD_TEXT, "warn": WARN_TEXT, "bad": BAD_TEXT, "muted": INK_SOFT}
STATUS_TINT = {"good": GOOD_TINT, "warn": WARN_TINT, "bad": BAD_TINT}


def _bgr(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """RGB -> BGR for OpenCV calls."""
    return (rgb[2], rgb[1], rgb[0])


def status_for(
    value: float, opt_min: float, opt_max: float, *, min_margin: float = 3.0,
) -> str:
    """Zone for a measured value: good | warn | bad.

    Warning margin = max(10% of the optimal width, ``min_margin``) -- the same
    rule the backend classifier and the web UI use, so the overlay colour agrees
    with the score and the coach notes.

    ``min_margin`` defaults to 3.0, which suits degrees. Pass a smaller floor for
    non-degree metrics (e.g. a pelvic ratio of 2.0-4.0, where a 3.0 floor would
    swallow the whole scale and call everything "warn").
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "muted"
    margin = max((opt_max - opt_min) * 0.10, min_margin)
    if opt_min <= value <= opt_max:
        return "good"
    if (opt_min - margin) <= value <= (opt_max + margin):
        return "warn"
    return "bad"


@lru_cache(maxsize=32)
def _font(bold: bool, size: int) -> Any:
    """Load (and cache) a bundled TTF at a given size.

    Falls back to PIL's bitmap default if the asset is missing so a packaging
    slip degrades the look instead of crashing the render.
    """
    from PIL import ImageFont

    path = FONT_BOLD if bold else FONT_REGULAR
    try:
        return ImageFont.truetype(str(path), size)
    except Exception as e:  # noqa: BLE001
        logger.warning("OVERLAY_FONT_FALLBACK", path=str(path), err=str(e))
        return ImageFont.load_default()


def text_size(text: str, bold: bool, size: int) -> tuple[int, int]:
    """Pixel (w, h) of ``text`` in the bundled font."""
    f = _font(bold, size)
    box = f.getbbox(text)
    return (box[2] - box[0], box[3] - box[1])


# --- render canvas --------------------------------------------------------

# Everything below is authored for a frame around 900 px wide. Chip text has
# hard minimum sizes (a 13 px label, a 22 px value) because below that it stops
# being readable at all -- so on a SMALL image the type does not shrink with
# the picture. A frame cropped out of a video or a phone screenshot can be
# ~300 px across, where one metric chip spans half the width, the leader
# offsets push chips off the edge, and the header collides with its own
# right-hand title.
#
# Shrinking the type to fit just trades unreadable-because-clipped for
# unreadable-because-tiny. Upscale the canvas instead and draw at the size the
# design was built for: the photo is soft either way (it was already low
# resolution -- that is what the low-resolution warning is for), but the
# annotation, which is the part the athlete actually reads, comes out clean.
RENDER_MIN_WIDTH = 900
RENDER_MIN_SHORT_SIDE = 720
RENDER_MAX_UPSCALE = 4.0
# Ceiling on the long side of the ANNOTATED render. Nothing to do with
# measurement -- landmarks come from the original pixels either way -- and
# everything to do with the payload: the annotated image is returned inline as
# a base64 data URI on a synchronous request, and a full-size phone photo
# (3024x4032) encodes to a ~15 MB data URI. At this ceiling the same photo is
# ~4 MB, and a frame straight off a phone (1080x1920) is untouched.
RENDER_MAX_LONG_SIDE = 2200


def fit_render_canvas(cv2_mod: Any, image: Any) -> Any:
    """Resize a frame into the size band the overlay geometry is drawn for.

    Scales small frames UP to the design size, and oversized ones DOWN to
    ``RENDER_MAX_LONG_SIDE``. Anything already in the band is returned as the
    ORIGINAL array, so callers must not assume they got a copy.
    """
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return image
    # How much this frame needs to grow to reach the design size; <= 1 for any
    # frame that is already big enough, which max(..., 1.0) flattens to "leave
    # it alone" before the two ceilings get a say.
    upscale = max(RENDER_MIN_WIDTH / w, RENDER_MIN_SHORT_SIDE / min(w, h))
    factor = min(
        max(upscale, 1.0),
        RENDER_MAX_UPSCALE,                     # do not blow up a thumbnail
        RENDER_MAX_LONG_SIDE / max(w, h),       # payload ceiling
    )
    if 0.99 <= factor <= 1.01:
        return image
    return cv2_mod.resize(
        image, (max(1, round(w * factor)), max(1, round(h * factor))),
        interpolation=(
            cv2_mod.INTER_LANCZOS4 if factor > 1 else cv2_mod.INTER_AREA
        ),
    )


# --- skeleton -------------------------------------------------------------

# Stroke weights of the DELIVERED skeleton, in pixels of the frame the athlete
# actually looks at.
#
# "Delivered" is the load-bearing word. Both renderers draw at one size and hand
# the result on at another: the overlay video is drawn on the display crop and
# then encoded down to a ~720p long edge, the keyframe still is drawn on the
# full frame and then shrunk to 720 wide. Scaling the stroke against the surface
# being drawn on therefore says nothing about what the rider sees -- and it was
# how a crop narrower than the 900 px design canvas ended up pinned to the
# minimum weight and then shaved another 12% by the encoder, i.e. the hairline
# skeleton that made the video look like a different product from the still.
SKELETON_LINE_PX = 3.0
SKELETON_DOT_PX = 4.5


def skeleton_weights(
    width: int, height: int, *, out_scale: float = 1.0,
) -> tuple[int, int]:
    """``(line_w, dot_r)`` to draw with, given a later resize of ``out_scale``.

    ``out_scale`` is the factor whatever happens after this render will apply
    (the ffmpeg downscale, the keyframe's resize); pass 1.0 when the drawn
    pixels are the delivered ones. The weights are pre-divided by it, so the
    stroke lands on the target regardless of how far the frame is scaled after.
    """
    out_scale = max(0.05, min(1.0, out_scale or 1.0))
    delivered_long = max(width, height, 1) * out_scale
    # A phone-sized overlay (~1280 long edge) is the design target; below it the
    # weights ease off, above it they grow, both within reach of the target.
    sk = max(0.75, min(1.6, delivered_long / 1280))
    return (
        max(2, round(SKELETON_LINE_PX * sk / out_scale)),
        max(3, round(SKELETON_DOT_PX * sk / out_scale)),
    )


# The glow is built on a reduced-resolution copy of the bones and scaled back
# up. It is a soft blur -- there is nothing in it above this resolution to
# preserve -- and doing it at full size costs ~13 ms a frame on a 1080p clip,
# which is the whole reason the video path used to go without it and ended up
# looking like a different product from the still.
GLOW_LAYER_LONG_EDGE = 480
GLOW_BLUR_SIGMA = 6.0          # in units of the design canvas, scaled with it


def draw_glow_skeleton(
    cv2_mod: Any,
    frame: Any,
    segments: list[tuple[tuple[int, int], tuple[int, int]]],
    dots: list[tuple[int, int]],
    *,
    glow: bool = True,
    line_w: int = 2,
    dot_r: int = 4,
) -> None:
    """Draw the neon skeleton with its soft glow, in place.

    The glow is a blurred copy of the bones screened back over the frame --
    one blur for the whole skeleton, not per bone, and built small (see
    :data:`GLOW_LAYER_LONG_EDGE`), so it is affordable on every frame of a
    clip rather than only on a one-off still.
    """
    if not segments and not dots:
        return

    if glow:
        h, w = frame.shape[:2]
        # Draw the glow small, blur it there, scale it back. `f` <= 1 always:
        # a frame already smaller than the glow canvas is left at its own size.
        f = min(1.0, GLOW_LAYER_LONG_EDGE / max(w, h, 1))
        gw, gh = max(1, int(round(w * f))), max(1, int(round(h * f)))
        layer = np.zeros((gh, gw, frame.shape[2]), dtype=frame.dtype)
        gw_line = max(1, int(round((line_w + 5) * f)))
        gr_dot = max(1, int(round((dot_r + 3) * f)))
        for (a, b) in segments:
            cv2_mod.line(
                layer, (int(a[0] * f), int(a[1] * f)), (int(b[0] * f), int(b[1] * f)),
                _bgr(NEON_DIM), gw_line, cv2_mod.LINE_AA,
            )
        for p in dots:
            cv2_mod.circle(
                layer, (int(p[0] * f), int(p[1] * f)), gr_dot,
                _bgr(NEON_DIM), -1, cv2_mod.LINE_AA,
            )
        sigma = max(1.0, GLOW_BLUR_SIGMA * f * max(1.0, w / 900))
        layer = cv2_mod.GaussianBlur(layer, (0, 0), sigmaX=sigma, sigmaY=sigma)
        if (gw, gh) != (w, h):
            layer = cv2_mod.resize(layer, (w, h), interpolation=cv2_mod.INTER_LINEAR)
        # screen-ish blend: keep the brighter of frame/glow so it never darkens
        cv2_mod.max(frame, layer, dst=frame)

    for (a, b) in segments:
        cv2_mod.line(frame, a, b, _bgr(NEON), line_w, cv2_mod.LINE_AA)
    for p in dots:
        cv2_mod.circle(frame, p, dot_r, _bgr(NEON), -1, cv2_mod.LINE_AA)
        cv2_mod.circle(frame, p, dot_r, _bgr((250, 255, 250)), 1, cv2_mod.LINE_AA)


def draw_corrected_marks(
    cv2_mod: Any, frame: Any, points: list[tuple[int, int]], *, r: int = 9,
) -> None:
    """Ring a joint the athlete placed by hand.

    Drawn OVER the skeleton dot, hollow and doubled, so it reads as a different
    kind of mark from a detected point at a glance: this one is a statement by
    a person, and anyone reading the picture -- the athlete, a coach, an expert
    reviewer -- is entitled to know which points those are.
    """
    for p in points:
        cv2_mod.circle(frame, p, r, _bgr(NEON), 2, cv2_mod.LINE_AA)
        cv2_mod.circle(frame, p, r + 3, _bgr((250, 255, 250)), 1, cv2_mod.LINE_AA)


def draw_hip_over_bb(
    cv2_mod: Any, frame: Any, bb: tuple[int, int], hip: tuple[int, int],
    angle_deg: float, facing: int, *, scale: float = 1.0,
) -> None:
    """The hip-over-crank reading on the footage: the crank axle ringed, the
    line up to the hip, a level stub on the rider's back side and the angle
    between them. Drawn in the correction colour: the axle is a point a
    person placed, not one the model found.
    """
    ax, ay = bb
    hx, hy = hip
    r = max(7, int(9 * scale))
    stub = max(40, int(70 * scale))
    # Ground stub: backwards from the axle, where the angle is read.
    bx = ax - facing * stub
    cv2_mod.line(frame, (bx, ay), (ax, ay), _bgr(HALO), max(3, int(5 * scale)), cv2_mod.LINE_AA)
    cv2_mod.line(frame, (bx, ay), (ax, ay), _bgr(LEADER), max(1, int(2 * scale)), cv2_mod.LINE_AA)
    cv2_mod.line(frame, (ax, ay), (hx, hy), _bgr(HALO), max(4, int(7 * scale)), cv2_mod.LINE_AA)
    cv2_mod.line(frame, (ax, ay), (hx, hy), _bgr(AMBER), max(2, int(3 * scale)), cv2_mod.LINE_AA)
    # The arc between them, at the axle. OpenCV angles run clockwise with y
    # down; "up and back" from the axle is the arc from the stub to the line.
    start = 180 if facing > 0 else 0
    sweep = angle_deg if facing > 0 else -angle_deg
    cv2_mod.ellipse(frame, (ax, ay), (stub // 2, stub // 2), 0, start, start + sweep,
                    _bgr(HALO), max(3, int(5 * scale)), cv2_mod.LINE_AA)
    cv2_mod.ellipse(frame, (ax, ay), (stub // 2, stub // 2), 0, start, start + sweep,
                    _bgr(AMBER), max(1, int(2 * scale)), cv2_mod.LINE_AA)
    cv2_mod.circle(frame, (ax, ay), r, _bgr(AMBER), 2, cv2_mod.LINE_AA)
    cv2_mod.circle(frame, (ax, ay), r + 3, _bgr((250, 255, 250)), 1, cv2_mod.LINE_AA)
    cv2_mod.circle(frame, (ax, ay), 2, _bgr(AMBER), -1, cv2_mod.LINE_AA)


def draw_leader(
    cv2_mod: Any, frame: Any,
    joint: tuple[int, int], anchor: tuple[int, int],
    color_rgb: tuple[int, int, int],
) -> None:
    """Thin leader line from a label chip to its joint, with an anchor ring.

    Drawn on a halo like the bones, so it reads on a pale path as well as on
    a dark garage.
    """
    cv2_mod.line(frame, joint, anchor, _bgr(HALO), 3, cv2_mod.LINE_AA)
    cv2_mod.line(frame, joint, anchor, _bgr(LEADER), 1, cv2_mod.LINE_AA)
    cv2_mod.circle(frame, joint, 6, _bgr(HALO), 3, cv2_mod.LINE_AA)
    cv2_mod.circle(frame, joint, 5, _bgr(color_rgb), 1, cv2_mod.LINE_AA)
    cv2_mod.circle(frame, joint, 2, _bgr(color_rgb), -1, cv2_mod.LINE_AA)


# The speed gradient -- the app's one stripe (tokens.css --g-speed): blue
# running through violet into coral. Drawn on the images that leave the app
# (the kinogram, the wordmark plate on the overlay) so they carry the same
# signature as the share card. Never a status colour.
SPEED_STOPS = ((36, 87, 197), (106, 90, 200), (241, 85, 63))


def speed_gradient(width: int) -> np.ndarray:
    """RGB row of ``width`` pixels along the speed gradient, uint8 (width, 3)."""
    width = max(1, int(width))
    t = np.linspace(0.0, 1.0, width)
    a, b, c = (np.array(s, dtype=np.float32) for s in SPEED_STOPS)
    left = a[None, :] + (b - a)[None, :] * np.clip(t / 0.45, 0, 1)[:, None]
    right = b[None, :] + (c - b)[None, :] * np.clip((t - 0.45) / 0.55, 0, 1)[:, None]
    row = np.where((t < 0.45)[:, None], left, right)
    return np.clip(row + 0.5, 0, 255).astype(np.uint8)


def draw_speed_rule(frame: np.ndarray, x0: int, x1: int, y: int, thickness: int = 3) -> None:
    """Paint the speed gradient as a horizontal rule on a BGR frame, in place."""
    h, w = frame.shape[:2]
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    y0, y1 = max(0, int(y)), min(h, int(y) + max(1, int(thickness)))
    if x1 <= x0 or y1 <= y0:
        return
    row = speed_gradient(x1 - x0)[:, ::-1]          # RGB -> BGR
    frame[y0:y1, x0:x1] = row[None, :, :]


# --- PIL chip layer -------------------------------------------------------

def _ink_boxes(alpha: np.ndarray, gap: int = 8) -> list[tuple[int, int, int, int]]:
    """Boxes (x1, y1, x2, y2) covering every non-transparent pixel of ``alpha``.

    One box per band of inked rows (bands closer than ``gap`` rows merge), cut
    to that band's own columns: the header at the top and the wordmark at the
    bottom stay two small boxes instead of one that spans the frame.
    """
    rows = np.flatnonzero(alpha.any(axis=1))
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) > gap)
    starts = np.concatenate(([rows[0]], rows[breaks + 1]))
    ends = np.concatenate((rows[breaks], [rows[-1]])) + 1
    boxes = []
    for y1, y2 in zip(starts.tolist(), ends.tolist()):
        cols = np.flatnonzero(alpha[y1:y2].any(axis=0))
        boxes.append((int(cols[0]), y1, int(cols[-1]) + 1, y2))
    return boxes


class ChipLayer:
    """Batches every chip/text draw into ONE PIL round-trip per frame.

    Converting BGR->PIL->BGR is the expensive part, so callers stage all chips
    then :meth:`flush` once. Usage::

        layer = ChipLayer(frame)
        layer.metric_chip((x, y), "TRUNK ANGLE", "9", "good")
        layer.header((10, 10), "BIKE", "77/100", "Good", "good")
        frame = layer.flush()
    """

    def __init__(self, frame: Any):
        self._frame = frame
        self._h, self._w = frame.shape[:2]
        self._ops: list[tuple[str, tuple, dict]] = []
        self._taken: list[tuple[int, int, int, int]] = []   # placed chip rects

    # -- staging ---------------------------------------------------------
    @staticmethod
    def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 3) -> bool:
        return not (
            a[2] + pad <= b[0] or a[0] >= b[2] + pad
            or a[3] + pad <= b[1] or a[1] >= b[3] + pad
        )

    def _place(self, rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        """Nudge a chip vertically until it clears every chip already staged.

        Tries alternating up/down offsets so a crowded joint (e.g. head vs trunk)
        doesn't end up with one chip painted over another's value.
        """
        h = rect[3] - rect[1]
        step = h + 4
        for k in range(0, 7):
            for sign in ((0,) if k == 0 else (-1, 1)):
                cand = (rect[0], rect[1] + sign * step * k,
                        rect[2], rect[3] + sign * step * k)
                # A nudge that clears a neighbour by leaving the frame has not
                # solved anything -- the chip is just unreadable somewhere else.
                if cand[1] < 2 or cand[3] > self._h - 2:
                    continue
                if not any(self._overlaps(cand, t) for t in self._taken):
                    self._taken.append(cand)
                    return cand
        self._taken.append(rect)
        return rect

    def metric_chip(
        self, anchor: tuple[int, int], label: str, value: str, status: str,
        *, scale: float = 1.0, align: str = "left",
    ) -> tuple[int, int, int, int]:
        """Stage a dark rounded chip: LABEL + big coloured value.

        ``anchor`` is the chip's left-middle (or right-middle when
        ``align='right'``). The chip is nudged vertically if it would collide
        with one already staged. Returns the final rect (x1, y1, x2, y2).
        """
        lab_s = max(9, int(13 * scale))
        val_s = max(13, int(22 * scale))
        pad_x, pad_y, gap = int(10 * scale), int(7 * scale), int(8 * scale)

        lw, lh = text_size(label, False, lab_s)
        vw, vh = text_size(value, True, val_s)
        w = pad_x * 2 + lw + gap + vw
        h = pad_y * 2 + max(lh, vh)

        x = anchor[0] - w if align == "right" else anchor[0]
        y = anchor[1] - h // 2
        # Callers clamp the ANCHOR into the frame, which is not the same thing
        # as clamping the chip: a left-aligned chip anchored near the right
        # edge still runs off it, and that is how "KNEE ANGLE" ended up as
        # "KNEE" with the number outside the picture. Clamp the whole rect.
        x = max(2, min(x, self._w - w - 2)) if self._w > w + 4 else 2
        y = max(2, min(y, self._h - h - 2)) if self._h > h + 4 else 2
        rect = self._place((x, y, x + w, y + h))
        self._ops.append(("chip", (rect, label, value, status, lab_s, val_s, pad_x, gap), {}))
        return rect

    def header(
        self, at: tuple[int, int], sport: str, score: str, grade: str, status: str,
        *, right_text: str | None = None, frame_w: int = 0, scale: float = 1.0,
    ) -> None:
        """Stage the top header: 'BIKE: 77/100 · Good' (+ optional right title).

        Stage this BEFORE the metric chips: it reserves its band across the top
        of the frame so no chip is placed underneath it.
        """
        h = int(21 * scale) + int(9 * scale) * 2 + 4
        band = (0, at[1] - 2, frame_w or at[0] + 400, at[1] + h + 2)
        self._taken.append(band)   # keep chips out of the header strip
        self._ops.append(("header", (at, sport, score, grade, status, right_text, frame_w, scale), {}))

    def brand(self, at: tuple[int, int], main: str, sub: str, *, scale: float = 1.0) -> None:
        """Stage the bottom-right wordmark.

        Chips staged AFTER it keep out of its corner: a runner's front foot
        lands there, and the ankle chip was painted under the mark. Stage it
        before the chips where that matters (the photo does).
        """
        tw, th = text_size(main, True, max(12, int(19 * scale)))
        dot, pad = max(2, int(3 * scale)), int(6 * scale)
        self._taken.append((at[0] - tw - dot * 2 - pad * 2 - 2, at[1] - th - pad,
                            at[0] + pad, at[1] + pad + (int(12 * scale) if sub else 0)))
        self._ops.append(("brand", (at, main, sub, scale), {}))

    def caption(
        self, at: tuple[int, int], text: str,
        *, scale: float = 1.0, align: str = "left", status: str = "ink",
        plate: bool = True,
    ) -> tuple[int, int, int, int]:
        """Stage a title plate -- bold text on an optional dark rounded slab.

        Unlike :meth:`metric_chip` this is one string with no value half, for
        naming a thing rather than measuring it (the kinogram's per-tile
        position titles). ``at`` is the plate's left-top corner, or right-top
        when ``align='right'``. Captions do NOT participate in the collision
        nudge: they title a fixed region and moving one would detach it from
        what it names.

        ``status`` accepts the usual good/warn/bad/muted keys; anything else
        (the ``"ink"`` default) paints the plain bright label colour.
        """
        size = max(10, int(15 * scale))
        pad_x, pad_y = int(9 * scale), int(5 * scale)
        tw, th = text_size(text, True, size)
        w = pad_x * 2 + tw
        h = pad_y * 2 + max(th, size)
        x = at[0] - w if align == "right" else at[0]
        y = at[1]
        x = max(1, min(x, self._w - w - 1)) if self._w > w + 2 else 1
        y = max(1, min(y, self._h - h - 1)) if self._h > h + 2 else 1
        rect = (x, y, x + w, y + h)
        self._taken.append(rect)   # metric chips route around the title
        self._ops.append(("caption", (rect, text, status, size, pad_x, plate), {}))
        return rect

    # -- render ----------------------------------------------------------
    def flush(self) -> Any:
        """Render every staged op and return the new BGR frame."""
        if not self._ops:
            return self._frame

        from PIL import Image, ImageDraw

        h, w = self._frame.shape[:2]
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)

        for kind, args, _ in self._ops:
            if kind == "chip":
                self._render_chip(d, *args)
            elif kind == "header":
                self._render_header(d, *args)
            elif kind == "brand":
                self._render_brand(d, *args)
            elif kind == "caption":
                self._render_caption(d, *args)

        # Composite only where the layer has ink. The chips, header and brand
        # cover a few percent of a 1080x1920 frame, and converting the whole
        # frame BGR -> RGBA -> RGB -> BGR for them was ~10 s of a 25 s overlay
        # render (503 frames). Where the layer is transparent alpha_composite
        # returns the base unchanged, so this is pixel-identical: the bands
        # below are the rows that hold ink, each cut to its own columns.
        out = self._frame.copy()
        for x1, y1, x2, y2 in _ink_boxes(np.asarray(layer.getchannel("A"))):
            base = Image.fromarray(np.ascontiguousarray(out[y1:y2, x1:x2, ::-1])).convert("RGBA")
            part = Image.alpha_composite(base, layer.crop((x1, y1, x2, y2))).convert("RGB")
            out[y1:y2, x1:x2] = np.asarray(part)[:, :, ::-1]
        return out

    # -- painters --------------------------------------------------------
    @staticmethod
    def _shadow(d, rect) -> None:
        """shadow/on-footage: 0 2 6 at ~28%, as two soft steps under the card."""
        x1, y1, x2, y2 = rect
        d.rounded_rectangle((x1 - 1, y1 + 2, x2 + 1, y2 + 4), radius=3, fill=SHADOW + (34,))
        d.rounded_rectangle((x1, y1 + 2, x2, y2 + 2), radius=2, fill=SHADOW + (48,))

    @staticmethod
    def _render_chip(d, rect, label, value, status, lab_s, val_s, pad_x, gap) -> None:
        """A solid card on a 2 px radius: white (or the status tint), bordered
        in ink or the status line, the label in ink and the value in the
        status text colour. Never a transparent label over footage."""
        x1, y1, x2, y2 = rect
        ChipLayer._shadow(d, rect)
        tint = STATUS_TINT.get(status, CHIP_BG)
        edge = STATUS_COLORS.get(status, CHIP_EDGE) if status in STATUS_TINT else CHIP_EDGE
        d.rounded_rectangle(rect, radius=2, fill=tint + (255,), outline=edge + (255,), width=1)

        lab_f, val_f = _font(False, lab_s), _font(True, val_s)
        cy = (y1 + y2) // 2
        lx = x1 + pad_x
        d.text((lx, cy), label, font=lab_f, fill=INK + (255,), anchor="lm")
        lw = lab_f.getbbox(label)[2] - lab_f.getbbox(label)[0]
        d.text((lx + lw + gap, cy), value, font=val_f,
               fill=STATUS_TEXT.get(status, INK) + (255,), anchor="lm")

    @staticmethod
    def _render_header(d, at, sport, score, grade, status, right_text, frame_w, scale) -> None:
        s_lab = max(13, int(21 * scale))
        s_val = max(13, int(21 * scale))
        pad_x, pad_y = int(14 * scale), int(9 * scale)

        lab = f"{sport}: "
        tail = f" · {grade}" if grade else ""
        lab_f, val_f = _font(True, s_lab), _font(True, s_val)
        lw = lab_f.getbbox(lab)[2] - lab_f.getbbox(lab)[0]
        vw = val_f.getbbox(score)[2] - val_f.getbbox(score)[0]
        tw = lab_f.getbbox(tail)[2] - lab_f.getbbox(tail)[0] if tail else 0
        h = pad_y * 2 + s_val + 4
        w = pad_x * 2 + lw + vw + tw

        x, y = at
        # The score badge stays a dark plate: it is the one label that is not
        # a measurement at a joint, and it is read against the frame's corner.
        d.rounded_rectangle((x, y, x + w, y + h), radius=2,
                            fill=CHIP_DARK + (230,), outline=None)
        cy = y + h // 2
        d.text((x + pad_x, cy), lab, font=lab_f, fill=INK_INVERSE + (255,), anchor="lm")
        d.text((x + pad_x + lw, cy), score, font=val_f,
               fill=INK_INVERSE + (255,), anchor="lm")
        if tail:
            d.text((x + pad_x + lw + vw, cy), tail, font=lab_f,
                   fill=(198, 204, 214, 255), anchor="lm")

        if right_text and frame_w:
            rf = _font(True, max(11, int(17 * scale)))
            rw = rf.getbbox(right_text)[2] - rf.getbbox(right_text)[0]
            margin = int(18 * scale)
            # On a narrow frame the title and the score chip want the same
            # pixels, and the title is the expendable one -- drop it rather
            # than paint "RUNNING PROFILE" through "RUN: 69/100 · Fair".
            if frame_w - margin - rw >= x + w + int(12 * scale):
                tw_pad = int(8 * scale)
                d.rounded_rectangle(
                    (frame_w - margin - rw - tw_pad, cy - int(12 * scale),
                     frame_w - margin + tw_pad, cy + int(12 * scale)),
                    radius=2, fill=CHIP_DARK + (190,),
                )
                d.text((frame_w - margin, cy), right_text, font=rf,
                       fill=(198, 204, 214, 255), anchor="rm")

    @staticmethod
    def _render_caption(d, rect, text, status, size, pad_x, plate) -> None:
        x1, y1, x2, y2 = rect
        if plate:
            d.rounded_rectangle(rect, radius=2, fill=CHIP_DARK + (230,), outline=None)
        d.text((x1 + pad_x, (y1 + y2) // 2), text, font=_font(True, size),
               fill=(STATUS_COLORS.get(status, INK_INVERSE) if status in STATUS_COLORS else INK_INVERSE) + (255,),
               anchor="lm")

    @staticmethod
    def _render_brand(d, at, main, sub, scale) -> None:
        """The wordmark on a 72% ink scrim: letters inverse, the coral dot unchanged."""
        mf = _font(True, max(12, int(19 * scale)))
        sf = _font(False, max(8, int(10 * scale)))
        x, y = at
        dot = max(2, int(3 * scale))
        tw = mf.getbbox(main)[2] - mf.getbbox(main)[0]
        th = mf.getbbox(main)[3] - mf.getbbox(main)[1]
        pad = int(6 * scale)
        left, bottom = x - tw - dot * 2 - pad * 2 - 2, y + pad + (int(12 * scale) if sub else 0)
        d.rounded_rectangle((left, y - th - pad, x + pad, bottom), radius=2, fill=CHIP_DARK + (184,))
        d.text((x - dot * 2 - 2, y), main, font=mf, fill=INK_INVERSE + (255,), anchor="rs")
        d.ellipse((x - dot * 2, y - th + dot, x, y - th + dot * 3), fill=(241, 85, 63, 255))
        if sub:
            d.text((x, y + int(12 * scale)), sub, font=sf, fill=(198, 204, 214, 210), anchor="rs")
        # The speed gradient along the bottom edge of the plate: the app's one
        # stripe, on every frame that leaves it.
        rule = speed_gradient(x + pad - left)
        for i, (r, g, b) in enumerate(rule.tolist()):
            d.line((left + i, bottom - 1, left + i, bottom), fill=(r, g, b, 255))


__all__ = [
    "NEON", "AMBER", "ROSE", "STATUS_COLORS", "STATUS_TEXT", "STATUS_TINT", "ACCENT", "HALO",
    "status_for", "text_size", "draw_glow_skeleton", "draw_leader", "ChipLayer",
    "draw_corrected_marks", "skeleton_weights", "FONT_REGULAR", "FONT_BOLD",
    "speed_gradient", "draw_speed_rule", "SPEED_STOPS",
]
