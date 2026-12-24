"""The coach behind a Full account: a name, a mark, a library of cues.

A Full subscriber who coaches hands these reports to athletes. What the
report lacked was the coach: it said Flapp at the top and nothing about who
read it, and every note the coach wanted to add lived in a message beside
the link. This is the account-level half of that -- who the coach is and the
phrases they reach for -- while the note on each report lives on the
analysis entry itself (``Analysis.data.coachNote``), where the report is.

One row per user, JSON inside: the fields are a handful of strings and one
small image, and their shape will move faster than a schema should. A new
table rather than a column on ``users``: ``create_all`` builds it on any
database, and the users table's hand-written migration list is exactly the
kind of thing that took production down for an afternoon once.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import JSON, BigInteger, ForeignKey, Integer
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base

MAX_NAME_CHARS = 60
MAX_TAGLINE_CHARS = 120
MAX_CUES = 40
MAX_CUE_CHARS = 200
# A mark, not a poster: the printed header shows it ~48 px tall. Resized
# client-side before upload; this is the ceiling the server holds.
MAX_LOGO_BYTES = 200 * 1024
LOGO_PREFIXES = ("data:image/png;base64,", "data:image/jpeg;base64,", "data:image/webp;base64,")


# The coach's own GO / NO-GO grid. Bounded on both sides: below 200 px the pose
# model mixes up the legs whatever the bar says (tracking_diagnostics measured
# it), and a NO-GO bar above 600 px refuses clips the analysis reads well.
CAPTURE_TINY_RANGE = (200, 600)
CAPTURE_SMALL_RANGE = (200, 800)


def clean_capture(raw: dict | None) -> dict | None:
    """The grid as stored, or None for "the standard bars". Raises ValueError
    on a size that is out of range or a warning bar under the NO-GO bar."""
    if not raw:
        return None
    tiny, small = int(raw["tiny_px"]), int(raw["small_px"])
    if not CAPTURE_TINY_RANGE[0] <= tiny <= CAPTURE_TINY_RANGE[1]:
        raise ValueError(f"The NO-GO size must be {CAPTURE_TINY_RANGE[0]}-{CAPTURE_TINY_RANGE[1]} px.")
    if not CAPTURE_SMALL_RANGE[0] <= small <= CAPTURE_SMALL_RANGE[1]:
        raise ValueError(f"The warning size must be {CAPTURE_SMALL_RANGE[0]}-{CAPTURE_SMALL_RANGE[1]} px.")
    if small < tiny:
        raise ValueError("The warning size can't be below the NO-GO size.")
    return {"tiny_px": tiny, "small_px": small, "drive_side": bool(raw.get("drive_side", True))}


# A fitter's own reference bands, set on the Workbench board
# (docs/WORKBENCH_PLAN_RU.md, W3). Stored inside the profile blob as
# ``{position: {reading: [lo, hi]}}`` -- a JSON column, so no migration, and
# the board is the only thing that writes it.
#
# They never silently replace Flapp's band: the board shows both, and in a
# report an athlete reads the fitter's band is labelled with the fitter's name
# (Artur, 2026-12-19). A band nobody can trace to either a study or a named
# person is the one thing this must not produce.
FITTER_BAND_POSITIONS = frozenset({
    "road_hoods", "road_drops", "tt_aero", "triathlon", "casual",
})
FITTER_BAND_READINGS = frozenset({
    "knee_at_bdc", "knee_at_tdc", "hip_at_tdc", "hip_at_bdc", "trunk_angle_avg",
    "elbow_angle_avg", "shoulder_angle_avg", "forearm_tilt_avg",
})
# Degrees. Wide on purpose: the point is the fitter's judgement, not ours.
FITTER_BAND_MIN_DEG = 0.0
FITTER_BAND_MAX_DEG = 200.0
FITTER_BAND_MIN_WIDTH_DEG = 1.0


def clean_fitter_bands(raw: Any) -> dict[str, dict[str, list[float]]]:
    """``{position: {reading: [lo, hi]}}``, cleaned, or ValueError.

    Anything unrecognised is dropped rather than refused: the board sends the
    whole set it holds, and one stale reading name should not cost a fitter
    the rest of their bands.
    """
    out: dict[str, dict[str, list[float]]] = {}
    if not isinstance(raw, dict):
        raise ValueError("Bands must be given per position.")
    for position, readings in raw.items():
        if position not in FITTER_BAND_POSITIONS or not isinstance(readings, dict):
            continue
        kept: dict[str, list[float]] = {}
        for reading, band in readings.items():
            if reading not in FITTER_BAND_READINGS:
                continue
            if band is None:
                continue
            if not isinstance(band, (list, tuple)) or len(band) != 2:
                raise ValueError(f"The band for {reading} needs a low and a high.")
            try:
                lo, hi = float(band[0]), float(band[1])
            except (TypeError, ValueError):
                raise ValueError(f"The band for {reading} is not a pair of numbers.") from None
            if not (FITTER_BAND_MIN_DEG <= lo < hi <= FITTER_BAND_MAX_DEG):
                raise ValueError(
                    f"The band for {reading} must read low to high, "
                    f"between {FITTER_BAND_MIN_DEG:.0f} and {FITTER_BAND_MAX_DEG:.0f} degrees.",
                )
            if hi - lo < FITTER_BAND_MIN_WIDTH_DEG:
                raise ValueError(f"The band for {reading} is too narrow to grade against.")
            kept[reading] = [round(lo, 1), round(hi, 1)]
        if kept:
            out[position] = kept
    return out


class CoachProfile(Base):
    __tablename__ = "coach_profiles"

    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), primary_key=True,
    )
    updated_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # {name, tagline, logo (data URI), cues: [str]}
    data: Mapped[dict] = mapped_column(JSON, nullable=False)
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
