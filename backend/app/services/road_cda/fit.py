"""FIT bytes -> arrays. Records with power and speed, plus the lap-button laps."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np

SEMI = 180.0 / 2**31  # FIT semicircles -> degrees
MAX_FIT_BYTES = 15 * 1024 * 1024


class FitError(ValueError):
    """The file is not a FIT activity we can read."""


@dataclass
class Ride:
    t: np.ndarray        # s, epoch
    v: np.ndarray        # m/s
    p: np.ndarray        # W
    lat: np.ndarray      # deg, NaN where missing
    lon: np.ndarray
    alt: np.ndarray      # m, NaN where missing
    dist: np.ndarray     # m, device distance (wheel sensor when there is one), NaN where missing
    temp: np.ndarray     # deg C, NaN where missing
    laps: list[tuple[float, float]] = field(default_factory=list)  # (start, end), epoch s
    day: str | None = None  # ISO date of the first record (UTC)


def _num(x) -> float:
    return float("nan") if x is None else float(x)


def parse_fit(data: bytes) -> Ride:
    """Read a FIT activity. Raises FitError when it has no records with power and speed."""
    if not data or len(data) > MAX_FIT_BYTES:
        raise FitError("too_big" if data else "empty")
    try:
        import fitdecode
    except ImportError as e:  # pragma: no cover - dependency is pinned
        raise FitError("reader_missing") from e
    rows: list[tuple] = []
    lap_raw: list[tuple[float, float | None]] = []  # (start, elapsed s or None)
    day = None
    try:
        with fitdecode.FitReader(io.BytesIO(data), check_crc=fitdecode.CrcCheck.WARN) as fr:
            for f in fr:
                if not isinstance(f, fitdecode.FitDataMessage):
                    continue
                g = lambda n, f=f: f.get_value(n, fallback=None)  # noqa: E731
                if f.name == "record":
                    ts = g("timestamp")
                    v = g("enhanced_speed")
                    if v is None:
                        v = g("speed")
                    p = g("power")
                    if ts is None or v is None or p is None:
                        continue
                    if day is None:
                        day = ts.date().isoformat()
                    lat, lon = g("position_lat"), g("position_long")
                    alt = g("enhanced_altitude")
                    if alt is None:
                        alt = g("altitude")
                    rows.append((ts.timestamp(), float(v), float(p),
                                 _num(lat) * SEMI if lat is not None else float("nan"),
                                 _num(lon) * SEMI if lon is not None else float("nan"),
                                 _num(alt), _num(g("distance")), _num(g("temperature"))))
                elif f.name == "lap":
                    st = g("start_time")
                    if st is not None:
                        el = g("total_elapsed_time")
                        lap_raw.append((st.timestamp(), float(el) if el else None))
    except FitError:
        raise
    except Exception as e:  # fitdecode raises its own error types on a broken file
        raise FitError("unreadable") from e
    if len(rows) < 60:
        raise FitError("no_power")
    a = np.array(rows, float)
    o = np.argsort(a[:, 0], kind="stable")
    a = a[o]
    return Ride(t=a[:, 0], v=a[:, 1], p=a[:, 2], lat=a[:, 3], lon=a[:, 4], alt=a[:, 5],
                dist=a[:, 6], temp=a[:, 7], laps=_lap_spans(lap_raw, float(a[-1, 0])), day=day)


def _lap_spans(raw: list[tuple[float, float | None]], ride_end: float) -> list[tuple[float, float]]:
    """(start, end) per lap. A lap ends where the next starts: some Garmins write every
    lap's own timestamp as the ride's start, so it is not trusted; the elapsed time
    only shortens a lap (a pause before the next press)."""
    starts = sorted({s for s, _ in raw})
    el = {s: e for s, e in raw}
    out = []
    for i, s in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else ride_end
        e = el.get(s)
        if e and s + e < end:
            end = s + e
        if end > s:
            out.append((s, end))
    return out
