"""Out-and-back laps -> CdA per lap -> one setup's CdA, or setup B against setup A, with an error and a verdict.

Per lap, on the shared window [lo, hi] of one road coordinate s:

    out:  eta*sum(P dt) - dKE - m g (H(hi) - H(lo)) - m g Crr D = 0.5 rho CdA sum((v + w)^2 v dt)
    back: same with -w and the height step reversed

Two equations, two unknowns (CdA, w). ``calm`` adds them with w = 0: the
height steps cancel, so it needs no altimeter. The day's height profile H
comes from the barometer over every pass (each pass minus its own mean).

Error of a difference: the spread of repeated laps of one setup, pooled over
the setups, never below SD_FLOOR_PCT (four laps cannot prove a road is
quieter than any road we measured). Two laps per setup at least; a change is
real when it clears the 95 % Student-t band of its standard error, so few
laps need a bigger change. Laps needed for a change of a given size come from
the same band.

One setup (``mode="single"``): its CdA itself, so what cancels in a difference
does not. The band is the laps' own (95 % Student-t of the mean) and what we
assume, each as a 95 % range, added in quadrature: rolling resistance
+-CRR_PM, power meter +-POWER_PM_PCT, weight +-MASS_PM_KG, and air density
from how the temperature and pressure were known. Rolling resistance is
usually the biggest part: more laps do not shrink it.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import t as student_t

from app.models.cda import CDA_RANGE

from .fit import Ride

G = 9.80665
M_ROT = 1.4          # kg: rims and tyres as extra inertia
CRR = 0.005          # assumed; equal on every lap, so it cancels in a difference
ETA = 0.975          # drivetrain
RH = 0.5             # humidity when nothing better is known
MIN_LAPS = 2         # per setup
MAX_SD_PCT = 6.0     # lap-to-lap spread above this: the road was too noisy that day
SD_FLOOR_PCT = 1.5   # no road without an air sensor is quieter: 2-2.6 % per lap measured (2025-06-28, 2026-12-15)
MIN_KPH = 15.0       # slower than this inside the window = a stop or a slow-down
MAX_OFF_ROAD_M = 30.0
MIN_HALF_M = 800.0   # out-and-back half length
LABELS = ("A", "B")
MODES = ("compare", "single")
CRR_RANGE = (0.002, 0.012)
CRR_PM = 0.001        # 95 %: tyre, pressure and road surface not measured
POWER_PM_PCT = 2.0    # 95 %: a calibrated, zeroed power meter
MASS_PM_KG = 1.0      # 95 %: bottles, clothes, the scale
# air density, 95 %, by where the number came from
PRESSURE_PM_PCT = {"you": 0.3, "altitude": 2.0}   # weather moves sea-level pressure ~ +-20 hPa
TEMP_PM_C = {"you": 1.0, "device": 3.0, "assumed": 8.0}  # a head unit in the sun reads warm


class RoadTestError(ValueError):
    """The whole test cannot be read; ``code`` says why (the screen words it)."""

    def __init__(self, code: str, **info: Any):
        super().__init__(code)
        self.code = code
        self.info = info


# -- geometry ---------------------------------------------------------------

def _xy(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    r = 6371000.0
    return np.stack([np.radians(lon - lon0) * r * math.cos(math.radians(lat0)),
                     np.radians(lat - lat0) * r], 1)


def _gps_ok(ride: Ride, i: np.ndarray) -> np.ndarray:
    return i[~(np.isnan(ride.lat[i]) | np.isnan(ride.lon[i]))]


def _segments(ride: Ride) -> list[np.ndarray]:
    """Sample indices of each lap-button lap; the whole ride when there are none."""
    if ride.laps:
        segs = [np.nonzero((ride.t >= a) & (ride.t <= b))[0] for a, b in ride.laps]
    else:
        segs = [np.arange(len(ride.t))]
    return [s for s in segs if len(s) >= 60]


def _split_returns(ride: Ride, idx: np.ndarray, xy: np.ndarray, near_m=40.0, away_m=300.0) -> list[np.ndarray]:
    """One lap-button lap can hold several out-and-backs: cut it where the rider comes back to its start."""
    g = _gps_ok(ride, idx)
    if len(g) < 60:
        return [idx]
    d = np.hypot(*(xy[g] - xy[g[0]]).T)
    cuts, armed = [0], False
    for j in range(1, len(d)):
        if d[j] > away_m:
            armed = True
        elif armed and d[j] < near_m:
            k = j
            while k + 1 < len(d) and d[k + 1] <= d[k]:
                k += 1
            cuts.append(k)
            armed = False
    if len(cuts) < 2:
        return [idx]
    pos = [int(np.searchsorted(idx, g[c])) for c in cuts] + [len(idx)]
    parts = [idx[a:b + 1] for a, b in zip(pos[:-1], pos[1:]) if b - a >= 60]
    return parts or [idx]


def _shape(ride: Ride, idx: np.ndarray, xy: np.ndarray) -> dict[str, Any]:
    g = _gps_ok(ride, idx)
    if len(g) < 60:
        return {"kind": "no_gps", "half_m": 0.0}
    p = xy[g]
    from_start = np.hypot(*(p - p[0]).T)
    half = float(from_start.max())
    path = float(np.sum(np.hypot(*np.diff(p, axis=0).T)))
    end_gap = float(from_start[-1])
    if half < MIN_HALF_M:
        kind = "short"
    elif end_gap > max(200.0, 0.15 * half):
        kind = "one_way"
    elif path / half > 2.5:
        kind = "loop"
    else:
        kind = "out_and_back"
    return {"kind": kind, "half_m": half}


def candidate_laps(ride: Ride) -> list[dict[str, Any]]:
    """The laps a rider can label, in order, with what each looks like."""
    ok = ~(np.isnan(ride.lat) | np.isnan(ride.lon))
    if ok.sum() < 60:
        raise RoadTestError("no_gps")
    lat0, lon0 = float(np.nanmean(ride.lat)), float(np.nanmean(ride.lon))
    xy = _xy(np.nan_to_num(ride.lat, nan=lat0), np.nan_to_num(ride.lon, nan=lon0), lat0, lon0)
    out = []
    for seg in _segments(ride):
        for part in _split_returns(ride, seg, xy):
            sh = _shape(ride, part, xy)
            dt = np.clip(np.diff(ride.t[part]), 0, 5)
            out.append({
                "index": len(out),
                "start": float(ride.t[part[0]]), "end": float(ride.t[part[-1]]),
                "minutes": round(float(dt.sum()) / 60, 1),
                "km": round(float(np.sum(ride.v[part][1:] * dt)) / 1000, 2),
                "power": round(float(np.mean(ride.p[part]))),
                "kph": round(3.6 * float(np.mean(ride.v[part])), 1),
                "kind": sh["kind"],
                "half_km": round(sh["half_m"] / 1000, 2),
                "_idx": part,
            })
    return out


# -- physics ----------------------------------------------------------------

def air_density(temp_c: float, pressure_hpa: float, rel_humidity: float = RH) -> float:
    """Moist-air density, kg/m^3 (Tetens saturation pressure)."""
    T = temp_c + 273.15
    p_sat = 6.1078 * 10 ** (7.5 * temp_c / (temp_c + 237.3)) * 100.0
    p_v = rel_humidity * p_sat
    return (pressure_hpa * 100.0 - p_v) / (287.058 * T) + p_v / (461.495 * T)


def pressure_at(alt_m: float) -> float:
    """Standard-atmosphere station pressure, hPa. Weather moves it by ~2 %: absolute CdA only."""
    return 1013.25 * (1 - 2.25577e-5 * alt_m) ** 5.25588


def _legs(ride: Ride, idx: np.ndarray, xy: np.ndarray, ref: np.ndarray, sg: np.ndarray):
    """Project a lap on the reference road; split at the turnaround."""
    g = _gps_ok(ride, idx)
    p = xy[g]
    off = np.empty(len(g))
    s = np.empty(len(g))
    for a in range(0, len(g), 400):  # nearest reference point, in chunks
        d = np.hypot(p[a:a + 400, None, 0] - ref[None, :, 0], p[a:a + 400, None, 1] - ref[None, :, 1])
        k = d.argmin(1)
        off[a:a + 400] = d[np.arange(len(k)), k]
        s[a:a + 400] = sg[k]
    turn = int(np.hypot(*(p - p[0]).T).argmax())
    return g, s, off, turn


def _leg_slice(ride: Ride, g: np.ndarray, s: np.ndarray, part: np.ndarray, lo: float, hi: float, sgn: int):
    m = part[(s[part] >= lo) & (s[part] <= hi)]
    if len(m) < 20:
        return None
    j = g[m[0]: m[-1] + 1]
    sj = s[m[0]: m[-1] + 1]
    d = ride.dist[j]
    if np.all(np.isfinite(d)) and np.ptp(d) > 100:
        # device distance pinned to the road coordinate: smooth s, scaled to the GPS span
        c = np.polyfit(d - d[0], sj, 1)
        sj = np.polyval(c, d - d[0])
    return {"sgn": sgn, "t": ride.t[j], "v": ride.v[j], "p": ride.p[j], "alt": ride.alt[j], "s": sj}


def _terms(leg, mass: float, H, crr: float, eta: float):
    t, v, p, s = leg["t"], leg["v"], leg["p"], leg["s"]
    dt = np.clip(np.diff(t), 0, 5)
    vm, pm = 0.5 * (v[1:] + v[:-1]), p[1:]
    e = eta * np.sum(pm * dt) - 0.5 * (mass + M_ROT) * (v[-1] ** 2 - v[0] ** 2) - mass * G * (H(s[-1]) - H(s[0]))
    e -= mass * G * crr * np.sum(vm * dt)
    return float(e), vm, dt


def _solve(out, back, mass, rho, H, crr, eta):
    eo, vo, to = _terms(out, mass, H, crr, eta)
    eb, vb, tb = _terms(back, mass, H, crr, eta)
    f = lambda w: 0.5 * rho * np.sum((vo + w) ** 2 * vo * to)  # noqa: E731
    b = lambda w: 0.5 * rho * np.sum((vb - w) ** 2 * vb * tb)  # noqa: E731
    calm = (eo + eb) / (f(0) + b(0))
    try:
        w = brentq(lambda w: eo / f(w) - eb / b(w), -6, 6)
        pair = eo / f(w)
    except ValueError:
        w, pair = float("nan"), float("nan")
    return float(pair), float(w), float(calm)


# -- the test ---------------------------------------------------------------

def _pooled_sd_pct(groups: dict[str, list[float]]) -> tuple[float | None, int]:
    num = den = 0.0
    for xs in groups.values():
        if len(xs) >= 2:
            a = np.array(xs) / np.mean(xs)
            num += (len(a) - 1) * float(a.var(ddof=1))
            den += len(a) - 1
    return (100 * math.sqrt(num / den) if den else None), int(den)


def laps_needed(sd_pct: float, delta_pct: float, cap: int = 200) -> int | None:
    """Laps per setup (equal on both sides) for a change of this size to clear the same
    Student-t band the verdict uses; None past ``cap`` (not a road test)."""
    d = abs(delta_pct)
    for n in range(MIN_LAPS, cap + 1):
        if float(student_t.ppf(0.975, 2 * n - 2)) * sd_pct * math.sqrt(2 / n) <= d:
            return n
    return None


def analyse(ride: Ride, labels: dict[int, str], mass_kg: float, *, crr: float = CRR, eta: float = ETA,
            temp_c: float | None = None, pressure_hpa: float | None = None, mode: str = "compare") -> dict[str, Any]:
    """``labels`` maps a candidate lap's index to "A" or "B"; laps left out are not used.
    ``mode="single"``: every marked lap is the one setup (stored as "A")."""
    if not 40 <= mass_kg <= 200:
        raise RoadTestError("mass")
    if mode not in MODES:
        raise RoadTestError("mode")
    if not CRR_RANGE[0] <= crr <= CRR_RANGE[1]:
        raise RoadTestError("crr")
    single = mode == "single"
    names = ("A",) if single else LABELS
    if single:
        labels = {i: "A" for i, lab in labels.items() if lab in LABELS}
    laps = candidate_laps(ride)
    by_i = {c["index"]: c for c in laps}
    use = [(i, lab) for i, lab in sorted(labels.items()) if lab in names and i in by_i]
    rows: list[dict[str, Any]] = []
    for i, lab in use:
        c = by_i[i]
        rows.append({"index": i, "label": lab, "power": c["power"], "kph": c["kph"], "minutes": c["minutes"],
                     "status": "ok" if c["kind"] == "out_and_back" else c["kind"]})
    if single and not rows:
        raise RoadTestError("need_one")
    if not single and {r["label"] for r in rows} != set(LABELS):
        raise RoadTestError("need_both")

    lat0, lon0 = float(np.nanmean(ride.lat)), float(np.nanmean(ride.lon))
    xy = _xy(np.nan_to_num(ride.lat, nan=lat0), np.nan_to_num(ride.lon, nan=lon0), lat0, lon0)
    good = [r for r in rows if r["status"] == "ok"]
    if not good:
        raise RoadTestError("no_out_and_back")

    # reference road: the outbound half of the first good lap, every 5 m
    first = _gps_ok(ride, by_i[good[0]["index"]]["_idx"])
    p0 = xy[first]
    turn0 = int(np.hypot(*(p0 - p0[0]).T).argmax())
    ref = p0[: turn0 + 1]
    c = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ref, axis=0).T))])
    sg = np.arange(0, c[-1], 5.0)
    ref = np.stack([np.interp(sg, c, ref[:, j]) for j in (0, 1)], 1)

    proj = {}
    for r in good:
        g, s, off, turn = _legs(ride, by_i[r["index"]]["_idx"], xy, ref, sg)
        if float(np.median(off)) > MAX_OFF_ROAD_M:
            r["status"] = "other_road"
            continue
        proj[r["index"]] = (g, s, turn)
    good = [r for r in good if r["status"] == "ok"]
    if not good:
        raise RoadTestError("not_same_road")

    road = min(float(sg[-1]), *[float(np.max(s)) for _, s, _ in proj.values()])
    margin = min(300.0, 0.12 * road)
    lo, hi = margin, road - margin

    legs = {}
    for r in good:
        g, s, turn = proj[r["index"]]
        n = len(g)
        out = _leg_slice(ride, g, s, np.arange(0, turn), lo, hi, 1)
        back = _leg_slice(ride, g, s, np.arange(turn, n), lo, hi, -1)
        if out is None or back is None:
            r["status"] = "short"
            continue
        if 3.6 * min(out["v"].min(), back["v"].min()) < MIN_KPH:
            r["status"] = "stopped"
            continue
        legs[r["index"]] = (out, back)
        r["power"] = round(float(np.mean(np.concatenate([out["p"], back["p"]]))))
        r["kph"] = round(3.6 * float(np.mean(np.concatenate([out["v"], back["v"]]))), 1)

    # the day's height profile from the barometer, every pass minus its own mean
    has_alt = bool(legs) and all(np.all(np.isfinite(L["alt"])) for pair in legs.values() for L in pair)
    if has_alt:
        gs = np.arange(lo, hi + 1, 10.0)
        prof = []
        for pair in legs.values():
            for L in pair:
                o = np.argsort(L["s"])
                prof.append(np.interp(gs, L["s"][o], L["alt"][o]))
        prof = np.array(prof)
        h = (prof - prof.mean(1, keepdims=True)).mean(0)
        H = lambda x: float(np.interp(x, gs, h))  # noqa: E731
    else:
        H = lambda x: 0.0  # noqa: E731

    temps = np.concatenate([ride.temp[by_i[i]["_idx"]] for i in legs]) if legs else np.array([])
    t_c = temp_c if temp_c is not None else (float(np.nanmean(temps)) if np.isfinite(temps).any() else 15.0)
    alts = np.concatenate([ride.alt[by_i[i]["_idx"]] for i in legs]) if legs else np.array([])
    alt_m = float(np.nanmean(alts)) if np.isfinite(alts).any() else 0.0
    p_hpa = pressure_hpa if pressure_hpa is not None else pressure_at(alt_m)
    rho = air_density(t_c, p_hpa)

    def lap_cda(i: int, mass: float, crr_: float, eta_: float) -> tuple[float, float, bool]:
        out, back = legs[i]
        pair, w, calm = _solve(out, back, mass, rho, H, crr_, eta_)
        use_pair = has_alt and math.isfinite(pair) and abs(w) < 5
        return (pair if use_pair else calm), w, use_pair

    groups: dict[str, list[float]] = {lab: [] for lab in names}
    for r in rows:
        if r["index"] not in legs:
            continue
        cda, w, use_pair = lap_cda(r["index"], mass_kg, crr, eta)
        if not (CDA_RANGE[0] < cda < CDA_RANGE[1]):
            r["status"] = "implausible"
            continue
        r.update(cda=round(cda, 4), wind=round(w, 2) if use_pair else None, method="pair" if use_pair else "calm")
        groups[r["label"]].append(cda)

    n = {k: len(v) for k, v in groups.items()}
    result: dict[str, Any] = {
        "laps": rows,
        "air": {"rho": round(rho, 4), "temp_c": round(t_c, 1), "pressure_hpa": round(p_hpa, 1),
                "pressure_from": "you" if pressure_hpa is not None else "altitude",
                "temp_from": "you" if temp_c is not None else ("device" if np.isfinite(temps).any() else "assumed")},
        "mode": mode,
        "assumed": {"mass_kg": mass_kg, "crr": crr, "eta": eta},
        "window_km": [round(lo / 1000, 2), round(hi / 1000, 2)],
        "height": "barometer" if has_alt else "none",
        "setups": {k: {"n": n[k], "cda": round(float(np.mean(v)), 4) if v else None} for k, v in groups.items()},
        "warnings": [],
    }
    pw = [r["power"] for r in rows if r.get("cda") is not None]
    if pw and min(pw) < 0.75 * max(pw):
        result["warnings"].append("power_spread")
    if not has_alt:
        result["warnings"].append("no_barometer")
    if min(n.values()) < MIN_LAPS:
        result["verdict"] = "need_laps"
        result["need"] = {k: max(0, MIN_LAPS - v) for k, v in n.items()}
        return result
    if single:
        used = [r["index"] for r in rows if r.get("cda") is not None]
        result.update(_single(groups["A"], used, lap_cda, mass_kg, crr, eta, t_c,
                              result["air"]["pressure_from"], result["air"]["temp_from"]))
        return result

    sd_seen, dof = _pooled_sd_pct(groups)
    sd = max(sd_seen, SD_FLOOR_PCT)
    a_m, b_m = float(np.mean(groups["A"])), float(np.mean(groups["B"]))
    d = 100 * (b_m / a_m - 1)
    se = sd * math.sqrt(1 / n["A"] + 1 / n["B"])
    k = float(student_t.ppf(0.975, dof))
    result.update(sd_pct=round(sd, 2), sd_seen_pct=round(sd_seen, 2), sd_floored=sd_seen < SD_FLOOR_PCT,
                  delta_pct=round(d, 2), se_pct=round(se, 2), delta_m2=round(b_m - a_m, 4),
                  band_pct=[round(d - k * se, 2), round(d + k * se, 2)])
    if sd > MAX_SD_PCT:
        result["verdict"] = "too_noisy"
    elif abs(d) >= k * se:
        result["verdict"] = "real"
    else:
        result["verdict"] = "too_close"
        result["laps_needed"] = laps_needed(sd, d)
    return result


def _single(cdas: list[float], used: list[int], lap_cda, mass: float, crr: float, eta: float,
            temp_c: float, pressure_from: str, temp_from: str) -> dict[str, Any]:
    """One setup's CdA with its 95 % band: the laps' own part and what we assume."""
    n = len(cdas)
    mean = float(np.mean(cdas))
    sd_seen, _ = _pooled_sd_pct({"A": cdas})
    sd = max(sd_seen, SD_FLOOR_PCT)
    laps_pct = float(student_t.ppf(0.975, n - 1)) * sd / math.sqrt(n)

    def shift(mass_: float, crr_: float, eta_: float) -> float:
        m = float(np.mean([lap_cda(i, mass_, crr_, eta_)[0] for i in used]))
        return 100 * abs(m / mean - 1)

    parts = {
        "crr": shift(mass, crr + CRR_PM, eta),
        "power": shift(mass, crr, eta * (1 + POWER_PM_PCT / 100)),
        "mass": shift(mass + MASS_PM_KG, crr, eta),
        # CdA goes as 1/rho, and the wind solve does not depend on rho
        "air": math.hypot(PRESSURE_PM_PCT.get(pressure_from, 2.0),
                          100 * TEMP_PM_C.get(temp_from, 8.0) / (273.15 + temp_c)),
    }
    assumed_pct = math.sqrt(sum(v * v for v in parts.values()))
    total = math.hypot(laps_pct, assumed_pct)
    out: dict[str, Any] = {
        "cda": round(mean, 4), "n": n,
        "sd_pct": round(sd, 2), "sd_seen_pct": round(sd_seen, 2), "sd_floored": sd_seen < SD_FLOOR_PCT,
        "laps_pct": round(laps_pct, 2), "assumed_pct": round(assumed_pct, 2),
        "assumed_parts_pct": {k: round(v, 2) for k, v in parts.items()},
        "total_pct": round(total, 2),
        "band_m2": [round(mean * (1 - total / 100), 4), round(mean * (1 + total / 100), 4)],
        "verdict": "too_noisy" if sd > MAX_SD_PCT else "measured",
    }
    # laps that would bring the laps' part down to the assumed part (no point past it)
    if laps_pct > assumed_pct:
        for m in range(n + 1, 201):
            if float(student_t.ppf(0.975, m - 1)) * sd / math.sqrt(m) <= assumed_pct:
                out["laps_to_match"] = m
                break
    return out
