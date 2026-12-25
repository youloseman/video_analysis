"""Road aero test core (services/road_cda): synthetic rides with a known CdA, wind and hills.

No real FIT file is committed (they hold GPS tracks). The core was checked by
hand against the Aero_sim R&D scripts on three real rides (2025-06-28 wheels,
2026-11-12 head position, 2026-12-15 helmets): per-lap CdA within 0.5 %.
"""

from __future__ import annotations

import math
import struct
from datetime import datetime, timezone

import numpy as np
import pytest

from app.services.road_cda import RoadTestError, analyse, candidate_laps, parse_fit
from app.services.road_cda.analysis import G, M_ROT, air_density, laps_needed
from app.services.road_cda.fit import FitError, Ride

LAT0, LON0 = 49.0, -123.0
M_PER_DEG_LAT = math.radians(1) * 6371000.0
T0 = datetime(2026, 12, 20, 16, 0, tzinfo=timezone.utc).timestamp()
ROAD_M = 3200.0
MASS = 81.0
RHO = air_density(10.0, 1000.0)


def _height(s):
    return 6.0 * np.sin(2 * np.pi * s / ROAD_M * 1.5)


def _lap(cda, power, wind, rng, east_m=0.0, stop_at=None, crr=0.005, eta=0.975):
    """One out-and-back at constant power, 1 Hz. Brakes to 15 km/h for the turnaround."""
    t, s, v, d = [], [], [], 0.0
    pos, vel, sgn, turned, stopped = 0.0, 9.0, 1, False, False
    while True:
        slope = float(np.gradient(_height(np.array([pos - 1, pos, pos + 1])))[1]) * sgn
        air = vel + sgn * wind
        f = eta * power / max(vel, 1.0) - MASS * G * crr - 0.5 * RHO * cda * air * abs(air) - MASS * G * slope
        vel = max(1.0, vel + f / (MASS + M_ROT))
        if stop_at is not None and not stopped and sgn == 1 and pos >= stop_at:
            vel, stopped = 1.0, True  # a stop inside the window
        if not turned and pos >= ROAD_M:
            sgn, turned, vel = -1, True, 4.2
        pos += sgn * vel
        d += vel
        t.append(len(t))
        s.append(pos)
        v.append(vel)
        if turned and pos <= 0:
            break
    s = np.clip(np.array(s), 0, ROAD_M)
    p = power + rng.normal(0, 4, len(s))
    return {"t": np.array(t, float), "s": s, "v": np.array(v), "p": p, "east": east_m,
            "dist": np.cumsum(v)}


def ride_from(laps_spec, seed=0, wind=1.0, gust_sd=0.0, jitter=0.0):
    """laps_spec: list of (cda, power) or dicts with extra _lap kwargs. Returns a Ride."""
    rng = np.random.default_rng(seed)
    T, V, P, LAT, LON, ALT, D, laps = [], [], [], [], [], [], [], []
    t_off, d_off = T0, 0.0
    for spec in laps_spec:
        kw = dict(spec) if isinstance(spec, dict) else {"cda": spec[0], "power": spec[1]}
        kw["cda"] *= 1 + rng.normal(0, jitter) if jitter else 1
        kw.setdefault("wind", wind + (rng.normal(0, gust_sd) if gust_sd else 0.0))
        L = _lap(rng=rng, **kw)
        laps.append((t_off, t_off + L["t"][-1]))
        T.append(t_off + L["t"])
        V.append(L["v"])
        P.append(L["p"])
        LAT.append(LAT0 + L["s"] / M_PER_DEG_LAT)
        LON.append(LON0 + L["east"] / (M_PER_DEG_LAT * math.cos(math.radians(LAT0))) + 0 * L["s"])
        ALT.append(50 + _height(L["s"]) + rng.normal(0, 0.15, len(L["s"])))
        D.append(d_off + L["dist"])
        t_off += L["t"][-1] + 60
        d_off += L["dist"][-1]
    cat = np.concatenate
    t = cat(T)
    return Ride(t=t, v=cat(V), p=cat(P), lat=cat(LAT), lon=cat(LON), alt=cat(ALT), dist=cat(D),
                temp=np.full(len(t), 10.0), laps=laps, day="2026-12-20")


def run(ride, labels, **kw):
    return analyse(ride, labels, MASS, temp_c=10.0, pressure_hpa=1000.0, **kw)


# -- the method -------------------------------------------------------------

def test_recovers_cda_wind_and_difference():
    A, B = 0.220, 0.209  # B is 5 % lower
    ride = ride_from([(A, 220), (B, 220), (A, 220), (B, 220)], wind=1.2)
    r = run(ride, {0: "A", 1: "B", 2: "A", 3: "B"})
    assert all(lap["status"] == "ok" and lap["method"] == "pair" for lap in r["laps"])
    assert r["setups"]["A"]["cda"] == pytest.approx(A, rel=0.01)
    assert r["delta_pct"] == pytest.approx(-5.0, abs=0.4)
    assert all(lap["wind"] == pytest.approx(1.2, abs=0.25) for lap in r["laps"])
    assert r["height"] == "barometer"


def test_power_does_not_move_cda():
    ride = ride_from([(0.22, 280), (0.22, 170), (0.22, 280), (0.22, 170)])
    r = run(ride, {0: "A", 1: "B", 2: "A", 3: "B"})
    assert abs(r["delta_pct"]) < 0.5
    assert "power_spread" in r["warnings"]


def test_big_change_is_real_small_change_is_too_close():
    big = ride_from([(0.22, 220), (0.198, 220)] * 3, jitter=0.02, gust_sd=0.2, seed=3)
    r = run(big, {i: "AB"[i % 2] for i in range(6)})
    assert r["verdict"] == "real"
    assert r["band_pct"][1] < 0

    small = ride_from([(0.22, 220), (0.2178, 220)] * 2, jitter=0.02, gust_sd=0.2, seed=4)
    r = run(small, {i: "AB"[i % 2] for i in range(4)})
    assert r["verdict"] == "too_close"
    assert r["laps_needed"] is None or r["laps_needed"] > 4


def test_quiet_synthetic_road_is_floored_not_trusted():
    ride = ride_from([(0.22, 220), (0.215, 220)] * 2, wind=0.0)
    r = run(ride, {i: "AB"[i % 2] for i in range(4)})
    assert r["sd_floored"] is True and r["sd_pct"] == 1.5


def test_one_lap_of_a_setup_asks_for_more():
    ride = ride_from([(0.22, 220), (0.21, 220), (0.22, 220)])
    r = run(ride, {0: "A", 1: "B", 2: "A"})
    assert r["verdict"] == "need_laps" and r["need"] == {"A": 0, "B": 1}
    assert "delta_pct" not in r


def test_noisy_day_says_so():
    ride = ride_from([(0.22, 220), (0.21, 220)] * 3, jitter=0.09, seed=1)
    r = run(ride, {i: "AB"[i % 2] for i in range(6)})
    assert r["verdict"] == "too_noisy"


def test_stop_and_other_road_are_dropped():
    ride = ride_from([(0.22, 220), (0.21, 220), {"cda": 0.22, "power": 220, "stop_at": 1500.0},
                      (0.21, 220), {"cda": 0.22, "power": 220, "east_m": 400.0}, (0.22, 220)])
    r = run(ride, {0: "A", 1: "B", 2: "A", 3: "B", 4: "A", 5: "A"})
    st = {lap["index"]: lap["status"] for lap in r["laps"]}
    assert st[2] == "stopped" and st[4] == "other_road"
    assert r["setups"]["A"]["n"] == 2


def test_labels_must_name_both_setups():
    ride = ride_from([(0.22, 220), (0.22, 220)])
    with pytest.raises(RoadTestError) as e:
        run(ride, {0: "A", 1: "A"})
    assert e.value.code == "need_both"


def test_laps_needed_follows_the_band():
    assert laps_needed(2.6, 10) == 3
    assert laps_needed(2.6, 5) == 4
    assert laps_needed(2.6, 2) == 15
    assert laps_needed(2.6, 0.1) is None


def test_candidate_laps_name_the_shape():
    ride = ride_from([(0.22, 220), (0.21, 220)])
    c = candidate_laps(ride)
    assert [x["kind"] for x in c] == ["out_and_back", "out_and_back"]
    assert c[0]["half_km"] == pytest.approx(3.2, abs=0.05)
    assert "_idx" in c[0]


# -- FIT reading ------------------------------------------------------------

_FIT_EPOCH = 631065600  # 1989-12-31 UTC
_CRC = [0x0000, 0xCC01, 0xD801, 0x1400, 0xF001, 0x3C00, 0x2800, 0xE401,
        0xA001, 0x6C00, 0x7800, 0xB401, 0x5000, 0x9C01, 0x8801, 0x4400]


def _crc(data: bytes, crc: int = 0) -> int:
    for byte in data:
        tmp = _CRC[crc & 0xF]
        crc = ((crc >> 4) & 0x0FFF) ^ tmp ^ _CRC[byte & 0xF]
        tmp = _CRC[crc & 0xF]
        crc = ((crc >> 4) & 0x0FFF) ^ tmp ^ _CRC[(byte >> 4) & 0xF]
    return crc


def _fit_bytes(ride: Ride, lap_timestamp_broken: bool = False) -> bytes:
    """A minimal FIT activity: record and lap messages, little-endian."""
    rec_fields = [(253, 4, 0x86), (0, 4, 0x85), (1, 4, 0x85), (2, 2, 0x84), (5, 4, 0x86),
                  (6, 2, 0x84), (7, 2, 0x84), (13, 1, 0x01)]
    lap_fields = [(253, 4, 0x86), (2, 4, 0x86), (7, 4, 0x86)]

    def define(local, glob, fields):
        return struct.pack("<BBBHB", 0x40 | local, 0, 0, glob, len(fields)) + b"".join(
            struct.pack("<BBB", *f) for f in fields)

    k = 2**31 / 180.0
    body = define(0, 20, rec_fields) + define(1, 19, lap_fields)
    for i in range(len(ride.t)):
        body += struct.pack("<BIiiHIHHb", 0, int(ride.t[i]) - _FIT_EPOCH, int(ride.lat[i] * k), int(ride.lon[i] * k),
                            int((ride.alt[i] + 500) * 5), int(ride.dist[i] * 100), int(ride.v[i] * 1000),
                            int(max(0, ride.p[i])), int(ride.temp[i]))
    for a, b in ride.laps:
        ts = ride.t[0] if lap_timestamp_broken else b
        body += struct.pack("<BIII", 1, int(ts) - _FIT_EPOCH, int(a) - _FIT_EPOCH, int((b - a) * 1000))
    head = struct.pack("<BBHI4s", 14, 0x20, 2132, len(body), b".FIT")
    head += struct.pack("<H", _crc(head))
    return head + body + struct.pack("<H", _crc(body))


@pytest.mark.parametrize("broken", [False, True])
def test_fit_round_trip_and_lap_ends(broken):
    src = ride_from([(0.22, 220), (0.21, 220), (0.22, 220), (0.21, 220)])
    ride = parse_fit(_fit_bytes(src, lap_timestamp_broken=broken))
    assert len(ride.t) == len(src.t)
    assert len(ride.laps) == 4
    assert ride.laps[1][0] == pytest.approx(src.laps[1][0])
    assert ride.laps[1][1] <= ride.laps[2][0]
    assert ride.day == "2026-12-20"
    r = run(ride, {0: "A", 1: "B", 2: "A", 3: "B"})
    assert r["delta_pct"] == pytest.approx(-4.5, abs=0.5)


def test_garbage_is_a_fit_error():
    with pytest.raises(FitError):
        parse_fit(b"not a fit file at all" * 10)
    with pytest.raises(FitError):
        parse_fit(b"")


# -- one setup: its CdA itself ---------------------------------------------

def test_one_setup_gives_its_cda_and_a_band_with_what_we_assume():
    ride = ride_from([(0.22, 220)] * 4, jitter=0.02, gust_sd=0.2, seed=5)
    r = run(ride, {i: "A" for i in range(4)}, mode="single")
    assert r["verdict"] == "measured" and r["n"] == 4 and list(r["setups"]) == ["A"]
    assert r["cda"] == pytest.approx(0.22, rel=0.04)
    assert r["band_m2"][0] < 0.22 < r["band_m2"][1]
    parts = r["assumed_parts_pct"]
    assert max(parts, key=parts.get) == "crr"           # rolling resistance leads
    assert parts["air"] == pytest.approx(0.46, abs=0.02)  # temperature and pressure as entered
    assert r["total_pct"] > max(r["laps_pct"], r["assumed_pct"])
    assert "delta_pct" not in r and "money" not in r


def test_one_setup_lower_rolling_resistance_leaves_more_for_air():
    ride = ride_from([(0.22, 220)] * 3)
    smooth = run(ride, {i: "A" for i in range(3)}, mode="single", crr=0.004)
    usual = run(ride, {i: "A" for i in range(3)}, mode="single")
    assert smooth["cda"] > usual["cda"]
    assert usual["cda"] == pytest.approx(0.22, rel=0.01)


def test_one_setup_reads_b_marks_as_the_same_setup():
    ride = ride_from([(0.22, 220)] * 3)
    r = run(ride, {0: "A", 1: "B", 2: "A"}, mode="single")
    assert r["n"] == 3 and {lap["label"] for lap in r["laps"]} == {"A"}


def test_one_setup_one_lap_asks_for_more_and_none_is_an_error():
    ride = ride_from([(0.22, 220)] * 2)
    r = run(ride, {0: "A"}, mode="single")
    assert r["verdict"] == "need_laps" and "cda" not in r
    with pytest.raises(RoadTestError) as e:
        run(ride, {}, mode="single")
    assert e.value.code == "need_one"


@pytest.mark.parametrize("kw,code", [({"crr": 0.03}, "crr"), ({"mode": "triple"}, "mode")])
def test_bad_rolling_resistance_or_mode(kw, code):
    with pytest.raises(RoadTestError) as e:
        run(ride_from([(0.22, 220)] * 2), {0: "A", 1: "A"}, **kw)
    assert e.value.code == code
