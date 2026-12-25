"""Road aero test endpoint: who may run it, the two steps, what lands in the CdA log.

The FIT file is never stored: the endpoint only reads it. The rows it saves are
the two setups' CdA, A as the baseline, with the source and protocol of a field test.
"""
from __future__ import annotations

import io

import pytest
from fastapi import HTTPException, UploadFile

from app.api import me
from app.api import road_test as api
from app.models.user import TIER_ADMIN, TIER_FULL
from tests.test_road_cda import _fit_bytes, ride_from


def upload(ride) -> UploadFile:
    return UploadFile(file=io.BytesIO(_fit_bytes(ride)), filename="ride.fit")


async def bike(db, user):
    return await me.create_profile(me.ProfileIn(name="Speedmax", sport="bike", kind="tt"), user, db)


async def call(pid, ride, user, db, **kw):
    args = {"labels": "", "mass_kg": None, "temp_c": 10.0, "pressure_hpa": 1000.0, "variable": None,
            "mode": "compare", "crr": None, "save": False, "athlete_id": None}
    args.update(kw)
    return await api.road_test(pid, upload(ride), user=user, db=db, **args)


async def cda_rows(db, user, pid):
    return next(p for p in (await me.list_profiles(user, db))["profiles"] if p["id"] == pid)["cda"]


AB = [(0.22, 220), (0.198, 220)] * 3


async def test_closed_while_the_pilot_is_admin_only(make_user, db):
    u = await make_user(tier=TIER_FULL)
    p = await bike(db, u)
    with pytest.raises(HTTPException) as e:
        await call(p["id"], ride_from(AB), u, db)
    assert e.value.status_code == 404


async def test_the_file_alone_lists_its_laps(make_user, db):
    u = await make_user(tier=TIER_ADMIN)
    p = await bike(db, u)
    out = await call(p["id"], ride_from(AB), u, db)
    assert out["day"] == "2026-12-20"
    assert [x["kind"] for x in out["laps"]] == ["out_and_back"] * 6
    assert all("_idx" not in x for x in out["laps"])


async def test_labels_give_the_verdict_and_save_both_setups(make_user, db):
    u = await make_user(tier=TIER_ADMIN)
    p = await bike(db, u)
    labels = '{"0":"A","1":"B","2":"A","3":"B","4":"A","5":"B"}'
    out = await call(p["id"], ride_from(AB, jitter=0.01, seed=2), u, db, labels=labels, mass_kg=81.0,
                     variable="helmet", save=True)
    assert out["verdict"] == "real"
    assert out["money"]["delta_pct"] < 0 and out["money"]["band_seconds"][0] < out["money"]["band_seconds"][1]
    assert out["saved"] == ["A", "B"]
    rows = await cda_rows(db, u, p["id"])
    assert {r["variable"] for r in rows} == {"baseline", "helmet"}
    assert all(r["source"] == "field_test" and r["protocol"] == "repeated_loops" for r in rows)
    assert all(r["measured_on"] == "2026-12-20" for r in rows)


async def test_too_few_laps_are_not_saved(make_user, db):
    u = await make_user(tier=TIER_ADMIN)
    p = await bike(db, u)
    out = await call(p["id"], ride_from([(0.22, 220), (0.21, 220), (0.22, 220)]), u, db,
                     labels='{"0":"A","1":"B","2":"A"}', mass_kg=81.0, save=True)
    assert out["verdict"] == "need_laps" and out["saved"] == []
    assert await cda_rows(db, u, p["id"]) == []


async def test_a_broken_file_and_a_missing_mass_say_why(make_user, db):
    u = await make_user(tier=TIER_ADMIN)
    p = await bike(db, u)
    with pytest.raises(HTTPException) as e:
        await api.road_test(p["id"], UploadFile(file=io.BytesIO(b"x" * 500), filename="x.fit"), labels="",
                            mass_kg=None, temp_c=None, pressure_hpa=None, variable=None, save=False,
                            athlete_id=None, user=u, db=db)
    assert e.value.status_code == 422 and e.value.detail["code"].startswith("fit_")
    with pytest.raises(HTTPException) as e:
        await call(p["id"], ride_from(AB), u, db, labels='{"0":"A","1":"B"}')
    assert e.value.detail["code"] == "mass"


async def test_somebody_elses_setup_is_not_found(make_user, db):
    owner, other = await make_user(tier=TIER_FULL), await make_user(tier=TIER_ADMIN)
    p = await bike(db, owner)
    with pytest.raises(HTTPException) as e:
        await call(p["id"], ride_from(AB), other, db)
    assert e.value.status_code == 404


async def test_one_setup_saves_one_row_with_its_band(make_user, db):
    u = await make_user(tier=TIER_ADMIN)
    p = await bike(db, u)
    out = await call(p["id"], ride_from([(0.22, 220)] * 4, jitter=0.01, seed=3), u, db,
                     labels='{"0":"A","1":"A","2":"A","3":"A"}', mass_kg=81.0, mode="single", crr=0.005, save=True)
    assert out["verdict"] == "measured" and out["saved"] == ["A"] and out["money"] is None
    rows = await cda_rows(db, u, p["id"])
    assert len(rows) == 1 and rows[0]["variable"] is None
    assert rows[0]["value_m2"] == pytest.approx(out["cda"], abs=1e-4)
    assert "±" in rows[0]["note"] and "Crr 0.005" in rows[0]["note"]


def test_the_app_learns_whether_the_test_is_open():
    from app.api.auth import TokenOut, UserOut
    assert "road_test" in TokenOut.model_fields and "road_test" in UserOut.model_fields


async def test_a_named_tester_is_let_in_while_the_pilot_is_admin_only(make_user, db, monkeypatch):
    import dataclasses
    u = await make_user(tier=TIER_FULL)
    p = await bike(db, u)
    base = api.settings
    monkeypatch.setattr(api, "settings", dataclasses.replace(base, road_test_emails=(u.email.lower(),)))
    assert api.road_test_open(u)
    out = await call(p["id"], ride_from(AB), u, db)
    assert len(out["laps"]) == 6
    monkeypatch.setattr(api, "settings", dataclasses.replace(base, road_test_emails=("someone@else.test",)))
    assert not api.road_test_open(u)
