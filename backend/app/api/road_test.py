"""Road aero test: ``POST /me/profiles/{id}/road-test`` (services/road_cda).

One endpoint, two steps, because the FIT file is never stored (it holds a GPS
track, often from home):

1. the file alone -> the laps found in it, for the rider to mark A or B;
2. the same file again with ``labels`` -> CdA per lap, B against A with its
   band and verdict, and, with ``save``, the two setups written to the CdA
   log (A as the baseline, B as the tested change). ``mode=single``: the
   marked laps are one setup, its CdA with a band that includes what we
   assume, and ``save`` writes that one row.

Who may run it: the setup's writer (api/cda._writable_profile: the owner, or a
coach for a roster or linked athlete), while ``settings.road_test`` lets this
account in ("admin" pilot plus the testers named in ROAD_TEST_EMAILS, then
"all"). Closed = 404, like every other miss.
"""
from __future__ import annotations

import json
import time
from typing import Any

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.cda import MAX_PER_PROFILE, _writable_profile
from app.core.config import settings
from app.core.db import get_session
from app.core.security import get_current_user
from app.models.cda import CdaMeasurement
from app.models.user import TIER_ADMIN, User
from app.services import cda_math
from app.services.road_cda import RoadTestError, analyse, candidate_laps, parse_fit
from app.services.road_cda.fit import MAX_FIT_BYTES, FitError

logger = structlog.get_logger()
router = APIRouter(prefix="/me", tags=["road-test"])

SAVE_VERDICTS = ("real", "too_close")
SAVE_SINGLE = ("measured",)


def road_test_open(user: User) -> bool:
    """Admins, everybody once ``road_test`` is "all", and the named testers
    (``ROAD_TEST_EMAILS``) in between."""
    if getattr(user, "tier", None) == TIER_ADMIN or settings.road_test == "all":
        return True
    email = (getattr(user, "email", None) or "").strip().lower()
    return bool(email) and email in settings.road_test_emails


def _bad(code: str, **info: Any) -> HTTPException:
    return HTTPException(status_code=422, detail={"code": code, **info})


def _labels(raw: str) -> dict[int, str]:
    try:
        d = json.loads(raw) if raw else {}
        return {int(k): str(v).upper() for k, v in d.items()}
    except (ValueError, TypeError, AttributeError) as e:
        raise _bad("labels") from e


def _money(result: dict[str, Any]) -> dict[str, Any] | None:
    """Watts and seconds of B against A, and of both ends of the band."""
    if "B" not in result["setups"]:
        return None
    a, b = result["setups"]["A"]["cda"], result["setups"]["B"]["cda"]
    if a is None or b is None or "band_pct" not in result:
        return None
    out = cda_math.difference({"value_m2": a}, {"value_m2": b})
    lo, hi = (a * (1 + x / 100) for x in result["band_pct"])
    out["band_watts_40"] = [round(cda_math.watts(c - a, 40.0), 1) for c in (lo, hi)]
    out["band_seconds"] = [round(cda_math.seconds_over(a, c, cda_math.SECONDS_SPEED_KMH,
                                                     cda_math.SECONDS_DISTANCE_KM)) for c in (lo, hi)]
    return out


@router.post("/profiles/{profile_id}/road-test")
async def road_test(
    profile_id: int,
    fit: UploadFile = File(...),
    labels: str = Form(""),
    mass_kg: float | None = Form(None),
    temp_c: float | None = Form(None),
    pressure_hpa: float | None = Form(None),
    variable: str | None = Form(None),
    mode: str = Form("compare"),
    crr: float | None = Form(None),
    save: bool = Form(False),
    athlete_id: int | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    if not road_test_open(user):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
    p = await _writable_profile(db, user, profile_id, athlete_id)
    data = await fit.read(MAX_FIT_BYTES + 1)
    try:
        ride = parse_fit(data)
    except FitError as e:
        raise _bad("fit_" + str(e)) from e

    lab = _labels(labels)
    if not lab:
        try:
            laps = candidate_laps(ride)
        except RoadTestError as e:
            raise _bad(e.code, **e.info) from e
        logger.info("ROAD_TEST_LAPS", profile_id=p.id, by=user.id, laps=len(laps))
        return {"day": ride.day, "laps": [{k: v for k, v in c.items() if not k.startswith("_")} for c in laps]}

    if mass_kg is None:
        raise _bad("mass")
    try:
        result = analyse(ride, lab, mass_kg, temp_c=temp_c, pressure_hpa=pressure_hpa, mode=mode,
                         **({"crr": crr} if crr is not None else {}))
    except RoadTestError as e:
        raise _bad(e.code, **e.info) from e
    result["day"] = ride.day
    result["money"] = _money(result)
    result["saved"] = []

    if save and mode == "single" and result.get("verdict") in SAVE_SINGLE:
        n = await db.scalar(select(func.count(CdaMeasurement.id)).where(CdaMeasurement.profile_id == p.id)) or 0
        if n + 1 > MAX_PER_PROFILE:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                                detail=f"This setup already holds {MAX_PER_PROFILE} measurements. Delete an old one first.")
        note = (f"Road aero test, {result['n']} laps. ±{result['total_pct']:.1f} % "
                f"(laps ±{result['laps_pct']:.1f}, assumed ±{result['assumed_pct']:.1f}, Crr {result['assumed']['crr']})")
        db.add(CdaMeasurement(profile_id=p.id, user_id=p.user_id, value_m2=result["cda"],
                              measured_on=ride.day or time.strftime("%Y-%m-%d"), source="field_test",
                              protocol="repeated_loops", note=note, variable=cda_math.variable_or_none(variable),
                              entered_by_user_id=user.id, created_at_ms=int(time.time() * 1000)))
        await db.commit()
        result["saved"] = ["A"]
    elif save and mode != "single" and result.get("verdict") in SAVE_VERDICTS:
        n = await db.scalar(select(func.count(CdaMeasurement.id)).where(CdaMeasurement.profile_id == p.id)) or 0
        if n + 2 > MAX_PER_PROFILE:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                                detail=f"This setup already holds {MAX_PER_PROFILE} measurements. Delete an old one first.")
        var = cda_math.variable_or_none(variable)
        if var == cda_math.BASELINE:
            var = None
        now = int(time.time() * 1000)
        band = result["band_pct"]
        for key, v in (("A", cda_math.BASELINE), ("B", var)):
            s = result["setups"][key]
            note = (f"Road aero test, {s['n']} laps. A" if key == "A" else
                    f"Road aero test, {s['n']} laps. B vs A {result['delta_pct']:+.1f} % "
                    f"({band[0]:+.1f} to {band[1]:+.1f})")
            row = CdaMeasurement(profile_id=p.id, user_id=p.user_id, value_m2=s["cda"],
                                 measured_on=ride.day or time.strftime("%Y-%m-%d"), source="field_test",
                                 protocol="repeated_loops", note=note, variable=v,
                                 entered_by_user_id=user.id, created_at_ms=now + (key == "B"))
            db.add(row)
        await db.commit()
        result["saved"] = ["A", "B"]

    logger.info("ROAD_TEST_RESULT", profile_id=p.id, by=user.id, mode=mode, verdict=result.get("verdict"),
                delta_pct=result.get("delta_pct"), laps=len(result["laps"]), saved=bool(result["saved"]))
    return result
