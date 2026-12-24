"""The coach profile of a Coach account: GET / PUT ``/me/coach``.

Coach and admin only. The report a coach hands an athlete carries the
coach's name and mark and the coach's own notes; a plan that does not
include handing reports to athletes has no use for any of it, so the other
tiers get a 402 that says which plan does. See ``models.coach``.
"""

from __future__ import annotations

import base64
import time
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.security import get_current_user
from app.models.coach import (
    LOGO_PREFIXES,
    clean_capture,
    clean_fitter_bands,
    MAX_CUE_CHARS,
    MAX_CUES,
    MAX_LOGO_BYTES,
    MAX_NAME_CHARS,
    MAX_TAGLINE_CHARS,
    CoachProfile,
)
from app.models.user import COACH_TIERS, User, workbench_access

logger = structlog.get_logger()
router = APIRouter(prefix="/me", tags=["coach"])


def coach_allowed(user: User | None) -> bool:
    return user is not None and user.tier in COACH_TIERS


def _require_coach(user: User) -> None:
    if not coach_allowed(user):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="The coach profile -- your name and mark on the report, and your "
                   "cue library -- is part of the Coach plan.",
        )


class CoachIn(BaseModel):
    name: str = Field(default="", max_length=MAX_NAME_CHARS)
    tagline: str = Field(default="", max_length=MAX_TAGLINE_CHARS)
    logo: str | None = Field(default=None, max_length=MAX_LOGO_BYTES * 2)
    cues: list[str] = Field(default_factory=list, max_length=MAX_CUES)


def _clean(body: CoachIn) -> dict[str, Any]:
    name = " ".join(body.name.split())[:MAX_NAME_CHARS]
    tagline = " ".join(body.tagline.split())[:MAX_TAGLINE_CHARS]
    cues: list[str] = []
    seen: set[str] = set()
    for raw in body.cues:
        cue = " ".join(str(raw).split())[:MAX_CUE_CHARS]
        key = cue.lower()
        if cue and key not in seen:
            seen.add(key)
            cues.append(cue)
    logo = (body.logo or "").strip() or None
    if logo:
        if not logo.startswith(LOGO_PREFIXES):
            raise HTTPException(422, "The logo must be a PNG, JPEG or WebP image.")
        payload = logo.split(",", 1)[1]
        try:
            raw_bytes = base64.b64decode(payload, validate=True)
        except Exception:  # noqa: BLE001
            raise HTTPException(422, "The logo image could not be read.")
        if len(raw_bytes) > MAX_LOGO_BYTES:
            raise HTTPException(
                413, f"The logo is too large -- keep it under {MAX_LOGO_BYTES // 1024} KB "
                     "(it is shown about 48 px tall).",
            )
    return {"name": name, "tagline": tagline, "logo": logo, "cues": cues[:MAX_CUES]}


def _public(row: CoachProfile | None) -> dict[str, Any]:
    d = (row.data if row else None) or {}
    return {
        "name": d.get("name") or "",
        "tagline": d.get("tagline") or "",
        "logo": d.get("logo") or None,
        "cues": list(d.get("cues") or []),
        "updated_at_ms": row.updated_at_ms if row else None,
        # The coach's GO / NO-GO grid; null = the standard bars.
        "capture": d.get("capture") or None,
        # When they confirmed they may upload other people's footage.
        "others_ok_at_ms": d.get("others_ok_at_ms") or None,
    }


async def _row_for(db: AsyncSession, user: User) -> CoachProfile | None:
    return (
        await db.execute(select(CoachProfile).where(CoachProfile.user_id == user.id))
    ).scalar_one_or_none()


@router.get("/coach")
async def get_coach(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The coach profile, or an empty one; ``allowed`` says whether this
    plan may set it, so the client can show the card or the upgrade line
    without a second call."""
    row = await _row_for(db, user) if coach_allowed(user) else None
    return {"allowed": coach_allowed(user), **_public(row)}


@router.put("/coach")
async def put_coach(
    body: CoachIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    _require_coach(user)
    data = _clean(body)
    row = await _row_for(db, user)
    now = int(time.time() * 1000)
    if row is None:
        row = CoachProfile(user_id=user.id, updated_at_ms=now, data=data)
        db.add(row)
    else:
        # Reassigned, not mutated: JSON columns do not track in-place edits.
        # The grid and the confirmation have their own endpoints and stay.
        row.data = {**(row.data or {}), **data}
        row.updated_at_ms = now
    await db.commit()
    logger.info("COACH_PROFILE_SAVED", user_id=user.id, cues=len(data["cues"]), logo=bool(data["logo"]))
    return {"allowed": True, **_public(row)}


async def capture_for(db: AsyncSession, user_id: int) -> dict[str, Any] | None:
    """A coach's GO / NO-GO grid, or None for the standard bars."""
    row = (
        await db.execute(select(CoachProfile).where(CoachProfile.user_id == user_id))
    ).scalar_one_or_none()
    return ((row.data if row else None) or {}).get("capture") or None


async def _patch_data(db: AsyncSession, user: User, patch: dict[str, Any]) -> dict[str, Any]:
    row = await _row_for(db, user)
    now = int(time.time() * 1000)
    if row is None:
        row = CoachProfile(user_id=user.id, updated_at_ms=now, data=patch)
        db.add(row)
    else:
        row.data = {**(row.data or {}), **patch}
        row.updated_at_ms = now
    await db.commit()
    return {"allowed": True, **_public(row)}


class BandsIn(BaseModel):
    # {position: {reading: [lo, hi]}}; a reading set to null drops it.
    bands: dict[str, Any] = Field(default_factory=dict)


_BANDS_402 = (
    "Your own reference ranges are part of the Workbench board, which is not "
    "open on this account yet."
)


@router.get("/coach/bands")
async def get_bands(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The fitter's own reference ranges, by position.

    Gated on the board rather than on the Coach plan: these are the board's
    numbers, they are written nowhere else, and the board has its own gate
    (models.user.workbench_access).
    """
    if not workbench_access(user):
        raise HTTPException(status.HTTP_402_PAYMENT_REQUIRED, _BANDS_402)
    row = await _row_for(db, user)
    return {
        "bands": ((row.data if row else None) or {}).get("fitter_bands") or {},
        # What the athlete's report calls this band when it carries it.
        "author": ((row.data if row else None) or {}).get("name") or "",
    }


@router.put("/coach/bands")
async def put_bands(
    body: BandsIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Replace the fitter's own ranges. The whole set, not a patch: the board
    holds them all and sends what it holds, so a reading deleted there is
    deleted here."""
    if not workbench_access(user):
        raise HTTPException(status.HTTP_402_PAYMENT_REQUIRED, _BANDS_402)
    try:
        bands = clean_fitter_bands(body.bands)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    await _patch_data(db, user, {"fitter_bands": bands})
    logger.info(
        "FITTER_BANDS_SAVED", user_id=user.id,
        positions=len(bands), readings=sum(len(v) for v in bands.values()),
    )
    row = await _row_for(db, user)
    return {"bands": bands, "author": ((row.data if row else None) or {}).get("name") or ""}


class CaptureIn(BaseModel):
    tiny_px: int | None = None
    small_px: int | None = None
    drive_side: bool = True
    # True goes back to the standard bars.
    reset: bool = False


@router.put("/coach/capture")
async def put_capture(
    body: CaptureIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The coach's own GO / NO-GO grid (asked for by a fitter who knows what his
    clients' cameras do). It moves what is flagged before an analysis, not what
    the analysis measures, and it reaches the camera and the intake page too."""
    _require_coach(user)
    if body.reset:
        return await _patch_data(db, user, {"capture": None})
    if body.tiny_px is None or body.small_px is None:
        raise HTTPException(422, "Give both sizes, or reset to the standard bars.")
    try:
        grid = clean_capture(body.model_dump(exclude={"reset"}))
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    logger.info("COACH_CAPTURE_SAVED", user_id=user.id, **(grid or {}))
    return await _patch_data(db, user, {"capture": grid})


@router.post("/coach/others-consent")
async def confirm_others(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The coach confirms they have permission to upload other people's footage
    (privacy.html section 3, terms.html section 3). Asked once, kept on the
    profile with its date."""
    _require_coach(user)
    logger.info("COACH_OTHERS_CONFIRMED", user_id=user.id)
    return await _patch_data(db, user, {"others_ok_at_ms": int(time.time() * 1000)})
