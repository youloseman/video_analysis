"""Per-user cloud history/progress: save, list, delete, import analyses.

The client keeps the same entry shape it uses in localStorage; here we persist
it per account so history + progress survive device switches. All endpoints
require a valid bearer token.

The list endpoint returns entries *without* their annotated keyframe: a frame is
a ~100-160 KB base64 JPEG, so a full history would otherwise be an 8-16 MB JSON
on every dashboard load -- worst for the most active (most valuable) accounts.
Each entry carries ``has_keyframe`` instead and the client pulls frames one at a
time from ``/analyses/{client_id}/keyframe`` as cards scroll into view.

Neither of the two big things is read to build that list. ``Analysis.result``
is the analyzer's full output (~490 KB a row) and ``Analysis.keyframe`` is the
annotated frame (~45 KB); the list serves neither, so both are deferred and the
two facts the response does want -- is there a report to sell, is there a frame
to fetch -- are answered by ``IS NOT NULL`` without reading either value. What
is left of an entry is under a kilobyte.

The frame only became skippable once it stopped being a key inside ``data``:
a JSON blob is fetched whole or not at all. See services/keyframe_store.py for
the move and for why rows written earlier are read from both places.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from app.core.db import get_session
from app.core.security import get_current_user
from app.models.analysis import Analysis
from app.models.profile import (
    CRANK_MM_RANGE,
    DEFAULT_KIND,
    MAX_NAME_CHARS,
    PROFILE_KINDS,
    PROFILE_POSITIONS,
    Profile,
)
from app.models.user import (
    User,
    has_coach,
    has_full,
    history_cap,
    profile_limit,
    workbench_access,
)
from app.services import bike_catalog, cda_math
from app.services.keyframe_store import split_keyframe, stored_keyframe
from app.services.result_gating import (
    ACCESS_FULL,
    access_for_stored,
    gate_for_access,
)
from app.services.video_analysis.biomechanics.kona_field import pro_field
from app.services.video_analysis.llm_recommendations import (
    generate_progress_summary,
)

logger = structlog.get_logger()
router = APIRouter(prefix="/me", tags=["me"])


class PromoIn(BaseModel):
    code: str = Field(..., min_length=1, max_length=32)


@router.get("/promo/{code}")
async def promo_info(code: str) -> dict[str, Any]:
    """What a code gives, for a visitor who has not signed up yet -- the app
    says it before asking for an account. No account, so no once-per-account
    check here; redeeming does that."""
    from app.services.promo import check

    try:
        credits, key = check(code, already=None)
    except ValueError as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(e))
    from app.services.promo import codes

    from app.services import season_pass

    return {
        "code": key, "credits": credits, "until": codes()[key]["until"].isoformat(),
        # A team or club code that also opens the season pass says so before
        # sign-up: it is what the coach's post promised.
        "season": season_pass.describe(key) if season_pass.on_sale(key) else None,
    }


@router.post("/promo")
async def redeem_promo(
    body: PromoIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Redeem a promo code: free full reports, once per account."""
    from app.api.billing import pays_for_plan
    from app.services import analytics, season_pass
    from app.services.promo import check

    key = (body.code or "").strip().upper()
    if user.promo_code and season_pass.on_sale(key):
        # A team or club code opens the Early Season Pass even on an account
        # that redeemed another code before (2026-12-10: a club member who
        # opened the team's link would have been told "already used" and
        # never seen the pass). No reports this time, those stay once per
        # account; the account now carries the code that opens the pass.
        was = user.promo_code
        user.promo_code = key
        await db.commit()
        logger.info("PROMO_SEASON_CODE", user_id=user.id, code=key, was=was)
        analytics.capture_bg(analytics.person_id(user), "promo_redeemed",
                             {"code": key, "credits": 0, "was": was})
        return {
            "code": key, "added": 0, "unlock_credits": user.unlock_credits,
            "season_offer": season_pass.offer(user, pays_for_plan(user)),
        }

    try:
        credits, code = check(body.code, already=user.promo_code)
    except ValueError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    user.unlock_credits = int(user.unlock_credits or 0) + credits
    user.promo_code = code
    await db.commit()
    logger.info("PROMO_REDEEMED", user_id=user.id, code=code, credits=credits)
    analytics.capture_bg(analytics.person_id(user), "promo_redeemed", {"code": code, "credits": credits})
    return {
        "code": code, "added": credits, "unlock_credits": user.unlock_credits,
        "season_offer": season_pass.offer(user, pays_for_plan(user)),
    }


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)

MAX_PER_USER = 100


# An entry id is made by the client ('h' + Date.now()) and ends up in HTML
# attributes on this user's screens AND their coach's, so it is held to
# characters that need no escaping anywhere.
CLIENT_ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


class AnalysisIn(BaseModel):
    # The full frontend entry; only these are read explicitly, the rest is kept.
    model_config = ConfigDict(extra="allow")
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.:-]+$")
    at: int = 0
    kind: str | None = None
    sport: str | None = None
    score: int | None = None


class ImportIn(BaseModel):
    # Raw dicts, validated one by one: a device's history is imported once at
    # sign-in, and one odd legacy entry must not reject the other ninety-nine.
    items: list[dict[str, Any]] = Field(default_factory=list)


async def _upsert(db: AsyncSession, user: User, entry: dict[str, Any]) -> None:
    cid = str(entry.get("id") or "")
    if not CLIENT_ID_RE.fullmatch(cid):
        return
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == user.id, Analysis.client_id == cid,
            )
        )
    ).scalar_one_or_none()
    # ``has_keyframe`` is a transport flag from the thin list, never stored.
    entry.pop("has_keyframe", None)
    # A free photo's full result, held by the photo route under this token
    # (services/photo_stash): the row takes it below, the entry never keeps it.
    photo_token = entry.pop("photoToken", None)
    # Likewise the coach's "seen" mark: it lives in ``clip_reviews`` and is
    # laid over the entry on the way out (api/squad.py), never kept in it.
    entry.pop("reviewedAt", None)
    at = int(entry.get("at") or 0)
    # The upload behind this entry. Kept as a column, not just inside data,
    # because the storage sweeper joins on it -- and because it is what lets an
    # Expert Review reach the actual footage weeks later. Photo analyses have
    # none: nothing was ever written to disk for them.
    job_id = str(entry.get("jobId") or "")[:64] or None
    if job_id and not await _owned_job(db, user, job_id):
        # Somebody else's upload. Taken on trust, the id alone would hand over
        # the whole analysis: ``_attach_result`` copies the full result from
        # the store, ``/overlays`` mints a media token for the footage, and
        # deleting the entry deletes the clip -- all on the strength of a
        # twelve-character id that rides in the result URL and in the
        # overlay's download filename. The entry is still saved; it just does
        # not point at footage that is not theirs.
        logger.warning("JOB_LINK_REFUSED", user_id=user.id, job_id=job_id)
        entry.pop("jobId", None)
        job_id = None
    profile_id = await _owned_profile_id(db, user, entry.get("profileId"))
    # Whose clip, on a coach's account. Same trust rule as the profile: only
    # one of the caller's own athletes, else unfiled (api/athletes.py).
    from app.api.athletes import owned_athlete_id

    athlete_id = await owned_athlete_id(db, user, entry.get("athleteId"))
    sport = entry.get("sport")
    kind = entry.get("kind")
    score = entry.get("score")
    # The frame goes to its own column, never back into the blob: it is 98% of
    # the entry's bytes and the history list has to be able to not read it.
    entry, frame = split_keyframe(entry)
    if row is not None:
        # The client edits entries it fetched from the thin list (no frame), so
        # a re-save that omits the keyframe must not wipe the stored one.
        row.keyframe = frame or stored_keyframe(row)
        row.data = entry
        row.created_at_ms = at
        # A re-save from the thin list carries no jobId, and losing the link
        # would orphan footage that is still inside its retention window.
        if job_id:
            row.job_id = job_id
            _attach_result(row, job_id)
        _attach_photo_result(row, user, kind, photo_token)
        row.sport = sport
        row.kind = kind
        row.score = score
        # Only overwritten when the client actually names one: a re-save from
        # the thin list carries no profileId, and dropping the filing every
        # time an entry is edited would empty the profiles over a week.
        if profile_id is not None:
            row.profile_id = profile_id
        if athlete_id is not None:
            row.athlete_id = athlete_id
    else:
        row = Analysis(
            user_id=user.id, client_id=cid, created_at_ms=at, job_id=job_id,
            profile_id=profile_id, athlete_id=athlete_id,
            sport=sport, kind=kind, score=score, data=entry, keyframe=frame,
        )
        if job_id:
            _attach_result(row, job_id)
        _attach_photo_result(row, user, kind, photo_token)
        db.add(row)
    if athlete_id is not None and entry.get("coachNote"):
        # A coach's note on their own clip arrives through this door (the
        # linked athlete's goes through api/coach_link.write_note). Either
        # way a written note means the clip has been looked at.
        from app.api.squad import mark_reviewed

        await db.flush()
        await mark_reviewed(db, user, row.id)


async def _owned_profile_id(
    db: AsyncSession, user: User, raw: Any,
) -> int | None:
    """Validate a client-supplied profile id against the caller's own profiles.

    Taken on trust it would be a way to file an analysis under somebody else's
    bike -- which sounds harmless until you notice that profile filtering is
    what the comparison screens read from.
    """
    try:
        pid = int(raw)
    except (TypeError, ValueError):
        return None
    owned = await db.scalar(
        select(Profile.id).where(Profile.id == pid, Profile.user_id == user.id)
    )
    return int(owned) if owned else None


async def _owned_job(db: AsyncSession, user: User, job_id: str) -> bool:
    """Whether this account may link ``job_id`` to one of its history entries.

    Two ways to be the owner, mirroring ``jobs.authorized_job``: the live job
    in the store names this user, or -- once the store has forgotten the job
    (a redeploy, or ``job_ttl_hours``) -- one of this user's own rows already
    points at it, which is how it got there in the first place. A job nobody
    remembers and nobody has claimed is NOT claimable: the files under that id
    may still be on the volume, and "first to name it owns it" is the exact
    rule this exists to refuse.
    """
    from app.core.jobs import JOBS

    job = JOBS.get(job_id)
    if job is not None:
        return job.get("owner_user_id") == user.id
    mine = await db.scalar(
        select(Analysis.id).where(
            Analysis.user_id == user.id, Analysis.job_id == job_id,
        )
    )
    return mine is not None


async def _enforce_cap(db: AsyncSession, user: User) -> None:
    # By tier: a roster of fifteen passes a hundred rows inside a season, and
    # dropping one athlete's spring to make room for another's autumn is the
    # wrong trade (models.user.HISTORY_CAPS).
    stale = (
        await db.execute(
            select(Analysis.id, Analysis.client_id)
            .where(Analysis.user_id == user.id)
            .order_by(Analysis.created_at_ms.desc())
            .offset(history_cap(user.tier))
        )
    ).all()
    if stale:
        await db.execute(delete(Analysis).where(Analysis.id.in_([i for i, _ in stale])))
        await _delete_chats(db, user.id, [c for _, c in stale])


_KEPT_JOB_PARAMS = ("athlete_height_cm", "focus", "camera_side_override",
                    "crank_length_mm", "foot_reference")


def _attach_result(row: Analysis, job_id: str) -> None:
    """Copy the analyzer's full output onto the row, from the live job store.

    The client cannot supply this: it only ever received what its plan allowed,
    and letting it post the "full" result would make the browser the authority
    on its own entitlements. So the server takes it from the job it ran, which
    is the only place the complete object exists.

    Silent when the job has aged out of the store -- the entry is still saved,
    it just cannot be sold or opened by a later upgrade. The client saves within
    seconds of the result appearing, so that window is theoretical.
    """
    from app.core.jobs import JOBS

    job = JOBS.get(job_id) or {}
    result = job.get("result")
    if not result:
        return
    # The coach text is written onto the ROW later -- on unlock, or lazily on
    # the first entitled read -- and never onto the job: a free run makes no
    # LLM call. A re-save inside the job's lifetime used to copy the job's
    # result back over it, coach-less: a $4 unlock (2026-10-14) showed its text
    # in the page's own copy while the server's had none, so another device
    # would have paid for a second, different one.
    prev = row.result or {}
    if prev.get("ai_recommendations") and not result.get("ai_recommendations"):
        result = {**result, "ai_recommendations": prev["ai_recommendations"]}
    # A coach's edits live on the row too, and a re-save must not wipe them.
    if prev.get("coach_edits") and not result.get("coach_edits"):
        result = {**result, "coach_edits": prev["coach_edits"]}
    # What a re-measure needs and the files do not hold: the job itself is gone
    # with the next deploy (main._workable_job).
    params = job.get("params") or {}
    kept = {k: params[k] for k in _KEPT_JOB_PARAMS if params.get(k) is not None}
    if kept:
        result = {**result, "job_params": kept}
    row.result = result
    # Whether this was the account's free preview is decided by the server at
    # upload time and recorded here, so re-opening the report a year later still
    # shows what it showed on the day.
    if job.get("preview"):
        row.preview = True


def _attach_photo_result(row: Analysis, user: User, kind: Any, token: Any) -> None:
    """Put a free photo's full result on its row, from the photo route's stash.

    What ``_attach_result`` does for a clip, for a photo, which has no job: the
    client only ever held the teaser, so the full result comes from the server
    (services/photo_stash), owner-checked. A re-measure with adjusted joints
    re-saves the same entry with a new token and replaces the result -- but
    never once the report is bought: what was paid for stays what it was.
    """
    if kind != "photo" or not token or getattr(row, "unlocked_at_ms", None):
        return
    from app.services import photo_stash

    result = photo_stash.get(user.id, token)
    if result is None:
        return
    prev = row.result or {}
    if prev.get("coach_edits") and not result.get("coach_edits"):
        result = {**result, "coach_edits": prev["coach_edits"]}
    row.result = result


async def _delete_stored_clips(
    db: AsyncSession, user_id: int, client_ids: list[str] | None = None,
) -> int:
    """Remove the footage behind these analyses, before the rows go.

    Clips outlive their analysis now, which quietly created a way to break the
    privacy policy: deleting a history entry used to remove the only reference
    to a file that was already gone, and would now leave it sitting on the
    volume for the rest of its retention period. Deleting the row is the moment
    the person asked for the data to go, so the file goes with it.

    Failures here are logged, not raised: a clip that cannot be unlinked must
    not stop the deletion the customer actually asked for -- the sweeper will
    reach it once no row vouches for it.
    """
    from app.core.jobs import delete_job_files
    from app.services.retention import job_ids_for_user

    job_ids = await job_ids_for_user(db, user_id, client_ids)
    removed = sum(1 for jid in job_ids if delete_job_files(jid))
    if job_ids:
        logger.info(
            "CLIPS_DELETED", user_id=user_id, requested=len(job_ids), removed=removed,
        )
    return removed


def _without_keyframe(data: dict[str, Any], row: Analysis | None = None,
                     user: User | None = None,
                     sellable: bool | None = None,
                     has_keyframe: bool | None = None) -> dict[str, Any]:
    """Entry minus its base64 frame, flagged so the client knows to fetch it.

    ``access`` rides along because the client stored whatever it was shown at
    the time, which may now be less than it is entitled to -- after subscribing,
    or after paying to unlock this one report. It is the signal to go and fetch
    the real thing from ``/analyses/{id}/result`` instead of re-rendering a
    stale teaser.

    ``sellable`` is passed in rather than read off the row, because the only
    thing it asks of ``Analysis.result`` is whether there is one -- and the
    caller can get that answer from the database without fetching half a
    megabyte of JSON to look at it. See ``list_analyses``.
    """
    thin = {k: v for k, v in data.items() if k != "keyframe"}
    # ``data`` still carries the frame on rows the backfill has not reached, so
    # either source counts. Passed in by the listing, which asks the database
    # about the column rather than fetching it.
    thin["has_keyframe"] = (
        bool(data.get("keyframe")) if has_keyframe is None
        else bool(has_keyframe or data.get("keyframe"))
    )
    if row is not None:
        # The server's filing wins over whatever the client last remembered.
        thin["profileId"] = row.profile_id
        thin["athleteId"] = row.athlete_id
        thin["access"] = access_for_stored(user, row)
        # Nothing to reveal: written before results were stored server-side, so
        # an unlock would sell an empty report.
        thin["sellable"] = bool(row.result if sellable is None else sellable)
    return thin


@router.get("/kona-field")
async def get_kona_field(user: User = Depends(get_current_user)) -> dict[str, Any]:
    """The Kona 2026 pro field (kona_field.py), for the dashboard.

    A result only carries the field when it is an aero analysis, and a history
    entry carries none, so the dashboard's "you vs the Kona field" card asks
    here. The same median / middle half / range a result is served -- the
    published study, nothing per rider. Signed-in only, like the screen.
    """
    return pro_field("triathlon") or {}


async def _row_for_reader(
    db: AsyncSession, user: User, client_id: str, athlete_id: int | None,
) -> tuple[User, Analysis]:
    """The analysis a reader may open, and whose it is.

    Normally the caller's own. With ``athlete_id`` naming a LINKED athlete on
    the caller's roster (api/athletes.py), the athlete's -- read at the
    athlete's access level, which is the promise the consent box made.
    """
    from app.api.coach_link import reader_owner

    owner = await reader_owner(db, user, athlete_id)
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == owner.id, Analysis.client_id == client_id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.",
        )
    return owner, row


@router.get("/analyses")
async def list_analyses(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    profile_id: int | None = None,
    athlete_id: int | None = None,
) -> list[dict[str, Any]]:
    rows = await _list_rows(db, user, profile_id=profile_id, athlete_id=athlete_id)
    if has_coach(user.tier):
        # The coach's own clips filed under athletes carry when they were
        # marked as seen, so the squad can tell new from looked-at.
        from app.api.squad import reviews_for

        seen = await reviews_for(db, user, user.id)
        for e in rows:
            if e.get("athleteId") is not None:
                e["reviewedAt"] = seen.get(str(e.get("id") or ""))
    return rows


async def _list_rows(
    db: AsyncSession, owner: User, *, profile_id: int | None = None,
    athlete_id: int | None = None,
) -> list[dict[str, Any]]:
    """``owner``'s history, thin. The coach's view of a linked athlete calls
    this with the athlete as owner (api/athletes.py)."""
    # ``Analysis.result`` is deliberately NOT fetched. It is the analyzer's
    # complete output -- kinogram and keyframe as base64 among it -- and it
    # measures around 490 KB per row against the ~140 KB of ``data`` beside it.
    # None of it is served here: the response needs exactly one fact about it,
    # "is there one", which ``is_not(None)`` answers in the database without
    # reading the value. This used to be a bare ``select(Analysis)``, so a
    # hundred-entry history read roughly 63 MB out of Postgres and into Python
    # to build a response of one or two -- on every load of the app by a
    # signed-in athlete, i.e. exactly the people with the longest histories.
    #
    # ``defer`` rather than a column list so that adding a column to the model
    # does not silently stop it reaching the client; and the ``sellable``
    # expression is selected alongside rather than read off the row afterwards,
    # because touching the deferred attribute would issue a fresh query PER ROW
    # and land somewhere worse than where this started.
    # ``Analysis.keyframe`` is deferred for the same reason and is the larger
    # half of it: the annotated frame is ~45 KB against the ~0.9 KB of
    # everything else an entry holds, and this endpoint has never served it --
    # the client fetches frames one at a time from /analyses/{id}/keyframe as
    # cards scroll in. It could only be skipped once it stopped being a key
    # inside ``data``; see services/keyframe_store.py.
    query = (
        select(
            Analysis,
            Analysis.result.is_not(None).label("sellable"),
            Analysis.keyframe.is_not(None).label("has_keyframe"),
        )
        .options(defer(Analysis.result), defer(Analysis.keyframe))
        .where(Analysis.user_id == owner.id)
        .order_by(Analysis.created_at_ms.desc())
        .limit(history_cap(owner.tier))
    )
    if athlete_id is not None:
        query = query.where(Analysis.athlete_id == athlete_id)
    if profile_id is not None:
        # Filtering to one setup is what makes a trend line mean something:
        # road-bike angles and TT angles are both correct and describe nobody
        # when averaged together.
        query = query.where(Analysis.profile_id == profile_id)
    rows = (await db.execute(query)).all()
    return [
        _without_keyframe(
            row.data, row, owner,
            sellable=bool(sellable), has_keyframe=bool(has_frame),
        )
        for row, sellable, has_frame in rows
        # A coach's clip still in the lane, or stopped by the check, is not a
        # report yet. The batch screen speaks for those (services/coach_lane.py).
        if not (row.data or {}).get("coachHold")
    ]


@router.get("/analyses/{client_id}/keyframe")
async def get_keyframe(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> dict[str, Any]:
    """The annotated keyframe for one of the caller's analyses (data URI)."""
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    return {"keyframe": stored_keyframe(row)}


@router.get("/analyses/{client_id}/overlays")
async def get_overlays(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> dict[str, Any]:
    """Playable URLs for a saved analysis's overlay video(s), for an hour.

    The overlays outlive the job now -- they sit on the volume for the
    clip's retention period -- but a saved report had no way to reach them:
    the job token is gone with the job, and a <video> cannot send the
    session header. So this mints a media token (one job, one hour) and
    returns the URLs with it attached: ``left``/``right`` for a two-sided
    session, ``single`` for one clip, and nothing for a photo or a clip
    whose overlay was never rendered or has been swept.

    Paid readers only, like the kinogram: the overlay is part of what the
    plan buys.
    """
    from app.core.jobs import job_file
    from app.core.security import create_media_token

    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    # A swim clip is footage and nothing else: there is no report to unlock,
    # and watching your own upload is not part of what a plan sells.
    if row.sport == "swim":
        if not row.job_id or not job_file(row.job_id, "input"):
            return {"overlays": {}, "source": None}
        token = create_media_token(owner.id, row.job_id)
        return {"overlays": {}, "source": f"/jobs/{row.job_id}/source?mt={token}"}
    if access_for_stored(owner, row) != ACCESS_FULL:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This report has not been unlocked.",
        )
    if not row.job_id:
        return {"overlays": {}}
    token = create_media_token(owner.id, row.job_id)
    # The clip itself rides along: the crank editor on a saved report draws
    # on it (/jobs/<id>/source), the file in the browser being long gone.
    source = f"/jobs/{row.job_id}/source?mt={token}" if job_file(row.job_id, "input") else None
    # And the board's scrubbing copy on the same token. The URL is handed over
    # whenever the clip exists, built or not: GET /jobs/<id>/proxy makes it on
    # first use, and the board falls back to ``source`` if it cannot.
    proxy = (
        f"/jobs/{row.job_id}/proxy?mt={token}"
        if source and workbench_access(owner) else None
    )
    base = f"/jobs/{row.job_id}/overlay"
    out: dict[str, str] = {}
    for side in ("left", "right"):
        if job_file(row.job_id, f"overlay_{side}"):
            out[side] = f"{base}?side={side}&mt={token}"
    if not out and job_file(row.job_id, "overlay"):
        out["single"] = f"{base}?mt={token}"
    return {"overlays": out, "source": source, "proxy": proxy}


@router.get("/analyses/{client_id}/kinogram")
async def get_kinogram(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> dict[str, Any]:
    """The kinogram for one of the caller's analyses, if they may see it.

    Its own endpoint rather than a field on the history entry, for the same
    reason the keyframe has one: it is a second full-size image, the cabinet
    lists dozens of entries, and almost none of them are opened. The entry
    carries a boolean; the picture is fetched when somebody actually looks.

    Paid readers only -- the kinogram is rendered for every run now, precisely
    so that it exists on the day it is bought, and handing it out beforehand
    would give away the thing that was rendered to be sold.
    """
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    if access_for_stored(owner, row) != ACCESS_FULL:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This report has not been unlocked.",
        )
    return {"kinogram": (row.result or {}).get("kinogram_base64")}


@router.get("/analyses/{client_id}/report.pdf")
async def analysis_report_pdf(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> Response:
    """The report as a file: the same checks as the page, then the PDF service."""
    if not has_full(user.tier):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="The PDF report is part of the Full plan.",
        )
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    if owner.id != user.id and access_for_stored(owner, row) != ACCESS_FULL:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This report has not been unlocked on your athlete's plan.",
        )
    if not row.result:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This analysis was run before full reports were stored.",
        )
    await _refresh_fit_plan(db, row)
    await _ensure_coaching(db, row)
    resp = await saved_report_pdf(db, reader=user, owner=owner, row=row, athlete_id=athlete_id)
    logger.info("REPORT_PDF_FILE", user_id=user.id, analysis=client_id, bytes=len(resp.body))
    return resp


@router.get("/analyses/{client_id}/report", response_class=HTMLResponse)
async def analysis_report(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> HTMLResponse:
    """The Full plan's printable report: one branded A4 document per analysis.

    Served as HTML, not PDF: the browser saves it as a PDF (Print > Save as
    PDF), on a phone as well, and the server needs no Chromium. The coach text
    is written first if the report never had it, as when it is opened in-app.
    """
    if not has_full(user.tier):
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="The PDF report is part of the Full plan.",
        )
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    # The coach reads a linked athlete at the athlete's level, here as on every
    # other reader: the plan that opens this report is theirs, not the coach's.
    if owner.id != user.id and access_for_stored(owner, row) != ACCESS_FULL:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This report has not been unlocked on your athlete's plan.",
        )
    if not row.result:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This analysis was run before full reports were stored.",
        )
    await _refresh_fit_plan(db, row)
    await _ensure_coaching(db, row)
    html = await render_saved_report(db, reader=user, owner=owner, row=row, athlete_id=athlete_id)
    logger.info("REPORT_PDF_SERVED", user_id=user.id, analysis=client_id)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


async def _refresh_fit_plan(db: AsyncSession, row: Analysis) -> None:
    """Read a stored plan against its crank reading again. A crank marked before the
    seatpost card existed left "5 mm" in the plan and in the coach's text; this puts
    the card in and lets _ensure_coaching write the text again to match."""
    from app.main import with_hip_over_bb

    res = row.result or {}
    hob = (res.get("sport_specific_metrics") or {}).get("hip_over_bb") or res.get("hip_over_bb")
    if not isinstance(hob, dict) or not isinstance(res.get("fit_plan"), dict):
        return
    new = with_hip_over_bb(dict(res), hob)
    if new.get("fit_plan") != res.get("fit_plan"):
        row.result = new
        await db.commit()


async def _previous_clip(
    db: AsyncSession, row: Analysis, bars: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The last clip this one can honestly be read against: the app's cmpSame (same
    person, setup, side and position, since the two sides of a bike read differently),
    and not one whose own numbers are in doubt. Same owner, so nothing crosses accounts."""
    from datetime import datetime, timezone

    from app.services.report_pdf import _low_trust
    from app.services.video_analysis.capture_report import film_notes_of

    result = row.result or {}
    if not row.sport or result.get("kind") == "photo":
        return None
    def filmed(r: Analysis) -> int:
        return (r.data or {}).get("filmedAt") or r.created_at_ms or 0
    earlier = (await db.execute(
        select(Analysis).where(
            Analysis.user_id == row.user_id, Analysis.id != row.id,
            Analysis.sport == row.sport, Analysis.kind == row.kind,
            Analysis.athlete_id.is_(row.athlete_id) if row.athlete_id is None
            else Analysis.athlete_id == row.athlete_id,
            Analysis.profile_id.is_(row.profile_id) if row.profile_id is None
            else Analysis.profile_id == row.profile_id,
            Analysis.preview.is_(False), Analysis.result.is_not(None),
        ).order_by(Analysis.created_at_ms.desc()).limit(12)
    )).scalars().all()
    for prev in sorted(earlier, key=filmed, reverse=True):
        r = prev.result or {}
        if (filmed(prev) < filmed(row)
                and r.get("camera_side") == result.get("camera_side")
                and r.get("cycling_position") == result.get("cycling_position")
                and not _low_trust(film_notes_of(r, bars) or [])):
            when = datetime.fromtimestamp(filmed(prev) / 1000, timezone.utc)
            return {"filmed": f"{when.day} {when:%b %Y}", "result": r}
    return None


async def render_saved_report(
    db: AsyncSession, *, reader: User, owner: User, row: Analysis, athlete_id: int | None,
    pdf_url: str | None = None,
) -> str:
    """The branded document for one stored analysis. ``reader`` is whose mark
    goes on it (a coach's, when a coach is the one handing it over); ``owner``
    whose analysis it is."""
    from app.services.report_pdf import render_report_html

    result, meta = await saved_report_meta(db, reader=reader, owner=owner, row=row, athlete_id=athlete_id)
    from app.services.pdf_render import service_url

    if pdf_url and service_url():
        meta["pdf_url"] = pdf_url
    return render_report_html(result, meta)


async def saved_report_pdf(
    db: AsyncSession, *, reader: User, owner: User, row: Analysis, athlete_id: int | None,
) -> Response:
    """The same document as a PDF file, from the PDF service. 503 when there is
    none, and the app prints the page instead."""
    from app.services.pdf_render import PdfUnavailable, file_name, html_to_pdf
    from app.services.report_pdf import doc_title, foot_line, render_report_html

    result, meta = await saved_report_meta(db, reader=reader, owner=owner, row=row, athlete_id=athlete_id)
    meta = {**meta, "pdf": True, "draft": False}
    sport = result.get("sport_type") or result.get("sport") or ""
    try:
        pdf = await html_to_pdf(render_report_html(result, meta), foot_line(meta, sport))
    except PdfUnavailable:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail="The PDF could not be made just now. Print the report page instead.") from None
    from urllib.parse import quote

    name = file_name(doc_title(result, meta))
    ascii_name = name.encode("ascii", "ignore").decode() or "Flapp report.pdf"
    return Response(pdf, media_type="application/pdf", headers={
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name)}",
        "Cache-Control": "no-store",
    })


def coach_owned(reader: User, row: Analysis) -> bool:
    """A clip a coach filmed and filed under an athlete: the report is theirs to
    edit and approve. A linked athlete's own clip never is."""
    return bool(row.athlete_id) and row.user_id == reader.id and has_coach(reader.tier)


def reviewed_line(edits: dict[str, Any]) -> str | None:
    from datetime import datetime, timezone

    at = edits.get("reviewedAt")
    if not isinstance(at, (int, float)):
        return None
    when = datetime.fromtimestamp(at / 1000, timezone.utc)
    return " · ".join(x for x in (str(edits.get("reviewedBy") or ""), f"{when.day} {when:%b %Y}") if x)


async def saved_report_meta(
    db: AsyncSession, *, reader: User, owner: User, row: Analysis, athlete_id: int | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The result and the facts the report is drawn from."""
    from datetime import datetime, timezone

    from app.models.athlete import Athlete
    from app.models.coach import CoachProfile
    from app.models.profile import Profile
    from app.services.video_analysis.biomechanics.cycling_positions import (
        get_position_label,
    )

    result = dict(row.result or {})
    if (result.get("sport_type") or result.get("sport")) == "bike" and not result.get("pro_field"):
        result["pro_field"] = pro_field(result.get("cycling_position"))
    setup = None
    if row.profile_id:
        setup = await db.scalar(select(Profile.name).where(
            Profile.id == row.profile_id, Profile.user_id == owner.id))
    # Whose report: the athlete on the roster when there is one, else the
    # account. A coach's email on an athlete's report is the wrong name.
    who = owner.email
    if row.athlete_id or athlete_id:
        who = await db.scalar(select(Athlete.name).where(
            Athlete.id == (athlete_id or row.athlete_id), Athlete.coach_user_id == reader.id)) or who
    coach = None
    capture_bars = None
    if has_coach(reader.tier):
        prof = await db.get(CoachProfile, reader.id)
        d = (prof.data if prof else None) or {}
        capture_bars = d.get("capture") or None
        if d.get("name") or d.get("logo"):
            coach = {"name": d.get("name") or "", "tagline": d.get("tagline") or "", "logo": d.get("logo")}
    entry = row.data or {}
    when = datetime.fromtimestamp((entry.get("filmedAt") or row.created_at_ms or 0) / 1000, timezone.utc)
    today = datetime.now(timezone.utc)
    position = result.get("cycling_position")
    own = coach_owned(reader, row)
    edits = (result.get("coach_edits") or {}) if own else {}
    return result, {
        "edits": edits,
        "draft": own and not edits.get("reviewedAt"),
        "reviewed": reviewed_line(edits) if own else None,
        "athlete": who,
        "setup": setup,
        "filmed": f"{when.day} {when:%b %Y}",
        "prepared": f"Prepared {today.day} {today:%b %Y}",
        "position_label": get_position_label(position) if position else None,
        "keyframe": stored_keyframe(row),
        "kinogram": result.get("kinogram_base64"),
        "coach": coach,
        "capture_bars": capture_bars,
        "coach_note": entry.get("coachNote") or "",
        "coach_note_by": entry.get("coachName") or "",
        "previous": await _previous_clip(db, row, capture_bars),
    }


@router.get("/analyses/{client_id}/timeline")
async def get_timeline(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> dict[str, Any]:
    """The frame-by-frame record of a saved analysis, for its player.

    Fetched when the saved overlay is opened, like the overlay URLs and the
    kinogram: it is tens of kilobytes the listing has no use for. ``null``
    for a photo, a pair, or a report analyzed before the record existed --
    the player then falls back to the plain video controls.

    Paid readers only, like the overlay it plays over.
    """
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    if access_for_stored(owner, row) != ACCESS_FULL:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="This report has not been unlocked.",
        )
    return {"timeline": _with_band_fields((row.result or {}).get("timeline"))}


def _with_band_fields(timeline: dict[str, Any] | None) -> dict[str, Any] | None:
    """Name the reading each metric is graded against, for records stored
    before the timeline carried it.

    The Workbench board needs it to find the evidence behind a band and to
    put a fitter's own range against the right reading. Filled from the same
    function the analysis uses, never from the key's shape here, so there is
    one answer to "which band is this". An old record has no ``ungraded``
    list: it never kept those series, and inventing one is not possible.
    """
    # Handed back untouched if it is not a record with metrics in it: a
    # stored result is whatever was stored, and this is on the read path of
    # every saved analysis.
    if not isinstance(timeline, dict):
        return timeline
    metrics = timeline.get("metrics")
    if not isinstance(metrics, list) or all(m.get("field") for m in metrics if isinstance(m, dict)):
        return timeline
    from app.services.video_analysis.biomechanics.cycling_positions import (
        band_field_for,
    )

    out = dict(timeline)
    out["metrics"] = [
        ({**m, "field": m.get("field") or band_field_for(str(m.get("key") or ""))}
         if isinstance(m, dict) else m)
        for m in metrics
    ]
    return out


@router.get("/analyses/{client_id}/export")
async def export_analysis(
    client_id: str,
    format: str = "md",
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
) -> Response:
    """The AI export of a SAVED analysis, rather than of a live job.

    ``/jobs/<id>/export`` answers off the job, which expires within hours, and
    gates on the tier -- so it could not serve an unlocked report at all, and
    it stopped serving a subscriber's own report the moment the clip was swept.
    Yet ``export`` was on the list of things a $4 unlock buys. It was the same
    mistake as the annotated video, one step further along: not "we never
    rendered it" but "we render it from something we throw away".

    Nothing new is generated here -- the stored result is the same input the
    job route hands to the same builder.
    """
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    if access_for_stored(owner, row) != ACCESS_FULL:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="The AI export is available once this report is unlocked.",
        )
    if not row.result:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This analysis was run before full reports were stored.",
        )
    if format not in ("md", "json"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="format must be 'md' or 'json'",
        )

    from app.services.export import ai_export

    ext = "json" if format == "json" else "md"
    filename = ai_export.export_filename(row.result, job_id=client_id, ext=ext)
    disposition = {"Content-Disposition": f'attachment; filename="{filename}"'}
    logger.info("EXPORT_STORED", analysis=client_id, fmt=format)
    if format == "json":
        return JSONResponse(
            ai_export.build_json(row.result, job_id=client_id), headers=disposition,
        )
    # The coach's own note travels with the entry, not the result (it was
    # written on the saved report, by a person). Into the markdown it goes.
    entry = row.data or {}
    return PlainTextResponse(
        ai_export.build_markdown(
            row.result, job_id=client_id,
            coach_notes=entry.get("coachNote"),
            coach_name=", ".join(x for x in (entry.get("coachName"), entry.get("coachBio")) if x),
        ),
        media_type="text/markdown; charset=utf-8",
        headers=disposition,
    )


@router.get("/analyses/{client_id}/result")
async def get_analysis_result(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    athlete_id: int | None = None,
    coach: bool = True,
) -> dict[str, Any]:
    """The stored analysis itself, trimmed to what the caller may now see.

    Distinct from the history entry (``data``), which is the client's own
    rendering of a report and was frozen at whatever it was allowed to see that
    day. This serves the analyzer's output, gated at read time -- so subscribing
    opens every past report, and a one-off unlock opens exactly one.

    ``coach=false`` does not wait for missing coaching notes to be written: a
    saved report opens on its numbers and asks for the notes after.
    """
    owner, row = await _row_for_reader(db, user, client_id, athlete_id)
    if not row.result:
        # Ran before results were stored server-side. Saying so is better than
        # returning a shell that looks like a report we lost.
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This analysis was run before full reports were stored.",
        )
    access = access_for_stored(owner, row)
    if access == ACCESS_FULL and coach:
        await _ensure_coaching(db, row)
    from app.services.video_analysis.biomechanics.action_plan_builder import current_road_trunk
    from app.services.video_analysis.biomechanics.axle_level import current_level

    result = gate_for_access(current_level(current_road_trunk(row.result)), access)
    # The field as it is measured today, not as it stood when the clip was
    # analyzed: a report from before a joint was added to it had none.
    if result.get("pro_field"):
        result = {**result, "pro_field": pro_field(result.get("cycling_position"))
                  or result["pro_field"]}
    return {"access": access, "result": result}


async def _ensure_coaching(db: AsyncSession, row: Analysis) -> None:
    """Write the coaching notes if this report was run without them.

    A teaser makes no Gemini call: generating coaching for every free analysis
    would bill us on output nobody sees, and the overwhelming majority of them
    are never bought. So the call is deferred to the moment somebody is
    entitled to read it -- on unlock, or when a subscription opens the history
    retroactively -- and the answer is stored, because they may open it again.

    Failure is not an error here. The rest of the report -- every measurement,
    every finding, the drills -- is what was actually paid for and is already
    on the row; refusing to serve it because a language model was unreachable
    would be a strange way to treat somebody who has just paid.
    """
    result = row.result or {}
    if result.get("ai_recommendations"):
        return
    if result.get("kind") == "photo":
        # A free photo bought for $4 (services/photo_stash): its coaching was
        # never written, for the same reason as a clip's. A withheld score
        # gets none -- coaching a pose we could not measure is that rule
        # broken in prose (main.analyze_photo_endpoint).
        if (result.get("score") or {}).get("withheld"):
            return
        try:
            from app.services.video_analysis.llm_recommendations import (
                generate_photo_recommendations,
            )

            notes = await run_in_threadpool(
                generate_photo_recommendations,
                row.sport or result.get("sport") or "bike", result,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("LAZY_COACHING_FAILED", analysis=row.client_id, err=str(e))
            return
        if not notes:
            return
        row.result = {**result, "ai_recommendations": notes}
        await db.commit()
        logger.info("LAZY_COACHING_WRITTEN", analysis=row.client_id, kind="photo")
        return
    if (result.get("sport_type") or result.get("sport")) == "bike" and result.get("score_withheld"):
        return      # no score, no fit advice (runner.py, 2026-12-15)
    try:
        from app.services.video_analysis.llm_recommendations import (
            generate_recommendations,
        )

        notes = await run_in_threadpool(
            generate_recommendations,
            result.get("sport_type") or result.get("sport") or "run",
            result.get("technique_score"),
            result.get("letter_grade"),
            result.get("detected_issues") or [],
            result.get("angle_statistics") or {},
            result.get("sport_specific_metrics") or {},
            result.get("cycling_position"),
            fit_plan=result.get("fit_plan"),
            focus=result.get("focus"),
            next_steps=result.get("next_steps"),
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("LAZY_COACHING_FAILED", analysis=row.client_id, err=str(e))
        return
    if not notes:
        return
    # Reassigned rather than mutated: SQLAlchemy does not track edits made
    # inside a JSON column's dict, so an in-place update would be dropped on
    # commit and the call would be repeated on every read.
    row.result = {**result, "ai_recommendations": notes}
    await db.commit()
    logger.info("LAZY_COACHING_WRITTEN", analysis=row.client_id)


@router.post("/analyses", status_code=status.HTTP_201_CREATED)
async def save_analysis(
    body: AnalysisIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    await _upsert(db, user, body.model_dump())
    await _enforce_cap(db, user)
    await db.commit()
    return {"ok": True, "id": body.id}


@router.post("/analyses/import")
async def import_analyses(
    body: ImportIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    imported = 0
    for raw in body.items[:MAX_PER_USER]:
        try:
            item = AnalysisIn.model_validate(raw)
        except ValidationError:
            continue
        await _upsert(db, user, item.model_dump())
        imported += 1
    await _enforce_cap(db, user)
    await db.commit()
    return {"imported": imported}


class CompareSide(BaseModel):
    model_config = ConfigDict(extra="allow")
    score: int | None = None
    grade: str | None = None
    trends: dict[str, Any] = Field(default_factory=dict)
    cat: dict[str, Any] = Field(default_factory=dict)
    at: int = 0


class CompareIn(BaseModel):
    sport: str = "run"
    before: CompareSide
    after: CompareSide


@router.post("/compare-summary")
async def compare_summary(
    body: CompareIn,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """AI progress read comparing two of the caller's analyses (paid feature).

    Sends only the compact numeric trend maps to the LLM (no video, no
    personal data). Degrades to a 503 when the LLM is unavailable so the
    client can fall back to the numeric comparison it already shows.
    """
    if not user.is_paid:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="The AI progress summary is available on paid plans.",
        )
    sport = "bike" if body.sport == "bike" else "run"
    # ``generate_progress_summary`` is a blocking HTTP call to Gemini. Awaiting it
    # inline would stall the event loop for its whole duration -- and this service
    # runs a single worker, so every other caller's job-status poll would stall
    # with it. Hand it to the threadpool like the analyze endpoints do.
    result = await run_in_threadpool(
        generate_progress_summary,
        sport, body.before.model_dump(), body.after.model_dump(),
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Could not generate a progress summary right now.",
        )
    return result


@router.delete("/analyses", status_code=status.HTTP_204_NO_CONTENT)
async def delete_all_analyses(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> None:
    """Wipe the caller's whole history (e.g. after analyses run for other people
    polluted their stats). Distinct route from the per-item delete below."""
    await _delete_stored_clips(db, user.id)
    await db.execute(delete(Analysis).where(Analysis.user_id == user.id))
    await _delete_chats(db, user.id)
    await db.commit()


async def _delete_chats(db: AsyncSession, owner_id: int, client_ids: list[str] | None = None) -> None:
    """The report chat goes with the report: a question about a deleted
    analysis quotes numbers the athlete asked us to forget. Every reader's
    thread, the coach's included."""
    from app.models.chat import ChatMessage

    q = delete(ChatMessage).where(ChatMessage.owner_user_id == owner_id)
    if client_ids is not None:
        q = q.where(ChatMessage.analysis_client_id.in_(client_ids))
    await db.execute(q)


@router.delete("/analyses/{client_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_analysis(
    client_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> None:
    await _delete_stored_clips(db, user.id, [client_id])
    await db.execute(
        delete(Analysis).where(
            Analysis.user_id == user.id, Analysis.client_id == client_id,
        )
    )
    await _delete_chats(db, user.id, [client_id])
    await db.commit()


# --------------------------------------------------------------------------
# Equipment profiles: which bike (or which shoes) an analysis was filmed on.
#
# See models/profile.py for why this exists at all. The short version: a rider
# on a road bike and the same rider on a TT bike are two correct sets of angles,
# and averaging them produces a trend line describing nobody.
# --------------------------------------------------------------------------
def _crank(v: float | None) -> float | None:
    if v is None:
        return None
    lo, hi = CRANK_MM_RANGE
    if not lo <= v <= hi:
        raise ValueError(f"Cranks run {lo:g}–{hi:g} mm. Check the number.")
    return round(float(v), 1)


def _position(v: str | None) -> str | None:
    # An unknown position is dropped rather than refused: it is a convenience
    # default, and a stale client must not be unable to save a bike over it.
    return v if v in PROFILE_POSITIONS else None


def _short_text(v: str | None, limit: int) -> str | None:
    v = " ".join((v or "").split())[:limit]
    return v or None


def _year(v: int | None) -> int | None:
    if v is None:
        return None
    lo, hi = bike_catalog.YEAR_RANGE
    if not lo <= int(v) <= hi:
        raise ValueError(f"A model year between {lo} and {hi}, or leave it empty.")
    return int(v)


class _BikeFields(BaseModel):
    """What the bike is (services/bike_catalog.py). Shared by create and patch."""

    bike_family: str | None = None
    bike_model: str | None = None
    frame_size: str | None = None
    bike_year: int | None = None
    bike_generation: str | None = None

    @field_validator("bike_generation")
    @classmethod
    def _generation(cls, v: str | None) -> str | None:
        # A frame the parts data knows, or nothing (services/parts.py).
        from app.services import parts

        return v if v and v in parts.load_frames() else None

    @field_validator("bike_family")
    @classmethod
    def _family(cls, v: str | None) -> str | None:
        return bike_catalog.family_or_none(v)

    @field_validator("bike_model")
    @classmethod
    def _model(cls, v: str | None) -> str | None:
        return _short_text(v, bike_catalog.MAX_MODEL_CHARS)

    @field_validator("frame_size")
    @classmethod
    def _size(cls, v: str | None) -> str | None:
        return _short_text(v, bike_catalog.MAX_SIZE_CHARS)

    @field_validator("bike_year")
    @classmethod
    def _bike_year(cls, v: int | None) -> int | None:
        return _year(v)


_BIKE_COLUMNS = ("bike_family", "bike_model", "frame_size", "bike_year", "bike_generation")


class ProfileIn(_BikeFields):
    name: str = Field(min_length=1, max_length=MAX_NAME_CHARS)
    sport: str = "bike"
    kind: str = DEFAULT_KIND
    crank_length_mm: float | None = None
    position: str | None = None
    # On a coach's account: whose setup this is. Checked against the roster
    # on the way in; anybody else's id files it as the coach's own.
    athlete_id: int | None = None

    @field_validator("crank_length_mm")
    @classmethod
    def _crank_mm(cls, v: float | None) -> float | None:
        return _crank(v)

    @field_validator("position")
    @classmethod
    def _bike_position(cls, v: str | None) -> str | None:
        return _position(v)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Give the profile a name.")
        return v

    @field_validator("sport")
    @classmethod
    def _sport(cls, v: str) -> str:
        return "run" if v == "run" else "bike"

    @field_validator("kind")
    @classmethod
    def _kind(cls, v: str) -> str:
        return v if v in PROFILE_KINDS else DEFAULT_KIND


class ProfilePatch(_BikeFields):
    """Only the fields sent change; sending ``null`` clears crank, position or
    any of the bike fields."""

    name: str | None = Field(default=None, max_length=MAX_NAME_CHARS)
    kind: str | None = None
    archived: bool | None = None
    crank_length_mm: float | None = None
    position: str | None = None

    @field_validator("crank_length_mm")
    @classmethod
    def _crank_mm(cls, v: float | None) -> float | None:
        return _crank(v)

    @field_validator("position")
    @classmethod
    def _bike_position(cls, v: str | None) -> str | None:
        return _position(v)


def _profile_out(p: Profile, used: int = 0) -> dict[str, Any]:
    return {
        "id": p.id, "name": p.name, "sport": p.sport, "kind": p.kind,
        "archived": p.archived, "created_at_ms": p.created_at_ms,
        "crank_length_mm": p.crank_length_mm, "position": p.bike_position,
        "bike_family": p.bike_family, "bike_model": p.bike_model,
        "frame_size": p.frame_size, "bike_year": p.bike_year,
        "bike_generation": p.bike_generation,
        "athlete_id": p.athlete_id,
        "analyses": used,
    }


async def _refuse_if_no_room(db: AsyncSession, user: User) -> None:
    """402 when one more live profile would pass the plan's limit."""
    live = int(
        await db.scalar(
            select(func.count(Profile.id)).where(
                Profile.user_id == user.id, Profile.archived.is_(False),
            )
        )
        or 0
    )
    limit = profile_limit(user.tier)
    if limit == 0:
        # 402, not 403: this is a plan boundary, and the client shows a
        # different thing for "you cannot" than for "you have not paid".
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Saving your bike or your shoes is part of a paid plan.",
        )
    if live >= limit:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=(
                f"Your plan keeps {limit} equipment profile"
                f"{'s' if limit > 1 else ''}. Full keeps ten, and compares "
                f"one setup against another."
            ),
        )


async def _owned_profile(db: AsyncSession, user: User, profile_id: int) -> Profile:
    row = (
        await db.execute(
            select(Profile).where(
                Profile.id == profile_id, Profile.user_id == user.id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        # 404 rather than 403: ids are sequential, and confirming that one
        # exists would be a way to count somebody else's bikes.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Profile not found.",
        )
    return row


TRAIL_LEN = 4


async def _score_trails(
    db: AsyncSession, user_id: int, profile_ids: list[int],
) -> dict[int, list[int]]:
    """The last few video scores filed under each setup, oldest first.

    The same ``Analysis.score`` the history card and the squad table show: a
    withheld score was saved as null and stays out. Photos are left out too --
    a photo is graded on a different scale, and one in the middle of a row of
    video scores would read as a jump that never happened.
    """
    if not profile_ids:
        return {}
    rows = (
        await db.execute(
            select(Analysis.profile_id, Analysis.score)
            .where(
                Analysis.user_id == user_id,
                Analysis.profile_id.in_(profile_ids),
                Analysis.score.is_not(None),
                Analysis.kind == "video",
            )
            .order_by(Analysis.created_at_ms.desc())
        )
    ).all()
    out: dict[int, list[int]] = {}
    for pid, score in rows:
        got = out.setdefault(int(pid), [])
        if len(got) < TRAIL_LEN:
            got.append(int(score))
    return {pid: list(reversed(s)) for pid, s in out.items()}


@router.get("/profiles")
async def list_profiles(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The caller's setups, with how many analyses each holds.

    ``limit`` and ``used`` ride along so the client can render "1 of 1 — a plan
    keeps several" without a second call, and without knowing the tier table.
    """
    rows = (
        await db.execute(
            select(Profile)
            .where(Profile.user_id == user.id)
            .order_by(Profile.archived, Profile.created_at_ms)
        )
    ).scalars().all()
    counts = dict(
        (
            await db.execute(
                select(Analysis.profile_id, func.count(Analysis.id))
                .where(
                    Analysis.user_id == user.id,
                    Analysis.profile_id.is_not(None),
                )
                .group_by(Analysis.profile_id)
            )
        ).all()
    )
    trail = await _score_trails(db, user.id, [p.id for p in rows])
    live = sum(1 for p in rows if not p.archived)
    # Measured CdA rides along on bike setups (api/cda.py): the history and
    # the compare panel read it without a second call.
    from app.api.cda import rows_by_profile

    cda = await rows_by_profile(db, [p for p in rows if p.sport == "bike"], user.id)
    return {
        "profiles": [
            {
                **_profile_out(p, int(counts.get(p.id, 0))), "cda": cda.get(p.id, []),
                "scores": trail.get(p.id, []),
                **({"ladder": cda_math.ladder_status(cda.get(p.id, []))} if p.sport == "bike" else {}),
            }
            for p in rows
        ],
        "limit": profile_limit(user.tier),
        "used": live,
        # The family picker's list, from the one place that names them.
        "bike_families": [
            {"slug": k, "label": v} for k, v in bike_catalog.BIKE_FAMILIES.items()
        ],
        # What a CdA test can say it changed (services/cda_math.py).
        "cda_variables": [{"key": k, "label": v} for k, v in cda_math.VARIABLES.items()],
        # Road aero test (api/road_test.py): shown while the pilot lets this account in.
        "road_test": _road_test_open(user),
    }


@router.post("/profiles", status_code=status.HTTP_201_CREATED)
async def create_profile(
    body: ProfileIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    await _refuse_if_no_room(db, user)
    bike = body.sport == "bike"
    from app.api.athletes import owned_athlete_id

    row = Profile(
        user_id=user.id, name=body.name, sport=body.sport, kind=body.kind,
        created_at_ms=_now_ms(),
        crank_length_mm=body.crank_length_mm if bike else None,
        bike_position=body.position if bike else None,
        athlete_id=await owned_athlete_id(db, user, body.athlete_id),
        **{c: (getattr(body, c) if bike else None) for c in _BIKE_COLUMNS},
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    logger.info("PROFILE_CREATED", user_id=user.id, profile_id=row.id)
    return _profile_out(row)


@router.patch("/profiles/{profile_id}")
async def update_profile(
    profile_id: int,
    body: ProfilePatch,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    row = await _owned_profile(db, user, profile_id)
    if body.name is not None:
        name = body.name.strip()[:MAX_NAME_CHARS]
        if name:
            row.name = name
    if body.kind is not None and body.kind in PROFILE_KINDS:
        row.kind = body.kind
    if row.sport == "bike":
        if "crank_length_mm" in body.model_fields_set:
            row.crank_length_mm = body.crank_length_mm
        if "position" in body.model_fields_set:
            row.bike_position = body.position
        for c in _BIKE_COLUMNS:
            if c in body.model_fields_set:
                setattr(row, c, getattr(body, c))
    if body.archived is not None:
        # Un-archiving can push the account back over its limit (they retired a
        # bike, then downgraded). Refuse rather than silently allow it.
        if not body.archived and row.archived:
            await _refuse_if_no_room(db, user)
        row.archived = body.archived
    await db.commit()
    return _profile_out(row)


@router.delete("/profiles/{profile_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_profile(
    profile_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> None:
    """Remove a setup. Its analyses stay, unfiled.

    Deliberately not a cascade: the history is the athlete's, and the profile
    is a label on it. Losing three months of running because a pair of shoes
    was deleted would be a strange trade. ``archived`` is the softer option and
    the one the UI offers first.
    """
    row = await _owned_profile(db, user, profile_id)
    await db.execute(
        update(Analysis)
        .where(Analysis.user_id == user.id, Analysis.profile_id == row.id)
        .values(profile_id=None)
    )
    # What was measured on the bike goes with the bike (models/cda.py). Said
    # here as well as by the FK: SQLite enforces no ON DELETE without a pragma.
    from app.models.cda import CdaMeasurement

    await db.execute(delete(CdaMeasurement).where(CdaMeasurement.profile_id == row.id))
    await db.delete(row)
    await db.commit()
    logger.info("PROFILE_DELETED", user_id=user.id, profile_id=profile_id)


def _road_test_open(user: User) -> bool:
    from app.api.road_test import road_test_open  # late: road_test imports api.cda

    return road_test_open(user)
