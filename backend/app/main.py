"""FastAPI service for standalone video technique analysis (Milestone 3).

Endpoints
    GET  /                       -> redirect to interactive docs (/docs)
    GET  /health                 -> liveness + whether the pose model is present
    POST /analyze                -> upload a side-view clip, returns a job id
    GET  /jobs/{job_id}          -> job status + full result JSON when done
    GET  /jobs/{job_id}/overlay  -> the annotated overlay .mp4 (if generated)
    GET  /jobs/{job_id}/export   -> the analysis as an AI-readable .md / .json

Async job model: MediaPipe analysis is CPU-bound (~30-60 s per clip), so the
POST returns immediately with a ``job_id`` to poll. Work runs in a background
thread (Starlette runs sync BackgroundTasks in a threadpool, so the event loop
stays free for polling).

Job state is IN-MEMORY: fine for a single worker / MVP, but it does not survive
a restart and is not shared across workers. Move it to Redis or a DB when we add
persistence + multi-worker scaling (M4).

Because nothing else would ever delete them, a background sweeper drops jobs and
their upload directories once they are older than ``settings.job_ttl_hours``,
and concurrent analyses are capped by a semaphore (``max_concurrent_analyses``)
with a bounded queue in front of it (``max_queued_analyses``) -- MediaPipe
"heavy" is CPU/RAM-bound and the threadpool would otherwise start one per
thread and OOM the container.
"""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import hmac
import json
import math
import os
import re
import secrets
import errno
import functools
import shutil
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import structlog
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from app.api import academy as academy_routes
from app.api import auth as auth_routes
from app.api import billing as billing_routes
from app.api.billing import log_billing_configuration
from app.api import changelog as changelog_routes
from app.api import evidence as evidence_routes
from app.api import examples as examples_routes
from app.api import feedback as feedback_routes
from app.api import me as me_routes
from app.api import mobility as mobility_routes
from app.api.mobility import stored_profile as _stored_mobility
from app.core.compression import (
    SelectiveGZipMiddleware,
    accepts_brotli,
    brotli_encode,
)
from app.core.config import production_config_errors, settings
from app.core.db import SessionLocal, get_session, init_db
from app.core.headers import SecurityHeadersMiddleware
from app.core.meminfo import memory_health
from app.core.jobs import (
    ANALYSIS_SLOTS,
    JOBS,
    SLOT_WAIT_TIMEOUT_S,
    STORAGE_FULL_MESSAGE,
    UploadTooLarge,
    authorized_job,
    disk_refuses_uploads,
    storage_alert,
    delete_job_files,
    job_dir_for,
    job_file,
    pending_jobs,
    queue_ahead,
    log_storage_configuration,
    retained_job_ids,
    save_upload,
    sweep_upload_dirs,
    sweeper_loop,
)
from app.core.net import client_ip
from app.core.security import get_current_user, optional_user
from app.models.user import User, crank_access, workbench_access
from app.services import ad_pixel, analytics, failure_log, pricing, since_last
from app.services.analytics import log_analytics_configuration
from app.services.export import ai_export
from app.services.keyframe_store import backfill_keyframes
from app.services.notify import log_email_configuration, unsubscribe_token
from app.services.preview_release import release_orphaned_previews
from app.services.tier_grants import expire_tier_grants, grant_sweeper_loop
from app.services.result_gating import (
    ACCESS_FULL,
    ACCESS_TEASER,
    access_for,
    gate_for_access,
    is_free,
)
from app.services.usage_limits import (
    check_quota,
    next_reset,
    record_usage,
    refund_usage,
)
from app.services.video_analysis.bilateral_session import build_pair_result
from app.services.video_analysis.run_session import build_run_session
from app.services.video_analysis.runner import (
    DEFAULT_BIKE_POSITION,
    VALID_POSITIONS,
    _json_safe,
    run_analysis,
)
from app.services.video_analysis.progress import job_progress_hook

logger = structlog.get_logger()

# Max upload size (bytes). Phone clips are a few MB; cap to avoid abuse.
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
ALLOWED_SUFFIXES = {".mp4", ".mov", ".avi", ".m4v", ".mkv", ".webm"}
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
MAX_PHOTO_BYTES = 30 * 1024 * 1024  # 30 MB

# Can we produce an overlay a BROWSER can play? ``video_visualizer`` re-encodes
# to H.264 with ffmpeg and, when ffmpeg is missing, falls back to OpenCV's mp4v
# muxer -- a file that plays in VLC but that no browser decodes. That fallback
# fails in the one way nothing catches: the file exists, so the job looks
# successful, and the athlete gets a silent black player with no explanation.
#
# So: the encoder's absence is treated as "no overlay for this job", which routes
# into the ``overlay_failed`` path the client already has a sentence for. The
# file is still written, so it stays available on disk for local debugging.
# ffmpeg is installed in the image (see Dockerfile); this guards the day it is not.
OVERLAY_ENCODER_PRESENT = shutil.which("ffmpeg") is not None

# Job store, concurrency cap and expiry all live in app.core.jobs (see there for
# why). Imported under the original names so the routes below read unchanged.

# Per-IP rate limiter (rolling 24h). In-memory: single-instance only, resets on
# restart -- consistent with the in-memory job store. Move to Redis when we
# scale past one replica (M4b).
_RATE_WINDOW_S = 24 * 3600
_rate_hits: dict[str, deque] = {}


def _file_mb(path: str | None) -> float | None:
    """Size of an upload in MB for a failure report; None if it is already gone."""
    try:
        return round(os.path.getsize(path) / 1048576, 1) if path else None
    except OSError:
        return None


def _client_ip(request: Request) -> str:
    """Best-effort client IP (shared with the feedback endpoint)."""
    return client_ip(request)


# Kept but unused by the analysis endpoints: analysis now requires an account,
# so quotas are per-user. A per-IP cap can't be layered on top without punishing
# whole households, gyms and offices behind one NAT address.
def _rate_state(ip: str) -> tuple[int, int]:
    """Return (used, retry_after_seconds) for this IP after pruning old hits."""
    if settings.rate_limit_per_day <= 0:
        return 0, 0
    now = time.time()
    dq = _rate_hits.setdefault(ip, deque())
    while dq and now - dq[0] > _RATE_WINDOW_S:
        dq.popleft()
    retry = int(_RATE_WINDOW_S - (now - dq[0])) + 1 if dq else 0
    return len(dq), retry


def _rate_record(ip: str) -> None:
    _rate_hits.setdefault(ip, deque()).append(time.time())


async def _enforce_quota(
    request: Request, user: User, db: AsyncSession, noun: str,
) -> None:
    """Raise 429 if the caller is over their tier's quota (DB-backed
    monthly/daily). Does NOT record usage -- call after the upload validates so
    a rejected file never burns quota.

    Analysis requires an account, so there is no anonymous branch: the free
    plan *is* the signed-in Starter tier.
    """
    allowed, used, limit, window = await check_quota(db, user)
    if not allowed:
        reset = next_reset(window)
        when = "tomorrow" if window == "day" else "next month"
        logger.info(
            "QUOTA_EXCEEDED", user_id=user.id, tier=user.tier,
            used=used, limit=limit, window=window,
        )
        unit = "day" if window == "day" else "month"
        raise HTTPException(
            status_code=429,
            detail=(
                f"You've used all {limit} {noun}s on your plan this {unit}. "
                f"Your limit resets {when}."
            ),
            headers={"Retry-After": str(
                max(1, int((reset - datetime.now(timezone.utc)).total_seconds()))
            )},
        )


async def claim_preview(db: AsyncSession, user: User, job_id: str) -> bool:
    """Record ``job_id`` as the free preview iff nobody changed the claim since
    ``user`` was read. True when this job holds the preview."""
    from sqlalchemy import update
    from sqlalchemy.orm.attributes import set_committed_value

    seen = user.free_preview_job_id
    same = User.free_preview_job_id.is_(None) if seen is None else User.free_preview_job_id == seen
    res = await db.execute(
        update(User).where(User.id == user.id, same).values(free_preview_job_id=job_id)
        .execution_options(synchronize_session=False)
    )
    await db.commit()
    if res.rowcount != 1:
        return False
    set_committed_value(user, "free_preview_job_id", job_id)
    return True


def preview_available(user: User) -> bool:
    """Whether this account still has its one free preview to spend.

    The claim records the *job*, not a timestamp, so a run that failed can hand
    the preview back: it is the first analysis a new account ever runs -- the
    one most likely to be filmed badly, and the worst possible one to burn.

    A claimed job that has aged out of the store is treated as spent. The store
    keeps a job for ``job_ttl_hours``, which is far longer than anyone waits
    before retrying a failure, so the alternative reading -- "gone, therefore
    forgotten, therefore have another" -- would hand out a fresh preview every
    few hours forever.
    """
    if not is_free(user):
        return False
    claimed = user.free_preview_job_id
    if not claimed:
        return True
    # A photo used to claim the preview ("photo:<ms>"). It no longer does (see
    # photo_access), and a claim it left behind does not count: 95 of the
    # first 183 accounts to meet a paywall spent their one full report on a
    # still that our own banner calls approximate, and 2 of them paid. Their
    # first side-on clip is the report the preview exists to show.
    if claimed.startswith("photo:"):
        return True
    job = JOBS.get(claimed)
    if not job:
        return False
    if job.get("status") == "failed":
        return True
    # A run that COMPLETED and then declined to publish a score did not deliver
    # what the preview exists to show either. The preview is one report worth
    # judging us by; a page reading "not scored" is an honest answer and not
    # that report. Same reasoning as the failed case above, and it became
    # reachable the day the quality gate started withholding the number
    # (2026-08-31) -- before that a gated clip still carried a score, so this
    # branch had nothing to catch.
    return bool((job.get("result") or {}).get("score_withheld"))


def photo_access(user: User) -> str:
    """How much of a photo result this caller sees: full on a plan, the
    score-and-skeleton teaser otherwise. Never the preview.

    A photo is one frame and the report says so; the free preview is one
    report worth judging the product by, and a still is not that report. The
    photo card sells the first video instead (static/index.html,
    renderPhotoUpsell). Paywall read of 2026-10-28: photo-first accounts 95,
    paid 2; video-first 88, paid 14.
    """
    return ACCESS_FULL if not is_free(user) else ACCESS_TEASER


async def _record_and_headers(
    response: Response, request: Request, user: User,
    db: AsyncSession, kind: str,
) -> int:
    """Record one usage event and set X-RateLimit-* headers for the caller.
    Returns the event id (a video job keeps it, to refund on a clean no-pose
    failure -- see _refund_quota_slot)."""
    event_id = await record_usage(db, user.id, kind)
    _, used, limit, _window = await check_quota(db, user)
    response.headers["X-RateLimit-Limit"] = str(limit)
    response.headers["X-RateLimit-Remaining"] = str(max(0, limit - used))
    return event_id


def _small_keyframe(data_uri: str | None, max_w: int = 720, quality: int = 82) -> str | None:
    """Downscale an annotated image (data URI) to a small JPEG data URI for the
    history thumbnail. Returns None on failure."""
    if not data_uri or "," not in data_uri:
        return None
    try:
        import base64

        import cv2
        import numpy as np

        raw = base64.b64decode(data_uri.split(",", 1)[1])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        if w > max_w:
            img = cv2.resize(img, (max_w, int(round(h * max_w / w))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    except Exception:  # noqa: BLE001
        return None


# The loop uvicorn serves on. Worker threads (the ready-mail timer) hand
# coroutines to it instead of starting their own: the database engine's pooled
# asyncpg connections belong to this loop, and a second loop checking one out
# fails with "attached to a different loop" or leaves the pool broken.
SERVER_LOOP: asyncio.AbstractEventLoop | None = None


def _submit_to_server_loop(coro: Any, what: str, **ctx: Any) -> bool:
    """Run ``coro`` on the server loop from any thread; False if there is none."""
    loop = SERVER_LOOP
    if loop is None or loop.is_closed():
        coro.close()
        logger.warning(what + "_NO_LOOP", **ctx)
        return False

    def done(fut: Any) -> None:
        if fut.cancelled():
            return
        err = fut.exception()
        if err is not None:
            logger.warning(what + "_FAILED", err=str(err), **ctx)

    asyncio.run_coroutine_threadsafe(coro, loop).add_done_callback(done)
    return True


async def _do_refund_usage(event_id: int) -> None:
    async with SessionLocal() as db:
        await refund_usage(db, event_id)


def _refund_quota_slot(job_id: str, job: dict[str, Any]) -> None:
    """A video was charged a quota slot at upload time (see
    ``_record_and_headers``) because the job queue has no cheap way to know
    in advance whether a clip will show a usable pose. If it then failed
    cleanly -- no pose found, or the server never got to it -- the slot was
    never spent on anything, so give it back. Called from the analysis
    thread (``_process_job``). A crash in the analysis itself is a different,
    rarer kind of failure and is deliberately not refunded here."""
    event_id = job.get("usage_event_id")
    if event_id is None:
        return
    _submit_to_server_loop(
        _do_refund_usage(event_id), "QUOTA_REFUND", job_id=job_id, event_id=event_id,
    )


def _lifecycle_failure(job: dict[str, Any]) -> None:
    """A clip that failed, or finished without a score: queue the help letters
    (services/lifecycle.py). Called from the analysis thread."""
    from app.services import lifecycle

    uid = job.get("owner_user_id")
    if uid and lifecycle.mode() != "off":
        _submit_to_server_loop(lifecycle.note_failure(uid), "LIFECYCLE_FAILURE", user_id=uid)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global SERVER_LOOP
    SERVER_LOOP = asyncio.get_running_loop()
    # Refuse to serve rather than serve fail-open. Railway keeps the previous
    # container while a new one fails its health check, so this costs a
    # blocked deploy, never an outage.
    unsafe = production_config_errors()
    if unsafe:
        for problem in unsafe:
            logger.critical("UNSAFE_PRODUCTION_CONFIG", problem=problem)
        raise RuntimeError("Refusing to start: " + "; ".join(unsafe))
    await init_db()
    # Same class of problem as the two below: a missing volume breaks nothing
    # visible until somebody's footage is needed weeks later and is not there.
    log_storage_configuration()
    # Say in the deploy log whether checkout can actually charge anyone; every
    # way it can be broken is otherwise silent until a customer hits it.
    log_billing_configuration()
    # Same reason: a delivered review that silently announces itself to
    # nobody looks exactly like one that did.
    log_email_configuration()
    # And again: an empty dashboard reads as "nobody used it", whether that is
    # true or the key was never set.
    log_analytics_configuration()
    if not OVERLAY_ENCODER_PRESENT:
        logger.error(
            "OVERLAY_ENCODER_MISSING",
            detail="ffmpeg not on PATH -- overlay videos are disabled "
                   "(they would be encoded as mp4v, which no browser plays)",
        )
    # Clear anything the previous process left behind before serving. On a
    # volume that is now most of the disk: the job store did not survive the
    # restart but the files did, so without this pass every upload from the
    # previous process would be unreachable AND undeletable -- no live job
    # claims it, and the ids are gone from memory. What the database still
    # vouches for is kept.
    keep = await retained_job_ids()
    if keep is not None:
        swept = await run_in_threadpool(sweep_upload_dirs, keep)
        logger.info("SWEEP_STARTUP", dirs_deleted=swept, retained=len(keep))
    # The same restart that emptied the store took every in-flight analysis
    # with it, and a new account's one free preview if that is what was
    # running. Hand those back before the first request, not after the first
    # complaint (see services/preview_release.py).
    async with SessionLocal() as db:
        await release_orphaned_previews(db)
        # Frames written before they had a column of their own still sit inside
        # the history blob, where the listing cannot avoid reading them. Moving
        # them is a data rewrite, so it is resumable and bounded rather than
        # something a deploy waits on: see services/keyframe_store.py.
        await backfill_keyframes(db)
        # Once at boot as well as every ten minutes: a grant that ran out
        # while the process was down should be gone when it is serving again,
        # not ten minutes later.
        expired = await expire_tier_grants(db)
        if expired:
            logger.info("TIER_GRANTS_SWEPT", expired=expired, at="startup")
    sweeper = asyncio.create_task(sweeper_loop())
    # A tier handed over by hand ("full for ten days, thanks for the
    # feedback") has no Stripe webhook coming to take it back. This is what
    # takes it back -- see services/tier_grants.py.
    grants = asyncio.create_task(grant_sweeper_loop())
    # A coach's batch and intake clips, one at a time (services/coach_lane.py).
    from app.services.coach_lane import lane_loop, open_lane, requeue_open

    open_lane()
    try:
        await requeue_open()
    except Exception as e:  # noqa: BLE001 -- serve anyway; new clips still run
        logger.warning("LANE_REQUEUE_FAILED", err=str(e))
    lane = asyncio.create_task(lane_loop())
    try:
        yield
    finally:
        sweeper.cancel()
        grants.cancel()
        lane.cancel()


# Hide the interactive API docs in production (they expose the full endpoint
# surface to end users). They stay on locally for development. Railway sets
# RAILWAY_ENVIRONMENT on every deploy; VA_ENABLE_DOCS=1 can force them back on.
_docs_on = os.environ.get("VA_ENABLE_DOCS") == "1" or not os.environ.get("RAILWAY_ENVIRONMENT")
app = FastAPI(
    title="Flapp",
    version="0.6.0",
    description="Flapp: side-view running & cycling form analysis with AI coaching.",
    lifespan=lifespan,
    docs_url="/docs" if _docs_on else None,
    redoc_url="/redoc" if _docs_on else None,
    openapi_url="/openapi.json" if _docs_on else None,
)

# Compression. The whole SPA -- CSS, markup and JS -- is inlined in one ~330 KB
# document and was going over the wire uncompressed; gzip takes it to roughly
# 60 KB. Repeat visits were already cheap (the root route ETags and 304s), so
# this is specifically about first paint for a first-time visitor. It also
# covers the server-rendered Academy pages and the JSON API. Text only -- see
# app/core/compression.py for why the stock middleware would break the overlay
# video.
app.add_middleware(SelectiveGZipMiddleware, minimum_size=1000)
# HSTS, no framing, no sniffing, referrer trimmed -- on every response, the
# streamed video included. See core/headers.py for what is deliberately absent.
app.add_middleware(SecurityHeadersMiddleware)

# CORS. The SPA is served by THIS app, so the website needs no cross-origin
# access at all -- every request it makes is same-origin, and CORS headers
# would only let other sites drive the API with someone else's browser.
#
# The one legitimate cross-origin caller is the mobile shell (mobile/): the
# same SPA bundled into a Capacitor WebView, which runs on capacitor://localhost
# (iOS) or https://localhost (Android: Capacitor's default androidScheme has
# been https since 6) and calls this API by absolute URL. Those origins are
# always allowed -- a web page cannot forge a capacitor:// origin, and
# localhost is only ever the device itself or a developer's own machine.
# Without them every request from the installed app dies on the preflight and
# the app reports "Network error" for a login that works in the browser. The
# Android one was missing until the app first ran on a phone (2026-11-01):
# http://localhost was listed on the assumption of the old default.
#
# So: VA_CORS_ORIGINS="*" opts back into the old permissive behaviour; an
# explicit comma-separated list is added ON TOP of the native origins;
# otherwise wildcard locally (a frontend on :3000 during development) and, in
# production, the native app origins only.
NATIVE_APP_ORIGINS = ["capacitor://localhost", "https://localhost", "http://localhost"]


def cors_origins(env: Mapping[str, str] = os.environ) -> list[str]:
    """The allow-list the CORS middleware is built from; empty = not installed."""
    configured = env.get("VA_CORS_ORIGINS", "").strip()
    if configured == "*":
        return ["*"]
    if configured:
        extra = [o.strip() for o in configured.split(",") if o.strip()]
        return NATIVE_APP_ORIGINS + [o for o in extra if o not in NATIVE_APP_ORIGINS]
    return list(NATIVE_APP_ORIGINS) if env.get("RAILWAY_ENVIRONMENT") else ["*"]


_cors_origins = cors_origins()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info("CORS_ENABLED", origins=_cors_origins)
else:
    logger.info("CORS_DISABLED", reason="same-origin only")

# Server-rendered Academy (SEO): /academy hub + article pages, sitemap, robots.
app.include_router(academy_routes.router)
# Accounts: /auth/register, /auth/login, /auth/me.
app.include_router(auth_routes.router)
# Per-user cloud history/progress: /me/analyses.
app.include_router(me_routes.router)
# Billing: /billing/checkout, /billing/webhook, /billing/portal, /billing/orders.
app.include_router(billing_routes.router)
# Expert Review fulfilment queue: /admin/orders (admin tier only).
app.include_router(billing_routes.admin_router)
from app.api import store as store_routes  # noqa: E402

app.include_router(store_routes.router)
# Result feedback: POST /feedback (anyone) + /admin/feedback* (admin tier only).
app.include_router(feedback_routes.router)
# Release notes: /changelog.json (in-app "What's new") + /changelog (public page).
app.include_router(changelog_routes.router)
# Public sample reports: /examples -- what a real analysis looks like to
# somebody who has not signed up, which is the one thing a score-only free
# tier cannot show them.
app.include_router(examples_routes.router)
# Why each reference range is what it is: /bands/evidence.json (the [?] on a band).
app.include_router(evidence_routes.router)
# Off-bike mobility screens: /mobility (profile), /mobility/screen (measure).
app.include_router(mobility_routes.router)
from app.api import prescan as prescan_routes  # noqa: E402
app.include_router(prescan_routes.router)
# The coach behind a Coach account: /me/coach (name, mark, cue library) and
# /me/athletes (the roster). docs/COACH_AREA_PLAN_RU.md.
from app.api import athletes as athlete_routes  # noqa: E402
from app.api import cda as cda_routes  # noqa: E402
from app.api import road_test as road_test_routes  # noqa: E402
from app.api import coach as coach_routes  # noqa: E402
from app.api import coach_link as coach_link_routes  # noqa: E402
from app.api import coach_reports as coach_report_routes  # noqa: E402
from app.api import coach_uploads as coach_upload_routes  # noqa: E402

app.include_router(coach_routes.router)
app.include_router(athlete_routes.router)
app.include_router(coach_link_routes.router)
app.include_router(coach_upload_routes.router)
app.include_router(coach_report_routes.router)
# Measured CdA on setups, and the coach's view of an athlete's setups.
app.include_router(cda_routes.router)
app.include_router(road_test_routes.router)
# Ask about this report: a chat grounded in one saved analysis.
from app.api import chat as chat_routes  # noqa: E402

app.include_router(chat_routes.router)
app.include_router(chat_routes.admin_router)
# Which parts fit this frame (app/data/parts).
from app.api import parts as parts_routes  # noqa: E402

app.include_router(parts_routes.router)
# Races, "seen" marks on clips and groups: what a coach keeps about the squad.
from app.api import squad as squad_routes  # noqa: E402

app.include_router(squad_routes.router)

# The Season Pass as a gift: bought without an account, applied with one
# (services/gift_pass.py).
from app.api import gift as gift_routes  # noqa: E402

app.include_router(gift_routes.router)


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class JobCreated(BaseModel):
    job_id: str
    status: str
    poll_url: str
    # Capability token for this job. The id alone is not a secret worth relying
    # on: it travels in a URL fragment, gets pasted into chats, and a job holds
    # someone's footage. Keep it out of the address bar (the client stores it in
    # sessionStorage) and pass it as ``?t=`` when polling or fetching the overlay.
    job_token: str


class JobStatus(BaseModel):
    job_id: str
    status: str  # queued | processing | completed | failed
    sport: str | None = None
    cycling_position: str | None = None
    # How many clips are ahead of this one while it waits for an analysis slot
    # (0 = next up). Only meaningful while status == "queued".
    queue_ahead: int = 0
    error: str | None = None
    overlay_available: bool = False
    overlay_url: str | None = None
    overlay_failed: bool = False
    # The report is complete and the overlay video is still being rendered:
    # keep polling, it becomes overlay_available (or overlay_failed).
    overlay_rendering: bool = False
    result: dict[str, Any] | None = None
    # A two-sided session analyses two clips in one job, so "processing" lasts
    # about twice as long. Without a word for which clip is running, the wait
    # looks identical to a hang -- and a silent spinner is exactly what makes
    # people reload and lose the run.
    stage: str | None = None
    # 0-100 while processing, from the analysis itself (frames detected so
    # far, then the fixed-cost phases). None when the run cannot count -- a
    # bar that guesses is worse than a sentence that does not.
    progress: int | None = None
    # Joint corrections (bike, paid): the adjustments currently applied to
    # this job's result, how many rounds are left, and -- when a re-measurement
    # failed -- why, with the previous result left standing.
    corrections: list[dict[str, Any]] | None = None
    rounds_left: int | None = None
    recompute_error: str | None = None


# --------------------------------------------------------------------------
# Background worker
# --------------------------------------------------------------------------
# The athlete's own question, on its way to a language model. Capped and
# stripped of newlines: the cap keeps one upload from spending the coach's
# whole token budget on a wall of text, and collapsing newlines stops the
# field being used to fake extra sections in the prompt. It is never used as
# an instruction -- the system prompt decides what the coach does with it.
FOCUS_MAX_CHARS = 200


async def _foot_reference(
    db: AsyncSession, user: User, position: str | None,
    profile_id: Any, athlete_id: Any,
) -> dict[str, Any] | None:
    """The athlete's usual ankle at BDC, from their own earlier bike clips.

    The same narrowing the comparisons use (me._previous_comparable): this
    owner, this athlete (or the owner's own clips), this setup (or the
    unfiled ones), on the position the clip is being graded for. Ids the
    caller does not own count as none, so nothing crosses accounts or
    rosters. None with no earlier clip: a first clip is read as measured.
    """
    from sqlalchemy import select

    from app.api.athletes import owned_athlete_id
    from app.api.me import _owned_profile_id
    from app.models.analysis import Analysis
    from app.services.video_analysis.biomechanics.knee_foot import foot_reference_from

    r = Analysis.result
    # Only the handful of fields the reference reads, never the results
    # themselves: one stored result with its timeline and frames runs to
    # hundreds of KB, and this is on the upload's own request.
    fields = {
        "ankle": r[("sport_specific_metrics", "ankle_at_bdc")],
        "det": r[("sport_specific_metrics", "pose_detector")],
        "det_old": r[("sport_specific_metrics", "sampling", "pose_detector")],
        "sm_side": r[("sport_specific_metrics", "camera_side")],
        "side": r[("camera_side",)],
        "position": r[("cycling_position",)],
        "kind": r[("kind",)],
        "withheld": r[("score_withheld",)],
    }
    try:
        pid = await _owned_profile_id(db, user, profile_id)
        aid = await owned_athlete_id(db, user, athlete_id)
        # A savepoint: a query Postgres refuses must not leave the request's
        # transaction aborted under the quota write that follows.
        async with db.begin_nested():
            rows = (await db.execute(
                select(*(f.as_string().label(k) for k, f in fields.items())).where(
                    Analysis.user_id == user.id, Analysis.sport == "bike",
                    Analysis.athlete_id.is_(None) if aid is None else Analysis.athlete_id == aid,
                    Analysis.profile_id.is_(None) if pid is None else Analysis.profile_id == pid,
                    Analysis.result.is_not(None),
                ).order_by(Analysis.created_at_ms.desc()).limit(24)
            )).mappings().all()
    except Exception as e:  # noqa: BLE001 -- a reference is a refinement, never a reason to refuse a clip
        logger.warning("FOOT_REFERENCE_FAILED", user_id=user.id, err=str(e))
        return None

    def num(v: Any) -> float | None:
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None
        return x if x == x else None

    results = [{
        "kind": m["kind"], "cycling_position": m["position"], "camera_side": m["side"],
        "score_withheld": m["withheld"] not in (None, "", "null", "0", "false", 0, False),
        "sport_specific_metrics": {
            "ankle_at_bdc": num(m["ankle"]), "camera_side": m["sm_side"],
            "pose_detector": m["det"] or m["det_old"],
        },
    } for m in rows]
    return foot_reference_from(results, position) or None


def _clean_focus(raw: str | None) -> str | None:
    if not raw:
        return None
    text = " ".join(str(raw).split())
    return text[:FOCUS_MAX_CHARS] or None


def _process_job(
    job_id: str, input_path: str, sport: str,
    cycling_position: str | None, overlay_path: str | None,
    free: bool = False, preview: bool = False,
    athlete_height_cm: int | None = None,
    focus: str | None = None,
    mobility_profile: dict[str, Any] | None = None,
    camera_side_override: str | None = None,
    crank_length_mm: float | None = None,
    foot_reference: dict[str, Any] | None = None,
    previous_clips: list[dict[str, Any]] | None = None,
) -> None:
    """Run the analysis for a job (executed in a threadpool by BackgroundTasks).

    ``free`` (starter): render the teaser keyframe (skeleton, no angle numbers,
    watermark), skip the paid LLM call, and trim the paid fields out of the
    served result.

    ``preview`` is the one exception per account: the coaching call runs and the
    keyframe keeps its numbers, because a score with nothing to read is a
    demonstration that the product exists rather than that it is worth paying
    for. The measurement table and the training plan are still withheld -- see
    services/result_gating.py for which half goes where and why.
    """
    job = JOBS.get(job_id)
    if job is None:
        return
    # Wait for a slot BEFORE flipping to "processing", so a job sitting in line
    # keeps reporting "queued" (with its position) rather than pretending to
    # work. This blocks a threadpool thread, which is cheap -- what it prevents
    # is N concurrent MediaPipe runs, which is not.
    if not ANALYSIS_SLOTS.acquire(timeout=SLOT_WAIT_TIMEOUT_S):
        logger.warning("JOB_SLOT_TIMEOUT", job_id=job_id)
        job["status"] = "failed"
        job["error"] = (
            "The server was busy for too long and gave up on this clip. "
            "Please try again in a few minutes."
        )
        _refund_quota_slot(job_id, job)
        return
    job["status"] = "processing"
    logger.info("JOB_START", job_id=job_id, sport=sport, position=cycling_position)
    # The report is served the moment it is measured; the overlay video
    # renders on behind it (runner ``overlay_done``) and the poll says
    # ``overlay_rendering`` until the file is whole. 12 s on a 1080p clip,
    # ~40 s on 4K, that nobody waits through any more.
    rendered = threading.Event()

    def _overlay_done(path: str | None) -> None:
        job["overlay_rendering"] = False
        if not path:
            logger.warning("OVERLAY_RENDER_FAILED", job_id=job_id)
        rendered.set()

    wants_overlay = bool(overlay_path) and not free
    job["overlay_rendering"] = wants_overlay
    try:
        result = run_analysis(
            input_path, sport, cycling_position,
            # No overlay video on a free plan, preview included: the annotated
            # video is a subscription feature, not part of the sample.
            overlay_path=None if free else overlay_path,
            # The preview shows its numbers. Burning them out of the frame while
            # the coaching talks about them would be a strange thing to show
            # somebody we are trying to convince.
            hide_angle_values=free and not preview,
            # AI coaching is a paid unlock, and the gate strips it from the
            # response anyway -- generating it for a teaser caller just burns a
            # billed Gemini call on output nobody ever sees. The preview is the
            # one free result where it IS shown, so there it runs.
            recommendations=(not free) or preview,
            # The kinogram IS rendered for free runs, unlike the coaching above
            # -- and the difference is that it cannot be made later. Coaching is
            # a Gemini call that works just as well on the day somebody pays
            # (see me._ensure_coaching); the kinogram needs the clip, and the
            # clip is gone in `job_ttl_hours`. Skipping it here used to mean a
            # $4 unlock handed back a report with a hole in it and no way to
            # fill it. The gate still withholds it from every free response,
            # including the preview -- it is rendered to be sold, not shown.
            kinogram=True,
            # The one real-world length a side view gets. Every tier, free
            # included -- it makes their centimetres correct rather than
            # unlocking anything, and a paywall in front of accuracy is a
            # different product from a paywall in front of detail.
            athlete_height_cm=athlete_height_cm,
            # What this athlete asked us to look at. Reaches the coach, never
            # the measurement: a question cannot change what the pose model saw.
            focus=focus,
            camera_side_override=camera_side_override,
            # Their off-bike range, if they have ever measured it. Also reaches
            # only the advice, never the measurement -- what it decides is
            # whether "get lower" is a sentence we are entitled to write.
            mobility_profile=mobility_profile,
            # The stabilized frames, kept beside the clip so the analysis can
            # be run again with the athlete's joint corrections applied. Same
            # directory, same retention: they expire with the footage.
            frames_store=str(Path(input_path).parent / "landmarks.npz"),
            crank_length_mm=crank_length_mm,
            # The athlete's usual foot angle, from their own earlier clips of
            # this setup (knee_foot.py): the knee at BDC is read at it.
            foot_reference=foot_reference,
            progress=job_progress_hook(job, sport),
            overlay_done=_overlay_done if wants_overlay else None,
            # The upload is the job's own file: a long one is cut in place.
            trim_long=sport in settings.clip_trim_sports,
        )
        safe = _json_safe(result)
        # A moment's state, not part of the report: the poll carries it as
        # overlay_rendering, and the stored result must not say it forever.
        safe.pop("overlay_pending", None)
        # Did the saddle change since the last clip like this one work?
        since_last.attach(safe, previous_clips)
        # Don't leak the server filesystem path; expose the API URL instead.
        if safe.get("overlay_video_path"):
            safe["overlay_video_path"] = f"/jobs/{job_id}/overlay"
        # The WHOLE result is kept. It used to be trimmed here, which quietly
        # decided that a free analysis would never be worth anything later:
        # the paid half was thrown away before anything could store it, so
        # unlocking a report afterwards had nothing to reveal and upgrading
        # could not open the history somebody had already built. Trimming now
        # happens on the way out, per reader -- see ``job_status``.
        job["result"] = safe
        job["preview"] = preview
        if result.get("status") == "completed":
            job["status"] = "completed"
        else:
            job["status"] = "failed"
            job["error"] = result.get("error_message")
            _refund_quota_slot(job_id, job)
        logger.info(
            "JOB_DONE", job_id=job_id, status=job["status"],
            score=safe.get("technique_score"), grade=safe.get("letter_grade"),
        )
        if job["status"] == "completed":
            _schedule_ready_mail(job_id)
        if job["status"] == "failed" or safe.get("score_withheld"):
            _lifecycle_failure(job)
        if wants_overlay and not rendered.wait(OVERLAY_RENDER_WAIT_S):
            # The render still reads the clip; re-encoding it underneath
            # would break the video. Keep the full-size clip this once.
            logger.warning("OVERLAY_RENDER_SLOW", job_id=job_id)
        elif job["status"] == "completed":
            # The clip is kept for weeks; keep it at 1080p (clip_store.py).
            # Still inside the slot, so encoding never runs beside two
            # analyses -- and after the overlay render, which reads the clip.
            from app.services.clip_store import compress_clip
            smaller = compress_clip(input_path)
            if smaller is not None:
                job["input_path"] = str(smaller)
    except Exception as e:  # noqa: BLE001
        logger.warning("JOB_FAILED", job_id=job_id, err=str(e))
        failure_log.report_crash(
            "video", e, job_id=job_id, sport=sport, position=cycling_position,
            stage=job.get("stage"), file_mb=_file_mb(input_path),
        )
        job["status"] = "failed"
        # Never the exception's own text: that is how three athletes were
        # told "'>' not supported between instances of 'NoneType' and 'int'".
        job["error"] = failure_log.user_message(e)
        job["overlay_rendering"] = False
        _lifecycle_failure(job)
    finally:
        ANALYSIS_SLOTS.release()


# --------------------------------------------------------------------------
# Re-measuring a clip with the athlete's joint corrections (bike, paid).
# See docs/LANDMARK_CORRECTION_PLAN_RU.md. The frames the analysis measured
# from are on disk beside the clip (landmark_store); a correction is a
# constant offset per joint applied to all of them, and the measuring half of
# the pipeline runs again without the detector.
# --------------------------------------------------------------------------

_RECOMPUTE_STAGE = "Measuring again with your adjustments…"
_RESET_STAGE = "Restoring the automatic measurement…"
_BASELINE_KEYS = (
    "knee_at_bdc", "knee_at_tdc", "trunk_angle_avg", "hip_angle_avg",
    "elbow_angle_avg", "shoulder_angle_avg", "forearm_tilt_avg",
    "head_alignment_avg", "pelvic_ratio", "saddle_height_assessment",
)


def _baseline_of(result: dict[str, Any]) -> dict[str, Any]:
    """The automatic reading, kept beside every corrected one so the
    adjustment stays visible as a delta rather than replacing history."""
    metrics = result.get("sport_specific_metrics") or {}
    return {
        "technique_score": result.get("technique_score"),
        "letter_grade": result.get("letter_grade"),
        "score_breakdown": result.get("score_breakdown"),
        "metrics": {k: metrics.get(k) for k in _BASELINE_KEYS},
    }


def _rounds_left(job: dict[str, Any]) -> int:
    from app.services.correction_limits import PER_ANALYSIS

    return max(0, PER_ANALYSIS - int(job.get("recompute_rounds") or 0))


def _correction_access(job: dict[str, Any], user: User) -> None:
    """The refusals every corrections call shares. 402 first: the plan is the
    reason most callers will be turned away, and it is the one with a fix."""
    if is_free(user):
        raise HTTPException(
            status_code=402,
            detail=(
                "Adjusting the joint points is part of a paid plan. The "
                "automatic measurement is unchanged."
            ),
        )
    if job.get("sport") != "bike":
        raise HTTPException(400, "Joint adjustment is available for cycling clips only for now.")
    if job.get("pair"):
        raise HTTPException(
            400, "A two-sided session cannot be adjusted yet -- adjust each clip "
            "on its own analysis.",
        )


async def _owned_job(
    job_id: str, token: str | None, user: User, db: AsyncSession,
) -> dict[str, Any]:
    """The job, or -- for its owner, once the in-memory store has forgotten it
    (every deploy, and ``job_ttl_hours`` regardless) -- the job rebuilt from
    what outlives it: the stored analysis and the files on the volume.

    The crank marking used to be reachable only from the report on screen
    right after the analysis: leave the page while a bike clip was being
    measured, come back through History, and the reading a paying athlete had
    been promised was nowhere (Corbin, 2026-10-27). The clip and its measured
    frames sit on the volume for the whole retention period; this is what lets
    a saved report use them. Read-mostly: nothing here re-runs the detector.
    """
    try:
        return authorized_job(job_id, token, user.id)
    except HTTPException:
        from sqlalchemy import select

        from app.core.jobs import job_dir_for
        from app.models.analysis import Analysis

        row = (await db.execute(
            select(Analysis).where(Analysis.user_id == user.id, Analysis.job_id == job_id)
            .order_by(Analysis.id.desc()).limit(1)
        )).scalar_one_or_none()
        if row is None or not row.result:
            raise
        res = dict(row.result)
        clip = job_file(job_id, "input")
        return {
            "status": "completed", "restored": True, "owner_user_id": user.id,
            "sport": row.sport or res.get("sport_type"),
            "cycling_position": res.get("cycling_position"),
            "pair": bool(res.get("pair") or res.get("bilateral")),
            "result": res,
            "frames_store": str(job_dir_for(job_id) / "landmarks.npz"),
            "input_path": str(clip) if clip else None,
            "corrections": res.get("corrections") or [],
            "baseline": res.get("baseline"),
            "recompute_rounds": 1 if res.get("corrections") else 0,
            # Kept with the row since 2026-12-24 (api/me._attach_result). Older
            # rows have none: the height is the account's, the rest is unknown
            # and the analyzer takes its own defaults, as it would on a clip
            # uploaded without them.
            "params": dict(res.get("job_params") or {"athlete_height_cm": user.height_cm}),
        }


async def _workable_job(
    job_id: str, token: str | None, user: User, db: AsyncSession,
) -> dict[str, Any]:
    """``_owned_job`` for what re-measures the clip: the background worker and
    the poll that follows read the job from the store, so one rebuilt from the
    saved analysis is put back there first. Before this the joints of a saved
    report could be moved but not measured: 404 after every deploy."""
    from app.core.jobs import job_dir_for

    job = await _owned_job(job_id, token, user, db)
    if not job.get("restored"):
        return job
    if not job.get("input_path"):
        raise HTTPException(
            410,
            "The clip behind this report is no longer stored, so it cannot be "
            "measured again. Analyze the clip again to adjust it.",
        )
    folder = job_dir_for(job_id)
    overlay = job_file(job_id, "overlay")
    job.update({
        "job_dir": str(folder), "created_at": time.time(), "token": None, "error": None,
        "overlay_path": str(overlay or folder / "overlay.mp4"),
    })
    # Two calls at once keep one job: the first in the store wins.
    return JOBS.setdefault(job_id, job)


def with_hip_over_bb(result: dict[str, Any], block: dict[str, Any]) -> dict[str, Any]:
    """A result with a crank reading, and its fit plan read against it. When that
    changes the plan, the coach's text goes too: it was written to the old plan
    ("move the saddle 5 mm" over a card for a new seatpost) and is written again
    the next time the report is opened (api/me._ensure_coaching)."""
    from app.services.video_analysis.biomechanics.action_plan_builder import apply_hip_over_bb
    from app.services.video_analysis.biomechanics.legs_unread import plan_for

    out = {**result, "hip_over_bb": block}
    fit = result.get("fit_plan")
    if isinstance(fit, dict):
        new = apply_hip_over_bb(fit, block, result.get("cycling_position"))
        if result.get("score_withheld"):
            new = plan_for(result["score_withheld"], new)   # no saddle card on unread legs
        if (new or {}).get("diagnostics") != fit.get("diagnostics"):
            out["fit_plan"] = new
            out.pop("ai_recommendations", None)
    return out


async def _persist_hob(db: AsyncSession, user: User, job_id: str, block: dict[str, Any],
                       crank_length_mm: float | None = None, *, crank_reading: bool = True) -> None:
    """Write a crank reading into the stored analysis, so it survives the
    job store and shows on the saved report -- not only in this tab. With
    both wheel axles marked, the trunk and forearm are levelled on them there
    too (axle_level.py). ``crank_reading`` False (a plan without the crank
    reading): the levelling only."""
    from sqlalchemy import select

    from app.models.analysis import Analysis
    from app.services.video_analysis.biomechanics.axle_level import level_video_result

    rows = (await db.execute(
        select(Analysis).where(Analysis.user_id == user.id, Analysis.job_id == job_id)
    )).scalars().all()
    for row in rows:
        if not row.result:
            continue
        res = level_video_result(dict(row.result), block, crank_length_mm)
        res = {**res, "axles_marked": True}
        if crank_reading:
            res = with_hip_over_bb(res, block)
            res["bike_points"] = block.get("points")
            ssm = res.get("sport_specific_metrics")
            if isinstance(ssm, dict):
                res["sport_specific_metrics"] = {**ssm, "hip_over_bb": block}
        row.result = res
    if rows:
        await db.commit()


def _frames_store_or_410(job: dict[str, Any]) -> Path:
    path = job.get("frames_store")
    if not path or not Path(path).is_file():
        raise HTTPException(
            410,
            "The measured frames of this clip are no longer stored, so its "
            "joints cannot be adjusted. Analyze the clip again to adjust it.",
        )
    return Path(path)


def _with_bike_marks(
    result: dict[str, Any], previous: dict[str, Any] | None,
    frames: list[dict[str, Any]], corrections: list[dict[str, Any]],
    crank_length_mm: float | None,
) -> dict[str, Any]:
    """The crank and axle marks of the report being replaced, on the new one.

    Moving a joint measures the clip again from its frames, and the marks are
    not in the frames: the levelling was dropped, and a trunk read against the
    axles went back to the camera's number (2026-12-24, a score of 54 became
    91 for one nudged hip). The bike did not move, so its tilt holds; the hip
    over the crank is read again, because the hip may be the joint that moved.
    ``frames`` already carry the corrections (``apply_corrections``)."""
    from app.services.video_analysis.biomechanics.axle_level import level_video_result
    from app.services.video_analysis.biomechanics.hip_over_bb import (
        hip_over_bb,
        median_hip,
        report_says_knee_high,
    )

    prev = previous or {}
    level, points = prev.get("level") or {}, prev.get("bike_points")
    out = result
    if level.get("front_up_deg"):
        out = level_video_result(out, {"ref": "axles", "facing": "right",
                                       "tilt_deg": level["front_up_deg"]}, crank_length_mm)
    old = prev.get("hip_over_bb") or {}
    if points and frames:
        hip, shoulder, n = median_hip(frames, result.get("camera_side") or "left", None)
        if hip is not None:
            try:
                block = hip_over_bb(
                    hip, points, aspect=frames[0]["frame_width"] / frames[0]["frame_height"],
                    shoulder=shoulder, crank_length_mm=crank_length_mm,
                    hip_source="video_median", frames=n,
                    cycling_position=result.get("cycling_position"),
                    knee_bdc_high=report_says_knee_high(result),
                )
                block["c_source"] = old.get("c_source") or "user"
                out = {**with_hip_over_bb(out, block), "bike_points": block["points"]}
                ssm = out.get("sport_specific_metrics")
                if isinstance(ssm, dict):
                    out["sport_specific_metrics"] = {**ssm, "hip_over_bb": block}
            except ValueError as e:
                logger.info("HIP_OVER_BB_NOT_KEPT", err=str(e))
    if prev.get("axles_marked"):
        out = {**out, "axles_marked": True}
    # Both steps drop the coach's text when they move what it was written to;
    # it is written again when the report is next read (me._ensure_coaching).
    return out


# What a redraw replaces on a result: the pictures, and what describes them.
_PICTURES = ("keyframe_base64", "keyframe_free_base64", "kinogram_base64", "kinogram")
_PICTURE_NOTES = ("keyframe_crop", "keyframe_joints")


def _pictures_level(result: dict[str, Any] | None) -> tuple[float, float]:
    """The tilt the report's trunk is read with, and the one its video and
    stills were drawn with, in degrees (0 = the picture's edge)."""
    r = result or {}
    return (float((r.get("level") or {}).get("front_up_deg") or 0.0),
            float(r.get("pictures_level") or 0.0))


def _draw_on_axles(
    job: dict[str, Any], result: dict[str, Any], corrections: list[dict[str, Any]],
    overlay_to: str | None,
) -> dict[str, Any]:
    """The clip's pictures drawn again with the numbers of ``result``: the
    trunk and forearm against the axles, and its score on the badge. The video
    goes to ``overlay_to``. Returns what to lay over the result. Until
    2026-12-24 the video kept the camera's numbers: "92" burned into the frame
    beside a report that said 75. Raises when nothing could be drawn."""
    from app.services.video_analysis.biomechanics.corrections import apply_corrections
    from app.services.video_analysis.landmark_store import load_frames
    from app.services.video_analysis.runner import analyze_from_frames

    frames, meta = load_frames(job["frames_store"])
    if corrections:
        apply_corrections(frames, corrections, job["sport"])
    params = job.get("params") or {}
    level, _ = _pictures_level(result)
    withheld = bool(result.get("score_withheld"))
    drawn = analyze_from_frames(
        frames, job["input_path"], job["sport"],
        result.get("cycling_position") or job.get("cycling_position"),
        video_info=meta["video_info"],
        sampling_meta=meta.get("sampling_meta"), stabilizer_ctx=meta.get("stabilizer_ctx"),
        overlay_path=overlay_to, recommendations=False, kinogram=True,
        hide_angle_values=bool(result.get("keyframe_free_base64")),
        athlete_height_cm=params.get("athlete_height_cm"),
        camera_side_override=params.get("camera_side_override") or meta.get("camera_side_override")
        or result.get("camera_side"),
        crank_length_mm=params.get("crank_length_mm"), foot_reference=params.get("foot_reference"),
        picture_level={"front_up_deg": level,
                       "technique_score": None if withheld else result.get("technique_score"),
                       "letter_grade": "" if withheld else result.get("letter_grade")},
    )
    if overlay_to and not drawn.get("overlay_video_path"):
        raise RuntimeError("the overlay video was not rendered")
    if not drawn.get("keyframe_base64"):
        raise RuntimeError("the keyframe was not rendered")
    safe = _json_safe({k: drawn.get(k) for k in _PICTURES})
    notes = _json_safe({k: (drawn.get("sport_specific_metrics") or {}).get(k) for k in _PICTURE_NOTES})
    return {"pictures": {k: v for k, v in safe.items() if v is not None},
            "notes": {k: v for k, v in notes.items() if v is not None}, "level": level}


def _with_pictures(result: dict[str, Any], drawn: dict[str, Any]) -> dict[str, Any]:
    out = {**result, **drawn["pictures"], "pictures_level": drawn["level"]}
    if isinstance(out.get("sport_specific_metrics"), dict):
        out["sport_specific_metrics"] = {**out["sport_specific_metrics"], **drawn["notes"]}
    return out


def _redraw_job(job_id: str, seq: int) -> dict[str, Any] | None:
    """Draw a marked clip's pictures again (threadpool). None when the marks or
    the joints changed meanwhile, or nothing could be drawn: the report keeps
    the pictures it had, and says they carry the camera's numbers."""
    job = JOBS.get(job_id)
    if job is None:
        return None
    if not ANALYSIS_SLOTS.acquire(timeout=SLOT_WAIT_TIMEOUT_S):
        if job.get("redraw_seq") == seq:
            job["redraw"] = "failed"
        return None
    tmp = Path(job["job_dir"]) / f"redraw_{seq}.mp4"
    try:
        if job.get("redraw_seq") != seq:
            return None
        overlay = job_file(job_id, "overlay")
        drawn = _draw_on_axles(job, job["result"], list(job.get("corrections") or []),
                               str(tmp) if overlay else None)
        if job.get("redraw_seq") != seq:
            return None
        if overlay:
            os.replace(tmp, overlay)
        # The same object: the crank endpoint and the poll hold on to it.
        job["result"].update(_with_pictures(job["result"], drawn))
        job["redraw"] = "done"
        logger.info("REDRAW_DONE", job_id=job_id, level=drawn["level"], video=bool(overlay))
        return drawn
    except Exception as e:  # noqa: BLE001 -- the report stands without it
        logger.warning("REDRAW_FAILED", job_id=job_id, err=str(e))
        failure_log.report_crash("redraw", e, job_id=job_id, sport=job.get("sport"))
        if job.get("redraw_seq") == seq:
            job["redraw"] = "failed"
        return None
    finally:
        tmp.unlink(missing_ok=True)
        ANALYSIS_SLOTS.release()


async def _redraw_pictures(job_id: str, user_id: int, seq: int) -> None:
    """``_redraw_job``, and its pictures onto the saved analysis: the page may
    be closed by the time they are ready."""
    from sqlalchemy import select

    from app.models.analysis import Analysis

    drawn = await run_in_threadpool(_redraw_job, job_id, seq)
    if drawn is None:
        return
    async with SessionLocal() as db:
        rows = (await db.execute(select(Analysis).where(
            Analysis.user_id == user_id, Analysis.job_id == job_id))).scalars().all()
        for row in rows:
            # A row marked differently meanwhile gets its own redraw.
            if row.result and abs(_pictures_level(row.result)[0] - drawn["level"]) < 0.05:
                row.result = _with_pictures(dict(row.result), drawn)
                if row.keyframe:
                    row.keyframe = drawn["pictures"]["keyframe_base64"]
        await db.commit()


def _process_recompute(
    job_id: str, corrections: list[dict[str, Any]],
    mobility_profile: dict[str, Any] | None,
) -> None:
    """Run the measuring half again on the stored frames (threadpool).

    An empty ``corrections`` list is the reset: the automatic measurement,
    re-rendered. Whatever happens, the job ends ``completed`` -- on a failure
    the previous result is left standing and ``recompute_error`` says why,
    because a clip that WAS measured must not turn into one that was not.
    """
    job = JOBS.get(job_id)
    if job is None:
        return
    previous = job.get("result")
    # A redraw still under way was for the joints as they were.
    job["redraw_seq"], job["redraw"] = int(job.get("redraw_seq") or 0) + 1, None
    if not ANALYSIS_SLOTS.acquire(timeout=SLOT_WAIT_TIMEOUT_S):
        job["status"], job["stage"] = "completed", None
        job["recompute_error"] = (
            "The server was busy for too long; your previous measurement is "
            "unchanged. Please try again in a few minutes."
        )
        return
    job["status"], job["stage"] = "processing", (
        _RECOMPUTE_STAGE if corrections else _RESET_STAGE
    )
    try:
        from app.services.video_analysis.biomechanics.corrections import (
            apply_corrections,
        )
        from app.services.video_analysis.landmark_store import load_frames
        from app.services.video_analysis.runner import analyze_from_frames

        frames, meta = load_frames(job["frames_store"])
        if corrections:
            apply_corrections(frames, corrections, job["sport"])
        params = job.get("params") or {}
        # Axles marked: the pictures are drawn after the numbers are levelled.
        levelled = bool(_pictures_level(previous)[0])
        result = analyze_from_frames(
            frames, job["input_path"], job["sport"], job.get("cycling_position"),
            video_info=meta["video_info"],
            sampling_meta=meta.get("sampling_meta"),
            stabilizer_ctx=meta.get("stabilizer_ctx"),
            overlay_path=None if levelled else job.get("overlay_path"),
            recommendations=True, hide_angle_values=False, kinogram=not levelled,
            athlete_height_cm=params.get("athlete_height_cm"),
            focus=params.get("focus"),
            mobility_profile=mobility_profile,
            camera_side_override=(
                params.get("camera_side_override") or meta.get("camera_side_override")
            ),
            corrections=corrections or None,
            crank_length_mm=params.get("crank_length_mm"),
            foot_reference=params.get("foot_reference"),
        )
        if result.get("status") != "completed":
            raise RuntimeError(result.get("error_message") or "re-measurement failed")
        safe = _json_safe(result)
        since_last.attach(safe, params.get("previous_clips"))
        safe = _with_bike_marks(safe, previous, frames, corrections, params.get("crank_length_mm"))
        if levelled:
            safe = _with_pictures(safe, _draw_on_axles(job, safe, corrections, job.get("overlay_path")))
            safe["overlay_video_path"] = job.get("overlay_path")
        if safe.get("overlay_video_path"):
            safe["overlay_video_path"] = f"/jobs/{job_id}/overlay"
        safe["baseline"] = job.get("baseline") if corrections else None
        safe["plausibility_warnings"] = job.get("plausibility_warnings") or []
        job["result"] = safe
        job["corrections"] = list(corrections)
        job["recompute_error"] = None
        if not corrections:
            job["recompute_rounds"] = 0
            job["baseline"] = None
        # For the record beside the frames: an Expert Review opened later
        # should see what the athlete moved, and by how much.
        try:
            (Path(job["job_dir"]) / "corrections.json").write_text(
                json.dumps({
                    "corrections": job["corrections"],
                    "baseline": job.get("baseline"),
                    "plausibility_warnings": safe["plausibility_warnings"],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError as e:
            logger.warning("CORRECTIONS_RECORD_FAILED", job_id=job_id, err=str(e))
        logger.info(
            "RECOMPUTE_DONE", job_id=job_id, corrections=len(corrections),
            score=safe.get("technique_score"),
            baseline=((job.get("baseline") or {}).get("technique_score")),
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("RECOMPUTE_FAILED", job_id=job_id, err=str(e))
        failure_log.report_crash("recompute", e, job_id=job_id, sport=job.get("sport"))
        job["result"] = previous
        if corrections:
            # The round was not delivered, so it is not spent.
            job["recompute_rounds"] = max(0, int(job.get("recompute_rounds") or 0) - 1)
        job["recompute_error"] = (
            "We couldn't re-measure this clip with those adjustments. Your "
            "previous measurement is unchanged."
        )
    finally:
        job["status"], job["stage"] = "completed", None
        ANALYSIS_SLOTS.release()


def _process_pair_job(
    job_id: str, left_path: str, right_path: str, cycling_position: str | None,
    overlay_left: str | None, overlay_right: str | None,
    athlete_height_cm: int | None = None,
    focus: str | None = None,
    mobility_profile: dict[str, Any] | None = None,
    sport: str = "bike",
    crank_length_mm: float | None = None,
) -> None:
    """Analyse both side clips of one ride and merge them into one verdict.

    Runs inside a SINGLE analysis slot. Two clips take about twice as long, but
    claiming two slots for one job would let a pair monopolise a small server
    and could deadlock it outright when capacity is two.

    Which clip is which is not detected here -- the rider put each file in a
    labelled slot, so each analysis is told its side outright. That is the same
    override the single-clip form offers, and on a pair it is free: nobody
    uploads two clips without knowing which is which.

    Per-clip coaching prose is deliberately NOT generated (``recommendations``
    off). One report per leg is the contradiction this feature exists to end;
    the merged result gets one report written about the merged numbers, which
    is also one Gemini call instead of two.
    """
    job = JOBS.get(job_id)
    if job is None:
        return
    if not ANALYSIS_SLOTS.acquire(timeout=SLOT_WAIT_TIMEOUT_S):
        logger.warning("JOB_SLOT_TIMEOUT", job_id=job_id)
        job["status"] = "failed"
        job["error"] = (
            "The server was busy for too long and gave up on this session. "
            "Please try again in a few minutes."
        )
        return
    job["status"] = "processing"
    logger.info("PAIR_JOB_START", job_id=job_id, position=cycling_position)
    try:
        # The slots ARE the side declaration, and on a bike each clip is
        # analysed as the side its slot names -- a clip in the wrong slot is
        # measured on its far leg, which produces a full report about the
        # wrong leg and nothing that looks like an error. The footage says
        # which side it is (the depth vote, which every single-clip analysis
        # already trusts), so the job checks the slot against it: two clips
        # swapped with each other are put right and the rider is told; two
        # clips of the same side are refused, because no swap makes a pair.
        # At most one analysis is thrown away.
        slots = {"left": (left_path, overlay_left), "right": (right_path, overlay_right)}
        swapped = False
        results: dict[str, dict[str, Any]] = {}
        while len(results) < 2:
            side = "left" if "left" not in results else "right"
            n = len(results) + 1
            path, overlay = slots[side]
            job["stage"] = f"Analyzing the {side}-side clip ({n} of 2)…"
            hook = job_progress_hook(
                job, sport, prefix=f"{side.capitalize()} side, {n} of 2 · ",
                span=((n - 1) / 2, n / 2),
            )
            res = run_analysis(
                path, sport, cycling_position if sport == "bike" else None,
                overlay_path=overlay,
                recommendations=False,
                kinogram=True,
                athlete_height_cm=athlete_height_cm,
                focus=focus,
                mobility_profile=mobility_profile if sport == "bike" else None,
                # Bike only: a run side view sees both legs, so a user-set
                # unilateral lock there would claim a certainty the sport
                # does not have. The slots still say which clip is which.
                camera_side_override=side if sport == "bike" else None,
                crank_length_mm=crank_length_mm if sport == "bike" else None,
                progress=hook,
                trim_long=sport in settings.clip_trim_sports,
            )
            if res.get("status") != "completed":
                job["status"] = "failed"
                job["error"] = (
                    f"The {side}-side clip could not be analysed: "
                    f"{res.get('error_message') or 'unknown error'}"
                )
                return
            conflict = res.get("camera_side_conflict") or {}
            if conflict.get("confident"):
                # The side they are missing is the one neither clip shows.
                missing = "right" if conflict["detected"] == "left" else "left"
                if side == "left" and not swapped:
                    logger.info("PAIR_SLOTS_SWAPPED", job_id=job_id, **conflict)
                    slots = {"left": slots["right"], "right": slots["left"]}
                    swapped = True
                    continue
                # Either both clips read as the same side, or the swap did
                # not help: there is no pair here.
                job["status"] = "failed"
                job["error"] = (
                    f"Both clips look like they were filmed from the "
                    f"{conflict['detected']} side ({conflict['votes_against']} of "
                    f"{conflict['votes']} frames agree on the one in the {side} "
                    f"slot). A two-sided session needs one clip of each side -- "
                    f"film the {missing} side and try again."
                )
                logger.info("PAIR_SAME_SIDE", job_id=job_id, slot=side, **conflict)
                return
            results[side] = res
        if swapped:
            # The overlays were rendered to the paths the slots named, and
            # the slots were swapped: what is in overlay_left.mp4 is now the
            # right side's clip. Follow the files.
            overlay_left, overlay_right = overlay_right, overlay_left

        job["stage"], job["progress"] = "Merging both sides…", 99
        if sport == "run":
            # A run pair shares no rigid object to pool geometry against --
            # what it shares is the athlete. See run_session.py: the metrics
            # both clips measure independently become the session's own error
            # bar, and the merge is refused outright when either clip failed
            # the leg-identity check.
            session = build_run_session(results["left"], results["right"])
            # The score, the angle table and the findings cannot be merged --
            # a run pair shares no ruler to pool them against -- so they are
            # carried from ONE clip, and it has to be the same clip the
            # unmergeable summary values came from. It was hardcoded to the
            # left while run_session picked its own base by whichever summary
            # dict had more keys, so a session could show the left clip's score
            # above the right clip's knee angles, both labelled "both sides".
            base = results[session["base_side"]]
            # `timeline` too: it is one clip's frames, and the pair panel
            # plays two overlays. Until it carries one record per side, a
            # session has no player timeline rather than the wrong one.
            merged = {k: v for k, v in base.items()
                      if k not in ("keyframe_base64", "overlay_video_path",
                                   "kinogram_base64", "ai_recommendations",
                                   "timeline")}
            merged["run_session"] = session["session"]
            merged["keyframe_base64"] = base.get("keyframe_base64")
            if session["merged_summary"] is not None:
                merged["sport_specific_metrics"] = session["merged_summary"]
                merged["camera_side"] = "both"
        else:
            merged = build_pair_result(
                results["left"], results["right"], cycling_position,
                recommendations=True,
            )
        if swapped:
            # The loud channel, first in line: the rider's own labelling was
            # wrong and the session silently doing the right thing would leave
            # them believing the slots mean nothing.
            summary = dict(merged.get("sport_specific_metrics") or {})
            summary["quality_warnings"] = [
                "The two clips were in each other's slots -- the one marked "
                "Left was filmed from the right side and vice versa. They were "
                "swapped before analysis, so every number here is the side the "
                "footage actually shows.",
                *(summary.get("quality_warnings") or []),
            ]
            merged["sport_specific_metrics"] = summary
            if isinstance(merged.get("bilateral"), dict):
                merged["bilateral"]["slots_swapped"] = True
        safe = _json_safe(merged)
        # BOTH overlays are kept and both are offered. The rider filmed two
        # clips; showing one and silently dropping the other was the first
        # version's mistake -- it made a two-sided session look like it had
        # only half happened.
        job["overlay_paths"] = {
            side: path for side, path in
            (("left", overlay_left), ("right", overlay_right))
            if path and Path(path).exists()
        }
        base_side = (safe.get("bilateral") or {}).get("base_side") or "left"
        chosen = job["overlay_paths"].get(base_side or "") or next(
            iter(job["overlay_paths"].values()), None,
        )
        if chosen:
            job["overlay_path"] = chosen
            safe["overlay_video_path"] = f"/jobs/{job_id}/overlay"
        if safe.get("bilateral") is not None:
            safe["bilateral"]["overlays"] = {
                side: f"/jobs/{job_id}/overlay?side={side}"
                for side in job["overlay_paths"]
            }
        job["result"] = safe
        job["preview"] = False
        job["status"] = "completed"
        job["stage"] = None
        logger.info(
            "PAIR_JOB_DONE", job_id=job_id,
            combined=(safe.get("bilateral") or {}).get("combined"),
            score=safe.get("technique_score"),
        )
        _schedule_ready_mail(job_id)
        from app.services.clip_store import compress_clip
        for clip in (left_path, right_path):
            compress_clip(clip)
    except Exception as e:  # noqa: BLE001
        logger.warning("PAIR_JOB_FAILED", job_id=job_id, err=str(e))
        failure_log.report_crash(
            "pair", e, job_id=job_id, sport=sport, position=cycling_position,
            stage=job.get("stage"),
            file_mb=(_file_mb(left_path) or 0) + (_file_mb(right_path) or 0) or None,
        )
        job["status"] = "failed"
        job["error"] = failure_log.user_message(e)
    finally:
        job["stage"] = None
        ANALYSIS_SLOTS.release()


# How long the job keeps its analysis slot after the report is served while
# the overlay renders behind it (ffmpeg's own limit is 300 s). Past it the clip
# is left uncompressed rather than re-encoded under a render still reading it.
OVERLAY_RENDER_WAIT_S = 360

# How long after a result lands we wait to see whether anybody came for it.
# The client polls every 2.5 s, so a tab that is still open marks the job seen
# almost immediately; this only has to outlast a slow network and a phone that
# woke up late.
READY_MAIL_GRACE_S = 45


def _schedule_ready_mail(job_id: str) -> None:
    """Email the athlete IF they are not there when their result lands.

    A timer, not a queue, because the job store is already in-memory and
    single-instance (see core/jobs.py): a durable notification would need
    durable jobs first, and promising delivery this cannot keep would be worse
    than the current honest gap -- a restart mid-grace loses the mail, and the
    result is still waiting in their history.
    """
    def check() -> None:
        job = JOBS.get(job_id)
        if not job or job.get("seen") or job.get("mailed"):
            return
        job["mailed"] = True
        _submit_to_server_loop(_send_ready_mail(job_id, job), "READY_MAIL", job_id=job_id)

    timer = threading.Timer(READY_MAIL_GRACE_S, check)
    timer.daemon = True          # never hold a shutdown open for a courtesy mail
    timer.start()


async def _send_ready_mail(job_id: str, job: dict[str, Any]) -> None:
    """Look the owner up, respect their preference, send once."""
    user_id = job.get("owner_user_id")
    if not user_id:
        return
    from app.services.notify import analysis_ready_email, email_enabled, send_email
    if not email_enabled():
        return
    async with SessionLocal() as db:
        user = await db.get(User, user_id)
        if not user or not user.email or not user.notify_on_ready:
            return
        email = user.email
        token = unsubscribe_token(user.id)
        uid = user.id
    result = job.get("result") or {}
    base = (settings.public_base_url or "").rstrip("/")
    subject, text, html = analysis_ready_email(
        sport=result.get("sport_type") or "run",
        score=result.get("technique_score"),
        grade=result.get("letter_grade"),
        report_url=f"{base}/app#job={job_id}",
        unsubscribe_url=f"{base}/unsubscribe?u={uid}&t={token}",
    )
    await run_in_threadpool(send_email, email, subject, text, html)
    logger.info("READY_MAIL_SENT", job_id=job_id)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
STATIC_DIR = Path(__file__).parent / "static"

# Content types for the formats this app ships, declared rather than looked up.
#
# ``mimetypes`` seeds itself from the HOST -- the Windows registry here,
# /etc/mime.types in the container -- so the type of a file we serve depended on
# what the machine happened to know. It did not know webp: every image on the
# landing page, the capture guide and the sample reports went out as
# ``application/octet-stream``, which loses CDN image handling and can make a
# browser offer a download instead of a picture.
#
# Registered at import so it applies to StaticFiles and FileResponse alike.
for _mime, _ext in (
    ("image/webp", ".webp"),
    ("font/woff2", ".woff2"),
    ("image/avif", ".avif"),
    ("text/csv", ".csv"),
):
    mimetypes.add_type(_mime, _ext)


class _RevalidatingStatic(StaticFiles):
    """Static media a deploy can actually replace.

    The shells below are served ``no-cache``, so a deploy changes the HTML for
    everyone at once -- but the media that HTML points at was mounted bare,
    with no cache headers at all. Browsers then fall back to HEURISTIC
    freshness (roughly a tenth of the file's age), which is how a hero video
    swapped in August went on playing the July clip for anyone who had already
    visited: fresh markup, stale film. The filenames here are stable by design,
    so correctness has to come from revalidation rather than from the URL.

    ETag and Last-Modified still do the real work -- the common answer is a
    304, so this costs a round-trip, not the four megabytes.
    """

    async def get_response(self, path: str, scope: Any) -> Response:
        response = await super().get_response(path, scope)
        response.headers.setdefault("Cache-Control", "no-cache, must-revalidate")
        return response


# Landing-page media (hero video, product screenshots). StaticFiles handles
# Range requests and conditional GETs, which the hero <video> relies on.
app.mount("/media", _RevalidatingStatic(directory=STATIC_DIR / "media"), name="media")


# The SPA's own code, lifted out of the document it is written in.
#
# index.html carries the whole app in one <script> block -- 538 KB of it,
# against ~110 KB of markup. That is the source file, and it stays the source
# file: the front-end tests read it as a string, and the mobile shell copies it
# whole into a local bundle where a second file would buy nothing. The split
# happens on the way OUT instead, so the served page is markup with a
# content-hashed <script src> and the code is a resource of its own.
#
# What that buys is caching. The shell is stamped with a build id and served
# no-cache, so every deploy re-sends the entire document to everyone who comes
# back. Most deploys do not touch the app's code -- a colour, a heading, a
# price -- and after this one those cost a 25 KB document instead of a 163 KB
# one, with the code answered out of the browser's cache on a URL that only
# changes when the code does.
#
# Attribute-less <script>…</script>, which is how both of the SPA's are
# written. The BIGGEST one is the app; the small bootstrap in <head> has to
# stay where it is (it runs before the body exists), and so does anything
# analytics injects later.
_INLINE_SCRIPT = re.compile(r"<script>(.*?)</script>", re.DOTALL)

# Below this, extracting is a losing trade: a round trip costs more than the
# bytes. Comfortably above the head bootstrap (362 chars) and the landing
# page's scripts, comfortably below the app (538 KB).
_SPA_SCRIPT_MIN = 50_000


@lru_cache(maxsize=4)
def _spa_script(filename: str) -> str | None:
    """The app's inline script body, or None if this shell has no big one.

    Only the landing page is in the second category, and it is small enough
    that taking its script out would trade a cacheable resource for an extra
    round trip on the page whose whole job is to paint fast.
    """
    try:
        doc = (STATIC_DIR / filename).read_text(encoding="utf-8")
    except OSError:
        return None
    bodies = _INLINE_SCRIPT.findall(doc)
    if not bodies:
        return None
    biggest = max(bodies, key=len)
    return biggest if len(biggest) >= _SPA_SCRIPT_MIN else None


@lru_cache(maxsize=4)
def _spa_script_version(filename: str) -> str:
    """Content hash of the extracted script, for its cache-busting URL."""
    body = _spa_script(filename)
    if body is None:
        return "0"
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]


@lru_cache(maxsize=8)
def _static_version(filename: str) -> str:
    """A short hash of a static file's bytes, for cache-busting its URL.

    Cached for the process: these files do not change under a running server,
    and hashing 109 KB on every page load to learn that would be a strange way
    to save bandwidth. A deploy restarts the process, which is exactly when the
    answer can differ.
    """
    try:
        data = (STATIC_DIR / filename).read_bytes()
    except OSError:
        return "0"
    return hashlib.sha256(data).hexdigest()[:12]


# Rendered shells, keyed by everything that can change one. Same reasoning as
# ``_static_version`` above, and the same lifetime: the inputs are the file on
# disk, the price catalogue, the analytics key and the request's own origin --
# the first three are fixed for the life of the process, and the fourth is one
# of a handful of hostnames that answer.
#
# It is worth caching because the work is not small: the SPA shell is ~650 KB,
# and rendering it means a disk read, ten full-document string replacements and
# two SHA-256 passes -- about 19 ms of CPU, measured, on a machine faster than
# the container. That was being paid on EVERY request to ``/`` or ``/app``,
# including the ones that end in a 304, because the ETag can only be compared
# after the document it describes has been built. On a single-worker box whose
# CPU is already the analysis bottleneck, that is the landing page competing
# with somebody's clip.
#
# ``lru_cache`` rather than a plain dict for the bound: the origin comes from
# request headers, so an attacker varying Host must not be able to grow this
# without limit. Same backstop as ``_BROTLI_CACHE_MAX``, same handful of real
# entries (2 documents x the domains that answer).
# The coach page is the v3 landing with two regions swapped: its HEAD (title,
# description, social tags) and its BODY (nav to footer). Styles and scripts
# stay the landing's, so the coach board keeps the exact look and motion it
# had as a section of that page, and there is one stylesheet to maintain.
COACH_PAGE = "landing-coach.html"
# Pages built the same way: the blocks cut from the landing on 2026-11-29.
LANDING_PAGES = {"/coach": COACH_PAGE, "/run": "landing-run.html",
                 "/how-it-works": "landing-how.html", "/research": "landing-research.html",
                 "/gift": "landing-gift.html"}
_COACH_HOST = "landing-v3.html"


def _compose_coach_page(coach: str) -> str:
    doc = (STATIC_DIR / _COACH_HOST).read_text(encoding="utf-8")
    for tag in ("HEAD", "BODY"):
        start, end = f"<!--{tag}-->", f"<!--/{tag}-->"
        a, b = doc.index(start), doc.index(end) + len(end)
        ca, cb = coach.index(start), coach.index(end) + len(end)
        doc = doc[:a] + coach[ca + len(start):cb - len(end)] + doc[b:]
    return doc


@lru_cache(maxsize=8)
def _render_shell(
    filename: str, canonical_path: str, origin: str,
) -> tuple[str, bytes, str]:
    """``(html, utf-8 body, etag)`` for one shell on one origin.

    Pure by construction: everything it reads is either a constant for the
    process or one of its three arguments. Call ``cache_clear`` after changing
    a static file or the price catalogue under a running server (tests do).
    """
    html_doc = (STATIC_DIR / filename).read_text(encoding="utf-8")
    if filename in LANDING_PAGES.values():
        html_doc = _compose_coach_page(html_doc)
    # Analytics goes in before the build stamp on purpose: switching it on
    # changes what the document contains, so it should change the build id and
    # bust the ETag with it -- exactly like a price change below.
    html_doc = analytics.inject(html_doc)
    # The ad pixel goes on the marketing page only, never on the app shell:
    # /app holds the athlete's footage and email, and promises no ad trackers.
    if filename in ("landing.html", "landing-v3.html") or filename in LANDING_PAGES.values():
        html_doc = ad_pixel.inject(ad_pixel.apply_disclosure(html_doc))
    # The landing page prints its prices as plain HTML -- it is a marketing
    # page, so the numbers have to be in the document for crawlers and in the
    # first paint, not fetched afterwards. Rendering them here from the same
    # catalogue the API serves is what stops the landing page from becoming a
    # fourth independent copy of the price list, which is how it last came to
    # disagree with the Terms of Service about the currency.
    #
    # Before the build stamp on purpose: a price change is a change to what the
    # page says, so it should change the build id and bust the ETag with it.
    if pricing.LANDING_TOKEN in html_doc:
        html_doc = html_doc.replace(
            pricing.LANDING_TOKEN, pricing.render_landing_pricing(),
        )
    if pricing.COACH_PLAN_TOKEN in html_doc:
        html_doc = html_doc.replace(
            pricing.COACH_PLAN_TOKEN, pricing.render_coach_plan(),
        )
        for token, amount in pricing.coach_page_prices().items():
            html_doc = html_doc.replace(token, amount)
    if pricing.EXPERT_PRICE_TOKEN in html_doc:
        html_doc = html_doc.replace(
            pricing.EXPERT_PRICE_TOKEN, pricing.headline_price("expert"),
        )
    if pricing.NOTES_PRICE_TOKEN in html_doc:
        html_doc = html_doc.replace(
            pricing.NOTES_PRICE_TOKEN, pricing.headline_price("notes"),
        )
    if pricing.FREE_LIMIT_TOKEN in html_doc:
        html_doc = html_doc.replace(
            pricing.FREE_LIMIT_TOKEN, str(pricing.starter_monthly_limit()),
        )
    if pricing.SEO_OFFERS_TOKEN in html_doc:
        html_doc = html_doc.replace(
            pricing.SEO_OFFERS_TOKEN, pricing.seo_offers_json(),
        )
    # Point the stylesheet link at a content-hashed URL. Done BEFORE the build
    # stamp, so a CSS change also changes the document's own hash and neither
    # can go stale while the other updates.
    html_doc = html_doc.replace(
        '<link rel="stylesheet" href="/app.css">',
        f'<link rel="stylesheet" href="/app.css?v={_static_version("app.css")}">',
    )
    # And lift the app's own code out of the document onto a hashed URL of its
    # own (see _spa_script). The <script src> takes the exact position the
    # inline block held -- last thing in the body, not deferred -- so execution
    # order is the one the app was written for.
    #
    # Also before the build stamp, and for a better reason than the CSS: the
    # hash in this URL is of the code itself, so stamping afterwards is what
    # makes a JS-only change produce a new build id. Without that ordering the
    # id would only track the markup, and the field that records which build
    # produced a piece of feedback would stop moving when the app did.
    # Only the app's shell: /app.js serves index.html's code, so a landing whose
    # biggest script grew past the size line (landing v3 reached 50,007 chars on
    # 2026-12-02) would have loaded the app's script in place of its own.
    # The board's script is fetched on demand by the app, so its cache-busting
    # hash cannot ride in a <script src>. It goes in a meta tag the app reads
    # instead -- before the build stamp, so a board-only change still moves the
    # build id and a cached shell cannot keep asking for last week's board.
    if "__WB_V__" in html_doc:
        html_doc = html_doc.replace(
            'content="__WB_V__"', f'content="{_static_version("workbench.js")}"',
        )
    script = _spa_script(filename) if filename == "index.html" else None
    if script is not None:
        html_doc = html_doc.replace(
            f"<script>{script}</script>",
            f'<script src="/app.js?v={_spa_script_version(filename)}"></script>',
            1,
        )
    # Stamp a build id so every piece of result feedback records which build
    # produced it. Digested from the file as-is, before the per-host rewrites
    # below, so the same shell reports the same build on every domain.
    if "__BUILD__" in html_doc:
        html_doc = html_doc.replace(
            "__BUILD__", hashlib.sha256(html_doc.encode("utf-8")).hexdigest()[:12],
        )
    for card in ("/og-image.png", "/media/gift/og.jpg"):
        html_doc = html_doc.replace(f'content="{card}"', f'content="{origin}{card}"')
    html_doc = html_doc.replace(
        f'property="og:url" content="{canonical_path}"',
        f'property="og:url" content="{origin}{canonical_path}"',
    )
    html_doc = html_doc.replace(
        f'rel="canonical" href="{canonical_path}"',
        f'rel="canonical" href="{origin}{canonical_path}"',
    )
    # The whole page (JS + CSS) is inlined in this one document, so a cached
    # copy keeps running the previous build after a deploy -- which is how a
    # redesigned share card can keep rendering the old layout. This response
    # carried no cache headers at all, leaving it to browser heuristics; pin it
    # to always revalidate, with an ETag so an unchanged shell still costs a 304.
    body = html_doc.encode("utf-8")
    etag = '"' + hashlib.sha256(body).hexdigest()[:32] + '"'
    return html_doc, body, etag


def _serve_shell(request: Request, filename: str, canonical_path: str) -> Response:
    """Serve an inlined static HTML shell (landing page or SPA).

    OG/Twitter ``og:url`` and ``og:image`` are stored as root-relative paths in
    the static file and rewritten to absolute URLs by ``_render_shell``, using
    the request's own origin — so link previews resolve on any host (localhost,
    Railway, custom domain) without hardcoding a base URL.

    Behind Railway's proxy TLS terminates at the edge, so ``request.base_url``
    reports http:// even on an https:// request -- trust X-Forwarded-Proto (as
    the Academy pages already do) or the tags advertise insecure URLs.
    """
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    host = request.headers.get("x-forwarded-host") or request.headers.get(
        "host", request.url.netloc
    )
    origin = f"{proto}://{host}".rstrip("/")
    html_doc, body, etag = _render_shell(filename, canonical_path, origin)
    # Vary on our own account: this response can now come back in two encodings,
    # and a shared cache that missed that would hand brotli bytes to a client
    # that only reads gzip. The gzip middleware adds this header for the
    # responses IT compresses; a pre-encoded one never reaches that code.
    headers = {
        "Cache-Control": "no-cache, must-revalidate",
        "ETag": etag,
        "Vary": "Accept-Encoding",
    }
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    # Brotli, when the client asked for it and the document has been compressed
    # before (see core/compression: keyed on this same ETag, so the cache is
    # exact by construction). Falls through to the gzip middleware whenever
    # brotli is missing, refused, or would not have helped.
    if accepts_brotli(request.headers.get("accept-encoding", "")):
        packed = brotli_encode(body, etag)
        if packed is not None:
            return Response(
                content=packed, media_type="text/html; charset=utf-8",
                headers={**headers, "Content-Encoding": "br"},
            )
    return HTMLResponse(html_doc, headers=headers)


@app.get("/", include_in_schema=False)
def root(request: Request) -> Response:
    """Marketing landing page. The app itself lives at /app; a script on the
    landing page forwards legacy hash deep-links (/#job=… etc.) to /app.

    2026-12-03 (Artur: "Выкатывай лендинг на прод"): / is landing v3 and its
    pages are indexed. Going back is this one line to "landing.html" (still
    served at /classic) and noindex on the v3 pages."""
    return _serve_shell(request, "landing-v3.html", "/")


@app.get("/classic", include_in_schema=False)
def landing_classic(request: Request) -> Response:
    """The landing before v3, kept one route away so the switch can be undone
    in a line. Its canonical stays "/" so search engines index one page."""
    return _serve_shell(request, "landing.html", "/")


@app.get("/v3", include_in_schema=False)
def landing_v3(request: Request) -> Response:
    """The preview address while v3 was being built: links shared then land home."""
    return RedirectResponse("/", status_code=301)


@app.get("/coach", include_in_schema=False)
def coach_page(request: Request) -> Response:
    """For coaches and bike fitters: the coach area and its plan, off the landing."""
    return _serve_shell(request, COACH_PAGE, "/coach")


@app.get("/run", include_in_schema=False)
def run_page(request: Request) -> Response:
    """Running: the run chapter, off the landing."""
    return _serve_shell(request, LANDING_PAGES["/run"], "/run")


@app.get("/how-it-works", include_in_schema=False)
def how_page(request: Request) -> Response:
    """How it works: shoot, fix, re-check, and the coaching it returns."""
    return _serve_shell(request, LANDING_PAGES["/how-it-works"], "/how-it-works")


@app.get("/research", include_in_schema=False)
def research_page(request: Request) -> Response:
    """Research: the Kona 2026 pro positions and what a degree is worth."""
    return _serve_shell(request, LANDING_PAGES["/research"], "/research")


@app.get("/gift", include_in_schema=False)
def gift_page(request: Request) -> Response:
    """The Season Pass, for a friend or for yourself (services/gift_pass.py).
    A landing page, so the ad pixel is allowed here: the ads point at it."""
    return _serve_shell(request, LANDING_PAGES["/gift"], "/gift")


@app.get("/app", include_in_schema=False)
def app_shell(request: Request) -> Response:
    """The single-page application (analyze, results, history, pricing)."""
    return _serve_shell(request, "index.html", "/app")


@app.get("/favicon.svg", include_in_schema=False)
def favicon_svg() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/favicon.ico", include_in_schema=False)
def favicon_ico() -> FileResponse:
    # A real 16/32/48 ICO, built from the SVG master by scripts/build_brand.py.
    return FileResponse(STATIC_DIR / "favicon.ico", media_type="image/x-icon")


@app.get("/og-image.png", include_in_schema=False)
def og_image() -> FileResponse:
    return FileResponse(STATIC_DIR / "og-image.png", media_type="image/png")


# ---- PWA (installable app + Capacitor-ready asset set) -----------------------
# Icons are plain files; StaticFiles gives us content-type + conditional GETs.
app.mount("/icons", StaticFiles(directory=STATIC_DIR / "icons"), name="icons")


@app.post("/unsubscribe", include_in_schema=False)
async def unsubscribe_one_click(
    u: int, t: str, list: str | None = None,  # noqa: A002
    db: AsyncSession = Depends(get_session),
) -> Response:
    """The mail client's own "Unsubscribe" button (RFC 8058): Gmail and Apple
    Mail POST to the address in ``List-Unsubscribe`` without opening a page."""
    await unsubscribe(u, t, list, db)
    return Response(status_code=200)


@app.get("/unsubscribe", include_in_schema=False)
async def unsubscribe(
    u: int, t: str, list: str | None = None,  # noqa: A002 -- the query parameter's name
    db: AsyncSession = Depends(get_session),
) -> Response:
    """One click, no login, from the mail itself.

    Always answers the same way, whether or not the signature checked out: a
    page that says "no such account" turns an unsubscribe link into a way to
    test whether an address is registered here.
    """
    page = (
        '<!doctype html><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Unsubscribed · Flapp</title>'
        '<link rel="stylesheet" href="/tokens.css">'
        '<style>body{font-family:Manrope,Segoe UI,sans-serif;color:var(--c-ink);'
        'background:var(--c-bg);display:flex;min-height:100vh;align-items:center;'
        'justify-content:center;margin:0;padding:24px;text-align:center}'
        'div{max-width:34rem}h1{font-family:Archivo,sans-serif;color:var(--c-navy);'
        'font-size:24px;margin:0 0 12px}p{color:var(--c-ink-soft);line-height:1.6}'
        'a{color:var(--c-blue)}</style>'
        '<div><h1>Done: no more of those</h1>'
        + ('<p>We won\'t send you Flapp news any more. Mail about your own '
           'analyses and purchases still comes.</p>' if list == "news" else
           '<p>We won\'t email you when an analysis finishes. Your reports are all '
           'still in your history.</p>')
        + '<p><a href="/app">Back to Flapp</a></p></div>'
    )
    if list == "news":
        if hmac.compare_digest(t or "", unsubscribe_token(u, "news")):
            user = await db.get(User, u)
            if user:
                user.news_opt_out = True
                user.marketing_opt_in = False
                await db.commit()
                logger.info("UNSUBSCRIBED", user_id=u, kind="news")
        return HTMLResponse(page)
    if hmac.compare_digest(t or "", unsubscribe_token(u)):
        user = await db.get(User, u)
        if user:
            user.notify_on_ready = False
            await db.commit()
            logger.info("UNSUBSCRIBED", user_id=u, kind="analysis_ready")
    return HTMLResponse(page)


@app.get("/tokens.css", include_in_schema=False)
def tokens_css() -> FileResponse:
    """The shared design tokens, linked by the SPA, the landing page and the
    Academy. Revalidated rather than cached hard: a colour that changes has to
    reach every surface on the next visit, and the file is ~2 KB."""
    return FileResponse(
        STATIC_DIR / "tokens.css",
        media_type="text/css",
        headers={"Cache-Control": "no-cache, must-revalidate"},
    )


@app.get("/app.css", include_in_schema=False)
def app_css(request: Request) -> Response:
    """The SPA's stylesheet, lifted out of the document it used to be inlined in.

    Cached HARD, unlike tokens.css above, and the difference is the ``?v=``
    the shell appends: that hash is of this file's own bytes, so a changed
    stylesheet is a changed URL and there is nothing to revalidate. A CSS
    change reaches everyone on their next load; an unchanged one is never
    fetched again, which is the whole reason for taking it out of a document
    that is stamped per build.

    Served without the hash (someone typing the path) it still works -- it
    just falls back to revalidating, because then we cannot know the copy they
    hold is current.
    """
    path = STATIC_DIR / "app.css"
    versioned = request.query_params.get("v") == _static_version("app.css")
    return FileResponse(
        path,
        media_type="text/css",
        headers={
            "Cache-Control": (
                "public, max-age=31536000, immutable" if versioned
                else "no-cache, must-revalidate"
            ),
        },
    )


@app.get("/app.js", include_in_schema=False)
def app_js(request: Request) -> Response:
    """The SPA's code, lifted out of index.html on the way out.

    Cached exactly like app.css and for the same reason: the ``?v=`` the shell
    appends is a hash of these bytes, so changed code is a changed URL and
    there is nothing to revalidate. Served without the hash it falls back to
    revalidating, because then we cannot know the copy they hold is current.

    404 rather than an empty body when there is no script to serve: a page
    asking for this that gets 200 and nothing would be a blank app with no
    error, which is the single worst way for this to fail.
    """
    body = _spa_script("index.html")
    if body is None:
        raise HTTPException(404, "no extracted script")
    version = _spa_script_version("index.html")
    versioned = request.query_params.get("v") == version
    headers = {
        "Cache-Control": (
            "public, max-age=31536000, immutable" if versioned
            else "no-cache, must-revalidate"
        ),
        "Vary": "Accept-Encoding",
    }
    # Brotli, same as the shell and for a sharper reason. Splitting the app out
    # of the document costs compression efficiency -- 527 KB of code compresses
    # worse alone than it did sharing a window with the markup -- and the
    # gzip middleware alone gives back 178 KB against the 163 KB the whole
    # undivided document used to cost. That would make a first visit WORSE,
    # which is not a trade worth making for a caching win. Brotli closes it.
    #
    # Compressed once per distinct script (the key is a hash of these bytes)
    # and kept, exactly like the shell -- see core/compression for why this is
    # not middleware.
    if accepts_brotli(request.headers.get("accept-encoding", "")):
        packed = brotli_encode(body.encode("utf-8"), f"app.js:{version}")
        if packed is not None:
            return Response(
                content=packed,
                media_type="application/javascript; charset=utf-8",
                headers={**headers, "Content-Encoding": "br"},
            )
    return Response(
        content=body,
        media_type="application/javascript; charset=utf-8",
        headers=headers,
    )


@app.get("/workbench.js", include_in_schema=False)
def workbench_js(request: Request) -> Response:
    """The Workbench board's code, loaded only when a board is opened.

    A file of its own rather than more of index.html, which is already 20k
    lines and 527 KB of code that every athlete downloads to read one report.
    The board is for the few accounts models.user.workbench_access names, and
    its canvas, tools and inspector have no business on a phone that came to
    look at a knee angle. The app fetches this on the first board and never
    again -- cached exactly like /app.css and /app.js, by a hash of these
    bytes, immutable when the hash matches.

    Not gated by plan: it is code, not data, and every board endpoint behind it
    checks access on its own. Gating the script would only move the 402 to a
    place where the app cannot show it.
    """
    path = STATIC_DIR / "workbench.js"
    try:
        body = path.read_bytes()
    except OSError:
        raise HTTPException(404, "no board script") from None
    version = _static_version("workbench.js")
    # The same stamp the shell carries in <meta name="flapp-workbench">. The
    # board's MARKUP is in that document and its code is fetched late -- a tab
    # left open across a deploy pairs an old document with a new script, and
    # the app compares these two rather than draw a board with half its
    # controls missing. Substituted after the hash is taken, so the version
    # still describes the file on disk.
    body = body.replace(b"'__WB_V__'", f"'{version}'".encode(), 1)
    versioned = request.query_params.get("v") == version
    headers = {
        "Cache-Control": (
            "public, max-age=31536000, immutable" if versioned
            else "no-cache, must-revalidate"
        ),
        "Vary": "Accept-Encoding",
    }
    if accepts_brotli(request.headers.get("accept-encoding", "")):
        packed = brotli_encode(body, f"workbench.js:{version}")
        if packed is not None:
            return Response(
                content=packed,
                media_type="application/javascript; charset=utf-8",
                headers={**headers, "Content-Encoding": "br"},
            )
    return Response(
        content=body,
        media_type="application/javascript; charset=utf-8",
        headers=headers,
    )


@app.get("/manifest.webmanifest", include_in_schema=False)
def manifest() -> FileResponse:
    """Web app manifest — makes /app installable to the home screen."""
    return FileResponse(
        STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
    )


@app.get("/sw.js", include_in_schema=False)
def service_worker() -> FileResponse:
    """Service worker, served from the root so its scope covers the whole site
    (/, /app, …). `no-cache` so browsers always revalidate and pick up a new SW
    on the next visit rather than pinning an old one."""
    return FileResponse(
        STATIC_DIR / "sw.js",
        media_type="text/javascript",
        headers={
            "Cache-Control": "no-cache, must-revalidate",
            # Explicitly allow root scope even though the file lives at /sw.js.
            "Service-Worker-Allowed": "/",
        },
    )


@app.get("/offline.html", include_in_schema=False)
def offline() -> FileResponse:
    """Offline fallback shown by the service worker when the network is down."""
    return FileResponse(STATIC_DIR / "offline.html", media_type="text/html")


@app.get("/apple-touch-icon.png", include_in_schema=False)
@app.get("/apple-touch-icon-precomposed.png", include_in_schema=False)
def apple_touch_icon() -> FileResponse:
    """iOS home-screen icon. iOS probes these root paths directly, so answer
    them (not just the <link> in the shell)."""
    return FileResponse(STATIC_DIR / "icons" / "apple-touch-icon.png", media_type="image/png")


@app.get("/privacy", include_in_schema=False)
def privacy() -> Response:
    """Serve the privacy policy.

    Read and rewritten rather than handed over as a file because the analytics
    snippet has to be on this page in particular: the opt-out button in the
    cookies section is wired to it, and an opt-out that only works on pages you
    have already left is not one.
    """
    doc = (STATIC_DIR / "privacy.html").read_text(encoding="utf-8")
    # Section 7 ships in two versions -- "we run analytics" and "we don't" --
    # and this is what keeps the true one. See services/analytics.py.
    doc = analytics.apply_disclosure(doc)
    # Same for the ad pixel's section -- and the pixel's script is on this
    # page too, because this is where the choice can be changed.
    doc = ad_pixel.apply_disclosure(doc)
    return HTMLResponse(ad_pixel.inject(analytics.inject(doc)))


@app.get("/terms", include_in_schema=False)
def terms() -> Response:
    """Serve the terms of service, with the plan table rendered from the
    catalogue rather than transcribed into it.

    This document is where a stale price stops being a typo: it is the one the
    customer is agreeing to. It is also where the last drift happened -- it
    promised Canadian dollars for months while the pricing page charged in USD.
    """
    doc = (STATIC_DIR / "terms.html").read_text(encoding="utf-8")
    if pricing.TERMS_TOKEN in doc:
        doc = doc.replace(pricing.TERMS_TOKEN, pricing.render_terms_table())
    return HTMLResponse(analytics.inject(doc))


def build_commit(app_dir: Path = Path(__file__).parent) -> str:
    """The git commit this process was built from, or "dev".

    CI writes ``app/BUILD_SHA`` right before ``railway up`` (the CLI uploads a
    directory, so Railway's own RAILWAY_GIT_COMMIT_SHA is never set), and the
    deploy smoke test waits for /health to report that exact commit. Without it
    a deploy whose new container never went live -- Railway keeps the old one
    serving -- passed the smoke test on the old container's 200.
    """
    try:
        sha = (app_dir / "BUILD_SHA").read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        sha = ""
    return sha or os.environ.get("RAILWAY_GIT_COMMIT_SHA", "") or "dev"


BUILD_COMMIT = build_commit()


@app.get("/health")
def health() -> dict[str, Any]:
    pending = pending_jobs()
    return {
        "status": "ok",
        "commit": BUILD_COMMIT,
        "model_present": settings.model_path.exists(),
        # Deliberately alongside model_present: both are "a dependency the image
        # is supposed to bake in", and both degrade a feature rather than the
        # process when they go missing -- so neither shows up without asking.
        "overlay_encoder_present": OVERLAY_ENCODER_PRESENT,
        "active_jobs": len(pending),
        "running": sum(1 for j in pending if j["status"] == "processing"),
        "queued": sum(1 for j in pending if j["status"] == "queued"),
        "capacity": settings.max_concurrent_analyses,
        "stored_jobs": len(JOBS),
        # The number behind ``capacity``. One analysis peaks at ~600 MB and
        # leaves ~287 MB of loaded model resident, so the cap is a memory
        # budget and not a throughput preference -- and it was set without
        # anybody being able to see the budget. An OOM on a single-worker
        # deploy takes every in-flight analysis with it, so this is the row to
        # read before raising the cap. Empty off a container (a laptop has no
        # limit to report) rather than a row of nulls.
        "memory": memory_health(),
        # Can this deployment actually take money, and is every plan wired up?
        #
        # It could not be checked from outside. The answer existed only as a
        # line in the deploy log -- BILLING_READY / BILLING_TEST_MODE /
        # BILLING_PRICES_MISSING -- which scrolls away, so the single most
        # consequential setting in the app was the one you could not look at.
        # After a go-live that is exactly the question being asked, and "did
        # the live key actually take?" deserves an answer that survives.
        #
        # Says the MODE and the COUNT, never a key or a price id: that a
        # deployment is in test mode is not a secret, and a real card being
        # declined at the end of checkout announces it far more loudly.
        "billing": _billing_health(),
        # Coaching degrades to silence by design, and silence is exactly what a
        # clean analysis looks like -- so a coach that stopped answering is
        # invisible from the outside. This is the number that makes it visible:
        # models configured in the chain, and how many reports in the last 24h
        # got none of them.
        "coaching": _coaching_health(),
    }


def _coaching_health() -> dict[str, Any]:
    from app.services.video_analysis.llm_recommendations import llm_failures_24h

    chain = []
    if settings.gemini_api_key:
        chain.append(settings.gemini_model)
    if settings.openai_api_key:
        chain.append(settings.openai_model)
    chat = [settings.gemini_chat_model] if settings.gemini_api_key else []
    if settings.openai_api_key:
        chat.append(settings.openai_model)
    return {
        "chat_chain": chat,
        # Model names, never keys: which model wrote a report is already
        # printed under the report itself.
        "chain": chain,
        "has_fallback": len(chain) > 1,
        "exhausted_24h": llm_failures_24h(),
    }


def _billing_health() -> dict[str, Any]:
    key = str(settings.stripe_secret_key or "")
    prices = settings.plan_price_map
    configured = sorted(p for p, v in prices.items() if v)
    # A price id reused across two plans charges the customer for a plan they
    # did not pick, and nothing else in the running app can see it -- see
    # billing.log_billing_configuration and docs/STRIPE_GO_LIVE_RU.md §7.
    seen: set[str] = set()
    reused = False
    for plan in configured:
        price = prices[plan]
        if price in seen:
            reused = True
            break
        seen.add(price)
    mode = (
        "disabled" if not key
        else "test" if key.startswith("sk_test_")
        else "live"
    )
    return {
        "mode": mode,
        "plans_configured": len(configured),
        "plans_total": len(prices),
        "plans_missing": sorted(set(prices) - set(configured)),
        "price_reused": reused,
    }


@app.post("/analyze", response_model=JobCreated, status_code=202)
async def analyze_endpoint(
    background_tasks: BackgroundTasks,
    request: Request,
    response: Response,
    video: UploadFile = File(..., description="Side-view video clip (mp4/mov/...)."),
    sport: str = Form(..., description="run | bike"),
    position: str | None = Form(
        None, description="Cycling position (bike only): "
        "road_hoods | road_drops | tt_aero | triathlon | casual.",
    ),
    camera_side: str | None = Form(
        None, description="Bike only: which side of the rider faces the "
        "camera ('left' | 'right'). Omit for automatic detection.",
    ),
    overlay: bool = Form(
        True, description="Also render the annotated overlay video.",
    ),
    focus: str | None = Form(
        None, description="Optional: what the athlete wants looked at closely.",
    ),
    crank_length_mm: float | None = Form(
        None, description="Bike only, optional: the rider's crank length in mm "
        "(150-185). Scales the saddle-height estimate; 172.5 assumed without it.",
    ),
    profile_id: int | None = Form(
        None, description="Optional: the setup (profile) this clip will be filed "
        "under. Bike: its earlier clips give the athlete's usual foot angle.",
    ),
    athlete_id: int | None = Form(
        None, description="Optional, coach accounts: whose clip this is.",
    ),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> JobCreated:
    """Accept a clip + params, kick off analysis, return a job id to poll."""
    ip = _client_ip(request)
    # Backpressure before anything expensive: past this depth the wait is longer
    # than anyone will sit through, so say so now instead of accepting the upload
    # and letting it rot in a queue. Checked before the quota so a rejected clip
    # never costs the caller an analysis.
    backlog = len(pending_jobs())
    if backlog >= settings.max_queued_analyses:
        logger.info("BACKPRESSURE", backlog=backlog, ip=ip)
        raise HTTPException(
            status_code=503,
            detail=(
                "We're at capacity right now: too many clips are being analyzed. "
                "Please try again in a few minutes."
            ),
            headers={"Retry-After": "120"},
        )
    await _enforce_quota(request, user, db, "clip")

    if sport not in ("run", "bike"):
        raise HTTPException(400, "sport must be 'run' or 'bike'")

    cycling_position: str | None = None
    side_override: str | None = None
    if sport == "bike":
        cycling_position = position or DEFAULT_BIKE_POSITION
        if cycling_position not in VALID_POSITIONS:
            raise HTTPException(
                400, f"invalid position; valid: {sorted(VALID_POSITIONS)}",
            )
        if camera_side:
            if camera_side not in ("left", "right"):
                raise HTTPException(
                    400, "camera_side must be 'left' or 'right'",
                )
            side_override = camera_side
    crank: float | None = None
    if sport == "bike" and crank_length_mm is not None:
        if not (150.0 <= crank_length_mm <= 185.0):
            raise HTTPException(400, "crank_length_mm must be between 150 and 185")
        crank = float(crank_length_mm)
    foot_ref = (await _foot_reference(db, user, cycling_position, profile_id, athlete_id)
                if sport == "bike" else None)
    previous_clips = (await since_last.load_previous(db, user, cycling_position, profile_id, athlete_id)
                      if sport == "bike" else None)

    if not settings.model_path.exists():
        raise HTTPException(
            503, "pose model not installed on the server "
            "(backend/models/pose_landmarker_heavy.task)",
        )

    suffix = Path(video.filename or "").suffix.lower() or ".mp4"
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            400, f"unsupported file type '{suffix}'; "
            f"allowed: {sorted(ALLOWED_SUFFIXES)}",
        )

    # A full volume refuses here, with a sentence, rather than half-way
    # through the write (core/jobs.disk_refuses_uploads).
    if await run_in_threadpool(disk_refuses_uploads):
        await run_in_threadpool(storage_alert)
        raise HTTPException(503, STORAGE_FULL_MESSAGE)

    # The id is minted before the clip is validated now, because streaming it
    # to disk needs somewhere to stream it TO. A rejected upload takes its
    # directory with it -- see the cleanups below.
    job_id = uuid.uuid4().hex[:12]
    job_dir = settings.uploads_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{suffix}"
    try:
        size = await run_in_threadpool(
            save_upload, video.file, input_path, MAX_UPLOAD_BYTES,
        )
    except UploadTooLarge:
        delete_job_files(job_id, job_dir)
        raise HTTPException(
            413, f"file too large (> {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        ) from None
    except OSError as e:
        delete_job_files(job_id, job_dir)
        logger.warning("UPLOAD_WRITE_FAILED", job_id=job_id, err=str(e))
        if e.errno == errno.ENOSPC:
            await run_in_threadpool(storage_alert)
            raise HTTPException(503, STORAGE_FULL_MESSAGE) from None
        raise HTTPException(
            507, "We couldn't store this clip. Please try again in a moment.",
        ) from None
    if size == 0:
        delete_job_files(job_id, job_dir)
        raise HTTPException(400, "empty upload")
    await run_in_threadpool(storage_alert)

    # The overlay video is a paid unlock. Leave ``overlay_path`` unset for a free
    # caller even when the form asked for one: the worker would skip rendering
    # anyway, and a recorded-but-missing path is what made /jobs report
    # ``overlay_failed`` -- i.e. an error message where the paywall belongs.
    free = is_free(user)
    # The one report a free account gets in a form worth judging us by. Claimed
    # here rather than on completion so two uploads in a row cannot both spend
    # it; handed back by ``preview_available`` if this run fails.
    preview = preview_available(user)
    overlay_path = str(job_dir / "overlay.mp4") if (overlay and not free) else None
    job_token = secrets.token_urlsafe(24)
    JOBS[job_id] = {
        "status": "queued",
        "sport": sport,
        "cycling_position": cycling_position,
        "result": None,
        "error": None,
        "overlay_path": overlay_path,
        "created_at": time.time(),
        "job_dir": str(job_dir),
        # Who may read this job back (see _authorized_job).
        "token": job_token,
        "owner_user_id": user.id,
        # What a re-measurement with joint corrections needs to reproduce the
        # run: the inputs that are not on disk, and the corrections so far.
        "params": {
            "athlete_height_cm": user.height_cm,
            "focus": _clean_focus(focus),
            "camera_side_override": side_override,
            "crank_length_mm": crank,
            "foot_reference": foot_ref,
            "previous_clips": previous_clips,
        },
        "frames_store": str(job_dir / "landmarks.npz"),
        "input_path": str(input_path),
        "corrections": [],
        "recompute_rounds": 0,
        "baseline": None,
    }

    if preview:
        # Claimed by compare-and-swap on the value preview_available() read:
        # ``user`` was loaded before the upload, so two clips sent together
        # both saw the preview free and both wrote their job id -- two full
        # reports for the one free preview. The loser runs as a normal free
        # analysis.
        preview = await claim_preview(db, user, job_id)
        if preview:
            logger.info("PREVIEW_CLAIMED", user_id=user.id, job_id=job_id)
        else:
            logger.info("PREVIEW_CLAIM_LOST", user_id=user.id, job_id=job_id)

    # Charge before queuing: the job dict needs the event id in hand so a
    # clean no-pose failure can refund it (_refund_quota_slot).
    JOBS[job_id]["usage_event_id"] = await _record_and_headers(
        response, request, user, db, "video",
    )
    background_tasks.add_task(
        _process_job, job_id, str(input_path), sport, cycling_position,
        overlay_path, free, preview, user.height_cm, _clean_focus(focus),
        _stored_mobility(user) if sport == "bike" else None,
        side_override, crank, foot_ref, previous_clips,
    )
    logger.info("JOB_QUEUED", job_id=job_id, sport=sport, bytes=size, ip=ip)
    return JobCreated(
        job_id=job_id, status="queued",
        poll_url=f"/jobs/{job_id}", job_token=job_token,
    )


async def _store_clip(video: UploadFile, suffix: str) -> tuple[str, Path, int]:
    """Stream a clip to a fresh job directory: ``(job_id, path, bytes)``.

    For the uploads nothing measures before a person looks (a swim clip, a
    guest order). A full volume refuses before the write, with a sentence; a
    rejected upload takes its directory with it.
    """
    if await run_in_threadpool(disk_refuses_uploads):
        await run_in_threadpool(storage_alert)
        raise HTTPException(503, STORAGE_FULL_MESSAGE)
    job_id = uuid.uuid4().hex[:12]
    job_dir = settings.uploads_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    input_path = job_dir / f"input{suffix}"
    try:
        size = await run_in_threadpool(save_upload, video.file, input_path, MAX_UPLOAD_BYTES)
    except UploadTooLarge:
        delete_job_files(job_id, job_dir)
        raise HTTPException(
            413, f"file too large (> {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        ) from None
    except OSError as e:
        delete_job_files(job_id, job_dir)
        logger.warning("UPLOAD_WRITE_FAILED", job_id=job_id, err=str(e))
        if e.errno == errno.ENOSPC:
            await run_in_threadpool(storage_alert)
            raise HTTPException(503, STORAGE_FULL_MESSAGE) from None
        raise HTTPException(
            507, "We couldn't store this clip. Please try again in a moment.",
        ) from None
    if size == 0:
        delete_job_files(job_id, job_dir)
        raise HTTPException(400, "empty upload")
    await run_in_threadpool(storage_alert)
    return job_id, input_path, size


@app.post("/upload-swim", status_code=201)
async def upload_swim_endpoint(
    background_tasks: BackgroundTasks,
    request: Request,
    video: UploadFile = File(..., description="A swim clip, ideally underwater from the side."),
    stroke: str | None = Form(None, description="freestyle | breaststroke | backstroke | butterfly"),
    pool: str | None = Form(None, description="pool_25m | pool_50m | pool_25y | endless"),
    view: str | None = Form(None, description="underwater_side | underwater_front | deck_side"),
    focus: str | None = Form(None, description="Optional: the athlete's question for the coach."),
    consent_training: bool = Form(False, description="May this clip help improve the analysis?"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Store a swim clip for a coach to review. Nothing is measured.

    See services/swim.py for why. No queue, no analysis quota -- the clip is
    only worth anything once a review is bought for it, which is what the
    unordered-clip cap protects. The history row is written HERE rather than
    by the client, as with every other upload: there is no result to wait
    for, and the row is what proves this account owns the footage
    (retention.user_owns_job) once the job store has forgotten it.
    """
    from app.models.analysis import Analysis
    from app.services import swim

    stroke_v = swim.pick(stroke, swim.STROKES, swim.DEFAULT_STROKE)
    pool_v = swim.pick(pool, swim.POOLS, swim.DEFAULT_POOL)
    view_v = swim.pick(view, swim.VIEWS, swim.DEFAULT_VIEW)
    for name, value, allowed in (
        ("stroke", stroke_v, swim.STROKES), ("pool", pool_v, swim.POOLS), ("view", view_v, swim.VIEWS),
    ):
        if value not in allowed:
            raise HTTPException(400, f"invalid {name}; valid: {sorted(allowed)}")

    suffix = Path(video.filename or "").suffix.lower() or ".mp4"
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            400, f"unsupported file type '{suffix}'; allowed: {sorted(ALLOWED_SUFFIXES)}",
        )
    if await swim.unordered_clips(db, user.id) >= swim.MAX_UNORDERED_CLIPS:
        raise HTTPException(
            429,
            f"You already have {swim.MAX_UNORDERED_CLIPS} swim clips waiting for a review. "
            "Book a review on one of them, or delete one, before uploading another.",
        )
    job_id, input_path, size = await _store_clip(video, suffix)

    now_ms = int(time.time() * 1000)
    entry = swim.build_entry(
        client_id=f"s{now_ms}{secrets.token_hex(2)}", at_ms=now_ms, job_id=job_id, stroke=stroke_v,
        pool=pool_v, view=view_v, question=swim.clean_question(focus),
        consent_training=consent_training, filename=video.filename,
    )
    db.add(Analysis(
        user_id=user.id, client_id=entry["id"], created_at_ms=now_ms, job_id=job_id,
        sport=swim.SPORT_SWIM, kind="video", score=None, data=entry,
    ))
    await db.commit()
    # Kept for weeks like any clip, so stored at 1080p H.264 like any clip --
    # which is also what makes an iPhone's HEVC .mov play in the browser.
    from app.services.clip_store import compress_clip
    background_tasks.add_task(compress_clip, str(input_path))
    logger.info("SWIM_UPLOADED", job_id=job_id, user_id=user.id, bytes=size,
                stroke=stroke_v, view=view_v, ip=_client_ip(request))
    return entry


@app.post("/guest-order", status_code=201)
async def guest_order_endpoint(
    background_tasks: BackgroundTasks,
    request: Request,
    video: UploadFile = File(..., description="The clip, as it is -- nothing is checked before paying."),
    email: str = Form(..., description="Where the review is delivered; the account is made from it."),
    sport: str = Form(..., description="bike | run | swim"),
    plan: str = Form(..., description="notes | expert"),
    accept_privacy: bool = Form(False),
    marketing: bool = Form(False),
    focus: str | None = Form(None, description="Optional: the athlete's question for the coach."),
    position: str | None = Form(None, description="Bike only: the cycling position."),
    stroke: str | None = Form(None),
    pool: str | None = Form(None),
    view: str | None = Form(None),
    consent_training: bool = Form(False),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """A coach order from the home page: clip, email and payment, no sign-up.

    See services/guest.py. Answers with the Stripe Checkout URL; the order
    itself is recorded by the webhook, like any other. A bike or run clip is
    analysed now and filed in the account's History when done; a swim clip is
    filed as it is, as /upload-swim does.
    """
    from app.api import auth as auth_api
    from app.api import billing as billing_api
    from app.models.analysis import Analysis
    from app.services import guest, swim

    auth_api._throttle(f"guest-order:{_client_ip(request)}", guest.ORDERS_PER_IP, guest.ORDERS_WINDOW_S)
    guest.check_order(sport, plan, accept_privacy)
    address = guest.clean_email(email)
    suffix = Path(video.filename or "").suffix.lower() or ".mp4"
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            400, f"unsupported file type '{suffix}'; allowed: {sorted(ALLOWED_SUFFIXES)}",
        )
    cycling_position: str | None = None
    if sport == "bike":
        cycling_position = position or DEFAULT_BIKE_POSITION
        if cycling_position not in VALID_POSITIONS:
            raise HTTPException(400, f"invalid position; valid: {sorted(VALID_POSITIONS)}")
    if sport != "swim":
        if not settings.model_path.exists():
            raise HTTPException(503, "pose model not installed on the server")
        if len(pending_jobs()) >= settings.max_queued_analyses:
            raise HTTPException(
                503, "We're at capacity right now. Please try again in a few minutes.",
                headers={"Retry-After": "120"},
            )
    # Sold out, paused or unpriced is said before the upload, not after it.
    if plan == "notes":
        await billing_api._require_notes_slot(db)
    else:
        await billing_api._require_review_slot(db)
    billing_api._require_stripe()
    if not settings.plan_price_map.get(plan):
        raise HTTPException(503, "This can't be purchased right now. Please try again shortly.")

    user = await guest.account_for(db, address, marketing)
    if sport == "swim" and await swim.unordered_clips(db, user.id) >= swim.MAX_UNORDERED_CLIPS:
        raise HTTPException(
            429, "There are already swim clips waiting for payment on this email. "
            "Pay for one of them, or email support@getflapp.com.",
        )
    job_id, input_path, size = await _store_clip(video, suffix)
    now_ms = int(time.time() * 1000)
    question = swim.clean_question(focus)
    if sport == "swim":
        entry = swim.build_entry(
            client_id=f"s{now_ms}{secrets.token_hex(2)}", at_ms=now_ms, job_id=job_id,
            stroke=swim.pick(stroke, swim.STROKES, swim.DEFAULT_STROKE),
            pool=swim.pick(pool, swim.POOLS, swim.DEFAULT_POOL),
            view=swim.pick(view, swim.VIEWS, swim.DEFAULT_VIEW),
            question=question, consent_training=consent_training, filename=video.filename,
        )
    else:
        entry = guest.pending_entry(
            client_id=f"h{now_ms}{secrets.token_hex(2)}", at_ms=now_ms, job_id=job_id,
            sport=sport, position=cycling_position, question=question,
        )
    row = Analysis(
        user_id=user.id, client_id=entry["id"], created_at_ms=now_ms, job_id=job_id,
        sport=sport, kind="video", score=None, data=entry,
    )
    db.add(row)
    await db.commit()
    # The payment page before the analysis: a request that fails runs none of
    # its background tasks, so a job registered first would sit "queued"
    # forever and count against the queue limit. If Stripe refuses, the clip
    # and its row go -- nothing was bought.
    try:
        out = await billing_api.start_checkout(
            billing_api.CheckoutIn(plan=plan, analysis_client_id=entry["id"]),
            request, user, db, return_to=guest.RETURN_TO,
        )
    except Exception as e:  # noqa: BLE001
        await db.delete(row)
        await db.commit()
        delete_job_files(job_id, input_path.parent)
        if isinstance(e, HTTPException):
            raise
        logger.warning("GUEST_CHECKOUT_FAILED", err=str(e), user_id=user.id)
        raise HTTPException(502, "Could not open the payment page. Please try again in a minute.") from None

    from app.services.clip_store import compress_clip
    if sport == "swim":
        background_tasks.add_task(compress_clip, str(input_path))
    else:
        JOBS[job_id] = {
            "status": "queued", "sport": sport, "cycling_position": cycling_position,
            "result": None, "error": None, "overlay_path": None,
            "created_at": time.time(), "job_dir": str(input_path.parent),
            "token": secrets.token_urlsafe(24), "owner_user_id": user.id,
            # Nobody is waiting on a page for this one: no "your analysis is
            # ready" mail -- the receipt and the coach's answer are the emails.
            "mailed": True,
            "params": {"athlete_height_cm": None, "focus": question,
                       "camera_side_override": None, "crank_length_mm": None},
            "frames_store": str(input_path.parent / "landmarks.npz"),
            "input_path": str(input_path), "corrections": [], "recompute_rounds": 0,
            "baseline": None,
        }
        background_tasks.add_task(
            _process_job, job_id, str(input_path), sport, cycling_position,
            None, True, False, None, question, None, None, None,
        )
        # Runs after the analysis: a request's background tasks run in order.
        background_tasks.add_task(guest.file_analysis, user.id, entry["id"], job_id)
    analytics.capture_bg(analytics.person_id(user), "guest_order_started", {"sport": sport, "plan": plan})
    logger.info("GUEST_ORDER", job_id=job_id, user_id=user.id, sport=sport, plan=plan,
                bytes=size, ip=_client_ip(request))
    return {"url": out.get("url"), "analysis_client_id": entry["id"]}


@app.post("/analyze-pair", status_code=200)
async def analyze_pair_endpoint(
    background_tasks: BackgroundTasks,
    request: Request,
    response: Response,
    video_left: UploadFile = File(..., description="Clip filmed from the rider's LEFT side."),
    video_right: UploadFile = File(..., description="Clip filmed from the rider's RIGHT side."),
    sport: str = Form("bike", description="run | bike"),
    position: str | None = Form(
        None, description="Cycling position (bike only): road_hoods | "
        "road_drops | tt_aero | triathlon | casual.",
    ),
    overlay: bool = Form(True, description="Also render the annotated overlay video."),
    focus: str | None = Form(
        None, description="Optional: what the athlete wants looked at closely.",
    ),
    crank_length_mm: float | None = Form(
        None, description="Bike only, optional: the rider's crank length in mm "
        "(150-185), as on the single-clip form. 172.5 assumed without it.",
    ),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> JobCreated:
    """Two side clips of one ride, analysed together into a single verdict.

    A side view can only measure the leg nearest the camera, so a complete
    bike fit takes two clips -- and measured separately they contradict each
    other by several degrees at the bottom of the stroke, where the metric is
    most sensitive and the pose model least sure of the hip. Merging them
    against one shared body ends that (see ``biomechanics.bilateral``).

    Bike only: a running side view already sees both legs, so there is nothing
    here for it to fix.

    Spends two clips of quota, because it really is two analyses, and is
    checked up front -- discovering the second one is unaffordable after the
    first has run would burn compute and still owe the rider an answer.
    """
    # The crank the single-clip form takes: until 2026-12-10 a pair never got
    # it, and the saddle millimetres assumed 172.5 on every pair.
    crank: float | None = None
    if sport == "bike" and crank_length_mm is not None:
        if not (150.0 <= crank_length_mm <= 185.0):
            raise HTTPException(400, "crank_length_mm must be between 150 and 185")
        crank = float(crank_length_mm)
    ip = _client_ip(request)
    backlog = len(pending_jobs())
    if backlog >= settings.max_queued_analyses:
        logger.info("BACKPRESSURE", backlog=backlog, ip=ip)
        raise HTTPException(
            status_code=503,
            detail=(
                "We're at capacity right now: too many clips are being analyzed. "
                "Please try again in a few minutes."
            ),
            headers={"Retry-After": "120"},
        )

    if is_free(user):
        # The single-clip analysis is the free tier's product; this is the one
        # that costs twice as much to run and answers a question one clip
        # cannot. Refused here rather than downgraded silently.
        raise HTTPException(
            status_code=402,
            detail=(
                "Two-sided analysis is part of a paid plan. On the free plan "
                "you can still analyze each side separately."
            ),
        )

    await _enforce_quota(request, user, db, "clip")
    _allowed, used, limit, window = await check_quota(db, user)
    if limit - used < 2:
        unit = "day" if window == "day" else "month"
        raise HTTPException(
            status_code=429,
            detail=(
                f"A two-sided session uses two clips, and you have "
                f"{max(0, limit - used)} left this {unit}. Analyze one side "
                f"now, or wait for your limit to reset."
            ),
        )

    if sport not in ("run", "bike"):
        raise HTTPException(400, "sport must be 'run' or 'bike'")
    cycling_position = None
    if sport == "bike":
        cycling_position = position or DEFAULT_BIKE_POSITION
        if cycling_position not in VALID_POSITIONS:
            raise HTTPException(
                400, f"invalid position; valid: {sorted(VALID_POSITIONS)}",
            )
    if not settings.model_path.exists():
        raise HTTPException(
            503, "pose model not installed on the server "
            "(backend/models/pose_landmarker_heavy.task)",
        )

    if await run_in_threadpool(disk_refuses_uploads):
        await run_in_threadpool(storage_alert)
        raise HTTPException(503, STORAGE_FULL_MESSAGE)
    job_id = uuid.uuid4().hex[:12]
    job_dir = settings.uploads_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    total_bytes = 0
    for side, upload in (("left", video_left), ("right", video_right)):
        suffix = Path(upload.filename or "").suffix.lower() or ".mp4"
        if suffix not in ALLOWED_SUFFIXES:
            # The right clip being rejected leaves the left one already on
            # disk, and no job will ever claim it. Take the directory with us,
            # the same as every other refusal in this loop.
            delete_job_files(job_id, job_dir)
            raise HTTPException(
                400, f"unsupported file type '{suffix}' for the {side} clip; "
                f"allowed: {sorted(ALLOWED_SUFFIXES)}",
            )
        path = job_dir / f"{side}{suffix}"
        # Streamed, for the reasons in core/jobs.save_upload -- and doubly so
        # here, where a pair is two clips and the old path held both of them in
        # memory at once.
        try:
            size = await run_in_threadpool(
                save_upload, upload.file, path, MAX_UPLOAD_BYTES,
            )
        except UploadTooLarge:
            delete_job_files(job_id, job_dir)
            raise HTTPException(
                413,
                f"the {side} clip is too large "
                f"(> {MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
            ) from None
        except OSError as e:
            delete_job_files(job_id, job_dir)
            logger.warning("UPLOAD_WRITE_FAILED", job_id=job_id, side=side, err=str(e))
            if e.errno == errno.ENOSPC:
                await run_in_threadpool(storage_alert)
                raise HTTPException(503, STORAGE_FULL_MESSAGE) from None
            raise HTTPException(
                507, "We couldn't store these clips. Please try again in a moment.",
            ) from None
        if size == 0:
            delete_job_files(job_id, job_dir)
            raise HTTPException(400, f"the {side} clip is empty")
        paths[side] = str(path)
        total_bytes += size

    overlay_left = str(job_dir / "overlay_left.mp4") if overlay else None
    overlay_right = str(job_dir / "overlay_right.mp4") if overlay else None
    job_token = secrets.token_urlsafe(24)
    JOBS[job_id] = {
        "status": "queued",
        "sport": sport,
        "cycling_position": cycling_position,
        "result": None,
        "error": None,
        # Set to the clip the merge is built on once both have run.
        "overlay_path": None,
        "created_at": time.time(),
        "job_dir": str(job_dir),
        "token": job_token,
        "owner_user_id": user.id,
        "stage": "Queued: two clips to analyze…",
        "pair": True,
    }

    background_tasks.add_task(
        _process_pair_job, job_id, paths["left"], paths["right"],
        cycling_position, overlay_left, overlay_right,
        user.height_cm, _clean_focus(focus),
        _stored_mobility(user) if sport == "bike" else None,
        sport,
        crank,
    )
    # Two analyses, two clips of quota.
    await _record_and_headers(response, request, user, db, "video")
    await _record_and_headers(response, request, user, db, "video")
    logger.info(
        "PAIR_JOB_QUEUED", job_id=job_id, bytes=total_bytes, ip=ip,
        position=cycling_position,
    )
    return JobCreated(
        job_id=job_id, status="queued",
        poll_url=f"/jobs/{job_id}", job_token=job_token,
    )


@app.post("/analyze-photo", status_code=200)
async def analyze_photo_endpoint(
    request: Request,
    response: Response,
    photo: UploadFile = File(..., description="Side-view still photo (jpg/png/heic)."),
    sport: str = Form(..., description="run | bike"),
    position: str | None = Form(None, description="Cycling position (bike only)."),
    coaching: bool = Form(True, description="Include AI coaching."),
    focus: str | None = Form(
        None, description="Optional: what the athlete wants looked at closely.",
    ),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Analyze a single still photo. Synchronous (~5s) -- returns the full
    result inline, including an annotated image (data URI) + optional coaching.
    Shares the analysis quota with video analyses.
    """
    ip = _client_ip(request)
    await _enforce_quota(request, user, db, "photo")

    if sport not in ("run", "bike"):
        raise HTTPException(400, "sport must be 'run' or 'bike'")
    cycling_position: str | None = None
    if sport == "bike":
        # Respect an explicit choice; otherwise leave it None so the photo
        # analyzer auto-detects the position from the measured trunk angle
        # (a flat aero back -> tt_aero, upright -> casual, etc.). Substituting
        # DEFAULT_BIKE_POSITION here would silently disable that auto-detect and
        # score every un-picked photo against road_hoods.
        cycling_position = position or None
        if cycling_position is not None and cycling_position not in VALID_POSITIONS:
            raise HTTPException(400, f"invalid position; valid: {sorted(VALID_POSITIONS)}")
    if not settings.model_path.exists():
        raise HTTPException(503, "pose model not installed on the server")

    suffix = Path(photo.filename or "").suffix.lower() or ".jpg"
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(
            400, f"unsupported image type '{suffix}'; allowed: {sorted(ALLOWED_IMAGE_SUFFIXES)}",
        )
    data = await photo.read()
    if len(data) == 0:
        raise HTTPException(400, "empty upload")
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, f"file too large (> {MAX_PHOTO_BYTES // (1024 * 1024)} MB)")

    free = is_free(user)
    from app.services.video_analysis.photo_analyzer import analyze_photo
    # Running contact readings and the run "no score" rule: switched on for
    # everyone by RUN_CONTACT_METRICS, and always on for an admin account so
    # they can be checked on real photos before that. See config. The same
    # answer offers the app's "Run · photo" tile (/auth/me run_photo).
    from app.models.user import run_photo_access
    contact = run_photo_access(user)
    try:
        result = await run_in_threadpool(
            analyze_photo, data, sport, cycling_position, free,
            contact,
        )
    except ValueError as e:
        # No pose detected / undecodable image -> user-actionable 422. The
        # largest group of athletes we lose (6 of 14 by 24.10) stop here, and
        # the photo is deleted, so its shape is the only evidence left of why.
        failure_log.report_rejected(
            "photo", str(e), sport=sport, position=cycling_position,
            **failure_log.image_meta(data),
        )
        raise HTTPException(422, str(e))
    except Exception as e:  # noqa: BLE001
        logger.warning("PHOTO_FAILED", err=str(e), ip=ip)
        failure_log.report_crash(
            "photo", e, sport=sport, position=cycling_position,
            **failure_log.image_meta(data),
        )
        raise HTTPException(500, "photo analysis failed")

    # Compact annotated frame for the client-side history record.
    result["keyframe_base64"] = _small_keyframe(result.get("thumbnail_base64"))

    # Where the crank axle is, for the hip-over-crank reading (Full): found in
    # the picture so the athlete checks a point rather than hunts for one.
    if sport == "bike" and crank_access(user) and isinstance(result.get("pose"), dict):
        result["bike_auto"] = await run_in_threadpool(_photo_bike_auto, data, result["pose"])

    # Free callers don't get AI coaching (it's a paid unlock; a photo has no
    # preview, see photo_access). A withheld photo gets none either: coaching a
    # pose we could not measure is the score-withheld rule broken in prose.
    withheld = (result.get("score") or {}).get("withheld")
    if coaching and not free and not withheld:
        from app.services.video_analysis.llm_recommendations import (
            generate_photo_recommendations,
        )
        # The question rides in the result, which is also how it reaches the
        # report: the athlete sees what they asked, above the answer.
        result["focus"] = _clean_focus(focus)
        result["ai_recommendations"] = await run_in_threadpool(
            generate_photo_recommendations, sport, result,
        )

    # A free photo is for sale at $4 (Artur, 2026-11-28). What it would open is
    # held for the history save: the numbers already measured above, and the
    # report's frame (services/photo_stash). No LLM call: the coaching is
    # written when somebody may read it (api/me._ensure_coaching).
    photo_token = (
        await _hold_free_photo(user, data, sport, result, focus=_clean_focus(focus))
        if free else None
    )
    if free:
        result = gate_for_access(result, photo_access(user))
        # Whether the first side-on clip would still open in full -- the photo
        # card's main offer is that clip, and it should say so only when true.
        result["locked"]["preview_waiting"] = preview_available(user)
        if photo_token:
            # The history save hands this back, and the row gets the full
            # result (api/me._upsert) -- which is what makes it sellable.
            result["photo_token"] = photo_token

    await _record_and_headers(response, request, user, db, "photo")
    logger.info(
        "PHOTO_DONE", sport=sport, ip=ip,
        score=(result.get("score") or {}).get("overall_score"),
    )
    return _json_safe(result)


async def _hold_free_photo(
    user: User, data: bytes, sport: str, result: dict[str, Any], *,
    focus: str | None, corrections: list[dict[str, Any]] | None = None,
) -> str | None:
    """Hold what a $4 unlock of this free photo would open; returns its token.

    ``result`` is the photo as measured, before the free gate: every number is
    already in it (only the picture was drawn without them). Held with it is
    the report's frame, numbers on, drawn on a reduced copy from the pose just
    found -- measured on real photos at 0.04-0.2 s and 100-240 KB, against a
    second full-size render and up to a megabyte. Nothing else is prepared: a
    free photo is uploaded far more often than it is bought.

    None, and the photo is not for sale, when there is no report behind it: a
    withheld score (only a reshoot helps -- the score-withheld rule), a photo
    without a pose to draw from (a run photo outside the run-photo read), or
    a frame that would not draw.
    """
    if (result.get("score") or {}).get("withheld") or not isinstance(result.get("pose"), dict):
        return None
    from app.services import photo_stash
    from app.services.photo_corrections import report_frame

    try:
        frame = await run_in_threadpool(
            report_frame, data, sport, result.get("cycling_position"),
            result["pose"], corrections,
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("PHOTO_REPORT_FRAME_FAILED", err=str(e), sport=sport)
        frame = None
    # The drawing comes back at the renderer's own JPEG quality, 200-400 KB
    # on an outdoor photo; re-encoded it is about half that and reads the same.
    frame = _small_keyframe(frame, max_w=1080, quality=80) if frame else None
    if not frame:
        return None
    # ``kind`` lets the readers that already tell a photo from a clip (report
    # PDF, compare, lazy coaching) do so on the stored result. One picture is
    # kept, not two: the readers fall back from keyframe to thumbnail.
    held = {k: v for k, v in result.items() if k != "keyframe_base64"}
    held.update(kind="photo", focus=focus, thumbnail_base64=frame)
    return photo_stash.put(user.id, held)


@app.post("/analyze-photo/recompute", status_code=200)
async def analyze_photo_recompute_endpoint(
    request: Request,
    response: Response,
    photo: UploadFile = File(..., description="The SAME photo the analysis was run on."),
    sport: str = Form(..., description="bike, or run where the run-photo read is on (run_photo_access)"),
    position: str | None = Form(None, description="Cycling position the result was filed under."),
    pose: str = Form(..., description="The `pose` object the analysis returned, verbatim (JSON)."),
    corrections: str = Form(
        "[]", description="JSON list of {landmark, dx, dy, frame_idx?} in normalized image units.",
    ),
    coaching: bool = Form(True, description="Regenerate the AI coaching for the corrected pose."),
    focus: str | None = Form(None, description="Optional: what the athlete wants looked at closely."),
    bike_points: str | None = Form(
        None, description=("JSON object of points the athlete placed on the bike, normalized: "
                           "C (crank axle, required), P (pedal axle), FA / RA (wheel axles)."),
    ),
    crank_length_mm: float | None = Form(None, description="Crank length, for the cm scale."),
    c_source: str | None = Form(None, description="Where the crank axle came from: auto_* or user."),
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    """Measure a photo again with the athlete's joint corrections applied.

    Synchronous like ``/analyze-photo`` and cheaper: no pose model runs, the
    signed ``pose`` from the first result is the baseline. Paid plans move any
    camera-side joint and get every angle and the score measured again. A free
    account may move the hip and the knee (the points a slipped knee marker
    gets wrong): the picture is redrawn on the corrected points, the score
    stays the automatic one (Artur, 2026-10-18), and the result goes back
    through the same free gate. No analysis quota either way; a daily cap
    (see ``services/correction_limits``).
    """
    ip = _client_ip(request)
    free = is_free(user)
    # A running photo is re-measured the way it was measured: image-plane,
    # stance leg named by position -- which is the run-photo read, so it goes
    # to whoever gets that read (the same rule /analyze-photo uses).
    from app.models.user import run_photo_access

    if sport not in ("bike", "run") or (sport == "run" and not run_photo_access(user)):
        raise HTTPException(400, "joint adjustment is available for cycling photos only for now")
    cycling_position: str | None = (position or None) if sport == "bike" else None
    if cycling_position is not None and cycling_position not in VALID_POSITIONS:
        raise HTTPException(400, f"invalid position; valid: {sorted(VALID_POSITIONS)}")

    try:
        pose_obj = json.loads(pose)
        corr_obj = json.loads(corrections)
        points_obj = json.loads(bike_points) if bike_points else None
    except ValueError:
        raise HTTPException(400, "pose, corrections and bike_points must be JSON")
    if not isinstance(corr_obj, list):
        raise HTTPException(400, "corrections must be a JSON list")
    if points_obj is not None and not isinstance(points_obj, dict):
        raise HTTPException(400, "bike_points must be a JSON object")
    if points_obj and not crank_access(user):
        # Where the rider sits over the crank: Full only (Artur, 2026-10-26;
        # it was Enthusiast and up from 2026-10-18).
        raise HTTPException(status_code=402, detail=_HIP_OVER_BB_402)
    if free:
        from app.services.video_analysis.biomechanics.corrections import FREE_DRAGGABLE_LANDMARKS
        side = pose_obj.get("camera_side") if isinstance(pose_obj, dict) else None
        free_pts = FREE_DRAGGABLE_LANDMARKS.get(side or "", ())
        if any(not isinstance(c, dict) or c.get("landmark") not in free_pts for c in corr_obj):
            raise HTTPException(
                status_code=402,
                detail=(
                    "On the free plan you can move the hip and the knee. Moving the "
                    "other joints, and re-scoring, is part of a paid plan."
                ),
            )

    suffix = Path(photo.filename or "").suffix.lower() or ".jpg"
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(
            400, f"unsupported image type '{suffix}'; allowed: {sorted(ALLOWED_IMAGE_SUFFIXES)}",
        )
    data = await photo.read()
    if len(data) == 0:
        raise HTTPException(400, "empty upload")
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, f"file too large (> {MAX_PHOTO_BYTES // (1024 * 1024)} MB)")

    from app.services.correction_limits import take_recompute

    allowed, used, limit = take_recompute(user.id, user.tier)
    response.headers["X-Recompute-Limit"] = str(limit)
    response.headers["X-Recompute-Remaining"] = str(max(0, limit - used))
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"You have used today's {limit} joint adjustments. The cap "
                "resets over the next 24 hours; the automatic measurement is "
                "unchanged."
            ),
            headers={"Retry-After": "3600"},
        )

    from app.services.photo_corrections import recompute_photo

    try:
        result = await run_in_threadpool(
            functools.partial(recompute_photo, hide_angle_values=free,
                              bike_points=points_obj, crank_length_mm=crank_length_mm),
            data, sport, cycling_position, pose_obj, corr_obj,
        )
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:  # noqa: BLE001
        logger.warning("PHOTO_RECOMPUTE_FAILED", err=str(e), ip=ip)
        raise HTTPException(500, "photo re-measurement failed")

    result["keyframe_base64"] = _small_keyframe(result.get("thumbnail_base64"))
    if isinstance(result.get("hip_over_bb"), dict):
        result["hip_over_bb"]["c_source"] = _clean_c_source(c_source)
    if free:
        # What a $4 unlock opens is the photo as re-measured, score included,
        # the way a plan would have re-measured it -- held before the free
        # reader's copy goes back to the automatic score.
        photo_token = await _hold_free_photo(
            user, data, sport, result, focus=_clean_focus(focus), corrections=corr_obj,
        )
        # The picture follows the athlete's points; the score does not.
        base_score = (result.get("baseline") or {}).get("score")
        if base_score is not None:
            result["score"] = base_score
        result["score_kept"] = True
        result = gate_for_access(result, ACCESS_TEASER)
        if photo_token:
            result["photo_token"] = photo_token
        logger.info("PHOTO_RECOMPUTE_FREE", ip=ip, user_id=user.id,
                    corrections=len(result.get("corrections") or []))
        return _json_safe(result)
    if coaching and not (result.get("score") or {}).get("withheld"):
        from app.services.video_analysis.llm_recommendations import (
            generate_photo_recommendations,
        )
        result["focus"] = _clean_focus(focus)
        result["ai_recommendations"] = await run_in_threadpool(
            generate_photo_recommendations, sport, result,
        )

    logger.info(
        "PHOTO_RECOMPUTE", sport=sport, ip=ip, user_id=user.id,
        corrections=len(result.get("corrections") or []),
        score=(result.get("score") or {}).get("overall_score"),
        baseline=((result.get("baseline") or {}).get("score") or {}).get("overall_score"),
    )
    return _json_safe(result)


@app.get("/jobs/{job_id}", response_model=JobStatus)
def job_status(
    job_id: str,
    t: str | None = None,
    user: User | None = Depends(optional_user),
) -> JobStatus:
    job = authorized_job(job_id, t, user.id if user else None)
    # Somebody is here for it. Recorded before anything else so the ready-mail
    # check can tell "left the page" from "watching the spinner" -- see
    # _maybe_notify_ready.
    if job.get("status") == "completed":
        job["seen"] = True
    # Gate on read. The stored result is complete; what this caller may see
    # depends on their plan now -- so upgrading mid-analysis, or coming back to
    # a job after subscribing, shows the full thing without re-running it.
    access = access_for(user, bool(job.get("preview")))
    result = job.get("result")
    if result is not None:
        result = gate_for_access(result, access)
    # A file that exists while the render is still writing it is not ready:
    # ffmpeg writes the index last (faststart), and a half file plays as
    # broken.
    overlay_rendering = bool(job.get("overlay_rendering"))
    overlay_ready = (
        OVERLAY_ENCODER_PRESENT
        and not overlay_rendering
        and bool(job.get("overlay_path"))
        and Path(job["overlay_path"]).exists()
    )
    # Overlay was requested for this job but the file never materialized after a
    # completed run -- rendering failed (e.g. ffmpeg). Let the client say so
    # instead of silently hiding the video with no explanation.
    overlay_failed = (
        bool(job.get("overlay_path"))
        and job.get("status") == "completed"
        and not overlay_rendering
        and not overlay_ready
    )
    return JobStatus(
        job_id=job_id,
        status=job["status"],
        sport=job.get("sport"),
        cycling_position=job.get("cycling_position"),
        queue_ahead=queue_ahead(job) if job["status"] == "queued" else 0,
        error=job.get("error"),
        overlay_available=overlay_ready,
        overlay_url=f"/jobs/{job_id}/overlay" if overlay_ready else None,
        overlay_failed=overlay_failed,
        overlay_rendering=overlay_rendering and job.get("status") == "completed",
        result=result,
        stage=job.get("stage"),
        progress=job.get("progress") if job["status"] == "processing" else None,
        corrections=(job.get("corrections") or None) if access == ACCESS_FULL else None,
        rounds_left=(
            _rounds_left(job)
            if (access == ACCESS_FULL and job.get("sport") == "bike" and job.get("frames_store"))
            else None
        ),
        recompute_error=job.get("recompute_error") if access == ACCESS_FULL else None,
    )


class CorrectionsIn(BaseModel):
    corrections: list[dict[str, Any]]


@app.get("/jobs/{job_id}/landmarks")
async def job_landmarks(
    job_id: str,
    t: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The measured joint points of every analyzed frame, for the editor.

    Only the near-side points the report reads (see
    ``corrections.DRAGGABLE_LANDMARKS``), as detected -- the corrections in
    force are returned beside them, and the client applies the offsets to
    draw, exactly as the server applies them to measure.
    """
    job = await _owned_job(job_id, t, user, db)
    _correction_access(job, user)
    if job.get("status") != "completed" or not job.get("result"):
        raise HTTPException(409, "This analysis has not finished yet.")
    path = _frames_store_or_410(job)

    from app.services.video_analysis.biomechanics.corrections import (
        DRAGGABLE_LANDMARKS,
    )
    from app.services.video_analysis.landmark_store import load_frames

    frames, meta = await run_in_threadpool(load_frames, path)
    side = (job.get("result") or {}).get("camera_side") or "left"
    draggable = list(DRAGGABLE_LANDMARKS.get(side, ()))

    def _pt(lm: Any) -> list[Any]:
        x, y, v = float(lm.x), float(lm.y), float(getattr(lm, "visibility", 1.0))
        return [
            None if math.isnan(x) else round(x, 4),
            None if math.isnan(y) else round(y, 4),
            round(0.0 if math.isnan(v) else v, 2),
        ]

    return {
        "job_id": job_id,
        "camera_side": side,
        "draggable": draggable,
        "fps": (meta.get("video_info") or {}).get("fps"),
        "frame_width": frames[0]["frame_width"] if frames else None,
        "frame_height": frames[0]["frame_height"] if frames else None,
        "frames": [
            {"i": f["frame_idx"], "p": [_pt(f["normalized_landmarks"][k]) for k in draggable]}
            for f in frames
        ],
        "corrections": job.get("corrections") or [],
        "rounds_left": _rounds_left(job),
    }


@app.post("/jobs/{job_id}/corrections", status_code=202)
async def job_corrections(
    job_id: str,
    body: CorrectionsIn,
    background_tasks: BackgroundTasks,
    response: Response,
    t: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Apply joint corrections to a finished analysis and measure it again.

    Cumulative: what is sent is added to what is already in force. Refused
    before anything is spent when the plan, the sport, the round count or the
    daily cap say no; the geometry check runs on the stored frames before
    the cap is spent, so an impossible move costs nothing. Then a background
    re-measurement, polled through ``/jobs/{id}`` like the original.
    """
    job = await _workable_job(job_id, t, user, db)
    _correction_access(job, user)
    if job.get("status") in ("queued", "processing"):
        raise HTTPException(409, "This clip is still being measured -- wait for it to finish.")
    if not job.get("result"):
        raise HTTPException(409, "This analysis has no result to adjust.")
    path = _frames_store_or_410(job)
    if _rounds_left(job) <= 0:
        from app.services.correction_limits import PER_ANALYSIS

        raise HTTPException(
            status_code=429,
            detail=(
                f"This analysis has had its {PER_ANALYSIS} rounds of adjustment. "
                "Reset to the automatic measurement to start over, or analyze "
                "the clip again."
            ),
        )

    from app.services.video_analysis.biomechanics.corrections import (
        check_plausibility,
        normalize_corrections,
    )
    from app.services.video_analysis.landmark_store import load_frames

    side = (job.get("result") or {}).get("camera_side") or "left"
    try:
        merged = normalize_corrections(
            list(job.get("corrections") or []) + list(body.corrections), side,
        )
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not merged:
        raise HTTPException(422, "No adjustment to apply -- move a joint point first.")

    frames, _meta = await run_in_threadpool(load_frames, path)
    aspect = 1.0
    if frames and frames[0].get("frame_height"):
        aspect = frames[0]["frame_width"] / frames[0]["frame_height"]
    try:
        warnings = check_plausibility(frames, merged, side, aspect=aspect)
    except ValueError as e:
        raise HTTPException(422, str(e))

    from app.services.correction_limits import take_recompute

    allowed, used, limit = take_recompute(user.id, user.tier)
    response.headers["X-Recompute-Limit"] = str(limit)
    response.headers["X-Recompute-Remaining"] = str(max(0, limit - used))
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"You have used today's {limit} joint adjustments. The cap "
                "resets over the next 24 hours; the current measurement is "
                "unchanged."
            ),
            headers={"Retry-After": "3600"},
        )

    if job.get("baseline") is None:
        job["baseline"] = _baseline_of(job["result"])
    job["plausibility_warnings"] = warnings
    job["recompute_rounds"] = int(job.get("recompute_rounds") or 0) + 1
    job["status"], job["stage"], job["recompute_error"] = "processing", _RECOMPUTE_STAGE, None
    background_tasks.add_task(_process_recompute, job_id, merged, _stored_mobility(user))
    logger.info(
        "RECOMPUTE_QUEUED", job_id=job_id, user_id=user.id,
        corrections=len(merged), round=job["recompute_rounds"],
    )
    return {
        "job_id": job_id, "status": "processing",
        "corrections": merged, "plausibility_warnings": warnings,
        "rounds_left": _rounds_left(job),
    }


def _clean_c_source(v: Any) -> str:
    return v if v in ("auto_chainring", "auto_wheels", "auto_guess", "user") else "user"


_HIP_OVER_BB_402 = (
    "Measuring where you sit over the crank is part of the Full plan. "
    "The automatic measurement is unchanged."
)
_LEVEL_402 = (
    "Marking the wheel axles is part of a paid plan. "
    "The automatic measurement is unchanged."
)

# The board is not on sale yet: it opens for the accounts
# models.user.workbench_access names, and says so rather than offering a plan
# that does not include it.
_WORKBENCH_402 = (
    "The Workbench board is not open on this account yet."
)


def _photo_bike_auto(image_bytes: bytes, pose: dict[str, Any]) -> dict[str, Any] | None:
    """The crank axle found on a photo, or None (never raises)."""
    try:
        from types import SimpleNamespace

        from app.services.video_analysis.biomechanics.bb_detect import detect_crank, leg_and_hip
        from app.services.video_analysis.photo_analyzer import decode_photo

        image = decode_photo(image_bytes)
        h, w = image.shape[:2]
        lms = [SimpleNamespace(x=r[0] if r[0] is not None else math.nan,
                               y=r[1] if r[1] is not None else math.nan)
               for r in pose.get("landmarks") or []]
        if len(lms) < 33:
            return None
        got = leg_and_hip(lms, w, h, pose.get("camera_side") or "right")
        if got is None:
            return None
        hip, leg, facing = got
        return detect_crank(image, hip, leg, facing)
    except Exception as e:  # noqa: BLE001 -- a convenience, never a reason to fail a photo
        logger.warning("BIKE_AUTO_FAILED", kind="photo", err=str(e))
        return None


def _video_bike_auto(video_path: str, frames: list[dict[str, Any]], side: str,
                     corrections: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The crank axle found on a clip's median frame, or None."""
    from statistics import median

    from app.services.video_analysis.biomechanics.bb_detect import (
        detect_crank,
        leg_and_hip,
        median_frame,
    )
    from app.services.video_analysis.biomechanics.hip_over_bb import median_hip

    image = median_frame(video_path)
    if image is None:
        return None
    h, w = image.shape[:2]
    hip_n, sh_n, n = median_hip(frames, side, corrections)
    if hip_n is None:
        return None
    # Thigh + shank: the median over the tracked frames (one frame at the top
    # of the stroke foreshortens the thigh).
    legs = []
    for f in frames[:: max(1, len(frames) // 60)]:
        got = leg_and_hip(f.get("normalized_landmarks") or [], w, h, side)
        if got:
            legs.append(got[1])
    if not legs:
        return None
    hip = (hip_n[0] * w, hip_n[1] * h)
    facing = 1 if (sh_n is None or sh_n[0] >= hip_n[0]) else -1
    out = detect_crank(image, hip, float(median(legs)), facing)
    out["frames"] = n
    return out


@app.get("/jobs/{job_id}/bike-auto")
async def job_bike_auto(
    job_id: str,
    t: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Where the crank axle is on this clip, found on the median frame.

    Asked for when the athlete opens the crank marking; cached on the job.
    Every paid plan: the wheel axles that level the trunk are marked in the
    same editor (job_bike_points), and the crank starts the marking there too.
    """
    job = await _owned_job(job_id, t, user, db)
    if is_free(user) and not crank_access(user):
        raise HTTPException(status_code=402, detail=_LEVEL_402)
    if job.get("sport") != "bike" or not job.get("result"):
        raise HTTPException(409, "Nothing to search on this analysis.")
    if job.get("bike_auto") is not None:
        return {"job_id": job_id, "bike_auto": job["bike_auto"]}
    path = _frames_store_or_410(job)
    video = job.get("input_path")
    if not video or not Path(video).is_file():
        raise HTTPException(410, "The clip is no longer stored, so the crank cannot be searched for. Place it by hand.")
    from app.services.video_analysis.landmark_store import load_frames

    frames, _meta = await run_in_threadpool(load_frames, path)
    side = (job.get("result") or {}).get("camera_side") or "left"
    try:
        auto = await run_in_threadpool(_video_bike_auto, video, frames, side, job.get("corrections"))
    except Exception as e:  # noqa: BLE001
        logger.warning("BIKE_AUTO_FAILED", kind="video", job_id=job_id, err=str(e))
        auto = None
    job["bike_auto"] = auto or {}
    logger.info("BIKE_AUTO", job_id=job_id, method=(auto or {}).get("method"))
    return {"job_id": job_id, "bike_auto": job["bike_auto"]}


class BikePointsIn(BaseModel):
    points: dict[str, Any]
    crank_length_mm: float | None = None
    # auto_chainring / auto_wheels / auto_guess (taken as found) or user (moved)
    c_source: str | None = None


@app.post("/jobs/{job_id}/bike-points")
async def job_bike_points(
    job_id: str,
    body: BikePointsIn,
    t: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
    background_tasks: BackgroundTasks = None,  # type: ignore[assignment]
) -> dict[str, Any]:
    """Where the rider sits over the crank, from the axle the athlete marked.

    The crank axle is fixed in the frame on a trainer; the hip is the median
    of every tracked frame (biomechanics/hip_over_bb). Synchronous and cheap:
    no detector -- the stored frames and a few points. Full only (Artur,
    2026-10-26). When the axles moved the trunk, the video and the stills are
    drawn again behind the answer (``redrawing``; GET /jobs/{id}/redraw).

    Levelling is not (Artur, 2026-12-10): on every paid plan both wheel axles
    re-read the trunk and forearm, the score and the plan (axle_level.py) --
    accuracy, not a feature. Without Full that is all a marking does: the
    crank reading itself is neither returned nor stored.
    """
    job = await _owned_job(job_id, t, user, db)
    full = crank_access(user)
    if not full and is_free(user):
        raise HTTPException(status_code=402, detail=_LEVEL_402)
    if job.get("sport") != "bike":
        raise HTTPException(400, "This reading is for cycling clips.")
    if job.get("pair"):
        raise HTTPException(400, "Mark the crank on one of the two clips' own analyses.")
    if job.get("status") in ("queued", "processing"):
        raise HTTPException(409, "This clip is still being measured -- wait for it to finish.")
    result = job.get("result")
    if not result:
        raise HTTPException(409, "This analysis has no result to measure against.")
    path = _frames_store_or_410(job)

    from app.services.video_analysis.biomechanics.hip_over_bb import (
        hip_over_bb,
        median_hip,
        normalize_bike_points,
        report_says_knee_high,
    )
    from app.services.video_analysis.landmark_store import load_frames

    try:
        points = normalize_bike_points(body.points)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if not full and not ("FA" in points and "RA" in points):
        raise HTTPException(status_code=402, detail=_HIP_OVER_BB_402)
    frames, _meta = await run_in_threadpool(load_frames, path)
    side = result.get("camera_side") or "left"
    hip, shoulder, n = median_hip(frames, side, job.get("corrections"))
    if hip is None:
        raise HTTPException(422, "The hip was not tracked on this clip, so the crank cannot be measured against it.")
    aspect = 1.0
    if frames and frames[0].get("frame_height"):
        aspect = frames[0]["frame_width"] / frames[0]["frame_height"]
    crank = body.crank_length_mm or (job.get("params") or {}).get("crank_length_mm")
    try:
        block = hip_over_bb(
            hip, points, aspect=aspect, shoulder=shoulder, crank_length_mm=crank,
            hip_source="video_median", frames=n,
            cycling_position=result.get("cycling_position") or job.get("cycling_position"),
            knee_bdc_high=report_says_knee_high(result),
        )
    except ValueError as e:
        raise HTTPException(422, str(e))
    # Onto the result the athlete's history copies (api/me._attach_result), and
    # beside the other bike readings so the coach prompt sees it next time.
    block["c_source"] = _clean_c_source(body.c_source)
    # Both wheel axles marked: the trunk and forearm are read against them
    # too, and the score, plan and aero card with them (axle_level.py). The
    # crank length the plan was built with, not the one typed for this scale.
    from app.services.video_analysis.biomechanics.axle_level import level_video_result

    plan_crank = (job.get("params") or {}).get("crank_length_mm")
    levelled = level_video_result(result, block, plan_crank)
    moved = _level_change(result, levelled)
    updated = with_hip_over_bb(levelled, block) if full else dict(levelled)
    # Marked, whatever it moved: the report stops asking (SPA levelHintShown).
    updated["axles_marked"] = True
    result.clear()
    result.update(updated)
    if full:
        result["bike_points"] = block["points"]
        summary = result.get("sport_specific_metrics")
        if isinstance(summary, dict):
            summary["hip_over_bb"] = block
        job["bike_points"] = block["points"]
    await _persist_hob(db, user, job_id, block, plan_crank, crank_reading=full)
    logger.info("HIP_OVER_BB", job_id=job_id, user_id=user.id, angle=block["angle_deg"],
                ref=block["ref"], frames=n, restored=bool(job.get("restored")),
                levelled=result.get("level"))
    # The client draws the whole report again when the numbers moved -- from
    # this answer. It used to ask for the report a second time, and that read
    # waits for the coach to be written again: half a minute of the old trunk
    # angle on screen after "Measure" (Artur, 2026-12-24).
    relevelled = levelled is not result
    redrawing = False
    want, have = _pictures_level(result)
    if background_tasks is not None and abs(want - have) >= 0.05 and job.get("input_path"):
        live = await _workable_job(job_id, t, user, db)
        seq = live["redraw_seq"] = int(live.get("redraw_seq") or 0) + 1
        live["redraw"] = "running"
        background_tasks.add_task(_redraw_pictures, job_id, user.id, seq)
        redrawing = True
    return {"job_id": job_id, "hip_over_bb": block if full else None,
            "level": result.get("level"), "relevelled": relevelled,
            "changed": moved if relevelled else None, "redrawing": redrawing,
            "result": gate_for_access(dict(result), access_for(user)) if relevelled else None}


@app.get("/jobs/{job_id}/redraw")
async def job_redraw(
    job_id: str,
    t: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Whether the pictures drawn again after an axle marking are ready, and
    the stills when they are. ``status``: running, done, failed, or none when
    nothing is being drawn (a restart in between, joints moved since)."""
    job = await _owned_job(job_id, t, user, db)
    status = job.get("redraw") or "none"
    out: dict[str, Any] = {"status": status}
    if status == "done":
        shown = gate_for_access(dict(job["result"]), access_for(user))
        out.update({k: shown.get(k) for k in ("keyframe_base64", "kinogram_base64", "kinogram", "pictures_level")})
        summary = shown.get("sport_specific_metrics") or {}
        out.update({k: summary.get(k) for k in _PICTURE_NOTES})
    return out


def _level_change(before: dict[str, Any], after: dict[str, Any]) -> dict[str, list[float]]:
    """What levelling did to the two lines it moves: ``{field: [was, is]}``."""
    a, b = (r.get("sport_specific_metrics") or {} for r in (before, after))
    return {k: [a[k], b[k]] for k in ("trunk_angle_avg", "forearm_tilt_avg")
            if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float))}


@app.delete("/jobs/{job_id}/corrections", status_code=202)
async def job_corrections_reset(
    job_id: str,
    background_tasks: BackgroundTasks,
    response: Response,
    t: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Drop every correction and restore the automatic measurement.

    Costs a render (the overlay is re-drawn without the offsets), so it
    counts against the daily cap -- but not against the per-analysis rounds,
    which start over.
    """
    job = await _workable_job(job_id, t, user, db)
    _correction_access(job, user)
    if job.get("status") in ("queued", "processing"):
        raise HTTPException(409, "This clip is still being measured -- wait for it to finish.")
    if not job.get("corrections"):
        return {
            "job_id": job_id, "status": job.get("status"), "corrections": [],
            "rounds_left": _rounds_left(job),
        }
    _frames_store_or_410(job)

    from app.services.correction_limits import take_recompute

    allowed, used, limit = take_recompute(user.id, user.tier)
    response.headers["X-Recompute-Limit"] = str(limit)
    response.headers["X-Recompute-Remaining"] = str(max(0, limit - used))
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"You have used today's {limit} joint adjustments; the reset can wait until tomorrow.",
            headers={"Retry-After": "3600"},
        )
    job["plausibility_warnings"] = []
    job["status"], job["stage"], job["recompute_error"] = "processing", _RESET_STAGE, None
    background_tasks.add_task(_process_recompute, job_id, [], _stored_mobility(user))
    logger.info("RECOMPUTE_RESET_QUEUED", job_id=job_id, user_id=user.id)
    return {"job_id": job_id, "status": "processing", "corrections": [], "rounds_left": _rounds_left(job)}


@app.get("/jobs/{job_id}/export")
def job_export(
    job_id: str,
    format: str = "md",
    t: str | None = None,
    user: User | None = Depends(optional_user),
) -> Response:
    """The analysis as a document another AI can read (Markdown or JSON).

    The athlete's own numbers, written so ChatGPT/Claude/Gemini interpret them
    correctly rather than from priors -- see ``services/export/ai_export.py``
    for what that costs and why the raw result JSON is not it.

    Paid feature, and the check is not cosmetic: a free result is trimmed to a
    score by ``gate_free_result`` before it is ever stored, so a free export
    would be a document containing one number and a page of caveats. Better to
    say "this is on the paid plans" than to ship that.
    """
    job = authorized_job(job_id, t, user.id if user else None)
    if is_free(user):
        raise HTTPException(
            status_code=402,
            detail="The AI export is available on paid plans.",
        )
    result = job.get("result")
    if job.get("status") != "completed" or not result:
        raise HTTPException(409, "this analysis has no result to export (yet)")

    if format == "json":
        payload = ai_export.build_json(result, job_id=job_id)
        filename = ai_export.export_filename(result, job_id=job_id, ext="json")
        return JSONResponse(
            payload,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    if format != "md":
        raise HTTPException(400, "format must be 'md' or 'json'")

    text = ai_export.build_markdown(result, job_id=job_id)
    filename = ai_export.export_filename(result, job_id=job_id, ext="md")
    logger.info("EXPORT", job_id=job_id, fmt=format, chars=len(text))
    return PlainTextResponse(
        text,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/jobs/{job_id}/source")
async def job_source(
    job_id: str,
    mt: str | None = None,
    user: User | None = Depends(optional_user),
    db: AsyncSession = Depends(get_session),
) -> FileResponse:
    """The athlete's own clip, as stored (1080p), for the crank editor on a
    saved report -- the browser no longer holds the file. Owner only: the
    session, or a media token (a <video> sends no header), and the analysis
    must be theirs."""
    from app.core.security import media_token_user
    from app.services.retention import user_owns_job

    user_id = user.id if user else (media_token_user(mt, job_id) if mt else None)
    if user_id is None or not await user_owns_job(db, user_id, job_id):
        raise HTTPException(404, "unknown job_id")
    clip = job_file(job_id, "input")
    if clip is None:
        raise HTTPException(404, "The clip is no longer stored.")
    media = {".mov": "video/quicktime", ".webm": "video/webm"}.get(clip.suffix.lower(), "video/mp4")
    return FileResponse(clip, media_type=media)


@app.get("/jobs/{job_id}/proxy")
async def job_proxy(
    job_id: str,
    mt: str | None = None,
    user: User | None = Depends(optional_user),
    db: AsyncSession = Depends(get_session),
) -> FileResponse:
    """The clip re-encoded for scrubbing, for the Workbench board.

    The stored clip is 1080p H.264 at whatever GOP x264 chose, and on it a
    single frame step measured 103 ms median / 179 ms p95 in Chrome
    (2026-12-19, IMG_4088) -- the board promises an answer inside 100 ms and
    would miss it on the video alone. The same clip at 720p with a 5-frame GOP
    steps in 6 ms. See ``clip_store.build_proxy`` for the numbers and why not
    all-intra.

    Built here, on the first board that asks for it, and never during an
    analysis: a proxy is 4.6 MB against the stored 2.5 MB, and most clips will
    never have a board opened on them. It lives in the job directory, so the
    sweeper deletes it with everything else when the clip expires.

    Same ownership rule as ``/jobs/{id}/source`` -- a session or a media token,
    since a <video> sends no header -- plus the board's own gate: a proxy
    exists for the board and nothing else.
    """
    from app.core.security import media_token_user
    from app.services.clip_store import build_proxy
    from app.services.retention import user_owns_job

    user_id = user.id if user else (media_token_user(mt, job_id) if mt else None)
    if user_id is None or not await user_owns_job(db, user_id, job_id):
        raise HTTPException(404, "unknown job_id")
    # The gate is checked on the OWNER, not the caller: a <video> arrives with
    # a media token and no session, and without this an account outside the
    # pilot could still spend 2 s of ffmpeg and 4.6 MB of the volume per clip
    # just by asking for the URL.
    owner = user if (user is not None and user.id == user_id) else await db.get(User, user_id)
    if owner is None or not workbench_access(owner):
        raise HTTPException(status_code=402, detail=_WORKBENCH_402)
    existing = job_file(job_id, "proxy")
    if existing is not None:
        return FileResponse(existing, media_type="video/mp4")
    clip = job_file(job_id, "input")
    if clip is None:
        raise HTTPException(404, "The clip is no longer stored.")
    dest = job_dir_for(job_id) / "proxy.mp4"
    built = await run_in_threadpool(build_proxy, clip, dest)
    if built is None:
        # The board falls back to the stored clip rather than showing nothing;
        # 409 says "no proxy", not "no video", and the client knows the
        # difference.
        raise HTTPException(409, "No scrubbing copy could be made for this clip.")
    return FileResponse(built, media_type="video/mp4")


@app.get("/jobs/{job_id}/overlay")
async def job_overlay(
    job_id: str,
    t: str | None = None,
    side: str | None = None,
    mt: str | None = None,
    user: User | None = Depends(optional_user),
    db: AsyncSession = Depends(get_session),
) -> FileResponse:
    # Same gate as the poll. The token rides in the query string here because
    # this URL is consumed by <video src> and a download link, neither of which
    # can set a header.
    #
    # ``mt`` is a media token (security.create_media_token): the History page
    # plays a saved report's overlay through it, since the <video> there has
    # no header to send either and the job token is long gone. It names one
    # job and one user; the user still has to own the analysis.
    from app.core.security import media_token_user

    user_id = user.id if user else None
    if user_id is None and mt:
        user_id = media_token_user(mt, job_id)
    try:
        job = authorized_job(job_id, t, user_id)
    except HTTPException:
        # The job store is memory. A deploy empties it, and it forgets
        # finished jobs after job_ttl_hours regardless -- but the rendered
        # file is on the volume for the whole retention period, and the
        # athlete whose history points at this job is entitled to it for as
        # long as it exists. Without this, "the video stopped playing half an
        # hour later" was every redeploy between an upload and a replay.
        # Anonymous callers have nothing to be recognised by once the token
        # is gone with the job; for them the 404 stands.
        from app.services.retention import user_owns_job

        if user_id is None or not await user_owns_job(db, user_id, job_id):
            raise
        stem = f"overlay_{side}" if side in ("left", "right") else "overlay"
        overlay_path = job_file(job_id, stem)
    else:
        # A two-sided session rendered one overlay per clip, and both are the
        # athlete's own footage -- serving only the one the merge happened to
        # be built on hides half of what they filmed.
        overlay_path = job.get("overlay_path")
        if side in ("left", "right"):
            overlay_path = (job.get("overlay_paths") or {}).get(side)
        if job.get("overlay_rendering"):
            # Half a file plays as a broken video; the poll says when it is whole.
            raise HTTPException(409, "overlay is still rendering")
    if not overlay_path or not Path(overlay_path).exists():
        raise HTTPException(404, "overlay not available for this job")
    suffix = f"_{side}" if side in ("left", "right") else ""
    return FileResponse(
        overlay_path, media_type="video/mp4",
        filename=f"{job_id}{suffix}_overlay.mp4",
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        reload=False,
    )
