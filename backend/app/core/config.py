"""Minimal settings for the standalone video-analysis MVP (Milestone 1).

IMPORTANT: the copied biomechanics/detector core reads **no** ``settings.*``
fields at all -- a repo-wide search for ``settings.`` across
``app/services/video_analysis`` returns nothing. So this object is
deliberately tiny; it exists only to give the driver (and future
milestones) a single place to grow configuration.

No ``pydantic`` / ``pydantic-settings`` dependency on purpose: Milestone 1
requirements are limited to packages the core actually imports
(mediapipe, opencv, numpy, scipy, structlog). R2 / LLM keys are out of
scope for this milestone.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

# backend/ directory (this file is backend/app/core/config.py -> parents[2]).
BACKEND_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Overridable via environment variables."""

    # Pose model. The detector searches several locations
    # (see detectors/mediapipe_detector.py::_MODEL_SEARCH_PATHS); this
    # is the primary one the driver checks for a friendly error message.
    models_dir: Path = BACKEND_DIR / "models"
    model_filename: str = "pose_landmarker_heavy.task"

    # Cap on frames analyzed for long clips (mirrors the Motus default
    # baked into the frame extractor). Kept here so it is tunable later.
    max_analysis_frames: int = 450

    # RTMPose-m refinement (detectors/rtmpose_refiner.py): MediaPipe keeps
    # tracking, RTMPose places the body joints. Off unless a sport is listed in
    # VA_RTMPOSE_SPORTS ("bike", "run" or "bike,run"); a missing model or
    # onnxruntime falls back to MediaPipe alone, it never fails an analysis.
    rtmpose_sports: tuple[str, ...] = ()
    rtmpose_model_filename: str = "rtmpose-m_body7_halpe26.onnx"
    # Bike photos: RTMPose finds the rider itself instead of being cropped on
    # MediaPipe's face-based box (detectors/rider_finder.py). Needs "bike" in
    # VA_RTMPOSE_SPORTS; VA_PHOTO_FINDER=0 goes back to MediaPipe's box.
    photo_finder: bool = True
    # Bike clips: when MediaPipe loses the rider, the clip is read again with
    # RTMPose following him by itself (detectors/rider_track.py). Same need;
    # VA_VIDEO_RESCUE=0 leaves every clip to MediaPipe.
    video_rescue: bool = True
    # Bike clips: RTMPose follows the rider from the start and MediaPipe only
    # judges the camera angle on a few pictures (runner._read_bike_clip). A clip
    # the tracker is unsure of still goes the MediaPipe way. Needs video_rescue;
    # VA_VIDEO_FINDER=0 makes MediaPipe the first reader again.
    video_finder: bool = True

    # A clip long enough to be thinned is cut to its clearest window and read
    # at full rate (video_analysis/clip_window.py). On for bike by default
    # (Artur, 2026-11-24); VA_CLIP_TRIM_SPORTS overrides ("bike", "run",
    # "bike,run", or "none" / empty to switch it off). Run stays off until a
    # long 30 fps run clip has been compared.
    clip_trim_sports: tuple[str, ...] = ("bike",)

    # Who may open the Workbench board (models/user.workbench_access). The
    # board is Full-and-up by decision, but it opens as Artur's own pilot, so
    # the default is admin alone and widening it is a Railway variable:
    # VA_WORKBENCH_TIERS="full,coach,admin", VA_WORKBENCH_EMAILS="a@b.c,d@e.f".
    workbench_tiers: tuple[str, ...] = ("admin",)
    workbench_emails: tuple[str, ...] = ()

    # Where the API stores uploaded clips + generated overlays (M3).
    uploads_dir: Path = BACKEND_DIR / "uploads"

    # LLM coaching (M5). Read from env; never hard-code the key. When absent,
    # recommendations are skipped gracefully and analysis still works.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    # Report chat and Ask Flapp: an answer the athlete reads line by line and
    # pays for. Bench 2026-12-08 on the real chat prompt: 3.5 Flash-Lite told a
    # sore lower back to lengthen the reach; 3.8 Flash weighed reach against
    # stack and answered in ~4-5 s. Coaching blurbs stay on GEMINI_MODEL.
    gemini_chat_model: str = "gemini-3.8-flash"
    # Hard ceiling on a single Gemini request. Every LLM call is made from a
    # threadpool thread (the photo endpoint blocks the user on it outright), so
    # without this a hung request holds a worker slot until the socket gives up
    # on its own -- which can be minutes. Coaching is optional by design: a
    # timeout degrades to "no coaching", never to a failed analysis.
    gemini_timeout_s: float = 20.0

    # --- Second provider, used ONLY when the first one fails (see
    # services/video_analysis/llm_recommendations.py). A fallback on the same
    # vendor does not help against the failures that actually happen -- an
    # outage, a suspended key, a model retired out from under us -- so this one
    # is deliberately somebody else's API. Unset = the chain is Gemini-only,
    # exactly as before. ---
    openai_api_key: str | None = None
    openai_model: str = "gpt-5-mini"
    # Reasoning effort for the fallback. "minimal" is not a cost decision, it is
    # a latency one: measured on the real coaching prompt, gpt-5-mini answers in
    # 8.2 s at "minimal" and 21.9 s at "low" -- past the per-call ceiling below,
    # so "low" times out and the fallback never lands. It also spends 512
    # reasoning tokens to produce a SHORTER answer. Env-overridable because the
    # accepted values differ between model generations, and being able to
    # correct that without a redeploy is the whole point of the setting.
    openai_reasoning_effort: str = "minimal"

    # Wall-clock ceiling on the WHOLE coaching chain, across providers and
    # retries. Without it the ceiling above is per-call and they stack: two
    # providers x two attempts = four times the wait, and the photo endpoint
    # blocks the athlete on exactly that. When the budget runs out the chain
    # stops trying, which is the same graceful "no coaching" it already had.
    llm_deadline_s: float = 45.0

    # Abuse guard: max analyses per client (IP) per rolling 24h. 0 disables.
    rate_limit_per_day: int = 3

    # --- Job lifecycle. The job store is in-memory and uploads land on the
    # container's ephemeral disk, so both need an explicit reaper: nothing else
    # deletes them, and a long-lived instance would otherwise grow until the
    # disk (or the heap) fills. ---
    # How long a finished job stays fetchable (result JSON + overlay download)
    # before it and its upload directory are deleted. 0 disables the sweeper.
    job_ttl_hours: float = 6.0
    # How often the sweeper runs.
    job_sweep_interval_s: int = 600

    # --- Analysis concurrency. MediaPipe "heavy" is CPU- and RAM-bound; the
    # work runs in Starlette's threadpool, which would happily start ~40 of them
    # at once and OOM the container. Bound it, and reject new uploads once the
    # backlog is longer than a caller would sensibly wait through. ---
    max_concurrent_analyses: int = 2
    max_queued_analyses: int = 8

    # Accounts (auth). DATABASE_URL defaults to a local SQLite file; set it to a
    # Postgres URL (Railway) in prod. jwt_secret MUST be overridden in prod.
    database_url: str = f"sqlite+aiosqlite:///{BACKEND_DIR / 'flapp.db'}"
    jwt_secret: str = "dev-insecure-change-me"
    jwt_expire_days: int = 30

    # Account promoted to the ``admin`` tier on startup (15 analyses/day). Set to
    # your own email via ADMIN_EMAIL in prod; case-insensitive match.
    admin_email: str | None = None
    # Accounts that get the Full tier on sign-up without paying: App Review's
    # demo login, and nothing else. Comma-separated, lower-cased. A reviewer
    # who lands on a Starter account sees a locked report and no way to
    # unlock it in the app (there is none, by design) -- and rejects on 2.1.
    reviewer_emails: tuple[str, ...] = ()

    # Free-tier teaser: how many annotated phase photos the starter plan sees
    # (1 = one photo with the angle NUMBERS hidden; the "soft" default. 2 =
    # both phase photos). Env-overridable so we can A/B without a redeploy.
    starter_teaser_photos: int = 1

    # --- Billing (Stripe, Stage 4). All from env. Secret keys MUST stay in the
    # environment (never in git). Price IDs are NOT secret; they differ between
    # test and live mode, so they live in env too (swap when going live). When
    # stripe_secret_key is unset, the /billing endpoints return 503 and the
    # frontend degrades to a "coming soon" message. ---
    # Amounts live in services/pricing.py (the display catalogue); these are the
    # Stripe ids that actually charge. The two move together -- the comments
    # below are the only place the pairing is written down.
    stripe_secret_key: str | None = None
    # --- Plans sold in the store app, through RevenueCat (services/store_billing).
    # The secret v2 key reads a customer's subscriptions; webhook_auth is the
    # Authorization header their webhook sends. Both unset = the app sells nothing.
    revenuecat_secret_key: str | None = None
    revenuecat_webhook_auth: str | None = None
    revenuecat_project: str = "projbe27ab45"
    # Who is offered plans in the app: "off", "on", or emails while testing.
    store_iap: str = "off"
    # RevenueCat's Test Store (no Apple account needed). Never on in production.
    store_allow_test: bool = False
    stripe_webhook_secret: str | None = None
    stripe_price_enthusiast_m: str | None = None   # $9 / month
    stripe_price_enthusiast_y: str | None = None   # $69 / year
    stripe_price_full_m: str | None = None         # $13 / month (no review included)
    stripe_price_full_y: str | None = None         # $99 / year
    stripe_price_coach_m: str | None = None        # $39 / month (the coach plan)
    stripe_price_coach_y: str | None = None        # $349 / year (1 review included)
    stripe_price_expert: str | None = None         # $39 one-time
    stripe_price_unlock: str | None = None         # $4 one-time
    stripe_price_notes: str | None = None          # $12 one-time (Coach Notes)
    # The Expert Review at a re-check price: for an athlete who has had Notes or a
    # review and filmed again after making the changes. The window and the
    # one-per-delivery rule live in the checkout, not in this price.
    stripe_price_expert_recheck: str | None = None
    recheck_window_days: int = 45
    # The Expert Review at US$35, added to an Enthusiast checkout as one more
    # line item (the order bump). Deliberately NOT in plan_price_map: it is not
    # a plan anybody may buy on its own, only an add-on to a subscription.
    stripe_price_expert_bump: str | None = None
    # The Expert Review at the Full member price (US$29), charged instead of
    # the US$39 price when a Full subscriber buys one. Like the bump, not a
    # plan of its own: the plan key stays "expert".
    stripe_price_expert_member: str | None = None
    # The $4 report credited to the plan bought after it (services/unlock_credit):
    # a Stripe coupon, fixed US$4 off, duration once, restricted to the plan
    # products. Unset, nothing is credited and nothing is promised.
    stripe_coupon_unlock_credit: str | None = None
    unlock_credit_window_days: int = 7
    # The season pass (services/season_pass): a one-time price paid now for
    # Full until the season ends, then Full monthly by itself. Opened only by
    # the promo codes listed in SEASON_CODES (a coach's team, his club), sold
    # until season_sale_until. Unset price, nothing is offered.
    stripe_price_season: str | None = None
    season_codes: str = ""
    season_until: str = "2027-04-30"
    season_sale_until: str = "2027-02-15"
    # The Season Pass sold as a gift (services/gift_pass): one payment, four
    # months of Full from the day the code is applied. On sale until this day.
    gift_sale_until: str = "2027-02-15"

    # Expert Reviews accepted per rolling week. The deliverable is ~40 minutes
    # of one person's attention, so this is the only product here whose supply
    # is finite -- and the failure mode of ignoring that is a queue of people
    # who paid and are waiting, which is worse than a sold-out sign. Set while
    # the queue is empty on purpose: a limit added after the rush is an apology.
    # 0 disables the check.
    expert_review_slots_per_week: int = 5
    # Coach Notes accepted per rolling week -- ~12 minutes each, so more of
    # them, but the same finite person. 0 disables the check. Separate from
    # the review cap so a run on the cheap product cannot sell out the
    # expensive one.
    coach_notes_slots_per_week: int = 15
    # The pause button. Off = the card says "paused" and checkout refuses,
    # nothing else changes; delivered notes stay readable. For the week the
    # one person who writes them cannot.
    coach_notes_enabled: bool = True
    # Running photos: the metrics a frame at initial contact can give --
    # overstride, shin angle, foot strike -- and the "no score" rule for a frame
    # caught between phases. OFF for everyone until they have been checked on
    # real broadcast frames (docs/RUN_PHOTO_PLAN_RU.md); admin accounts see
    # them regardless, which is how they get checked. RUN_CONTACT_METRICS=1.
    run_contact_metrics: bool = False
    # Ask about this report (services/report_chat.py), rolled out in steps:
    # "admin" -- admin accounts only, so the answers get read on the live
    # models first (scripts/check_report_chat.py); "full" -- Full, Coach and
    # admin; "all" -- every paid plan. REPORT_CHAT=full / all. Default "all"
    # since 2026-11-22 (Artur: Enthusiast, Full and Coach), with the dollar
    # ceiling in report_chat.CHAT_BUDGET_USD behind the question count.
    report_chat: str = "all"
    # Road aero test (services/road_cda, api/road_test.py): CdA per lap from the
    # rider's own FIT file. "admin" -- admin accounts only, for the pilot on our
    # own and the testers' rides; "all" -- every signed-in bike setup.
    # ROAD_TEST=all. docs/ROAD_AERO_TEST_PLAN_RU.md.
    road_test: str = "admin"
    # Named accounts let in while road_test is "admin" (ROAD_TEST_EMAILS,
    # comma separated), as VA_WORKBENCH_EMAILS does for the board: one
    # tester at a time is a Railway variable, not a deploy.
    road_test_emails: tuple[str, ...] = ()
    # Absolute base URL for Checkout success/cancel redirects. Falls back to the
    # request origin when unset (works on any host).
    public_base_url: str | None = None
    # The PDF service (Gotenberg) on Railway's private network, e.g.
    # http://gotenberg.railway.internal:3000. Unset: reports are printed by the browser.
    gotenberg_url: str | None = None

    # --- Outbound email (see services/notify.py). Optional: with none of this
    # set, a delivered Expert Review is only discoverable inside the app. ---
    # "resend" | "smtp" | "" (disabled)
    email_provider: str = ""
    email_api_key: str | None = None          # resend
    # The From: address. Must be on a domain verified with the provider, or
    # everything lands in spam.
    email_from: str | None = None
    # Where "reply" goes when the athlete answers the notification. Falls back
    # to email_from.
    email_reply_to: str | None = None
    # --- Lifecycle letters (services/lifecycle.py): the customer-journey map
    # answered by mail. "off" queues nothing and sends nothing; "dry" works out
    # who would get what and only logs it; "on" sends. ---
    lifecycle_mail: str = "off"
    # Who the letters are from, and where a reply goes. support@ is routed to
    # Artur's inbox, so an answer to "reply, I read every one" arrives.
    lifecycle_from: str = "Artur at Flapp <support@getflapp.com>"
    lifecycle_reply_to: str = "support@getflapp.com"
    # The sender's postal line under every letter (CASL). The street is never
    # published by rule, so until a mailbox exists this is the city.
    mail_address: str = "Vancouver, BC, Canada"
    smtp_host: str | None = None
    smtp_port: int = 587                      # STARTTLS; 25 is blocked on most hosts
    smtp_user: str | None = None
    smtp_password: str | None = None

    # --- Product analytics (PostHog, see services/analytics.py). Optional: with
    # no key the snippet is never injected and the server never phones home, so
    # local development and a self-hosted copy stay silent by default. ---
    # Project API key (`phc_…`). Public by design -- it ends up in the page.
    posthog_key: str | None = None
    # --- Meta ad pixel (services/ad_pixel.py): public pages only, behind a
    # consent banner. The id is public by design -- it ends up in the page.
    # META_PIXEL_ID overrides it; META_PIXEL_ID=off turns the pixel, the
    # banner and the policy's pixel section off together. ---
    meta_pixel_id: str | None = "2975958449412807"
    # Ingestion host. `us` or `eu` cloud, or a reverse proxy on our own domain
    # (which is what gets past ad-blockers; see docs/POSTHOG_RU.md).
    posthog_host: str = "https://us.i.posthog.com"
    # Session replay is OFF unless this is set. It records the DOM -- which on a
    # results page includes the athlete's own overlay video -- so it is a
    # deliberate decision, not a default.
    posthog_session_recording: bool = False

    @property
    def stripe_enabled(self) -> bool:
        return bool(self.stripe_secret_key)

    @property
    def plan_price_map(self) -> dict[str, str | None]:
        """Frontend plan key -> Stripe price ID. Keys match startCheckout()."""
        return {
            "enthusiast_monthly": self.stripe_price_enthusiast_m,
            "enthusiast_yearly": self.stripe_price_enthusiast_y,
            "full_monthly": self.stripe_price_full_m,
            "full_yearly": self.stripe_price_full_y,
            "coach_monthly": self.stripe_price_coach_m,
            "coach_yearly": self.stripe_price_coach_y,
            "expert": self.stripe_price_expert,
            "unlock": self.stripe_price_unlock,
            "notes": self.stripe_price_notes,
            "expert_recheck": self.stripe_price_expert_recheck,
        }

    @property
    def price_tier_map(self) -> dict[str, str]:
        """Stripe price ID -> subscription tier (for webhook lifecycle). Only
        recurring plans map to a tier; the one-time Expert Review does not."""
        out: dict[str, str] = {}
        if self.stripe_price_enthusiast_m:
            out[self.stripe_price_enthusiast_m] = "enthusiast"
        if self.stripe_price_enthusiast_y:
            out[self.stripe_price_enthusiast_y] = "enthusiast"
        if self.stripe_price_full_m:
            out[self.stripe_price_full_m] = "full"
        if self.stripe_price_full_y:
            out[self.stripe_price_full_y] = "full"
        if self.stripe_price_coach_m:
            out[self.stripe_price_coach_m] = "coach"
        if self.stripe_price_coach_y:
            out[self.stripe_price_coach_y] = "coach"
        return out

    @property
    def model_path(self) -> Path:
        return self.models_dir / self.model_filename

    @property
    def rtmpose_model_path(self) -> Path:
        return self.models_dir / self.rtmpose_model_filename

    @property
    def async_database_url(self) -> str:
        """Normalize to an async driver URL (asyncpg for Postgres)."""
        url = self.database_url
        if url.startswith("postgres://"):
            return "postgresql+asyncpg://" + url[len("postgres://"):]
        if url.startswith("postgresql://"):
            return "postgresql+asyncpg://" + url[len("postgresql://"):]
        return url

    @property
    def auth_secure(self) -> bool:
        return self.jwt_secret != "dev-insecure-change-me"

    @property
    def llm_enabled(self) -> bool:
        """True when ANY provider in the coaching chain is configured."""
        return bool(self.gemini_api_key or self.openai_api_key)

    @property
    def analytics_enabled(self) -> bool:
        return bool(self.posthog_key)


def _pixel_id_env() -> str | None:
    """META_PIXEL_ID: unset keeps the default, "off"/"0"/"false" disables."""
    raw = os.environ.get("META_PIXEL_ID")
    if raw is None:
        return Settings.meta_pixel_id
    raw = raw.strip()
    if raw.lower() in ("", "off", "0", "false", "none"):
        return None
    return raw


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_settings() -> Settings:
    models_dir = os.environ.get("VA_MODELS_DIR")
    uploads_dir = os.environ.get("VA_UPLOADS_DIR")
    return Settings(
        models_dir=Path(models_dir).resolve() if models_dir else Settings.models_dir,
        uploads_dir=Path(uploads_dir).resolve() if uploads_dir else Settings.uploads_dir,
        gemini_api_key=os.environ.get("GEMINI_API_KEY") or None,
        gemini_model=os.environ.get("GEMINI_MODEL") or Settings.gemini_model,
        gemini_chat_model=os.environ.get("GEMINI_CHAT_MODEL") or Settings.gemini_chat_model,
        gemini_timeout_s=_float_env("GEMINI_TIMEOUT_S", Settings.gemini_timeout_s),
        openai_api_key=os.environ.get("OPENAI_API_KEY") or None,
        openai_model=os.environ.get("OPENAI_MODEL") or Settings.openai_model,
        openai_reasoning_effort=(
            (os.environ.get("OPENAI_REASONING_EFFORT") or "").strip()
            or Settings.openai_reasoning_effort
        ),
        llm_deadline_s=_float_env("LLM_DEADLINE_S", Settings.llm_deadline_s),
        rate_limit_per_day=_int_env("VA_RATE_LIMIT_PER_DAY", Settings.rate_limit_per_day),
        job_ttl_hours=_float_env("VA_JOB_TTL_HOURS", Settings.job_ttl_hours),
        job_sweep_interval_s=_int_env(
            "VA_JOB_SWEEP_INTERVAL_S", Settings.job_sweep_interval_s,
        ),
        max_concurrent_analyses=max(1, _int_env(
            "VA_MAX_CONCURRENT_ANALYSES", Settings.max_concurrent_analyses,
        )),
        max_queued_analyses=max(1, _int_env(
            "VA_MAX_QUEUED_ANALYSES", Settings.max_queued_analyses,
        )),
        database_url=os.environ.get("DATABASE_URL") or Settings.database_url,
        jwt_secret=os.environ.get("JWT_SECRET") or Settings.jwt_secret,
        jwt_expire_days=_int_env("JWT_EXPIRE_DAYS", Settings.jwt_expire_days),
        admin_email=(os.environ.get("ADMIN_EMAIL") or "").strip().lower() or None,
        reviewer_emails=tuple(
            e.strip().lower() for e in (os.environ.get("REVIEWER_EMAILS") or "").split(",") if e.strip()
        ),
        starter_teaser_photos=_int_env(
            "STARTER_TEASER_PHOTOS", Settings.starter_teaser_photos,
        ),
        stripe_secret_key=os.environ.get("STRIPE_SECRET_KEY") or None,
        revenuecat_secret_key=(os.environ.get("REVENUECAT_SECRET_KEY") or "").strip() or None,
        revenuecat_webhook_auth=(os.environ.get("REVENUECAT_WEBHOOK_AUTH") or "").strip() or None,
        revenuecat_project=os.environ.get("REVENUECAT_PROJECT") or Settings.revenuecat_project,
        store_iap=os.environ.get("STORE_IAP") or Settings.store_iap,
        store_allow_test=_bool_env("STORE_ALLOW_TEST", Settings.store_allow_test),
        stripe_webhook_secret=os.environ.get("STRIPE_WEBHOOK_SECRET") or None,
        stripe_price_enthusiast_m=os.environ.get("STRIPE_PRICE_ENTHUSIAST_M") or None,
        stripe_price_enthusiast_y=os.environ.get("STRIPE_PRICE_ENTHUSIAST_Y") or None,
        stripe_price_full_m=os.environ.get("STRIPE_PRICE_FULL_M") or None,
        stripe_price_full_y=os.environ.get("STRIPE_PRICE_FULL_Y") or None,
        stripe_price_coach_m=os.environ.get("STRIPE_PRICE_COACH_M") or None,
        stripe_price_coach_y=os.environ.get("STRIPE_PRICE_COACH_Y") or None,
        stripe_price_expert_bump=os.environ.get("STRIPE_PRICE_EXPERT_BUMP") or None,
        stripe_price_expert_member=os.environ.get("STRIPE_PRICE_EXPERT_MEMBER") or None,
        stripe_coupon_unlock_credit=os.environ.get("STRIPE_COUPON_UNLOCK_CREDIT") or None,
        stripe_price_season=os.environ.get("STRIPE_PRICE_SEASON") or None,
        season_codes=os.environ.get("SEASON_CODES") or "",
        season_until=os.environ.get("SEASON_UNTIL") or Settings.season_until,
        season_sale_until=os.environ.get("SEASON_SALE_UNTIL") or Settings.season_sale_until,
        gift_sale_until=os.environ.get("GIFT_SALE_UNTIL") or Settings.gift_sale_until,
        unlock_credit_window_days=_int_env(
            "UNLOCK_CREDIT_WINDOW_DAYS", Settings.unlock_credit_window_days,
        ),
        stripe_price_expert=os.environ.get("STRIPE_PRICE_EXPERT") or None,
        stripe_price_notes=os.environ.get("STRIPE_PRICE_NOTES") or None,
        stripe_price_expert_recheck=os.environ.get("STRIPE_PRICE_EXPERT_RECHECK") or None,
        recheck_window_days=_int_env("RECHECK_WINDOW_DAYS", Settings.recheck_window_days),
        coach_notes_slots_per_week=_int_env(
            "COACH_NOTES_SLOTS_PER_WEEK", Settings.coach_notes_slots_per_week,
        ),
        coach_notes_enabled=(os.environ.get("COACH_NOTES_ENABLED") or "1").strip().lower()
        not in ("0", "false", "no", "off"),
        run_contact_metrics=_bool_env("RUN_CONTACT_METRICS", Settings.run_contact_metrics),
        report_chat=(os.environ.get("REPORT_CHAT") or Settings.report_chat).strip().lower(),
        road_test=(os.environ.get("ROAD_TEST") or Settings.road_test).strip().lower(),
        road_test_emails=tuple(
            e for e in (x.strip().lower() for x in (os.environ.get("ROAD_TEST_EMAILS") or "").split(",")) if e
        ),
        stripe_price_unlock=os.environ.get("STRIPE_PRICE_UNLOCK") or None,
        expert_review_slots_per_week=_int_env(
            "EXPERT_REVIEW_SLOTS_PER_WEEK", Settings.expert_review_slots_per_week,
        ),
        public_base_url=(os.environ.get("PUBLIC_BASE_URL") or "").rstrip("/") or None,
        gotenberg_url=(os.environ.get("GOTENBERG_URL") or "").strip().rstrip("/") or None,
        email_provider=(os.environ.get("EMAIL_PROVIDER") or "").strip().lower(),
        email_api_key=os.environ.get("EMAIL_API_KEY") or None,
        email_from=os.environ.get("EMAIL_FROM") or None,
        email_reply_to=os.environ.get("EMAIL_REPLY_TO") or None,
        lifecycle_mail=(
            (os.environ.get("LIFECYCLE_MAIL") or "").strip().lower()
            if (os.environ.get("LIFECYCLE_MAIL") or "").strip().lower() in ("off", "dry", "on")
            else Settings.lifecycle_mail
        ),
        lifecycle_from=os.environ.get("LIFECYCLE_FROM") or Settings.lifecycle_from,
        lifecycle_reply_to=os.environ.get("LIFECYCLE_REPLY_TO") or Settings.lifecycle_reply_to,
        mail_address=(os.environ.get("NEWSLETTER_ADDRESS") or "").strip() or Settings.mail_address,
        smtp_host=os.environ.get("SMTP_HOST") or None,
        smtp_port=_int_env("SMTP_PORT", Settings.smtp_port),
        smtp_user=os.environ.get("SMTP_USER") or None,
        smtp_password=os.environ.get("SMTP_PASSWORD") or None,
        posthog_key=(os.environ.get("POSTHOG_KEY") or "").strip() or None,
        meta_pixel_id=_pixel_id_env(),
        posthog_host=(
            (os.environ.get("POSTHOG_HOST") or "").strip().rstrip("/")
            or Settings.posthog_host
        ),
        posthog_session_recording=_bool_env(
            "POSTHOG_SESSION_RECORDING", Settings.posthog_session_recording,
        ),
        rtmpose_sports=tuple(
            s for s in (x.strip().lower() for x in (os.environ.get("VA_RTMPOSE_SPORTS") or "").split(","))
            if s in ("bike", "run")
        ),
        photo_finder=(os.environ.get("VA_PHOTO_FINDER") or "1").strip().lower() not in ("0", "false", "off"),
        video_rescue=(os.environ.get("VA_VIDEO_RESCUE") or "1").strip().lower() not in ("0", "false", "off"),
        video_finder=(os.environ.get("VA_VIDEO_FINDER") or "1").strip().lower() not in ("0", "false", "off"),
        clip_trim_sports=(
            Settings.clip_trim_sports if os.environ.get("VA_CLIP_TRIM_SPORTS") is None else tuple(
                s for s in (x.strip().lower() for x in os.environ["VA_CLIP_TRIM_SPORTS"].split(","))
                if s in ("bike", "run")
            )
        ),
        workbench_tiers=(
            Settings.workbench_tiers if os.environ.get("VA_WORKBENCH_TIERS") is None else tuple(
                s for s in (x.strip().lower() for x in os.environ["VA_WORKBENCH_TIERS"].split(","))
                if s in ("starter", "enthusiast", "full", "coach", "admin")
            )
        ),
        workbench_emails=tuple(
            e for e in (
                x.strip().lower()
                for x in (os.environ.get("VA_WORKBENCH_EMAILS") or "").split(",")
            ) if e
        ),
    )


settings = _load_settings()


def production_config_errors(
    env: Mapping[str, str] | None = None, s: Settings | None = None,
) -> list[str]:
    """What would make this process unsafe to serve on Railway, in words.

    Both defaults exist so that a laptop runs with no setup, and both are
    silent in production: with JWT_SECRET missing every session is signed with
    a string that is in this file (anyone could mint one for the admin), and
    with DATABASE_URL missing accounts and paid orders go to a SQLite file that
    the next deploy throws away while /health stays green. Empty off Railway.
    """
    env = os.environ if env is None else env
    s = settings if s is None else s
    if not env.get("RAILWAY_ENVIRONMENT"):
        return []
    errors: list[str] = []
    if not s.auth_secure:
        errors.append("JWT_SECRET is not set: sessions would be signed with the public default")
    if s.database_url.startswith("sqlite"):
        errors.append("DATABASE_URL is not set: accounts would go to a file inside the container")
    return errors
