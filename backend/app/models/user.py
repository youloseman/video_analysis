"""User account model."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base

# Subscription tiers. Order matters for capability checks (higher = more).
TIER_STARTER = "starter"
TIER_ENTHUSIAST = "enthusiast"
TIER_FULL = "full"
# The coach: everything Full has, plus a roster of athletes, their intake
# links, the squad table and the coach's own brand on the report. A tier
# rather than a flag on the account so that grants, limits, Stripe's
# price->tier map and the client's plan checks all work the way they already
# do for Full (docs/COACH_AREA_PLAN_RU.md).
TIER_COACH = "coach"
TIER_ADMIN = "admin"
VALID_TIERS = (TIER_STARTER, TIER_ENTHUSIAST, TIER_FULL, TIER_COACH, TIER_ADMIN)

# Tiers that unlock the full (non-teaser) output + no watermark.
PAID_TIERS = (TIER_ENTHUSIAST, TIER_FULL, TIER_COACH, TIER_ADMIN)

# Tiers that get what only Full sells: today, where the rider sits over the
# crank against the Kona field (Artur, 2026-10-26 -- it was Enthusiast and up).
# Coach sits above Full and gets all of it.
FULL_TIERS = (TIER_FULL, TIER_COACH, TIER_ADMIN)

# Tiers that run a roster: athletes, intake links, the squad table, the
# coach's name and mark on the report. The account tools behind /me/coach
# and /me/athletes answer 402 to everyone else.
COACH_TIERS = (TIER_COACH, TIER_ADMIN)


def has_coach(tier: str | None) -> bool:
    return tier in COACH_TIERS


def has_full(tier: str | None) -> bool:
    return tier in FULL_TIERS


def run_photo_access(user: object) -> bool:
    """May this account analyse a running photo?

    Behind RUN_CONTACT_METRICS until the touchdown readings are checked on
    real frames; an admin account always may, which is how they get checked.
    The photo endpoint measures with the contact readings on exactly when
    this is true, and the app offers the "Run · photo" tile on the same answer.
    """
    from app.core.config import settings

    return bool(settings.run_contact_metrics) or getattr(user, "tier", None) == TIER_ADMIN


def crank_access(user: object) -> bool:
    """May this account take the hip-over-crank reading?

    Full does. So does an Enthusiast who had it when it moved to Full, until
    the end of the period they had already paid for (``crank_until``, set once
    by scripts/keep_crank.py) -- a feature somebody paid for does not vanish
    mid-period. Duck-typed: endpoint tests pass plain namespaces.
    """
    tier = getattr(user, "tier", None)
    if has_full(tier):
        return True
    until = getattr(user, "crank_until", None)
    if until is None or tier not in PAID_TIERS:
        return False
    if until.tzinfo is None:
        until = until.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) < until


def workbench_access(user: object) -> bool:
    """May this account open the Workbench board?

    Decided by Artur 2026-12-19: the board belongs to Full and up, but it opens
    as a pilot he runs alone, and access is then given one person at a time on
    his word. Both of those are env settings rather than code, so letting the
    next person in is a Railway variable and not a deploy:

    * ``VA_WORKBENCH_TIERS`` -- which plans may open it. Default ``admin``,
      which is the pilot. ``full,coach,admin`` is the shipped product.
    * ``VA_WORKBENCH_EMAILS`` -- named accounts, whatever their plan. This is
      how a fitter on the Coach pilot or one paying athlete gets in without
      opening the board to everybody on their plan.

    One helper, called from every board endpoint and reported to the client in
    ``/me``, so when the board gets a price of its own there is one place to
    change. Duck-typed, like the gates above: tests pass plain namespaces.
    """
    from app.core.config import settings

    tier = getattr(user, "tier", None)
    if tier in settings.workbench_tiers:
        return True
    email = (getattr(user, "email", None) or "").strip().lower()
    return bool(email) and email in settings.workbench_emails


# Analysis quota per tier: (max analyses, window). "month" = current calendar
# month (UTC); "day" = rolling 24h. Admin is deliberately a DAILY cap (per
# Artur's request) rather than unlimited -- it bounds how much CPU our own
# testing can burn. Raised 5 -> 10 because a live demo of the product runs
# through five clips before the conversation is over, then 10 -> 15 because a
# day of testing one change across run and bike clips reaches the old cap.
TIER_LIMITS: dict[str, tuple[int, str]] = {
    # Raised 3 -> 10 when reading became the paid thing rather than uploading.
    # A teaser costs a CPU slot and nothing else -- no Gemini call, no overlay
    # render -- so a low cap bought us nothing and cost the visitor the second
    # clip, which is the one they film after changing something. This is an
    # anti-abuse ceiling now, not a product tier.
    TIER_STARTER: (10, "month"),
    TIER_ENTHUSIAST: (30, "month"),
    # 120 -> 60. Nobody has ever come close: the heaviest real month across
    # every account is single digits, and an athlete filming themselves twice
    # a week lands around eight. A hundred and twenty was a number chosen to
    # feel unlimited, and the cost of that is that it is also the number a
    # scraper gets if an account is ever taken. Sixty is still far more than
    # the product is used for and half the exposure.
    TIER_FULL: (60, "month"),
    # A coach runs other people's clips: fifteen athletes filming twice a
    # month is already 30, and a camp week doubles it.
    TIER_COACH: (150, "month"),
    TIER_ADMIN: (15, "day"),
}


# Equipment profiles per tier (see models/profile.py). Keeping several setups
# of ONE sport -- road, TT, trainer -- is what makes a comparison BETWEEN them
# possible, and that is the thing a single bought report structurally cannot
# give you. So it is where Full earns its price, rather than in a quota nobody
# reaches.
#
# Enthusiast keeps two, of any sport -- two bikes is fine (Artur, 2026-10-26).
# Each keeps its own trend line; putting two of them side by side ("Two
# setups") stays Full's, and the SPA gates that view rather than the count.
# Starter keeps none -- profiles already made on it stay, nothing new is added
# (it was 1 / 1 / 10).
PROFILE_LIMITS: dict[str, int] = {
    TIER_STARTER: 0,
    TIER_ENTHUSIAST: 2,
    TIER_FULL: 10,
    # Setups live inside athletes on a roster (a TT bike and a road bike per
    # person); thirty athletes at two or three each is where this lands.
    TIER_COACH: 100,
    TIER_ADMIN: 100,
}
DEFAULT_PROFILE_LIMIT = PROFILE_LIMITS[TIER_STARTER]


def profile_limit(tier: str | None) -> int:
    """How many live profiles this tier may keep; unknown tiers get the free one."""
    return PROFILE_LIMITS.get(tier or "", DEFAULT_PROFILE_LIMIT)


# Athletes on a roster (models/athlete.py). Only the coach tier keeps one;
# everybody else's history is their own. Thirty since 2026-12-11 (Artur: a
# shop logging customer installs outgrows fifteen); the 150 clips a
# month is the real ceiling. Past thirty is "write to us" -- seats are not sold.
ATHLETE_LIMITS: dict[str, int] = {
    TIER_COACH: 30,
    TIER_ADMIN: 30,
}


def athlete_limit(tier: str | None) -> int:
    return ATHLETE_LIMITS.get(tier or "", 0)


# Saved analyses an account keeps before the oldest are dropped (api/me.py).
# A hundred was plenty for one athlete; a roster of fifteen filming twice a
# month passes it inside a season, and losing an athlete's spring to make
# room for another's autumn is the wrong trade.
HISTORY_CAPS: dict[str, int] = {
    TIER_COACH: 1000,
    TIER_ADMIN: 1000,
}
DEFAULT_HISTORY_CAP = 100


def history_cap(tier: str | None) -> int:
    return HISTORY_CAPS.get(tier or "", DEFAULT_HISTORY_CAP)



# Expert Reviews the Full tier includes per paid term. The pricing card says
# "1 Expert Review included ($39 value)", and this is the number that makes
# that sentence true rather than aspirational.
FULL_EXPERT_CREDITS = 1


def tier_limit(tier: str) -> tuple[int, str]:
    """(max, window) for a tier; unknown tiers fall back to the free plan."""
    return TIER_LIMITS.get(tier, TIER_LIMITS[TIER_STARTER])


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(200), nullable=False)
    # Subscription tier -- drives limits + teaser gating. Replaces the old
    # ``is_pro`` boolean (kept as a derived property for back-compat with the
    # frontend/token payload). New accounts start on the free ``starter`` tier.
    tier: Mapped[str] = mapped_column(
        String(20), default=TIER_STARTER, server_default=TIER_STARTER, nullable=False,
    )
    # When a tier was GIVEN rather than bought, the moment it stops.
    #
    # NULL means permanent, which is what every tier was until now: Stripe put
    # it there and a Stripe webhook takes it away. A hand-granted tier has no
    # webhook coming — nothing in the system would ever have revoked it — so
    # "full for ten days" was really "full forever, unless somebody remembers".
    # One date on the row makes the promise keepable; services/tier_grants.py
    # is what keeps it.
    #
    # Deliberately NOT a second source of truth about paid plans. Everything
    # that sets a tier from Stripe clears this, so a grant can never outlive a
    # purchase or cut one short.
    tier_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    # What a grant sits on top of. A customer paying for Full who is handed the
    # Coach plan for a pilot goes back to Full when it ends, not to the free
    # plan while Stripe keeps charging. NULL = nothing paid underneath.
    tier_after_grant: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # The hip-over-crank reading moved from Enthusiast to Full on 2026-10-26.
    # An Enthusiast who had it keeps it until this moment: the end of the
    # period they had paid for, read from Stripe once (scripts/keep_crank.py).
    # NULL for everyone else. See ``crank_access``.
    crank_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    is_pro: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    # --- Billing (Stripe, Stage 4). Null until the user starts a checkout. ---
    stripe_customer_id: Mapped[str | None] = mapped_column(
        String(64), index=True, nullable=True,
    )
    # Latest subscription status from Stripe: active | trialing | past_due |
    # canceled | unpaid | incomplete ... (None = no subscription).
    subscription_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    # --- A plan bought in the store app (services/store_billing). ---
    # The account's id at RevenueCat; made when the app first asks for it.
    store_customer_id: Mapped[str | None] = mapped_column(
        String(64), index=True, nullable=True,
    )
    # What that subscription gives, until when it is paid, and which store
    # bills it (app_store | play_store). All NULL = nothing bought there.
    store_tier: Mapped[str | None] = mapped_column(String(20), nullable=True)
    store_until: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    store_name: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Unspent Expert Reviews the account is entitled to (the Full tier includes
    # one). A credit is a *paid deliverable we owe*, so it is a balance on the
    # account rather than a flag derived from the tier: it must survive a
    # downgrade (they paid for the year), and spending it must be a single
    # decrement that cannot happen twice.
    expert_credits: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False,
    )
    # Free report unlocks Artur grants by hand -- a thank-you for a reported
    # bug (the first went to a subscriber who found the keyframe drawing his
    # leg in the wrong place, 2026-10-14). A balance like expert_credits: spent
    # one at a time by the unlock button instead of a $4 checkout.
    unlock_credits: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False,
    )
    # The analysis that spent this account's one free preview -- the single
    # report a free user gets in a form worth judging us by (see
    # services/result_gating.py). Stored as the JOB id rather than a timestamp
    # so a failed analysis can hand the preview back: burning somebody's one
    # good look at the product on a clip that errored is the worst possible
    # first impression, and it is exactly the run most likely to fail.
    free_preview_job_id: Mapped[str | None] = mapped_column(
        String(64), nullable=True,
    )
    # The Stripe object (Checkout Session today, invoice once renewals grant
    # too) that last topped the balance up. Stripe retries a webhook until it
    # gets a 2xx, so "granted on subscription purchase" without this is
    # "granted once per delivery attempt".
    expert_credit_grant_ref: Mapped[str | None] = mapped_column(
        String(255), nullable=True,
    )
    # Standing height in centimetres. The only body measurement the analysis
    # asks for, and it buys one specific thing: a real scale. A side view
    # measures everything in fractions of the picture, so turning any of it
    # into centimetres needs one known length. Without this the pipeline
    # assumes a population-average torso, which corresponds to a 156 cm
    # person -- see running_analyzer._lock_body_scale.
    #
    # Nullable, and must stay so. It is optional to give, the analysis works
    # without it, and a required body measurement on a sign-up form is a
    # reason not to sign up.
    height_cm: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # --- Off-bike mobility (see services/video_analysis/biomechanics/mobility)
    #
    # Stored on the athlete rather than the analysis because that is what it
    # is: your hamstrings are not a property of the clip you uploaded. One
    # measurement then informs every bike analysis you run afterwards, which is
    # the whole point -- nobody is going to lie on the floor before each ride.
    #
    # Kept as the measured angles, not the tiers. Tiers are our reading of the
    # number and the cut-points may well move; the degrees are what the camera
    # saw and will still be true if they do.
    mobility_hamstring_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    mobility_hip_flexion_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Range is trainable and it decays. A reading with no date is a reading
    # with no shelf life, and the report needs to be able to say "measured in
    # March" rather than implying it is current.
    mobility_measured_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    # "comfort" | "speed" -- a stated preference, never a measurement. It says
    # which end of a fit window the rider is aiming at; it does not move the
    # window.
    mobility_goal: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # What only the athlete knows, for the assistant (services/athlete_card.py):
    # weight, the event they train for and its date, what to keep in mind. One
    # small JSON object as TEXT, not a JSON column: TEXT is the same type in
    # SQLite and Postgres, so the raw ALTER that adds it cannot disagree with
    # the model (flapp-migrations-untested). NULL = nothing told.
    athlete_about: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Email me when an analysis finishes without me. Defaults ON because the
    # mail only ever goes to somebody who left before their own result
    # appeared -- see notify.analysis_ready_email and the delivery check in
    # main._maybe_notify_ready. Off is one click, from the mail itself, and
    # needs no login: an unsubscribe behind a password is not an unsubscribe.
    notify_on_ready: Mapped[bool] = mapped_column(
        Boolean, default=True, nullable=False, server_default="1",
    )
    # Product news (services/newsletter.py): off is one click from any issue,
    # no login, and separate from the analysis-ready mail -- leaving one list
    # must not silently leave the other.
    news_opt_out: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, server_default="0",
    )
    # Consent, recorded the way it was given (2026-10-24).
    #
    # privacy_accepted_at: when the athlete ticked "I agree to the Terms and the
    # Privacy Policy" at sign-up -- required, so every account created since
    # has it; NULL means an account from before the box existed.
    #
    # marketing_opt_in: express consent to product news, tips and offers by
    # email -- a separate, unticked-by-default box (Canada's anti-spam law,
    # CASL, wants consent for commercial email that is express, separate and
    # recorded). Service mail -- password resets, receipts, "your analysis is
    # ready", a delivered review -- needs none and is not governed by this.
    # marketing_changed_at: when it was last given or withdrawn, for the record.
    privacy_accepted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    marketing_opt_in: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, server_default="0",
    )
    marketing_changed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    # research_opt_in: may Flapp use this account's clips and the CdA numbers
    # it enters for aero research (2026-11-10). Separate, off unless switched
    # on, withdrawable; never asked at sign-up. Without it nothing leaves the
    # account for R&D (services/research.py is the one gate).
    research_opt_in: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False, server_default="0",
    )
    research_changed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    # The promo code this account redeemed (services/promo.py): one per
    # account, ever. NULL = none used.
    promo_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False,
    )

    @property
    def is_paid(self) -> bool:
        """True for any tier that unlocks full output (Enthusiast/Full/Admin)."""
        return self.tier in PAID_TIERS


class PlanLapse(Base):
    """A paid plan that ended, and the clips' grace after it (2026-11-11).

    Retention is read from the tier at sweep time, so without this a card that
    failed would take up to a year of footage at the next sweep. For
    ``services.retention.LAPSE_GRACE_DAYS`` after ``lapsed_at_ms`` the clips
    are kept as ``from_tier`` would keep them, and the owner is emailed twice.
    A row is written only on a drop from a paid plan to the free one; it is
    simply ignored once the account is paid again.
    """

    __tablename__ = "plan_lapses"

    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True,
    )
    from_tier: Mapped[str] = mapped_column(String(20), nullable=False)
    lapsed_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # 0 nothing sent, 1 the notice, 2 the reminder (or nothing left to say).
    emails_sent: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False,
    )
