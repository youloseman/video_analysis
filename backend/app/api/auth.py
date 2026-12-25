"""Email + password accounts: register / login / me / password reset (JWT bearer)."""

from __future__ import annotations

import re
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.db import get_session
from app.core.net import client_ip
from app.core.security import (
    RESET_TOKEN_TTL,
    create_reset_token,
    create_token,
    get_current_user,
    hash_password,
    is_guest,
    verify_password,
    verify_reset_token,
)
from app.api.road_test import road_test_open
from app.models.user import User, crank_access, run_photo_access, workbench_access
from app.services.report_chat import chat_state as report_chat_state
from app.services import analytics, lifecycle, newsletter, notify, unlock_credit
from app.services.preview_release import preview_state

logger = structlog.get_logger()
router = APIRouter(prefix="/auth", tags=["auth"])

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ---------------------------------------------------------------------------
# Attempt throttling. In-memory and per-process, like the analysis limiter in
# main.py -- this service runs one worker. The keys mix the caller's IP with
# the target email so one household behind a NAT is not locked out by a
# neighbour, while one address cannot be hammered from one place either.
# ---------------------------------------------------------------------------
LOGIN_ATTEMPTS = 10          # per (ip, email) ...
LOGIN_WINDOW_S = 15 * 60     # ... per 15 minutes
RESET_REQUESTS = 3           # per email ...
RESET_WINDOW_S = 60 * 60     # ... per hour
# Sign-ups per IP. Login and reset were throttled; registration was not, and
# it is the one that mints entitlements -- ten free analyses and a full free
# preview per address, with no email verification in the way. Generous enough
# for a club signing up from one wifi; not enough to script.
REGISTER_PER_IP = 8
REGISTER_WINDOW_S = 60 * 60
_attempts: dict[str, deque[float]] = {}

# A real bcrypt hash of nothing in particular, checked against when the
# address is unknown, so "no such account" costs the same ~250 ms as "wrong
# password" and the timing does not say which.
_DUMMY_HASH = hash_password("timing-equaliser")


def _throttle(key: str, limit: int, window_s: int) -> None:
    """Record one attempt under ``key`` and raise 429 once ``limit`` is hit
    inside the rolling window."""
    now = time.time()
    dq = _attempts.setdefault(key, deque())
    while dq and now - dq[0] > window_s:
        dq.popleft()
    if len(dq) >= limit:
        wait = int(window_s - (now - dq[0])) + 1
        minutes = max(1, -(-wait // 60))
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"Too many attempts. Try again in {minutes} min.",
        )
    dq.append(now)


def _caller(request: Request | None) -> str:
    return client_ip(request) if request is not None else "direct"


class Credentials(BaseModel):
    email: str
    password: str

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not _EMAIL_RE.match(v) or len(v) > 320:
            raise ValueError("Enter a valid email address.")
        return v

    @field_validator("password")
    @classmethod
    def _password(cls, v: str) -> str:
        if not (8 <= len(v) <= 72):
            raise ValueError("Password must be 8–72 characters.")
        return v


class LoginBody(BaseModel):
    """Login validates nothing about the password (just checks it) -- length
    rules only apply at registration."""

    email: str
    password: str

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        return v.strip().lower()


class TokenOut(BaseModel):
    token: str
    email: str
    tier: str
    is_pro: bool  # kept for back-compat; derived from tier
    # Unspent Expert Reviews (the Full tier includes one). Travels with the
    # session because the pricing screen has to offer "use the one you have"
    # instead of "buy one" -- and because a benefit nobody is told about is
    # indistinguishable from one that was never granted.
    expert_credits: int = 0
    # Free report unlocks granted by hand (users.unlock_credits): the unlock
    # button says "free" while there is one.
    unlock_credits: int = 0
    # Whether the hip-over-crank reading is open: Full, or an Enthusiast kept
    # on it to the end of a period paid before it moved (models.user).
    crank_access: bool = False
    # Whether the app offers "Run · photo" (models.user.run_photo_access).
    run_photo: bool = False
    # Whether the Workbench board opens for this account
    # (models.user.workbench_access). False for everybody until the pilot
    # widens, and the app shows no entry point at all when it is false.
    workbench: bool = False
    # Road aero test (api/road_test.road_test_open): the app shows its menu
    # entry only when this is true.
    road_test: bool = False
    # Ask about this report: "open", "full" / "plans" (which plan has it), or
    # "" while it is not launched (services/report_chat.chat_state).
    report_chat: str = ""
    # Who this browser is, for analytics only (see services/analytics.py). The
    # server sends purchases under the same id, which is what joins "signed up,
    # analysed twice, opened pricing" to "paid" as one person rather than two.
    analytics_id: str = ""


class RegisterBody(Credentials):
    """Sign-up adds the two consents to the credentials.

    ``accept_privacy`` must be true -- the account cannot exist without
    agreeing to how its data is handled. ``marketing`` is the separate,
    optional consent to news and offers; it defaults to no.
    """

    accept_privacy: bool = False
    marketing: bool = False


class MarketingBody(BaseModel):
    opt_in: bool


class ResearchBody(BaseModel):
    opt_in: bool


class PreviewOut(BaseModel):
    """The free full report: still to spend, or spent on which entry and when."""

    available: bool
    spent_at_ms: int | None = None
    entry_id: str | None = None


class UnlockCreditOut(BaseModel):
    """A paid $4 report still inside its credit window (services/unlock_credit)."""
    amount_minor: int
    until_ms: int
    entry_id: str | None = None
    order_id: int


class QuotaOut(BaseModel):
    limit: int
    remaining: int
    window: str


class UserOut(BaseModel):
    # Was missing until 2026-11-22: _user_out set it, pydantic dropped it, and
    # no account -- the admin's included -- was ever shown the report chat.
    report_chat: str = ""
    email: str
    tier: str
    is_pro: bool  # kept for back-compat; derived from tier
    expert_credits: int = 0
    unlock_credits: int = 0
    crank_access: bool = False
    run_photo: bool = False
    workbench: bool = False
    road_test: bool = False
    analytics_id: str = ""
    height_cm: int | None = None
    marketing_opt_in: bool = False
    research_opt_in: bool = False
    # A live Stripe subscription, so the billing portal has something to show.
    # A plan granted by hand (the coach pilot, a tester's Full) has none: the
    # "manage" button sent John Bye, on a Coach grant and asking to pay, to
    # "No billing account yet. Subscribe first." (2026-12-09).
    subscribed: bool = False
    # Who bills it: "stripe", "app_store", "play_store", or "" for nobody.
    billed_by: str = ""
    # A plan given rather than billed (a grant, a Season Pass code): its last
    # day, ISO. Account shows "until <day>" in place of a monthly price that
    # nobody is paying (Artur 2026-12-18).
    plan_until: str | None = None
    # "Season Pass" when that grant came from a gift code (/auth/me only: it
    # needs a query), else "".
    plan_label: str = ""
    # Only /auth/me fills this (it needs the job store and a query); the
    # sign-in answers leave it None and the SPA asks /auth/me after them.
    preview: PreviewOut | None = None
    # The $4 report that counts toward the next plan, while it still does.
    # Only /auth/me fills this too, and only with the coupon configured.
    unlock_credit: UnlockCreditOut | None = None
    # This window's allowance and what is left of it, the same count the
    # X-RateLimit-* headers carry after an analysis. Only /auth/me fills it,
    # so Account can show the number before the first analysis of a visit.
    quota: QuotaOut | None = None
    # The season pass this account's team or club code opens
    # (services/season_pass), while it is on sale. /auth/me only.
    season_offer: dict[str, Any] | None = None
    # A fresh session token, from /auth/me only: every visit renews the 30
    # days, so a coach using Flapp daily is never signed out mid-season
    # (2026-11-21: the token ran out a month after the last sign-in).
    token: str | None = None


@router.post("/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED)
async def register(
    body: RegisterBody, request: Request = None, db: AsyncSession = Depends(get_session),
) -> TokenOut:
    _throttle(f"register:{_caller(request)}", REGISTER_PER_IP, REGISTER_WINDOW_S)
    if not body.accept_privacy:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "Please agree to the Terms and the Privacy Policy to create an account.",
        )
    exists = (
        await db.execute(select(User).where(User.email == body.email))
    ).scalar_one_or_none()
    if exists:
        # Made from a coach order sent without signing up (services/guest.py):
        # the account is theirs once they prove the mailbox, not by claiming it.
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "We made an account with this email when you sent a clip to the coach. "
            "Use “Forgot password” to set one." if is_guest(exists)
            else "An account with this email already exists.",
        )
    # Promote the configured admin account on sign-up too, not only at startup,
    # so registering the admin email while the server is already running still
    # grants admin immediately.
    from app.models.user import TIER_ADMIN, TIER_FULL, TIER_STARTER

    is_admin = bool(settings.admin_email) and body.email == settings.admin_email
    # App Review's demo login: Full from the first sign-in, so the reviewer
    # sees the product rather than a locked report with no unlock in the app.
    is_reviewer = body.email in settings.reviewer_emails
    user = User(
        email=body.email,
        password_hash=await run_in_threadpool(hash_password, body.password),
        tier=TIER_ADMIN if is_admin else TIER_FULL if is_reviewer else TIER_STARTER,
        privacy_accepted_at=_now(),
        marketing_opt_in=bool(body.marketing),
        marketing_changed_at=_now() if body.marketing else None,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)
    # The welcome, fifteen minutes on (services/lifecycle.py). Its own commit:
    # a letter that cannot be queued must not undo the account.
    try:
        await lifecycle.on_signup(db, user)
        await db.commit()
    except Exception as e:  # noqa: BLE001
        await db.rollback()
        logger.warning("LIFECYCLE_QUEUE_FAILED", user_id=user.id, err=str(e))
    return TokenOut(
        token=create_token(user.id, user.password_hash), email=user.email,
        tier=user.tier, is_pro=user.is_paid,
        expert_credits=user.expert_credits or 0,
        unlock_credits=user.unlock_credits or 0,
        crank_access=crank_access(user),
        run_photo=run_photo_access(user),
        workbench=workbench_access(user),
        road_test=road_test_open(user),
        report_chat=report_chat_state(user),
        analytics_id=analytics.person_id(user),
    )


@router.post("/login", response_model=TokenOut)
async def login(
    body: LoginBody, request: Request = None, db: AsyncSession = Depends(get_session),
) -> TokenOut:
    _throttle(f"login:{_caller(request)}:{body.email}", LOGIN_ATTEMPTS, LOGIN_WINDOW_S)
    user = (
        await db.execute(select(User).where(User.email == body.email))
    ).scalar_one_or_none()
    # One message for both "no such account" and "wrong password": the form
    # must not double as a directory of who has signed up.
    # bcrypt is ~250 ms of CPU by design. Off the event loop, or every login
    # freezes the single worker for everyone else -- and the throttle above
    # only bounds attempts per (ip, email), not how many households log in
    # at once. The unknown-address branch still pays the same time so the
    # response cannot say which half of the check failed.
    ok = user is not None and await run_in_threadpool(
        verify_password, body.password, user.password_hash,
    )
    if user is None:
        await run_in_threadpool(verify_password, body.password, _DUMMY_HASH)
    if not ok:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password.")
    return TokenOut(
        token=create_token(user.id, user.password_hash), email=user.email,
        tier=user.tier, is_pro=user.is_paid,
        expert_credits=user.expert_credits or 0,
        unlock_credits=user.unlock_credits or 0,
        crank_access=crank_access(user),
        run_photo=run_photo_access(user),
        workbench=workbench_access(user),
        road_test=road_test_open(user),
        report_chat=report_chat_state(user),
        analytics_id=analytics.person_id(user),
    )


# ---------------------------------------------------------------------------
# Password reset: ask for a link, then set a new password with it.
# ---------------------------------------------------------------------------
class ForgotBody(BaseModel):
    email: str

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        return v.strip().lower()


class SentOut(BaseModel):
    sent: bool = True


class ResetBody(BaseModel):
    token: str
    password: str

    @field_validator("password")
    @classmethod
    def _password(cls, v: str) -> str:
        if not (8 <= len(v) <= 72):
            raise ValueError("Password must be 8–72 characters.")
        return v


def reset_link(token: str) -> str:
    """The SPA opens the reset form from the URL fragment; the token never
    reaches the server as a query string (and so never lands in access logs)."""
    base = settings.public_base_url or "https://getflapp.com"
    return f"{base}/app#reset={token}"


def _reset_mail(link: str) -> tuple[str, str, str]:
    hours = int(RESET_TOKEN_TTL.total_seconds() // 3600)
    subject = "Reset your Flapp password"
    text = (
        "Someone asked to reset the password for this Flapp account.\n\n"
        f"Set a new password here (the link works for {hours} hour"
        f"{'s' if hours != 1 else ''}, once):\n{link}\n\n"
        "If that wasn't you, ignore this email. Your password stays as it is.\n\n"
        "Flapp"
    )
    from app.services import mail_layout as m
    from app.services.notify import base_url

    body = m.page(
        title="Reset your password", kicker="Account",
        preheader=f"The link works for {hours} hour{'s' if hours != 1 else ''}, once.",
        body=(m.para("Someone asked to reset the password for this Flapp account.")
              + m.button(link, "Set a new password")
              + m.para(f"The link works for {hours} hour{'s' if hours != 1 else ''}, once.", muted=True, size=14)
              + m.fallback_link(link)
              + m.para("If that wasn't you, ignore this email. Your password stays as it is.",
                       muted=True, size=14)),
        base=base_url(),
    )
    return subject, text, body


@router.post("/forgot", response_model=SentOut)
async def forgot_password(
    body: ForgotBody, request: Request = None, db: AsyncSession = Depends(get_session),
) -> SentOut:
    """Always answers "sent", whether or not the address has an account --
    the response must not say who has signed up. The throttle is per email so
    one address cannot be flooded with reset mail."""
    _throttle(f"forgot:{body.email}", RESET_REQUESTS, RESET_WINDOW_S)
    _throttle(f"forgot-ip:{_caller(request)}", RESET_REQUESTS * 5, RESET_WINDOW_S)
    user = (
        await db.execute(select(User).where(User.email == body.email))
    ).scalar_one_or_none()
    if user is None:
        logger.info("PASSWORD_RESET_UNKNOWN_EMAIL")
        return SentOut()
    subject, text, body_html = _reset_mail(reset_link(create_reset_token(user)))
    # Sending is a blocking HTTPS round trip; keep it off the event loop.
    sent = await run_in_threadpool(notify.send_email, user.email, subject, text, body_html)
    logger.info("PASSWORD_RESET_REQUESTED", user_id=user.id, sent=sent)
    return SentOut()


@router.post("/reset", response_model=TokenOut)
async def reset_password(body: ResetBody, db: AsyncSession = Depends(get_session)) -> TokenOut:
    """Set the password and sign the person in -- they just proved they own
    the mailbox, and a second login form after that is friction for nothing."""
    user = await verify_reset_token(body.token, db)
    if user is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "This reset link is invalid or has expired. Request a new one.",
        )
    user.password_hash = await run_in_threadpool(hash_password, body.password)
    await db.commit()
    logger.info("PASSWORD_RESET", user_id=user.id)
    return TokenOut(
        token=create_token(user.id, user.password_hash), email=user.email,
        tier=user.tier, is_pro=user.is_paid,
        expert_credits=user.expert_credits or 0,
        unlock_credits=user.unlock_credits or 0,
        crank_access=crank_access(user),
        run_photo=run_photo_access(user),
        workbench=workbench_access(user),
        road_test=road_test_open(user),
        report_chat=report_chat_state(user),
        analytics_id=analytics.person_id(user),
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _user_out(user: User) -> UserOut:
    from app.api.billing import billed_by

    from app.services.tier_grants import as_utc

    payer = billed_by(user)
    until = as_utc(user.tier_until)
    live = until is not None and until > datetime.now(timezone.utc)
    return UserOut(
        subscribed=bool(payer), billed_by=payer,
        plan_until=until.date().isoformat() if live else None,
        email=user.email, tier=user.tier, is_pro=user.is_paid,
        expert_credits=user.expert_credits or 0,
        unlock_credits=user.unlock_credits or 0,
        crank_access=crank_access(user),
        run_photo=run_photo_access(user),
        workbench=workbench_access(user),
        road_test=road_test_open(user),
        report_chat=report_chat_state(user),
        analytics_id=analytics.person_id(user),
        height_cm=user.height_cm,
        # What the Account switch shows: whether the mail actually comes, which
        # for an account older than the sign-up box is yes until it says no.
        marketing_opt_in=newsletter.gets_offers(user),
        research_opt_in=bool(user.research_opt_in),
    )


@router.get("/me", response_model=UserOut)
async def me(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    # Whether the preview is still to spend is decided next to the job store
    # (main.preview_available), and main imports this router: resolved at
    # call time, when both are loaded.
    from app.main import preview_available

    out = _user_out(user)
    out.preview = PreviewOut(**await preview_state(db, user, preview_available(user)))
    credit = unlock_credit.credit_state(
        await unlock_credit.credited_unlock(db, user, int(time.time() * 1000))
    )
    out.unlock_credit = UnlockCreditOut(**credit) if credit else None
    from app.services.usage_limits import check_quota

    _ok, used, limit, window = await check_quota(db, user)
    out.quota = QuotaOut(limit=limit, remaining=max(0, limit - used), window=window)
    from app.services import season_pass

    out.season_offer = season_pass.offer(user, out.subscribed)
    if out.plan_until:
        from app.models.gift import Gift

        gifted = (await db.execute(
            select(Gift.id).where(Gift.redeemed_by == user.id).limit(1))).first()
        out.plan_label = "Season Pass" if gifted else ""
    out.token = create_token(user.id, user.password_hash)
    return out


@router.put("/me/marketing", response_model=UserOut)
async def set_marketing(
    body: MarketingBody,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    """Give or withdraw consent to news and offers by email (Account page).

    Giving it also lifts an earlier one-click unsubscribe from the news list
    (``news_opt_out``): ticking the box again is the athlete asking back in.
    Withdrawing sets both, so either flag alone keeps them off the list.
    """
    user.marketing_opt_in = body.opt_in
    user.marketing_changed_at = _now()
    user.news_opt_out = not body.opt_in
    await db.commit()
    logger.info("MARKETING_CONSENT", user_id=user.id, opt_in=body.opt_in)
    return _user_out(user)


@router.put("/me/research", response_model=UserOut)
async def set_research(
    body: ResearchBody,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    """Give or withdraw consent to aero research (Account page, or the box
    under a CdA measurement). Withdrawing stops any further use; what was
    already taken out for research is deleted by hand from the R&D set
    (services/research.py), which the time recorded here makes checkable."""
    user.research_opt_in = body.opt_in
    user.research_changed_at = _now()
    await db.commit()
    logger.info("RESEARCH_CONSENT", user_id=user.id, opt_in=body.opt_in)
    return _user_out(user)


class HeightBody(BaseModel):
    """The athlete's standing height, or ``null`` to withdraw it.

    Bounds match ``running_analyzer.PLAUSIBLE_HEIGHT_CM``: outside them a
    number is a unit mix-up (feet, inches, metres) rather than a person, and
    accepting one would silently scale every centimetre reading by it.
    """

    height_cm: int | None = Field(None, ge=120, le=230)


@router.put("/me/height", response_model=UserOut)
async def set_height(
    body: HeightBody,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> UserOut:
    """Store (or clear) the one body measurement the analysis uses.

    Deliberately its own endpoint and its own decision: it is optional, it is
    the only personal measurement asked for, and clearing it has to be as easy
    as giving it.
    """
    user.height_cm = body.height_cm
    await db.commit()
    logger.info("HEIGHT_SET", user_id=user.id, height_cm=body.height_cm)
    return _user_out(user)


class DeleteAccountBody(BaseModel):
    """Re-authentication for a destructive, irreversible action.

    The bearer token lives in localStorage for 30 days, so "is signed in" is a
    weak proof of intent for account deletion -- an unlocked laptop is enough.
    The password is asked for again."""

    password: str


class DeletedOut(BaseModel):
    deleted: bool
    email: str


@router.delete("/account", response_model=DeletedOut)
async def delete_account(
    body: DeleteAccountBody,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> DeletedOut:
    """Erase the account and everything attached to it.

    The privacy policy promises this ("Until you ask us to delete your account";
    "Usage records deleted when your account is deleted") and until now only an
    email to a human could deliver it.

    Children are deleted explicitly rather than left to ``ON DELETE CASCADE``:
    SQLite does not enforce foreign keys unless the pragma is on, so relying on
    the cascade would silently leave orphans in local/dev databases -- exactly
    the rows we are promising to remove.

    What goes: saved analyses (including their stored keyframes), usage records,
    submitted feedback (which can carry an annotated photo of them), and order
    history. Uploaded footage is covered too: clips now outlive the analysis
    that produced them (see ``services.retention``), so they have to be removed
    here rather than left to run out their own retention period. A live
    subscription is cancelled in Stripe first (``billing.cancel_live_subscriptions``).
    """
    if not await run_in_threadpool(verify_password, body.password, user.password_hash):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Wrong password: the account was not deleted.",
        )

    from app.api.billing import cancel_live_subscriptions, has_live_subscription
    from app.models.analysis import Analysis
    from app.models.feedback import Feedback
    from app.models.order import ORDER_DELIVERED, ORDER_REFUNDED, Order
    from app.models.usage import UsageEvent

    # Stop the billing before the row that Stripe's webhooks resolve a customer
    # to is gone. Before anything else, and fatal on failure: every other step
    # here is recoverable, a card that keeps being charged for a deleted
    # account is not.
    if has_live_subscription(user):
        await cancel_live_subscriptions(user)

    # An Expert Review that was paid for but never delivered is money owed. It
    # is their account to delete, so this does not block -- but it must not
    # vanish silently either, or the obligation disappears with the row.
    owed = (
        await db.execute(
            select(Order.id).where(
                Order.user_id == user.id,
                Order.status.not_in((ORDER_DELIVERED, ORDER_REFUNDED)),
            )
        )
    ).scalars().all()
    if owed:
        logger.warning(
            "ACCOUNT_DELETED_WITH_OPEN_ORDERS",
            email=user.email, order_ids=list(owed),
            action="refund or contact the customer",
        )

    # Footage first, while the rows that point at it still exist. Uploads used
    # to expire hours after the analysis, so there was nothing here to delete;
    # they now outlive it by weeks, and an erased account that left its clips on
    # the volume would be the most literal way to break this promise.
    from app.api.me import _delete_stored_clips

    await _delete_stored_clips(db, user.id)

    uid, email = user.id, user.email
    from app.models.user import PlanLapse

    for model in (Analysis, UsageEvent, Feedback, Order, PlanLapse):
        await db.execute(delete(model).where(model.user_id == uid))
    # Report chat: what they asked, and what a coach asked about their reports.
    from app.models.chat import ChatMessage
    from app.models.part_report import PartReport

    await db.execute(delete(ChatMessage).where(
        (ChatMessage.user_id == uid) | (ChatMessage.owner_user_id == uid)
    ))
    await db.execute(delete(PartReport).where(PartReport.user_id == uid))
    from app.models.store import StoreEvent

    await db.execute(delete(StoreEvent).where(StoreEvent.user_id == uid))
    await db.delete(user)
    await db.commit()
    logger.info("ACCOUNT_DELETED", user_id=uid)
    return DeletedOut(deleted=True, email=email)
