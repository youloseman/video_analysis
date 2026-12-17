"""Stripe billing: hosted Checkout + webhook + customer portal (Stage 4).

Flow
    POST /billing/checkout  -> creates a Checkout Session, returns its URL.
    (Stripe hosts the payment page; card data never touches this server.)
    POST /billing/webhook   -> Stripe calls this on payment/subscription events;
    we verify the signature and set the user's ``tier`` accordingly.
    POST /billing/portal    -> link to Stripe's hosted subscription-management page.

Subscriptions map to tiers (enthusiast/full); the one-time Expert Review does
not change tier (it's fulfilled manually). Admin accounts are never downgraded
by billing events.

All endpoints 503 when Stripe isn't configured (no STRIPE_SECRET_KEY), so the
frontend degrades to a "coming soon" message instead of erroring.
"""

from __future__ import annotations

import asyncio

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import stripe
import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel
from sqlalchemy import and_, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import jobs
from app.core.config import settings
from app.core.db import get_session
from app.core.security import get_current_user, is_guest, require_admin
from app.models.analysis import Analysis
from app.models.order import (
    ORDER_DELIVERED,
    ORDER_PAID,
    ORDER_REFUNDED,
    ORDER_STATUS_LABEL,
    ORDER_STATUSES,
    Order,
)
from app.models.user import (
    FULL_EXPERT_CREDITS,
    TIER_ADMIN,
    TIER_COACH,
    TIER_ENTHUSIAST,
    TIER_FULL,
    TIER_STARTER,
    User,
    has_full,
)
from app.services import (
    analytics, club_discount, coach_brief, expert_review, gift_pass, guest, lifecycle, notify,
    plan_lapse,
    pricing, season_pass, store_billing, swim, unlock_credit,
)
from app.services.result_gating import ACCESS_FULL, access_for_stored
from app.services.tier_grants import clear_grant


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


def _amount_major(cents: Any) -> float | None:
    """Stripe's minor units as a plain amount, for the revenue properties.

    Analytics wants dollars; Stripe speaks cents. Anything unparseable comes
    back as ``None`` rather than as a zero-dollar sale.
    """
    try:
        return round(int(cents) / 100, 2)
    except (TypeError, ValueError):
        return None

logger = structlog.get_logger()
router = APIRouter(prefix="/billing", tags=["billing"])
# Admin routes live off /admin (not /billing), so they need their own router.
admin_router = APIRouter(tags=["billing"])


class CheckoutIn(BaseModel):
    # Matches the frontend startCheckout() keys.
    plan: str
    # Which analysis an Expert Review is being bought for. The athlete picks it
    # before paying; without it the reviewer has to email and ask which clip was
    # meant. Ignored for subscription plans. It is the client-side id, the same
    # one history and /me/analyses use.
    analysis_client_id: str | None = None
    # The order bump: add an Expert Review at US$35 to an Enthusiast
    # subscription. Ignored on any other plan.
    add_review: bool = False


def log_billing_configuration() -> None:
    """Report, once at startup, whether we can actually take money.

    Every misconfiguration here is silent by construction: the pricing page
    renders all three tiers whatever the environment says, so a missing price ID
    shows up only as one dead button on the highest-intent screen in the
    product, and a test-mode key shows up only as real cards being declined at
    the very end of checkout. Neither raises anything. So say it out loud while
    someone is still reading the deploy log.
    """
    if not settings.stripe_enabled:
        logger.info("BILLING_DISABLED", reason="STRIPE_SECRET_KEY unset")
        return
    # The Coach plan is built but not on sale (docs/COACH_AREA_PLAN_RU.md,
    # phase 4): with neither of its prices set it is dormant by design, not a
    # misconfiguration, and the error below would cry wolf on every deploy.
    # One of the two set and the other not IS the copy-paste slip.
    coach_prices = {"coach_monthly", "coach_yearly"}
    coach_off = not any(settings.plan_price_map.get(p) for p in coach_prices)
    missing = sorted(
        p for p, price in settings.plan_price_map.items()
        if not price and not (coach_off and p in coach_prices)
    )
    if missing:
        logger.error("BILLING_PRICES_MISSING", plans=missing)
    else:
        logger.info("BILLING_READY", plans=sorted(set(settings.plan_price_map) - (coach_prices if coach_off else set())))
    if coach_off:
        logger.info("BILLING_COACH_OFF", reason="STRIPE_PRICE_COACH_M/Y unset -- Coach plan by grant only")
    if not settings.stripe_price_expert_bump:
        # Not an error: the checkbox simply does not render without it.
        logger.info("BILLING_BUMP_OFF", reason="STRIPE_PRICE_EXPERT_BUMP unset")
    if not settings.stripe_price_expert_member:
        # Not an error either: Full members pay the full US$39 until it is set.
        logger.info("BILLING_MEMBER_PRICE_OFF", reason="STRIPE_PRICE_EXPERT_MEMBER unset")

    # Two plans pointing at one Stripe price. Always a copy-paste slip -- the
    # ids are long, similar, and gathered by hand from five different screens --
    # and it is invisible from inside: checkout succeeds, Stripe charges, and
    # the customer is simply billed for the plan they did not choose. Monthly
    # and yearly are the pair this happens to, because they live in the same
    # product two rows apart.
    seen: dict[str, str] = {}
    for plan in sorted(settings.plan_price_map):
        price = settings.plan_price_map[plan]
        if not price:
            continue
        if price in seen:
            logger.error(
                "BILLING_PRICE_REUSED", price=price, plans=[seen[price], plan],
                detail=(
                    "two plans share one Stripe price -- whoever picks either "
                    "one is charged the same amount. Check the price ids."
                ),
            )
        else:
            seen[price] = plan
    if str(settings.stripe_secret_key or "").startswith("sk_test_"):
        logger.warning(
            "BILLING_TEST_MODE",
            detail="Stripe key is a TEST key -- live cards will be declined",
        )


def _require_stripe() -> None:
    if not settings.stripe_enabled:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Billing is not configured yet.",
        )
    stripe.api_key = settings.stripe_secret_key


def _base_url(request: Request) -> str:
    return settings.public_base_url or str(request.base_url).rstrip("/")


# A subscription in one of these states is still billing the customer, so a
# second Checkout would stack a second subscription on the same card rather than
# switch plans. ``incomplete``/``canceled``/``unpaid`` are deliberately absent:
# those never charge again, so a fresh Checkout is the right move.
LIVE_SUB_STATUSES = ("active", "trialing", "past_due")
# States in which Stripe has stopped charging for good. A subscription that
# reaches one of these has ended, whether or not a ``deleted`` event follows,
# so the tier it granted goes with it. ``incomplete`` is neither: the first
# payment is still pending and may yet land.
DEAD_SUB_STATUSES = ("unpaid", "canceled", "incomplete_expired")


def has_live_subscription(user: User) -> bool:
    """True when the user already pays for a plan (so send them to the portal)."""
    return bool(
        user.stripe_customer_id
        and user.subscription_status in LIVE_SUB_STATUSES
    )


def billed_by(user: User) -> str:
    """Who charges this account for its plan: "stripe", a store, or "" (nobody)."""
    if has_live_subscription(user):
        return "stripe"
    return (user.store_name or "app_store") if store_billing.live_tier(user) else ""


def pays_for_plan(user: User) -> bool:
    """A live subscription on either pipe: the card here, or a store's."""
    return bool(billed_by(user))


async def stripe_tier(user: User) -> str | None:
    """The tier this account's Stripe subscription pays for, read from Stripe.

    Asked only when a store plan changes on an account that also pays by card,
    so losing one does not take the other with it."""
    if not has_live_subscription(user) or not settings.stripe_enabled:
        return None
    stripe.api_key = settings.stripe_secret_key
    try:
        subs = await run_in_threadpool(
            stripe.Subscription.list, customer=str(user.stripe_customer_id), status="all", limit=20,
        )
    except stripe.StripeError as e:
        raise store_billing.StoreError(f"stripe unreadable: {e}") from e
    return store_billing.best(*[
        tier_for_price(_price_from_subscription(sub))
        for sub in json.loads(str(subs)).get("data") or []
        if sub.get("status") in LIVE_SUB_STATUSES
    ])


async def cancel_live_subscriptions(user: User) -> list[str]:
    """Stop billing this customer: cancel every subscription Stripe still runs
    for them. Returns the ids cancelled.

    Called from account deletion. Until it was, deleting an account removed
    the user row and nothing else: the card kept being charged every period,
    the renewal webhook found nobody to credit (``WEBHOOK_NO_USER``), and the
    customer's first sign that anything was wrong was a statement line from a
    service they had already left -- which is a chargeback, not a support
    ticket. The privacy policy said "cancel first"; a promise the product has
    to make the customer keep for it is not one.

    Immediate cancellation, no proration: the account is going, so there is
    no access left to keep until the period ends. Any Stripe failure raises --
    a deletion that leaves a subscription billing is worse than one that has
    to be retried.
    """
    _require_stripe()
    customer_id = str(user.stripe_customer_id or "")

    def _cancel_all() -> list[str]:
        done: list[str] = []
        subs = stripe.Subscription.list(customer=customer_id, status="all", limit=100)
        for sub in subs.auto_paging_iter():
            # ``canceled`` and ``incomplete_expired`` never bill again and
            # cannot be cancelled twice. Everything else -- including
            # ``incomplete``, which a late payment could still activate --
            # is stopped.
            if sub.status in ("canceled", "incomplete_expired"):
                continue
            stripe.Subscription.cancel(sub.id)
            done.append(sub.id)
        return done

    try:
        cancelled = await run_in_threadpool(_cancel_all)
    except stripe.StripeError as e:  # noqa: BLE001
        logger.warning("SUB_CANCEL_FAILED", err=str(e), user_id=user.id)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "We couldn't cancel your subscription just now, so the account was "
            "not deleted. Try again in a minute, or cancel it first under "
            "Manage subscription.",
        )
    logger.info("SUBS_CANCELLED", user_id=user.id, subscriptions=cancelled)
    return cancelled


# Every call into the Stripe SDK below goes through the threadpool. The SDK
# is synchronous -- each call is an HTTPS round trip of a few hundred
# milliseconds -- and this service runs one worker on one event loop, so a
# call made inline stalls every other request for its duration: the polls
# of somebody else's analysis, the health check, the next login. Same
# treatment ``notify.send_email`` already gets, for the same reason.
async def _portal_url(customer_id: str, return_to: str) -> str:
    portal = await run_in_threadpool(
        stripe.billing_portal.Session.create,
        customer=customer_id, return_url=return_to,
    )
    return portal.url


def tier_for_plan(plan: str) -> str | None:
    """Subscription tier a plan grants (None for the one-time Expert Review)."""
    return {
        "enthusiast_monthly": "enthusiast",
        "enthusiast_yearly": "enthusiast",
        "full_monthly": "full",
        "full_yearly": "full",
        "coach_monthly": "coach",
        "coach_yearly": "coach",
        season_pass.PLAN: "full",
    }.get(plan)


# Plans the order bump (an Expert Review at US$35) may ride on. Full has none:
# its yearly plan already includes a review, and the bump would undercut it.
BUMP_PLANS = ("enthusiast_monthly", "enthusiast_yearly")


def includes_review(plan: str | None) -> bool:
    """Whether a subscription plan includes an Expert Review per paid term.

    Full yearly only (Artur, 2026-10-26). Full monthly exists so Full can be
    tried for a month; a US$39 review inside a US$13 month would be a
    discount on the review, bought and cancelled. Coach yearly carries the
    same one: it is Full and more, and the yearly commitment is the same."""
    return plan in ("full_yearly", "coach_yearly")


def tier_for_price(price_id: str | None) -> str | None:
    """Tier a Stripe price maps to (from config); None if unknown/one-time."""
    if not price_id:
        return None
    return settings.price_tier_map.get(price_id)


@router.get("/expert-review/slots")
async def expert_review_slots(
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Whether a review can be taken on right now. Public: the card asks before
    it offers a button, and "fully booked" is better said before payment."""
    left = await review_slots_left(db)
    notes_left = await notes_slots_left(db)
    notes_open = settings.coach_notes_enabled and (notes_left is None or notes_left > 0)
    return {
        "left": left, "open": left is None or left > 0,
        "notes": {
            "left": notes_left, "open": notes_open,
            "paused": not settings.coach_notes_enabled,
        },
    }


@router.get("/plans")
def plans() -> dict[str, Any]:
    """The price list, for anyone -- signed in or not.

    Public and unauthenticated on purpose: it is the same information the
    landing page prints in plain HTML, and the pricing screen has to render
    for a visitor deciding whether to create an account at all.

    Every price carries an ``available`` flag derived from whether its Stripe
    id is configured, so a half-configured deploy renders an explanation
    instead of a button that 503s when pressed.
    """
    return pricing.catalog(
        settings.plan_price_map, settings.stripe_price_expert_bump,
        settings.stripe_price_expert_member,
    )


# --------------------------------------------------------------------------
# Expert Review credits (the "1 Expert Review included" on the Full tier).
#
# A credit is a deliverable we owe, not a capability the tier confers, so it
# lives as a balance on the account rather than as a check against the tier:
#   * it must outlive a downgrade -- they paid for the term that included it;
#   * spending it must be one decrement that cannot happen twice;
#   * granting it must be idempotent, because Stripe redelivers webhooks until
#     it gets a 2xx and "grant on purchase" would otherwise mean "grant per
#     delivery attempt".
# --------------------------------------------------------------------------
def grant_expert_credits(user: User, ref: str, count: int = FULL_EXPERT_CREDITS) -> bool:
    """Top the balance up once per Stripe object. True if anything changed.

    ``ref`` is the identity of the *payment* (a Checkout Session id today; an
    invoice id when renewals start granting too), not of the user or the
    subscription -- that is what makes a redelivered event a no-op while a
    genuine second purchase still counts.
    """
    if not ref or user.expert_credit_grant_ref == ref:
        return False
    user.expert_credits = (user.expert_credits or 0) + count
    user.expert_credit_grant_ref = ref
    return True


WEEK_MS = 7 * 24 * 60 * 60 * 1000


async def review_slots_left(db: AsyncSession) -> int | None:
    """How many Expert Reviews may still be taken on this week.

    ``None`` means no ceiling is configured. Counts orders *placed* in the last
    seven days rather than ones still open: the work is owed from the moment
    somebody pays, and letting the queue drain does not give back the hours
    already committed to it.

    This is the only product here whose supply is finite -- everything else
    scales with CPU. Selling more of it than one person can write turns a
    premium deliverable into a queue of people waiting on an apology.
    """
    cap = settings.expert_review_slots_per_week
    if cap <= 0:
        return None
    since = _now_ms() - WEEK_MS
    taken = int(
        await db.scalar(
            select(func.count(Order.id)).where(
                Order.plan.in_(("expert", "expert_credit", expert_review.PLAN_EXPERT_RECHECK)),
                Order.status != ORDER_REFUNDED,
                Order.created_at_ms >= since,
            )
        )
        or 0
    )
    return max(0, cap - taken)


async def notes_slots_left(db: AsyncSession) -> int | None:
    """Coach Notes still open this week (None = no ceiling). Same shape and
    the same reasoning as ``review_slots_left``; its own counter so the two
    products cannot sell each other out."""
    cap = settings.coach_notes_slots_per_week
    if cap <= 0:
        return None
    since = _now_ms() - WEEK_MS
    taken = int(
        await db.scalar(
            select(func.count(Order.id)).where(
                Order.plan == expert_review.PLAN_NOTES,
                Order.status != ORDER_REFUNDED,
                Order.created_at_ms >= since,
            )
        )
        or 0
    )
    return max(0, cap - taken)


async def _require_notes_slot(db: AsyncSession) -> None:
    if not settings.coach_notes_enabled:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Coach Notes are paused this week -- the coach is away. "
            "The Expert Review queue is still open.",
        )
    left = await notes_slots_left(db)
    if left is None or left > 0:
        return
    logger.info("NOTES_SLOTS_FULL", cap=settings.coach_notes_slots_per_week)
    raise HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "This week's Coach Notes are fully booked. They open again on "
        "Monday -- email support@getflapp.com if yours is time-sensitive.",
    )


async def _require_review_slot(db: AsyncSession) -> None:
    left = await review_slots_left(db)
    if left is None or left > 0:
        return
    # 503, not 402: they are not being asked for money, and the thing they
    # wanted exists -- there is simply none of this week left.
    logger.info("REVIEW_SLOTS_FULL", cap=settings.expert_review_slots_per_week)
    raise HTTPException(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "This week's Expert Reviews are fully booked. They open again on "
        "Monday. Email support@getflapp.com if yours is time-sensitive.",
    )


async def _require_unlockable(
    db: AsyncSession, user: User, analysis_client_id: str,
) -> None:
    """Refuse to charge $4 for a report that would open nothing.

    The client hides the button in these cases; the server did not check, so
    a stale tab or a hand-made request could pay for a report that is already
    open (a subscriber, or one bought twice), or one with nothing stored
    behind it (saved before full results were kept -- ``sellable`` is false
    on the listing). Each of those is a refund to process later.
    """
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == user.id, Analysis.client_id == analysis_client_id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, "That analysis is not in your history.",
        )
    if swim.is_swim(row.sport):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "A swim clip has no automatic report to unlock: a coach reviews it. "
            "Book Coach Notes or an Expert Review on it instead.",
        )
    if access_for_stored(user, row) == ACCESS_FULL:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "This report is already open for you.",
        )
    if not row.result:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "This report was saved before full results were stored, so there "
            "is nothing to unlock. Run the clip again to get a report you can open.",
        )


def _credit_session_key(user_id: int, analysis_client_id: str) -> str:
    """Idempotency key standing in for a Stripe session on a credit order.

    ``orders.stripe_session_id`` is NOT NULL and unique, which is exactly the
    guard a redemption needs: double-clicking "Use my included review" races
    two identical requests, and the second one loses to the constraint instead
    of spending a second credit.
    """
    return f"credit:{user_id}:{analysis_client_id}"


_BACKGROUND: set[asyncio.Task] = set()


async def _spend_credit(db: AsyncSession, user: User, column: str) -> bool:
    """Take one credit in the database, or report that there was none left.

    ``user.x = max(0, user.x - 1)`` read the balance in Python and wrote it
    back, so two requests for two different clips that both saw 1 both
    passed, both created an order and both wrote 0: two reviews (Bogdan's
    hours) or two unlocks for one credit. A conditional UPDATE lets the
    database decide; the decrement is part of the caller's transaction, so a
    rollback (a duplicate order) gives the credit back.
    """
    col = getattr(User, column)
    res = await db.execute(
        update(User).where(User.id == user.id, col > 0).values({column: col - 1})
        .execution_options(synchronize_session=False)
    )
    return res.rowcount == 1


async def _existing_order(db: AsyncSession, key: str) -> Order | None:
    return (
        await db.execute(select(Order).where(Order.stripe_session_id == key))
    ).scalar_one_or_none()


_CREDIT_GONE = "That credit was just used on another report. Reload to see your plan."


async def _redeem_unlock_credit(
    db: AsyncSession, user: User, analysis_client_id: str,
) -> dict[str, Any]:
    """Open one report on a granted credit: no Stripe, an order for the record.

    The order is what puts it in the review queue as a check, like a paid
    unlock -- Artur reads every report somebody was given, not only the ones
    they paid for. The same session-key constraint as the Expert Review credit
    keeps a double click from spending two.
    """
    key = f"unlock-credit:{user.id}:{analysis_client_id}"
    if not await _spend_credit(db, user, "unlock_credits"):
        await db.rollback()
        await db.refresh(user)
        if await _existing_order(db, key) is not None:
            # The double click that spent the last credit a moment ago.
            logger.info("UNLOCK_CREDIT_DUPLICATE", user_id=user.id, analysis=analysis_client_id)
            return {"mode": "unlock_credit", "credits_left": user.unlock_credits or 0}
        raise HTTPException(status.HTTP_409_CONFLICT, _CREDIT_GONE)
    now = _now_ms()
    order = Order(
        user_id=user.id, stripe_session_id=key, plan="unlock_credit",
        amount_total=0, currency=pricing.CURRENCY, status=ORDER_PAID,
        created_at_ms=now, updated_at_ms=now, analysis_client_id=analysis_client_id,
    )
    db.add(order)
    await _apply_unlock(db, user, analysis_client_id)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        await db.refresh(user)
        logger.info("UNLOCK_CREDIT_DUPLICATE", user_id=user.id, analysis=analysis_client_id)
        return {"mode": "unlock_credit", "credits_left": user.unlock_credits or 0}
    await db.refresh(user)
    # The coach text, written after the response like a paid unlock's; the
    # task is held so the loop cannot collect it mid-call.
    task = asyncio.create_task(_coach_after_unlock(user.id, analysis_client_id))
    _BACKGROUND.add(task)
    task.add_done_callback(_BACKGROUND.discard)
    logger.info("UNLOCK_CREDIT_REDEEMED", user_id=user.id, analysis=analysis_client_id,
                credits_left=user.unlock_credits)
    return {"mode": "unlock_credit", "order_id": order.id, "credits_left": user.unlock_credits or 0}


async def _redeem_expert_credit(
    db: AsyncSession, user: User, analysis_client_id: str,
) -> dict[str, Any]:
    """Spend one credit: create the order, decrement, never touch Stripe.

    Deliberately does not go through Checkout even for $0 -- a zero-amount
    Checkout Session still asks for a payment method, which is a strange thing
    to show someone who already paid for this a year ago.
    """
    key = _credit_session_key(user.id, analysis_client_id)
    if not await _spend_credit(db, user, "expert_credits"):
        await db.rollback()
        await db.refresh(user)
        existing = await _existing_order(db, key)
        if existing is not None:
            # Same clip, already redeemed: hand back the order that exists.
            logger.info("CREDIT_REDEEM_DUPLICATE", user_id=user.id, order_id=existing.id)
            return {"mode": "credit", "order_id": existing.id, "credits_left": user.expert_credits}
        raise HTTPException(status.HTTP_409_CONFLICT, _CREDIT_GONE)
    now = _now_ms()
    order = Order(
        user_id=user.id,
        stripe_session_id=key,
        plan="expert_credit",
        amount_total=0,
        currency=pricing.CURRENCY,
        status=ORDER_PAID,
        created_at_ms=now,
        updated_at_ms=now,
        analysis_client_id=analysis_client_id,
    )
    db.add(order)
    try:
        await db.commit()
    except IntegrityError:
        # Same user, same clip, already redeemed -- the unique constraint did
        # its job. Hand back the order that exists rather than an error: from
        # where the customer is standing, the thing they asked for is done.
        await db.rollback()
        existing = (
            await db.execute(
                select(Order).where(Order.stripe_session_id == key)
            )
        ).scalar_one_or_none()
        if existing is None:
            raise
        # The rollback took the decrement with it -- which is the point, the
        # duplicate spends nothing -- and expired every object in the session
        # along the way. Re-read the balance rather than reporting the value
        # this request briefly imagined it had.
        await db.refresh(user)
        logger.info("CREDIT_REDEEM_DUPLICATE", user_id=user.id, order_id=existing.id)
        return {
            "mode": "credit", "order_id": existing.id,
            "credits_left": user.expert_credits,
        }
    await db.refresh(user)
    logger.info(
        "CREDIT_REDEEMED", user_id=user.id, order_id=order.id,
        analysis=analysis_client_id, credits_left=user.expert_credits,
    )
    return {
        "mode": "credit", "order_id": order.id,
        "credits_left": user.expert_credits,
    }


@router.post("/checkout")
async def create_checkout(
    body: CheckoutIn,
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    return await start_checkout(body, request, user, db)


async def start_checkout(
    body: CheckoutIn, request: Request, user: User, db: AsyncSession,
    *, return_to: str | None = None,
) -> dict[str, Any]:
    """``return_to``: where Stripe sends a guest order back -- the home page
    they ordered from, not an app they have no password for (services/guest)."""
    # An Expert Review the account already owns is spent here, before Stripe is
    # consulted at all: the Full tier includes one, and sending that customer
    # to a payment page to buy a thing they have already bought is how an
    # included benefit turns into a support email.
    if body.plan == "expert" and (user.expert_credits or 0) > 0:
        analysis_id = (body.analysis_client_id or "").strip()[:64]
        if not analysis_id:
            # The paid path can survive this (the reviewer picks a clip in the
            # queue), but a credit is spent irreversibly the moment it is
            # redeemed -- so refuse rather than burn it on an unknown clip.
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Choose which analysis you'd like reviewed first.",
            )
        await _require_review_slot(db)
        return await _redeem_expert_credit(db, user, analysis_id)

    # An unlock buys one specific report, so an unnamed one is meaningless --
    # and unlike the Expert Review there is no human downstream to work out
    # which was meant.
    if body.plan == "unlock":
        unlock_id = (body.analysis_client_id or "").strip()[:64]
        if not unlock_id:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Choose which analysis you'd like to unlock.",
            )
        await _require_unlockable(db, user, unlock_id)
        # A granted free unlock is spent before Stripe is consulted.
        if (user.unlock_credits or 0) > 0:
            return await _redeem_unlock_credit(db, user, unlock_id)
    # Coach Notes are written ON one report; without it there is nothing to
    # write on, and unlike the review there is no picker in the queue.
    if body.plan == expert_review.PLAN_NOTES:
        if not (body.analysis_client_id or "").strip():
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "Open the report you'd like the notes on first.",
            )
        await _require_notes_slot(db)

    if body.plan == "expert":
        await _require_review_slot(db)
    if body.plan == expert_review.PLAN_EXPERT_RECHECK:
        await _require_recheck(db, user, body.analysis_client_id)
        await _require_review_slot(db)

    _require_stripe()
    # The season pass (services/season_pass) is Full monthly with the season
    # paid up front. Not in plan_price_map: nobody picks it off the price
    # list, only an account whose promo code opens it. Someone already paying
    # falls through to the portal below, like any second subscription.
    season = body.plan == season_pass.PLAN
    if season and not has_live_subscription(user) and season_pass.offer(user, False) is None:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "The Early Season Pass isn't open on this account. It comes with a team "
            "or club code, until the date on the offer.",
        )
    # Two different failures were sharing one 400 and one internal-sounding
    # string, which the client puts straight in front of the customer.
    if body.plan not in settings.plan_price_map and not season:
        # A plan key we do not sell. The caller is wrong; 400 is right.
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown plan.")
    price_id = settings.stripe_price_full_m if season else settings.plan_price_map[body.plan]
    # A Full subscriber buys a review at the member price (Artur, 2026-10-26:
    # what makes Full by the month worth more than Enthusiast). Same plan key,
    # same order and fulfilment; only the Stripe price differs.
    member_price = False
    if body.plan == "expert" and has_full(user.tier) and settings.stripe_price_expert_member:
        member_price, price_id = True, settings.stripe_price_expert_member
    elif body.plan == "expert" and user.tier == TIER_ENTHUSIAST and settings.stripe_price_expert_bump:
        # Enthusiast's member price is the bump's US$35 -- one Stripe price
        # for "a review, as an Enthusiast", at checkout or any time after.
        member_price, price_id = True, settings.stripe_price_expert_bump
    if not price_id:
        # A plan we DO sell, whose Stripe price was never configured. That is
        # our mistake, not the caller's -- and it is invisible until somebody
        # clicks Buy and gets a dead button. Shout in the logs, and give the
        # customer a sentence written for them rather than for us.
        logger.error("PLAN_PRICE_UNCONFIGURED", plan=body.plan, user_id=user.id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "This plan can't be purchased right now. Please try again shortly, "
            "or email support@getflapp.com and we'll sort it out.",
        )

    is_subscription = body.plan not in (
        "expert", "unlock", expert_review.PLAN_NOTES, expert_review.PLAN_EXPERT_RECHECK,
    )
    base = _base_url(request)

    # Already subscribed? A second Checkout does not upgrade anyone -- it creates
    # a SECOND subscription and charges for both. Stripe's portal is the only
    # place a plan can actually be switched, so send them there and let the
    # client explain why.
    if is_subscription and billed_by(user) not in ("", "stripe"):
        # Paid in the app: the plan is switched where it is billed.
        logger.info("CHECKOUT_REDIRECTED_TO_STORE", user_id=user.id, plan=body.plan)
        return {"url": store_billing.manage_url(user), "mode": "portal"}
    if is_subscription and has_live_subscription(user):
        try:
            url = await _portal_url(str(user.stripe_customer_id), f"{base}/")
        except stripe.StripeError as e:  # noqa: BLE001
            logger.warning("PORTAL_FAILED", err=str(e), user_id=user.id)
            raise HTTPException(
                status.HTTP_502_BAD_GATEWAY, "Could not open billing portal.",
            )
        logger.info("CHECKOUT_REDIRECTED_TO_PORTAL", user_id=user.id, plan=body.plan)
        return {"url": url, "mode": "portal"}

    # Reuse the user's Stripe customer across purchases; create on first use.
    customer_id = user.stripe_customer_id
    if not customer_id:
        customer = await run_in_threadpool(
            stripe.Customer.create,
            email=user.email, metadata={"user_id": str(user.id)},
        )
        customer_id = customer.id
        user.stripe_customer_id = customer_id
        await db.commit()

    line_items = [{"price": price_id, "quantity": 1}]
    # The season itself: a one-time line on the first invoice, charged now,
    # while the monthly price waits for the season's end (trial_end below).
    season_data: dict[str, Any] = {}
    if season:
        line_items.append({"price": settings.stripe_price_season, "quantity": 1})
        season_data = {"subscription_data": {
            "trial_end": season_pass.trial_end(season_pass.season_end()),
            "metadata": {"plan": season_pass.PLAN},
        }}
    if is_subscription:
        # Named on the subscription and its invoices in the Stripe dashboard.
        season_data.setdefault("subscription_data", {})["description"] = (
            "Flapp " + notify.PLAN_NAMES.get(body.plan, body.plan))
    # A $4 report bought in the last week comes off the plan's first invoice
    # (services/unlock_credit). Stripe takes either a fixed discount or the
    # promotion-code box on a session, never both, so a credited session has
    # no box: the $4 is the larger of the two for anyone it applies to.
    credited = (
        await unlock_credit.credited_unlock(db, user, _now_ms())
        if is_subscription and not season else None
    )
    # The order bump rides on the subscription's first invoice as a one-time
    # line; the webhook turns it into a review credit. Silently dropped when
    # it does not apply, rather than refused: the subscription is the sale.
    bump = bool(
        body.add_review and body.plan in BUMP_PLANS and settings.stripe_price_expert_bump
    )
    if bump:
        line_items.append({"price": settings.stripe_price_expert_bump, "quantity": 1})
    # A club member's 20% first year rides on the session, so nobody has to
    # retype the club code (services/club_discount). The $4 credit keeps its
    # place when both apply: Stripe takes one discount, and the page has
    # already promised that one.
    club_promo = (
        await run_in_threadpool(club_discount.promotion_code_id, user.promo_code)
        if is_subscription and not season and not credited and user.promo_code else None
    )
    if season:
        # Already the team price; a code on top would discount the months
        # after the season too. No box.
        discount: dict[str, Any] = {}
    elif credited:
        discount = {"discounts": [{"coupon": settings.stripe_coupon_unlock_credit}]}
    elif club_promo:
        discount = {"discounts": [{"promotion_code": club_promo}]}
    else:
        discount = {"allow_promotion_codes": True}

    def _session(discount: dict[str, Any]) -> Any:
        return stripe.checkout.Session.create(
            mode="subscription" if is_subscription else "payment",
            customer=customer_id,
            client_reference_id=str(user.id),
            line_items=line_items,
            # Carry the plan back so the client can acknowledge a one-time Expert
            # Review (which grants no tier, so tier-polling would never confirm it).
            success_url=(f"{base}{return_to}?order=paid&plan={body.plan}" if return_to
                         else f"{base}/app?checkout=success&plan={body.plan}"),
            cancel_url=(f"{base}{return_to}?order=cancelled" if return_to
                        else f"{base}/app?checkout=cancel"),
            **discount,
            **season_data,
            metadata={
                "user_id": str(user.id),
                "plan": body.plan,
                "tier": tier_for_plan(body.plan) or "",
                "unlock_credit_order": str(credited.id) if credited else "",
                # Round-trips through Stripe so the webhook can attach the order
                # to the analysis the athlete actually chose.
                "analysis_client_id": (body.analysis_client_id or "")[:64],
                "review_bump": "1" if bump else "",
                "member_price": "1" if member_price else "",
                "club_promo": ((user.promo_code or "")
                               if discount.get("discounts", [{}])[0].get("promotion_code") else ""),
            },
        )

    try:
        try:
            session_obj = await run_in_threadpool(_session, discount)
        except stripe.InvalidRequestError as e:
            # Stripe can still refuse a club code it listed as active (first-
            # order-only, a product it does not cover). The sale matters more
            # than the discount: retry with the box, where the member can type it.
            if not club_promo:
                raise
            logger.warning("CLUB_DISCOUNT_REFUSED", err=str(e), user_id=user.id,
                           code=user.promo_code)
            club_promo, discount = None, {"allow_promotion_codes": True}
            session_obj = await run_in_threadpool(_session, discount)
    except stripe.StripeError as e:  # noqa: BLE001
        logger.warning("CHECKOUT_FAILED", err=str(e), user_id=user.id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not start checkout.")
    if club_promo:
        logger.info("CHECKOUT_CLUB_DISCOUNT", user_id=user.id, plan=body.plan,
                    code=user.promo_code, promotion_code=club_promo)
    if credited:
        logger.info(
            "CHECKOUT_UNLOCK_CREDITED", user_id=user.id, plan=body.plan,
            order_id=credited.id, coupon=settings.stripe_coupon_unlock_credit,
        )
    return {"url": session_obj.url}


# --------------------------------------------------------------------------
# Orders (one-time purchases). The customer needs somewhere to see that their
# Expert Review was received and where it stands; the admin needs a queue.
# --------------------------------------------------------------------------
def _order_out(o: Order) -> dict[str, Any]:
    return {
        "id": o.id,
        "plan": o.plan,
        "status": o.status,
        "status_label": ORDER_STATUS_LABEL.get(o.status, o.status),
        "amount_total": o.amount_total,
        "currency": o.currency,
        "created_at_ms": o.created_at_ms,
        "updated_at_ms": o.updated_at_ms,
        "analysis_client_id": o.analysis_client_id,
        # Only a DELIVERED report exists as far as the customer is concerned; a
        # draft is working material. This flag is what puts the "Read your
        # review" link in their account, so it must not go true early.
        "has_report": bool(o.report) and o.status == ORDER_DELIVERED,
        "delivered_at_ms": o.delivered_at_ms,
        # Delivered but never opened. The dashboard turns this into a card,
        # because an email can be missed and Pricing is a strange place to go
        # looking for something you already bought.
        "unread": (
            bool(o.report) and o.status == ORDER_DELIVERED and not o.read_at_ms
        ),
    }


# --------------------------------------------------------------------------
# Re-check: the Expert Review again, cheaper, on a NEW clip.
#
# For an athlete who had Coach Notes or a review, made the changes and filmed
# again. Two rules, both enforced here and not in the price: it is open for
# ``recheck_window_days`` after the last DELIVERY, and once per delivery. No
# schema: "used" is "a re-check was ordered after that delivery".
# --------------------------------------------------------------------------
RECHECK_SOURCE_PLANS = ("expert", "expert_credit", expert_review.PLAN_NOTES)
DAY_MS = 24 * 60 * 60 * 1000


async def recheck_offer(db: AsyncSession, user: User) -> dict[str, Any] | None:
    """The delivery a re-check hangs off, or None when there is nothing to offer.

    Newest delivered Notes / review inside the window that has not already been
    followed by a re-check. A re-check does not itself open another one.
    """
    if (user.expert_credits or 0) > 0:
        return None      # the plan's included review comes first -- see create_checkout
    now = _now_ms()
    since = now - settings.recheck_window_days * DAY_MS
    src = (
        await db.execute(
            select(Order).where(
                Order.user_id == user.id,
                Order.plan.in_(RECHECK_SOURCE_PLANS),
                Order.status == ORDER_DELIVERED,
                Order.delivered_at_ms.is_not(None),
                Order.delivered_at_ms >= since,
            ).order_by(Order.delivered_at_ms.desc()).limit(1)
        )
    ).scalar_one_or_none()
    if src is None:
        return None
    used = await db.scalar(
        select(func.count(Order.id)).where(
            Order.user_id == user.id,
            Order.plan == expert_review.PLAN_EXPERT_RECHECK,
            Order.status != ORDER_REFUNDED,
            Order.created_at_ms >= src.delivered_at_ms,
        )
    )
    if used:
        return None
    return {
        "order_id": src.id,
        "plan": src.plan,
        "analysis_client_id": src.analysis_client_id,
        "since_ms": src.created_at_ms,
        "until_ms": int(src.delivered_at_ms) + settings.recheck_window_days * DAY_MS,
    }


async def _require_recheck(
    db: AsyncSession, user: User, analysis_client_id: str | None,
) -> None:
    if (user.expert_credits or 0) > 0:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Your plan already includes an Expert Review. Use that one for your new clip.",
        )
    offer = await recheck_offer(db, user)
    if offer is None:
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "A re-check follows a delivered Coach Notes or Expert Review, "
            "within a limited time, once per delivery.",
        )
    clip = (analysis_client_id or "").strip()[:64]
    if not clip:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Choose the new clip you'd like reviewed.",
        )
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == user.id, Analysis.client_id == clip,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That analysis is not in your history.")
    # A re-check is a second look at a CHANGE. The clip the coach already saw,
    # or one filmed before the order that got the advice, shows no change.
    if clip == offer["analysis_client_id"] or (row.created_at_ms or 0) <= offer["since_ms"]:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "A re-check is for a clip filmed after your review or notes. "
            "Film again after making the changes, then book it on that clip.",
        )


@router.get("/recheck")
async def my_recheck(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Whether this account may book a re-check now, and until when.

    The price is not here: it lives in ``/billing/plans`` with every other.
    """
    offer = await recheck_offer(db, user)
    configured = bool(settings.plan_price_map.get(expert_review.PLAN_EXPERT_RECHECK))
    if offer is None or not configured:
        return {"available": False}
    return {
        "available": True,
        "until_ms": offer["until_ms"],
        "since_ms": offer["since_ms"],
        "source_plan": offer["plan"],
        "source_analysis": offer["analysis_client_id"],
    }


@router.get("/orders")
async def my_orders(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> list[dict[str, Any]]:
    """The caller's one-time purchases, newest first. No Stripe call needed."""
    rows = (
        await db.execute(
            select(Order)
            .where(Order.user_id == user.id)
            .order_by(Order.created_at_ms.desc())
            .limit(50)
        )
    ).scalars().all()
    return [_order_out(o) for o in rows]


@router.get("/orders/{order_id}/report")
async def my_report(
    order_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """The delivered Expert Review for one of the caller's own orders.

    404 (not 403) for somebody else's order, and 404 for a report that has not
    shipped yet -- a draft is the reviewer's working material, not something the
    customer is entitled to watch being written.
    """
    order = (
        await db.execute(
            select(Order).where(Order.id == order_id, Order.user_id == user.id)
        )
    ).scalar_one_or_none()
    if order is None or not order.report or order.status != ORDER_DELIVERED:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No review to show yet.")
    # Which analysis this is about, so the athlete's copy carries the same
    # header as the sample they were shown before buying. Missing (deleted
    # history) degrades to a report with no context line, not to an error.
    entry = await _analysis_entry(db, user.id, order.analysis_client_id) or {}
    sport = entry.get("sport") or _sport_of(order.report)
    return {
        "order": _order_out(order),
        # Without the coach's internal notes to the product.
        "report": expert_review.public_report(order.report),
        "sections": expert_review.sections_for(sport, order.plan, report=order.report),
        # Their own frame and kinogram, shown after the verdict.
        "figures": expert_review.review_figures(
            await _analysis_media(db, user.id, order.analysis_client_id), sport),
        # What the analyzer said about its own capture -- after the coach,
        # with the numbers, never the coach's job to judge.
        "capture": "" if expert_review.is_notes_plan(order.plan) else expert_review.capture_notes(entry),
        "context": {
            "sport": sport, "kind": entry.get("kind"),
            "score": entry.get("score"), "grade": entry.get("grade"),
            "delivered_at_ms": order.delivered_at_ms,
        },
    }


def _sport_of(report: Any) -> str | None:
    """Which sport's section list renders this report.

    Inferred from the report itself rather than stored twice: a report carrying
    fit rows is a cycling one. Keeps an older stored report renderable after the
    template grows.
    """
    return "bike" if (report or {}).get("fit") else "run"


# --------------------------------------------------------------------------
# Expert Review: the fulfilment queue and the report editor (admin tier).
# --------------------------------------------------------------------------
async def _analysis_entry(
    db: AsyncSession, user_id: int, client_id: str | None,
) -> dict[str, Any] | None:
    """The stored analysis an order is attached to (the frontend's own entry)."""
    if not client_id:
        return None
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == user_id, Analysis.client_id == client_id,
            )
        )
    ).scalar_one_or_none()
    return (row.data or None) if row is not None else None


async def _analysis_media(
    db: AsyncSession, user_id: int, client_id: str | None,
) -> dict[str, str | None]:
    """The pictures a reviewer needs, at full detail.

    The history entry is what the athlete was served -- for a free preview,
    a keyframe with its numbers held back -- and keyframes moved out of it
    into their own column anyway, so the queue drew an empty frame on the
    first real Coach Notes order (2026-10-12). The stored result keeps the
    annotated frame WITH its numbers and the kinogram: the reviewer is not the
    free reader.
    """
    if not client_id:
        return {"keyframe": None, "kinogram": None}
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == user_id, Analysis.client_id == client_id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        return {"keyframe": None, "kinogram": None}
    res = row.result or {}
    # A bought photo keeps one picture, under ``thumbnail_base64``
    # (main._hold_free_photo); the row's own keyframe is the free reader's,
    # numbers held back.
    photo = res.get("thumbnail_base64") if res.get("kind") == "photo" else None
    keyframe = (res.get("keyframe_base64") or photo or row.keyframe
                or (row.data or {}).get("keyframe"))
    kinogram = res.get("kinogram_base64")
    return {
        "keyframe": keyframe if isinstance(keyframe, str) else None,
        "kinogram": kinogram if isinstance(kinogram, str) else None,
    }


def _analysis_brief(a: Analysis) -> dict[str, Any]:
    """One line per analysis for the reviewer's picker -- never the keyframe."""
    return {
        "id": a.client_id, "at": a.created_at_ms,
        "sport": a.sport, "kind": a.kind, "score": a.score,
    }


# The one-time purchases a person has to write. A $4 unlock is a one-time
# purchase too, and the queue listed it -- opening it showed the full Expert
# Review form for a report that needs nobody (order #3, 2026-10-13).
REVIEW_ORDER_PLANS = (
    expert_review.PLAN_EXPERT, expert_review.PLAN_NOTES,
    expert_review.PLAN_EXPERT_RECHECK,
)
# Paid reports nobody writes, but Artur reads (2026-10-13): every $4 unlock
# sits in the queue as a "check" -- the clip, the numbers and the coach text
# the athlete paid for, so a wrong position or a coach that contradicts its own
# table is caught by a person. Nothing is ever sent from a check; it is marked
# done on the order row only (report = {"qa": {...}}, never shown: a check
# never leaves "paid", and the athlete's view only reads delivered reports).
CHECK_ORDER_PLANS = ("unlock", "unlock_credit")


def _qa(order: Order) -> dict[str, Any]:
    r = order.report if isinstance(order.report, dict) else {}
    return r.get("qa") if isinstance(r.get("qa"), dict) else {}


def _require_review_order(order: Order | None) -> Order:
    if order is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    if order.plan not in REVIEW_ORDER_PLANS:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            f"A {order.plan} order has nothing to write: it is fulfilled automatically.",
        )
    return order


@admin_router.get("/admin/orders")
async def admin_orders(
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> list[dict[str, Any]]:
    """Fulfilment queue: the purchases a person writes, with the buyer's email."""
    rows = (
        await db.execute(
            select(Order, User.email, Analysis.sport)
            .join(User, User.id == Order.user_id)
            # Outer: an order nobody linked to a clip yet is still owed work.
            .outerjoin(Analysis, and_(Analysis.user_id == Order.user_id,
                                      Analysis.client_id == Order.analysis_client_id))
            .where(Order.plan.in_(REVIEW_ORDER_PLANS + CHECK_ORDER_PLANS))
            .order_by(Order.created_at_ms.desc())
            .limit(200)
        )
    ).all()
    return [
        {
            **_order_out(o), "email": email, "admin_note": o.admin_note, "sport": sport,
            # The queue needs to distinguish "nothing written" from "drafted but
            # not sent"; `has_report` deliberately only speaks about delivery.
            "has_draft": (o.plan not in CHECK_ORDER_PLANS) and not expert_review.is_empty(o.report),
            "kind": "check" if o.plan in CHECK_ORDER_PLANS else "write",
            "checked": bool(_qa(o).get("checked_at")),
        }
        for o, email, sport in rows
    ]


@admin_router.get("/admin/orders/{order_id}")
async def admin_order_detail(
    order_id: int,
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Everything needed to write the review on one screen.

    The order, the athlete's analysis (including its annotated keyframe -- the
    original clip is long gone, uploads expire in hours), the rest of their
    history so the reviewer can see a trend or re-point the order, the draft,
    and the section list that defines the template.
    """
    row = (
        await db.execute(
            select(Order, User.email)
            .join(User, User.id == Order.user_id)
            .where(Order.id == order_id)
        )
    ).first()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    order, email = row
    if order.plan in CHECK_ORDER_PLANS:
        return await _check_detail(db, order, email)
    _require_review_order(order)

    entry = await _analysis_entry(db, order.user_id, order.analysis_client_id)
    history = (
        await db.execute(
            select(Analysis)
            .where(Analysis.user_id == order.user_id)
            .order_by(Analysis.created_at_ms.desc())
            .limit(50)
        )
    ).scalars().all()
    sport = (entry or {}).get("sport") or "run"
    # An untouched order opens on a seeded draft rather than a blank page.
    report = order.report if not expert_review.is_empty(order.report) else \
        expert_review.prefill(entry, order.plan)
    return {
        **_order_out(order),
        "email": email,
        "admin_note": order.admin_note,
        "analysis": entry,
        "media": await _analysis_media(db, order.user_id, order.analysis_client_id),
        "history": [_analysis_brief(a) for a in history],
        "report": report,
        "sport": sport,
        "sections": expert_review.sections_for(sport, order.plan, report=report, coach=True),
        "missing_required": expert_review.missing_required(report, sport, order.plan),
        # Whether the clip is still on disk. The player is only drawn when it
        # is -- a dead <video> element reads as a broken page, not as "this one
        # predates stored footage".
        "clip_available": await _clip_path(db, order) is not None,
    }


def _photo_score(res: dict[str, Any]) -> dict[str, Any] | None:
    score = res.get("score")
    return score if res.get("kind") == "photo" and isinstance(score, dict) else None


async def _check_detail(db: AsyncSession, order: Order, email: str) -> dict[str, Any]:
    """What a paid report showed the athlete, for a person to check."""
    row = None
    if order.analysis_client_id:
        row = (
            await db.execute(
                select(Analysis).where(
                    Analysis.user_id == order.user_id,
                    Analysis.client_id == order.analysis_client_id,
                )
            )
        ).scalar_one_or_none()
    res = (row.result if row is not None else None) or {}
    metrics = res.get("sport_specific_metrics") or {}
    keep = ("knee_at_bdc", "knee_at_tdc", "hip_at_tdc", "hip_angle_avg", "trunk_angle_avg",
            "shoulder_angle_avg", "elbow_angle_avg", "forearm_tilt_avg", "pelvic_ratio",
            "helmet_above_back", "cadence_spm", "trunk_lean_avg", "overstride_ratio",
            "vertical_oscillation_cm", "ground_contact_ms")
    return {
        **_order_out(order),
        "email": email,
        "admin_note": order.admin_note,
        "kind": "check",
        "qa": _qa(order),
        "analysis": (row.data if row is not None else None),
        "media": await _analysis_media(db, order.user_id, order.analysis_client_id),
        "clip_available": await _clip_path(db, order) is not None,
        "result": {
            "sport": res.get("sport_type") or (row.sport if row is not None else None),
            "kind": row.kind if row is not None else None,
            # A bought photo (services/photo_stash) keeps its score in ``score``.
            "score": res.get("technique_score") or (_photo_score(res) or {}).get("overall_score"),
            "grade": res.get("letter_grade") or (_photo_score(res) or {}).get("grade"),
            "position": res.get("cycling_position"), "camera_side": res.get("camera_side"),
            "metrics": {k: metrics.get(k) for k in keep if metrics.get(k) is not None},
            "helmet_check": metrics.get("helmet_check"),
            "bands": res.get("reference_bands") or {},
            "score_breakdown": res.get("score_breakdown") or {},
            "warnings": (metrics.get("quality_warnings") or []) + list(res.get("warnings") or []),
            "coach_report": (res.get("ai_recommendations") or {}).get("report"),
        },
    }


@admin_router.get("/admin/orders/{order_id}/clip")
async def admin_order_clip(
    order_id: int,
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> FileResponse:
    """The footage this review was bought for.

    The whole product being sold here is a human watching the clip, and until
    uploads outlived their six-hour job the reviewer had only an annotated
    still to go on -- the template said so out loud. This is that repair.

    Admin-only and not signed with the athlete's job token: the reviewer is not
    the owner of the job, so ``authorized_job`` would (correctly) answer 404.
    """
    order = await db.get(Order, order_id)
    if order is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    path = await _clip_path(db, order)
    if path is None:
        # Expired, deleted by its owner, or from before analyses recorded which
        # upload produced them. All three are "there is no clip", and the queue
        # already says which by showing no player at all.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No clip stored for this order.")
    return FileResponse(path, filename=path.name)


@admin_router.get("/admin/orders/{order_id}/brief")
async def admin_order_brief(
    order_id: int,
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> HTMLResponse:
    """The coach's Russian brief for a Coach Notes order, as one HTML file.

    Clip, frame, kinogram, numbers and an answer form in a page Bogdan opens
    from Telegram with no login. It was assembled by hand from a prod dump
    until 2026-10-28; the queue now hands it over in one click.

    A swim clip gets one for an Expert Review too: run and bike reviews are
    written in the claude.ai form, whose checklist has no swimming in it.
    """
    order = await db.get(Order, order_id)
    if order is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    if order.plan not in REVIEW_ORDER_PLANS:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The brief is for Coach Notes orders.")
    row = None
    if order.analysis_client_id:
        row = (
            await db.execute(
                select(Analysis).where(
                    Analysis.user_id == order.user_id,
                    Analysis.client_id == order.analysis_client_id,
                )
            )
        ).scalar_one_or_none()
    if row is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Pick the athlete's clip on the order first.")
    if order.plan != expert_review.PLAN_NOTES and not swim.is_swim(row.sport):
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "Run and bike Expert Reviews are written in the review form, not a brief.")
    path = await _clip_path(db, order)
    clip = await run_in_threadpool(coach_brief.clip_for_brief, path) if path is not None else None
    if swim.is_swim(row.sport):
        html = coach_brief.render_swim_brief_html(
            order_id=order.id, plan=order.plan, paid_ms=order.created_at_ms,
            entry=row.data or {}, clip=clip,
        )
    else:
        html = coach_brief.render_brief_html(
            order_id=order.id, paid_ms=order.created_at_ms, result=row.result, entry=row.data,
            media=await _analysis_media(db, order.user_id, order.analysis_client_id), clip=clip,
        )
    name = f"Разбор_для_тренера_заказ_{order.id}.html"
    return HTMLResponse(html, headers={
        "Content-Disposition": f"attachment; filename=brief-order-{order.id}.html; filename*=UTF-8''{quote(name)}",
        "Cache-Control": "no-store",
    })


async def _clip_path(db: AsyncSession, order: Order) -> Path | None:
    """The stored upload behind an order's analysis, if it is still there."""
    if not order.analysis_client_id:
        return None
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == order.user_id,
                Analysis.client_id == order.analysis_client_id,
            )
        )
    ).scalar_one_or_none()
    if row is None or not row.job_id:
        return None
    return jobs.job_file(row.job_id, "input")


class OrderPatch(BaseModel):
    status: str | None = None
    admin_note: str | None = None
    # The report draft, in the shape services/expert_review.py defines. Saved
    # as often as the editor likes; publishing is a separate, deliberate act.
    report: dict[str, Any] | None = None
    # Re-point the order at a different analysis (wrong clip picked at checkout,
    # or none picked at all).
    analysis_client_id: str | None = None
    # A paid unlock is checked, not written: tick or untick it.
    checked: bool | None = None


@admin_router.patch("/admin/orders/{order_id}")
async def admin_update_order(
    order_id: int,
    body: OrderPatch,
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Move an order through the fulfilment states / save a draft / leave a note."""
    order = await db.get(Order, order_id)
    if order is not None and order.plan in CHECK_ORDER_PLANS:
        if body.report is not None or body.status is not None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                "A check takes a note and a tick; nothing is sent from it.")
        if body.admin_note is not None:
            order.admin_note = body.admin_note.strip()[:2000] or None
        if body.checked is not None:
            qa = dict(_qa(order))
            qa["checked_at"] = _now_ms() if body.checked else None
            order.report = {"qa": qa}
        order.updated_at_ms = _now_ms()
        await db.commit()
        return {**_order_out(order), "admin_note": order.admin_note, "qa": _qa(order)}
    order = _require_review_order(order)
    if body.status is not None:
        if body.status not in ORDER_STATUSES:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                f"status must be one of {list(ORDER_STATUSES)}",
            )
        order.status = body.status
    if body.admin_note is not None:
        order.admin_note = body.admin_note.strip()[:2000] or None
    if body.analysis_client_id is not None:
        order.analysis_client_id = body.analysis_client_id.strip()[:64] or None
    entry = await _analysis_entry(db, order.user_id, order.analysis_client_id)
    sport = (entry or {}).get("sport") or _sport_of(order.report)
    if body.report is not None:
        # Normalised server-side: the editor is not the last word on what may be
        # stored on an order row.
        order.report = expert_review.normalize_report(body.report, sport, order.plan)
    order.updated_at_ms = _now_ms()
    await db.commit()
    return {
        **_order_out(order), "admin_note": order.admin_note,
        "report": order.report,
        "missing_required": expert_review.missing_required(order.report, sport, order.plan),
    }


@admin_router.post("/admin/orders/{order_id}/publish")
async def admin_publish_report(
    order_id: int,
    request: Request,
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Deliver the review: the customer can read it from this moment on.

    Refuses on an incomplete report. The customer is shown "Your review has been
    delivered" the instant this succeeds, so the completeness gate belongs here
    rather than in the editor's markup, where it would be advisory.
    """
    order = _require_review_order(await db.get(Order, order_id))
    entry = await _analysis_entry(db, order.user_id, order.analysis_client_id)
    sport = (entry or {}).get("sport") or "run"
    missing = expert_review.missing_required(order.report, sport, order.plan)
    if missing:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Not ready to send, still empty: " + ", ".join(missing),
        )
    now = _now_ms()
    first_delivery = order.delivered_at_ms is None
    order.status = ORDER_DELIVERED
    order.delivered_at_ms = order.delivered_at_ms or now
    order.updated_at_ms = now
    # Re-publishing an edited report makes it unread again: the athlete has not
    # seen THIS version, and silently changing what they already read is worse
    # than telling them twice.
    order.read_at_ms = None
    # Coach Notes are delivered INTO the report: onto the athlete's history
    # entry, where the note block already renders, prints and exports them.
    # Re-publishing overwrites the same field, so an edit reaches the report.
    if expert_review.is_notes_plan(order.plan):
        await _write_notes_to_entry(db, order)
    await db.commit()
    logger.info("REVIEW_DELIVERED", order_id=order.id, user_id=order.user_id, plan=order.plan)

    # Tell them. Only on first delivery -- a typo fix should not re-email
    # someone. Blocking network call, so it goes to the threadpool; a mail
    # failure is logged and never fails a delivery that is otherwise complete.
    emailed = False
    if first_delivery:
        buyer = await db.get(User, order.user_id)
        if buyer is not None:
            mail = (
                expert_review.notes_ready_email
                if expert_review.is_notes_plan(order.plan)
                else expert_review.ready_email
            )
            # A guest has no password to open the app with: the button sets one
            # and signs them straight in (services/guest.py).
            subject, text, html = mail(
                order.report,
                guest.set_password_link(buyer) if is_guest(buyer) else f"{_base_url(request)}/app",
                recheck=_recheck_line(order, buyer),
            )
            emailed = await run_in_threadpool(
                notify.send_email, buyer.email, subject, text, html,
            )
    return {**_order_out(order), "report": order.report, "emailed": emailed}


def _recheck_line(order: Order, buyer: User) -> str | None:
    """One sentence for the delivery email: the re-check exists, what it costs,
    how long it stays open. None when it is not on offer to this buyer -- no
    price configured, the order is itself a re-check, or their plan still holds
    an unused review (that one comes first)."""
    if order.plan not in RECHECK_SOURCE_PLANS:
        return None
    if not settings.plan_price_map.get(expert_review.PLAN_EXPERT_RECHECK):
        return None
    if (buyer.expert_credits or 0) > 0:
        return None
    price = pricing.money(pricing.CARD_BY_ID["recheck"].prices[0].amount)
    return (
        "Made the changes? Film again and book a re-check: the full Expert "
        f"Review on your new clip, {price}, open for {settings.recheck_window_days} days."
    )


async def _write_notes_to_entry(db: AsyncSession, order: Order) -> None:
    """Put delivered Coach Notes on the analysis they were bought for.

    The entry's ``coachNote`` / ``coachName`` are what the report's note block
    reads (the same fields a coach-user's own note would use). Reassigned,
    not mutated: JSON columns do not track in-place edits.
    """
    if not order.analysis_client_id:
        logger.warning("NOTES_NO_ENTRY", order_id=order.id)
        return
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == order.user_id,
                Analysis.client_id == order.analysis_client_id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        logger.warning("NOTES_ENTRY_GONE", order_id=order.id, analysis=order.analysis_client_id)
        return
    reviewer = str((order.report or {}).get("reviewer") or "").strip() or "Flapp coach"
    bio = str((order.report or {}).get("reviewer_bio") or "").strip()
    row.data = {
        **(row.data or {}),
        "coachNote": expert_review.notes_text(order.report),
        "coachName": reviewer,
        # Who the coach is, printed under the name on the note block.
        "coachBio": bio,
        "coachOrderId": order.id,
    }


@router.post("/orders/{order_id}/read", status_code=status.HTTP_204_NO_CONTENT)
async def mark_report_read(
    order_id: int,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> None:
    """The athlete opened their review. Clears the unread card; idempotent."""
    order = (
        await db.execute(
            select(Order).where(Order.id == order_id, Order.user_id == user.id)
        )
    ).scalar_one_or_none()
    if order is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not found")
    if order.status == ORDER_DELIVERED and not order.read_at_ms:
        order.read_at_ms = _now_ms()
        await db.commit()


@admin_router.get("/admin/lifecycle")
async def admin_lifecycle(
    _admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """What the lifecycle letters would do right now, without sending any:
    how the existing accounts fall on the map, what is queued, what is due."""
    return await lifecycle.plan(db)


@admin_router.post("/admin/email-test")
async def admin_email_test(
    _admin: User = Depends(require_admin),
) -> dict[str, Any]:
    """Send a test message to the admin's own address.

    Mail config fails in ways nothing else catches: a token that lacks sending
    permission, a From: on a domain that was never verified, DNS that has not
    propagated. Every one of them shows up as a review that quietly announces
    itself to nobody. This makes the whole chain provable in one request instead
    of by delivering a real review and hoping.
    """
    if not notify.email_enabled():
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Email is not configured: set EMAIL_PROVIDER, EMAIL_API_KEY and "
            "EMAIL_FROM, then restart.",
        )
    sent = await run_in_threadpool(
        notify.send_email, _admin.email,
        "Flapp email test",
        "If you are reading this, delivered Expert Reviews will reach your "
        "athletes.\n",
        "<p>If you are reading this, delivered Expert Reviews will reach your "
        "athletes.</p>",
    )
    if not sent:
        # The reason is in the log with the provider's own wording; repeating a
        # guess here would just be a second, worse explanation.
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "The provider rejected it. See the server log for their reason "
            "(EMAIL_FAILED).",
        )
    return {"sent": True, "to": _admin.email, "provider": settings.email_provider}


@router.get("/expert-review/sample")
def expert_review_sample() -> dict[str, Any]:
    """A complete, real-shaped example report.

    Rendered by the same code as a delivered one and shown on the pricing page,
    because the Expert Review button otherwise sells something invisible: nobody
    knows what an Expert Review buys until after they have spent it.
    """
    return {
        "context": expert_review.SAMPLE_CONTEXT,
        "report": expert_review.SAMPLE_REPORT,
        "sections": expert_review.sections_for(expert_review.SAMPLE_SPORT),
        "figures": expert_review.SAMPLE_FIGURES,
    }


@router.post("/portal")
async def customer_portal(
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, str]:
    if billed_by(user) not in ("", "stripe"):
        return {"url": store_billing.manage_url(user)}
    _require_stripe()
    if not user.stripe_customer_id:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "No billing account yet. Subscribe first.",
        )
    try:
        url = await _portal_url(str(user.stripe_customer_id), f"{_base_url(request)}/app")
    except stripe.StripeError as e:  # noqa: BLE001
        logger.warning("PORTAL_FAILED", err=str(e), user_id=user.id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not open billing portal.")
    return {"url": url}


def _label_payment(invoice_id: str, name: str | None) -> None:
    """Name a subscription's first payment in the Stripe dashboard.

    Stripe lists it as "Subscription creation" whatever the plan, so a $39
    payment could be the Season Pass or Coach monthly. Best effort: a label
    must never fail the sale, so every error is only logged."""
    if not name:
        return
    try:
        for ip in stripe.InvoicePayment.list(invoice=invoice_id, limit=3).data:
            pi = getattr(getattr(ip, "payment", None), "payment_intent", None)
            pi_id = pi if isinstance(pi, str) else getattr(pi, "id", None)
            if pi_id:
                stripe.PaymentIntent.modify(pi_id, description=f"Flapp {name}")
    except Exception as e:  # noqa: BLE001
        logger.warning("PAYMENT_LABEL_FAILED", invoice=invoice_id, err=str(e))


@router.post("/webhook")
async def webhook(
    request: Request, background: BackgroundTasks,
    db: AsyncSession = Depends(get_session),
) -> dict[str, bool]:
    if not settings.stripe_enabled or not settings.stripe_webhook_secret:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Billing is not configured.",
        )
    payload = await request.body()
    sig = request.headers.get("stripe-signature", "")
    try:
        # Verify the signature (raises on tampering); we ignore the returned
        # StripeObject and process the raw JSON as a plain dict instead -- the
        # StripeObject's attribute/.get() semantics differ from a dict and broke
        # the handlers, and this keeps prod on the exact shape the tests cover.
        stripe.Webhook.construct_event(
            payload, sig, settings.stripe_webhook_secret,
        )
    except (ValueError, stripe.SignatureVerificationError):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid signature")
    event = json.loads(payload)
    sale = await _apply_event(db, event)
    if sale:
        # After the response: Stripe wants its 2xx quickly, and a mail outage
        # must never turn into a webhook failure that Stripe then retries.
        background.add_task(notify.notify_sale, sale, f"{_base_url(request)}/app#reviews")
        if sale.get("mode") == "subscription" and sale.get("invoice"):
            background.add_task(_label_payment, sale["invoice"],
                                notify.PLAN_NAMES.get(sale.get("plan") or ""))
        if sale.get("plan") == "unlock" and sale.get("analysis_client_id"):
            background.add_task(_coach_after_unlock, sale["user_id"], sale["analysis_client_id"])
        if sale.get("gift_id"):
            background.add_task(gift_pass.send_buyer_letter, sale["gift_id"])
            if sale.get("gift_to"):
                background.add_task(gift_pass.send_due_now)
        if sale.get("guest") and sale.get("plan") in REVIEW_ORDER_PLANS:
            background.add_task(guest.send_welcome, sale["user_id"], sale["plan"], sale.get("sport"))
        # What the buyer hears from us after paying (services/lifecycle.py).
        background.add_task(lifecycle.on_sale, sale)
    return {"received": True}


# --------------------------------------------------------------------------
# Event handling (kept separate from the HTTP layer so it is unit-testable
# without a live Stripe / a real signature).
# --------------------------------------------------------------------------
async def _user_by_id(db: AsyncSession, uid: Any) -> User | None:
    try:
        return await db.get(User, int(uid))
    except (TypeError, ValueError):
        return None


async def _user_by_customer(db: AsyncSession, customer_id: Any) -> User | None:
    if not customer_id:
        return None
    return (
        await db.execute(
            select(User).where(User.stripe_customer_id == str(customer_id))
        )
    ).scalar_one_or_none()


def _set_tier(user: User, tier: str) -> None:
    """Set a user's tier unless they're admin (billing never touches admins).

    Also clears any hand-granted expiry date. Everything Stripe decides is
    permanent until Stripe decides otherwise, so a tier that arrives through
    here must not be left on somebody's ten-day clock — that clock would
    revoke a subscription the customer is paying for. It is cleared on the way
    DOWN as well, which is what makes a lapse end a grant too: a single place,
    rather than a rule to remember at six call sites.

    The one exception is a granted Coach plan over a smaller paid one (a Full
    subscriber on a coach pilot). Every monthly renewal lands here, and letting
    it end the pilot would drop a coach's roster on a billing date. The grant
    stays, and what Stripe said is what they return to when it ends.
    """
    if user.tier == TIER_ADMIN:
        return
    # A plan bought in the store app is paid for whatever Stripe says.
    tier = store_billing.best(tier, store_billing.live_tier(user))
    if user.tier == TIER_COACH and user.tier_until is not None and tier != TIER_COACH:
        user.tier_after_grant = None if tier == TIER_STARTER else tier
        return
    user.tier = tier
    clear_grant(user)


async def _apply_event(db: AsyncSession, event: Any) -> dict[str, Any] | None:
    """Apply one Stripe event. Returns the sale to announce, if it is a new one."""
    etype = event["type"]
    obj = event["data"]["object"]
    sale = None
    if etype == "checkout.session.completed":
        sale = await _on_checkout_completed(db, obj)
    elif etype in ("customer.subscription.created", "customer.subscription.updated"):
        await _on_subscription_change(db, await _current_subscription(obj))
    elif etype == "customer.subscription.deleted":
        await _on_subscription_deleted(db, obj)
    elif etype == "invoice.payment_succeeded":
        await _on_invoice_paid(db, obj)
    else:
        return None
    await db.commit()
    return sale


async def _record_order(db: AsyncSession, user: User, obj: Any) -> bool:
    """Insert (once) the one-time purchase this Checkout Session paid for.

    Idempotent on the session id: Stripe retries a webhook until it gets a 2xx,
    so the same ``checkout.session.completed`` can arrive several times.
    Returns whether this delivery was the first.
    """
    session_id = str(obj.get("id") or "")
    if not session_id:
        logger.warning("ORDER_NO_SESSION_ID", user_id=user.id)
        return False
    existing = (
        await db.execute(
            select(Order).where(Order.stripe_session_id == session_id)
        )
    ).scalar_one_or_none()
    if existing is not None:
        return False
    now = _now_ms()
    meta = obj.get("metadata") or {}
    analysis_id = str(meta.get("analysis_client_id") or "").strip()[:64] or None
    db.add(Order(
        user_id=user.id,
        stripe_session_id=session_id,
        plan=str(meta.get("plan") or "expert")[:32],
        amount_total=obj.get("amount_total"),
        currency=(obj.get("currency") or None),
        status=ORDER_PAID,
        created_at_ms=now,
        updated_at_ms=now,
        analysis_client_id=analysis_id,
    ))
    if not analysis_id:
        # Not fatal -- the reviewer can pick one in the queue -- but it means
        # somebody paid without telling us what to look at, which is worth
        # knowing about if it starts happening often.
        logger.warning("ORDER_WITHOUT_ANALYSIS", user_id=user.id, session=session_id)
    logger.info(
        "ORDER_RECORDED", user_id=user.id, session=session_id,
        amount=obj.get("amount_total"), currency=obj.get("currency"),
        analysis=analysis_id,
    )
    return True


async def _on_checkout_completed(db: AsyncSession, obj: Any) -> dict[str, Any] | None:
    """Apply a paid Checkout Session; return it as a sale if it is news.

    "News" is the first delivery: a one-time order is new when its row is, a
    subscription when the account was not already active on that tier. Stripe
    redelivers until it gets a 2xx, and the owner should hear about a sale once.
    """
    # A Season Pass bought as a gift has no account behind it: the buyer may
    # never sign up. Its own row and code (services/gift_pass).
    if gift_pass.is_gift_session(obj):
        return await gift_pass.record_paid(db, obj)
    user = await _user_by_id(db, obj.get("client_reference_id"))
    if user is None:
        user = await _user_by_customer(db, obj.get("customer"))
    if user is None:
        # NB: not ``event=`` -- structlog reserves that kwarg for the message
        # itself, so passing it raises TypeError and turns an unmatched webhook
        # into a 500 that Stripe then retries forever.
        logger.warning("WEBHOOK_NO_USER", stripe_event="checkout.session.completed")
        return None
    # Keep the customer id linked (in case it was created Stripe-side).
    if obj.get("customer") and not user.stripe_customer_id:
        user.stripe_customer_id = str(obj["customer"])

    # Money, recorded from the one place that actually knows a payment
    # happened. The browser's own `checkout_returned` only fires if it survived
    # the redirect -- an abandoned tab, a blocked script or a dead phone all
    # lose the sale from the funnel while the charge goes through anyway.
    meta_all = obj.get("metadata") or {}
    # Which sport the bought review is on. Read from the analysis, not the
    # metadata, so a review bought before this field existed reads the same.
    sport = None
    if meta_all.get("analysis_client_id"):
        sport = await db.scalar(
            select(Analysis.sport).where(
                Analysis.user_id == user.id,
                Analysis.client_id == str(meta_all["analysis_client_id"])[:64],
            )
        )
    analytics.capture_bg(
        analytics.person_id(user), "purchase_completed",
        {
            "plan": str(meta_all.get("plan") or "") or None,
            "sport": sport,
            "tier": meta_all.get("tier") or None,
            "kind": obj.get("mode"),          # subscription | payment
            "revenue": _amount_major(obj.get("amount_total")),
            "$revenue": _amount_major(obj.get("amount_total")),
            "currency": (obj.get("currency") or "").upper() or None,
        },
    )

    sale = {
        "user_id": user.id, "email": user.email, "mode": obj.get("mode"),
        "plan": str(meta_all.get("plan") or ""), "tier": meta_all.get("tier") or None,
        "amount_total": obj.get("amount_total"), "currency": obj.get("currency"),
        "analysis_client_id": str(meta_all.get("analysis_client_id") or "") or None,
        # The $4 report this subscription was credited with, if any: the sale
        # email says so, which is how the credit's take-up is read by hand.
        "unlock_credit_order": str(meta_all.get("unlock_credit_order") or "") or None,
        # A subscription's first invoice: its payment gets the plan's name.
        "invoice": str(obj.get("invoice") or "") or None,
        "sport": sport,
        "guest": is_guest(user),
        "paid_ms": _now_ms(),
    }
    if obj.get("mode") == "subscription":
        meta = obj.get("metadata") or {}
        tier = meta.get("tier") or None
        is_new = not (tier and user.tier == tier and user.subscription_status == "active")
        if tier:
            _set_tier(user, tier)
            user.subscription_status = "active"
            logger.info("SUB_ACTIVATED", user_id=user.id, tier=tier)
        # The Full tier includes an Expert Review. Granted from the *purchase*
        # rather than from the resulting tier, so that an admin account (whose
        # tier billing deliberately never touches) still gets what it paid for.
        #
        # NB: this fires on purchase and on a re-subscribe, but not on an
        # automatic renewal -- Stripe reports those as `invoice.payment_
        # succeeded`, which this webhook does not listen for yet. First renewal
        # is a year out; granting on it is tracked with the rest of the Full
        # build-out.
        #
        # Full YEARLY only: Full monthly carries no review (includes_review).
        # The order bump is the other way a subscription checkout buys one.
        plan = str(meta.get("plan") or "")
        if includes_review(plan) and grant_expert_credits(user, str(obj.get("id") or "")):
            sale["credit_granted"] = True
            logger.info(
                "CREDIT_GRANTED", user_id=user.id,
                credits=user.expert_credits, reason="full_subscription",
            )
        elif meta.get("review_bump") == "1" and grant_expert_credits(
            user, f"{obj.get('id') or ''}:bump",
        ):
            sale["credit_granted"] = True
            sale["review_bump"] = True
            logger.info(
                "CREDIT_GRANTED", user_id=user.id,
                credits=user.expert_credits, reason="order_bump",
            )
        return sale if is_new else None
    # A one-time purchase grants no tier, so nothing about the account would
    # otherwise change. Record the order -- it is the only trace the customer
    # (and the fulfilment queue) has that they paid.
    is_new = await _record_order(db, user, obj)
    meta = obj.get("metadata") or {}
    if str(meta.get("plan") or "") == "unlock":
        await _apply_unlock(db, user, meta.get("analysis_client_id"))
    return sale if is_new else None


async def _coach_after_unlock(user_id: int, client_id: str) -> None:
    """Write the coaching an unlocked report was run without, right away.

    A free analysis makes no LLM call; the coaching used to be written lazily,
    the first time the unlocked report was fetched from the server. When the
    page showed its own saved copy instead, it never was: the first $4 unlock
    after this shipped (2026-10-12) paid for a report with no coach in it.
    Done here, on the payment, it no longer depends on what the page fetches.
    """
    from app.api.me import _ensure_coaching
    from app.core.db import SessionLocal

    try:
        async with SessionLocal() as db:
            row = (
                await db.execute(
                    select(Analysis).where(
                        Analysis.user_id == user_id, Analysis.client_id == client_id,
                    )
                )
            ).scalar_one_or_none()
            if row is not None:
                await _ensure_coaching(db, row)
    except Exception as e:  # noqa: BLE001 -- the lazy path still covers it
        logger.warning("UNLOCK_COACHING_FAILED", analysis=client_id, err=str(e))


async def _apply_unlock(
    db: AsyncSession, user: User, analysis_client_id: Any,
) -> None:
    """Open one stored report for good.

    Written onto the analysis rather than derived from the order on every read:
    a report is opened once and read many times, and joining orders per row on
    every history load would make the cheapest screen in the app the most
    expensive query.

    Idempotent by nature -- Stripe redelivers, and setting an already-set
    timestamp again would only move it. It is left alone.
    """
    client_id = str(analysis_client_id or "").strip()[:64]
    if not client_id:
        logger.warning("UNLOCK_WITHOUT_ANALYSIS", user_id=user.id)
        return
    row = (
        await db.execute(
            select(Analysis).where(
                Analysis.user_id == user.id, Analysis.client_id == client_id,
            )
        )
    ).scalar_one_or_none()
    if row is None:
        # Deleted between paying and the webhook landing. The order stands as
        # the record that they paid; nothing here can be opened.
        logger.warning("UNLOCK_ANALYSIS_MISSING", user_id=user.id, analysis=client_id)
        return
    if row.unlocked_at_ms:
        return
    row.unlocked_at_ms = _now_ms()
    logger.info("UNLOCKED", user_id=user.id, analysis=client_id)


def _price_id_from_item(item: Any) -> str | None:
    """Pull the price id out of an invoice line or a subscription item.

    Stripe has moved this field. Newer API versions carry it as
    ``pricing.price_details.price`` -- a bare id string -- and treat the
    embedded ``price`` object as deprecated. The live webhook destination is
    pinned to ``2026-06-24.dahlia``, newer than the version these handlers
    were written against, so read whichever shape arrives instead of betting
    on one and finding out a year from now.

    Betting wrong is silent, which is why it is worth four lines: an unread
    price yields ``tier_for_price(None) is None``, and a Full renewal then
    returns early without granting the review that renewal just paid for.
    """
    if not isinstance(item, dict):
        return None
    pricing = item.get("pricing")
    if isinstance(pricing, dict):
        details = pricing.get("price_details")
        if isinstance(details, dict) and details.get("price"):
            return str(details["price"])
    legacy = item.get("price")
    if isinstance(legacy, dict) and legacy.get("id"):
        return str(legacy["id"])
    if isinstance(legacy, str) and legacy:
        return legacy
    return None


def _price_from_invoice(obj: Any) -> str | None:
    try:
        return _price_id_from_item(obj["lines"]["data"][0])
    except (KeyError, IndexError, TypeError):
        return None


async def _on_invoice_paid(db: AsyncSession, obj: Any) -> None:
    """A subscription renewed. The Full tier includes a review per paid term,
    so a renewal owes another one.

    Only ``subscription_cycle``. Stripe also sends this for the invoice that
    opens a subscription, which ``checkout.session.completed`` has already
    granted against -- acting on both would hand out two credits for one
    purchase. The invoice id is the grant reference, so a redelivery of this
    event is a no-op for the same reason a redelivered checkout is.

    Until this existed, a Full subscriber's second year arrived with the
    included review silently missing: the card still promised it, and nothing
    would have agreed with them.
    """
    if obj.get("billing_reason") != "subscription_cycle":
        return
    user = await _user_by_customer(db, obj.get("customer"))
    if user is None:
        return
    price_tier = tier_for_price(_price_from_invoice(obj))
    # Recorded for every renewal, not only the Full one below: a renewal is
    # revenue, and retention is the number a subscription product lives on.
    analytics.capture_bg(
        analytics.person_id(user), "subscription_renewed",
        {
            "tier": price_tier,
            "revenue": _amount_major(obj.get("amount_paid")),
            "$revenue": _amount_major(obj.get("amount_paid")),
            "currency": (obj.get("currency") or "").upper() or None,
        },
    )
    # Only the yearly Full and Coach prices owe a review on renewal: a monthly
    # renewal maps to the same tier, and would otherwise hand one out every
    # month.
    yearly_prices = {p for p in (settings.stripe_price_full_y, settings.stripe_price_coach_y) if p}
    if price_tier not in (TIER_FULL, TIER_COACH) or _price_from_invoice(obj) not in yearly_prices:
        return
    if grant_expert_credits(user, str(obj.get("id") or "")):
        logger.info(
            "CREDIT_GRANTED", user_id=user.id,
            credits=user.expert_credits, reason="renewal",
        )


def _price_from_subscription(obj: Any) -> str | None:
    try:
        return _price_id_from_item(obj["items"]["data"][0])
    except (KeyError, IndexError, TypeError):
        return None


async def _current_subscription(obj: Any) -> Any:
    """The subscription as Stripe holds it now, not as this event saw it.

    Stripe does not deliver events in order, and retries a failed delivery for
    days. The payload is a snapshot from when the event was created, so a stale
    ``updated`` (status active) that lands after the ``deleted`` gave a
    cancelled customer their plan back for free, and an old price landing
    after a portal upgrade put them back on the plan they had left. Reading the
    subscription again makes every event say "look now", which is the same
    answer whatever order they come in.

    A Stripe error raises: the webhook answers 500 and Stripe redelivers,
    which is better than acting on a snapshot we just said is unreliable. Off
    Stripe (tests, a laptop) or with no id the payload is used as it is.
    """
    sub_id = obj.get("id")
    if not sub_id or not settings.stripe_enabled:
        return obj
    stripe.api_key = settings.stripe_secret_key
    try:
        fresh = await run_in_threadpool(stripe.Subscription.retrieve, str(sub_id))
    except stripe.StripeError as e:
        logger.warning("SUB_REFRESH_FAILED", subscription=str(sub_id), err=str(e))
        raise
    # Plain dict, the shape every handler here is written and tested against
    # (see the webhook route for why not the StripeObject itself).
    return json.loads(str(fresh))


async def _on_subscription_change(db: AsyncSession, obj: Any) -> None:
    user = await _user_by_customer(db, obj.get("customer"))
    if user is None:
        return
    status_str = obj.get("status")
    user.subscription_status = status_str
    tier = tier_for_price(_price_from_subscription(obj))
    if status_str in ("active", "trialing") and tier:
        _set_tier(user, tier)
        logger.info("SUB_SYNCED", user_id=user.id, tier=tier, status=status_str)
    elif status_str in DEAD_SUB_STATUSES:
        # The subscription stopped billing without a ``deleted`` event. That
        # is what Stripe sends when the dashboard's failed-payment rule is
        # "mark unpaid" rather than "cancel", when the first invoice was never
        # paid, or when a cancellation arrives as an update. Until this
        # branch existed the status was recorded and the tier kept -- a
        # non-payer on the paid plan for as long as nobody noticed.
        # ``past_due`` is deliberately not here: Stripe is still retrying
        # the card, and the customer keeps access through the grace period.
        was = user.tier
        _set_tier(user, TIER_STARTER)
        await plan_lapse.record_lapse(db, user, was)
        logger.info("SUB_LAPSED", user_id=user.id, status=status_str)


async def _on_subscription_deleted(db: AsyncSession, obj: Any) -> None:
    user = await _user_by_customer(db, obj.get("customer"))
    if user is None:
        return
    user.subscription_status = "canceled"
    was = user.tier
    _set_tier(user, TIER_STARTER)
    await plan_lapse.record_lapse(db, user, was)
    logger.info("SUB_CANCELED", user_id=user.id)
    analytics.capture_bg(analytics.person_id(user), "subscription_canceled", {})
