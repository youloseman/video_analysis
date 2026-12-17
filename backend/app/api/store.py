"""Plans bought in the store app: what the app needs, and RevenueCat's webhook."""

from __future__ import annotations

import hmac
import json
from datetime import datetime, timezone
from typing import Any

import structlog
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.auth import get_current_user
from app.api.billing import billed_by, grant_expert_credits
from app.core.config import settings
from app.core.db import get_session
from app.models.store import StoreEvent
from app.models.user import User
from app.services import analytics, lifecycle, notify, store_billing

logger = structlog.get_logger()

router = APIRouter(prefix="/billing", tags=["billing"])


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


@router.get("/store")
async def store_state(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Whether this account is offered plans in the app, and who it is to
    RevenueCat. Prices come from the store itself, in the buyer's currency."""
    if not store_billing.sells_to(user):
        return {"enabled": False, "billed_by": billed_by(user)}
    new = not user.store_customer_id
    cid = store_billing.customer_id(user)
    if new:
        await db.commit()
    return {"enabled": True, "customer_id": cid, "billed_by": billed_by(user),
            "plans": list(store_billing.PLANS)}


@router.post("/store/sync")
async def store_sync(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    """Called by the app right after a purchase or a restore, so the plan opens
    at once instead of when the webhook lands."""
    try:
        await store_billing.sync(db, user)
    except store_billing.StoreError as e:
        logger.warning("STORE_SYNC_FAILED", user_id=user.id, err=str(e))
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Your purchase went through, but we couldn't confirm it yet. "
            "It will open by itself in a few minutes.",
        )
    await db.commit()
    return {"tier": user.tier, "billed_by": billed_by(user)}


@router.post("/revenuecat")
async def revenuecat_webhook(
    request: Request, background: BackgroundTasks, db: AsyncSession = Depends(get_session),
) -> dict[str, bool]:
    if not store_billing.configured():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Store billing is not configured.")
    given = request.headers.get("authorization", "")
    if not hmac.compare_digest(given.encode(), str(settings.revenuecat_webhook_auth).encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid authorization")
    try:
        event = json.loads(await request.body())["event"]
        event_id, etype = str(event["id"]), str(event["type"])
    except (ValueError, KeyError, TypeError):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Not a RevenueCat event")
    try:
        sale = await apply_event(db, event_id, etype, event)
    except store_billing.StoreError as e:
        # Not a 2xx, so RevenueCat delivers it again.
        logger.warning("STORE_WEBHOOK_RETRY", store_event=etype, err=str(e))
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Try again later")
    if sale:
        background.add_task(notify.notify_sale, sale, f"{notify.base_url()}/app#reviews")
        background.add_task(lifecycle.on_sale, sale)
    return {"received": True}


def _customers(event: dict[str, Any]) -> list[str]:
    """Every customer an event is about. A transfer names two: the account the
    purchase left and the one it went to."""
    ids = [event.get("app_user_id"), event.get("original_app_user_id")]
    for key in ("aliases", "transferred_from", "transferred_to"):
        ids += event.get(key) or []
    return list(dict.fromkeys(str(i) for i in ids if i))


async def apply_event(
    db: AsyncSession, event_id: str, etype: str, event: dict[str, Any],
) -> dict[str, Any] | None:
    """Apply one event. Returns the sale to announce, if it is a new one."""
    if etype == "TEST" or await db.get(StoreEvent, event_id[:64]) is not None:
        return None
    users = (await db.execute(
        select(User).where(User.store_customer_id.in_(_customers(event)))
    )).scalars().all()
    if not users:
        logger.warning("STORE_WEBHOOK_NO_USER", store_event=etype)
    for user in users:
        await store_billing.sync(db, user)
    owner = next((u for u in users if u.store_customer_id == event.get("app_user_id")),
                 users[0] if users else None)
    live = str(event.get("environment") or "").upper() == "PRODUCTION"
    db.add(StoreEvent(
        id=event_id[:64], user_id=owner.id if owner else None, type=etype[:40],
        product_id=str(event.get("product_id") or "")[:120] or None,
        environment="production" if live else "sandbox", received_at_ms=_now_ms(),
    ))
    # Money is real only in production: a sandbox purchase opens the plan (App
    # Review buys that way) and is neither announced nor counted.
    sale = _money(owner, etype, event) if owner is not None and live else None
    try:
        await db.commit()
    except IntegrityError:       # the same event, delivered twice at once
        await db.rollback()
        return None
    return sale


def _money(user: User, etype: str, event: dict[str, Any]) -> dict[str, Any] | None:
    """What a paid event means for the books: the review it includes, the
    analytics, and -- for a first purchase -- the sale to announce."""
    plan = store_billing.plan_of(event.get("product_id"))
    tier = store_billing.PLANS.get(plan or "")
    price = event.get("price")
    revenue = round(float(price), 2) if isinstance(price, (int, float)) else None
    if etype == "EXPIRATION":
        analytics.capture_bg(analytics.person_id(user), "subscription_canceled",
                             {"store": event.get("store")})
        return None
    if etype not in ("INITIAL_PURCHASE", "RENEWAL"):
        return None
    granted = plan == store_billing.REVIEW_PLAN and grant_expert_credits(
        user, f"rc:{event.get('transaction_id') or event.get('id')}",
    )
    first = etype == "INITIAL_PURCHASE"
    analytics.capture_bg(
        analytics.person_id(user), "purchase_completed" if first else "subscription_renewed",
        {"plan": plan, "tier": tier, "kind": "subscription", "store": event.get("store"),
         # USD before the store's commission, like the Stripe events.
         "revenue": revenue, "$revenue": revenue, "currency": "USD"},
    )
    logger.info("STORE_PAID", user_id=user.id, plan=plan, first=first)
    if not first:
        return None
    sale: dict[str, Any] = {
        "user_id": user.id, "email": user.email, "mode": "subscription", "plan": plan or "",
        "tier": tier, "amount_total": None if revenue is None else round(revenue * 100),
        "currency": "usd", "paid_ms": _now_ms(), "store": str(event.get("store") or ""),
    }
    if granted:
        sale["credit_granted"] = True
    return sale
