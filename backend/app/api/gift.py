"""The Season Pass gift (services/gift_pass.py): buy without an account,
apply the code with one.

    GET  /gift/offer          what is on sale, for the /gift page
    POST /gift/checkout       open Stripe for one pass (no sign-in)
    GET  /gift/code/{code}    is this code good, before the visitor signs up
    POST /gift/redeem         apply it to the signed-in account
"""
from __future__ import annotations

from typing import Any

import stripe
import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_session
from app.core.security import get_current_user
from app.models.gift import GIFT_PAID
from app.models.user import User
from app.services import gift_pass

logger = structlog.get_logger()
router = APIRouter(prefix="/gift", tags=["gift"])


class GiftCheckoutIn(BaseModel):
    buyer_email: str = Field(max_length=320)
    # Empty: the pass is for the buyer (or they hand the code over themselves).
    recipient_email: str | None = Field(default=None, max_length=320)
    recipient_name: str | None = Field(default=None, max_length=200)
    from_name: str | None = Field(default=None, max_length=200)
    message: str | None = Field(default=None, max_length=2000)
    # When the recipient's letter goes, in Unix ms; the browser works out
    # Christmas morning in the buyer's own time zone. Empty: now.
    send_at_ms: int | None = None
    accept_terms: bool = False
    ph: str | None = Field(default=None, max_length=200)
    # The ad that brought them (utm_* of the page they bought on): purchases
    # per ad are read from the purchase itself, not from a joined session.
    utm_source: str | None = Field(default=None, max_length=100)
    utm_campaign: str | None = Field(default=None, max_length=100)
    utm_content: str | None = Field(default=None, max_length=100)


class RedeemIn(BaseModel):
    code: str = Field(max_length=40)


@router.get("/offer")
async def gift_offer() -> dict[str, Any]:
    return gift_pass.describe()


@router.post("/checkout")
async def gift_checkout(body: GiftCheckoutIn, request: Request) -> dict[str, Any]:
    from app.api.billing import _base_url, _require_stripe

    if not gift_pass.on_sale():
        raise HTTPException(status.HTTP_410_GONE, "The Season Pass is not on sale right now.")
    if not body.accept_terms:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "Please agree to the Terms and the Privacy Policy.")
    buyer = gift_pass.clean_email(body.buyer_email)
    recipient = gift_pass.clean_email(body.recipient_email, required=False)
    message = gift_pass.check_message(body.message)
    _require_stripe()
    params = gift_pass.checkout_params(
        base=_base_url(request), buyer_email=buyer, recipient_email=recipient,
        recipient_name=gift_pass.clean_text(body.recipient_name, gift_pass.NAME_MAX),
        from_name=gift_pass.clean_text(body.from_name, gift_pass.NAME_MAX),
        message=message, send_at_ms=body.send_at_ms, distinct_id=body.ph,
        utm={"utm_source": body.utm_source, "utm_campaign": body.utm_campaign,
             "utm_content": body.utm_content},
    )
    try:
        session = await run_in_threadpool(lambda: stripe.checkout.Session.create(**params))
    except stripe.StripeError as e:  # noqa: BLE001
        logger.warning("GIFT_CHECKOUT_FAILED", err=str(e))
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, "Could not start checkout.")
    logger.info("GIFT_CHECKOUT_STARTED", to_someone=bool(recipient))
    return {"url": session.url}


@router.get("/code/{code}")
async def gift_code(code: str, db: AsyncSession = Depends(get_session)) -> dict[str, Any]:
    """What a visitor who arrived with a code is told before signing up. Says
    nothing about who bought it or for whom."""
    gift = await gift_pass.lookup(db, code)
    if gift is None or gift.status != GIFT_PAID:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            "That gift code isn't valid or has already been used.")
    return {"code": gift.code, "months": gift_pass.MONTHS, "from_name": gift.from_name}


@router.post("/redeem")
async def gift_redeem(
    body: RedeemIn,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_session),
) -> dict[str, Any]:
    return await gift_pass.redeem(db, user, body.code)
