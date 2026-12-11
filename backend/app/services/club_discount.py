"""A club member's discount, put on the checkout without retyping it.

Club letters of 2026-12-08 promise members two things under one code: free
full reports (services/promo, PROMO_CODES) and 20% off the first year of any
plan. The 20% is a Stripe promotion code with the same name as the club code,
on the "Partners: 20% off first year" coupon. Checkout used to show only the
empty promotion-code box, so a member who came in by the club link and forgot
the code paid full price. Now the account's redeemed code is looked up in
Stripe at checkout and, when a live promotion code of that name exists, it
goes on the session.

The name is the link: no mapping to keep. A promo code with no Stripe twin
(a WhatsApp-group code, say) finds nothing and checkout is as before.
"""
from __future__ import annotations

import json
import time
from typing import Any

import stripe
import structlog

logger = structlog.get_logger()


def _usable(pc: Any, now: int) -> bool:
    expires = pc.get("expires_at")
    if expires and int(expires) <= now:
        return False
    cap = pc.get("max_redemptions")
    if cap and int(pc.get("times_redeemed") or 0) >= int(cap):
        return False
    return True


def promotion_code_id(code: str | None, *, now: int | None = None) -> str | None:
    """The id of the live Stripe promotion code named ``code``, or None.

    Never raises: a Stripe hiccup costs the member the automatic discount
    (the promotion-code box is still there), never the checkout."""
    code = (code or "").strip()
    if not code:
        return None
    now = int(time.time()) if now is None else now
    try:
        found = _plain(stripe.PromotionCode.list(code=code, active=True, limit=3))
        for pc in found.get("data") or []:
            if _usable(pc, now):
                return str(pc.get("id"))
    except Exception as e:  # noqa: BLE001
        logger.warning("CLUB_DISCOUNT_LOOKUP_FAILED", code=code, err=str(e))
    return None


def _plain(obj: Any) -> dict[str, Any]:
    """Stripe's answer as a plain dict. stripe-python 15 (prod) dropped
    ``.get`` from its objects: ``found.get("data")`` raised AttributeError,
    which escaped as a 500 and stopped every checkout of an account holding a
    promo code (John Bye, Coach yearly, 2026-12-10). Same conversion as the
    webhook and the subscription refresh in api/billing."""
    return obj if isinstance(obj, dict) else json.loads(str(obj))


__all__ = ["promotion_code_id"]
