"""The season pass: Full until the race season ends, paid once, then Full
monthly by itself.

John Bye, 2026-12 (Denver TT series, March-April): his team and his club
(RMTC) get Flapp for the season. Artur, 2026-12-08: one payment now for Full
through the end of April, and from May the plan carries on as Full monthly
unless they cancel.

In Stripe this is one Checkout: the Full monthly price with a trial that ends
on ``season_until``, plus a one-time "season pass" price on the first invoice.
The trial is the paid season, not a free one: the one-time line is charged at
checkout, and the first monthly charge lands the day after the season ends.
Nothing here runs on a timer: Stripe ends the trial and bills, and the tier
stays Full throughout because the subscription's price is Full monthly.

Who sees it: an account whose redeemed promo code (services/promo) is in
SEASON_CODES, with no live subscription, until ``season_sale_until``. A pass
bought in March would be a month of Full for the price of four, so the sale
closes well before the season does.
"""
from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Any

from app.core.config import settings
from app.models.user import TIER_ADMIN, TIER_COACH

PLAN = "full_season"
# What the one-time Stripe price (STRIPE_PRICE_SEASON) charges, in cents.
# Shown on the offer before Stripe is opened; the two must match.
PRICE_CENTS = 3900
# Full monthly afterwards (pricing.py full_monthly).
THEN_CENTS = 1300


def _day(raw: str) -> date | None:
    try:
        return date.fromisoformat((raw or "").strip())
    except ValueError:
        return None


def codes() -> set[str]:
    return {c.strip().upper() for c in (settings.season_codes or "").split(",") if c.strip()}


def season_end() -> date | None:
    return _day(settings.season_until)


def trial_end(day: date) -> int:
    """The Unix time the paid season ends: the last second of ``day``, UTC."""
    return int(datetime.combine(day, time(23, 59, 59), tzinfo=timezone.utc).timestamp())


def on_sale(code: str | None, today: date | None = None) -> bool:
    """Whether ``code`` opens the pass today, whoever holds it."""
    today = today or datetime.now(timezone.utc).date()
    sale_until, end = _day(settings.season_sale_until), season_end()
    return bool(
        settings.stripe_price_season and settings.stripe_price_full_m
        and code and code.strip().upper() in codes()
        and sale_until and end and today <= sale_until < end
    )


def describe(code: str) -> dict[str, Any]:
    end = season_end()
    return {
        "code": code.strip().upper(), "plan": PLAN,
        "price": PRICE_CENTS, "then": THEN_CENTS,
        "until": end.isoformat() if end else None,
        "sale_until": settings.season_sale_until,
    }


def offer(user: Any, live_subscription: bool, today: date | None = None) -> dict[str, Any] | None:
    """The pass this account may buy, or None.

    Not for anyone already paying (a second subscription would bill twice;
    checkout sends them to the portal), nor a coach or the admin. Full given
    for a while (tier_grants) is not paid for: the pass is offered, and the
    purchase ends the grant (Stripe always wins)."""
    if live_subscription or getattr(user, "tier", None) in (TIER_COACH, TIER_ADMIN):
        return None
    code = getattr(user, "promo_code", None)
    if not on_sale(code, today):
        return None
    return describe(code)


__all__ = ["PLAN", "codes", "describe", "offer", "on_sale", "season_end", "trial_end"]
