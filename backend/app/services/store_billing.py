"""Plans bought inside the store app, through RevenueCat.

The second billing pipe beside Stripe. Apple requires digital plans sold in the
iOS app to go through its own purchases; RevenueCat validates them and tells us
over a webhook (api/store.py). Three rules hold it together:

* **Ask, don't believe the event.** Events arrive late, twice and out of order.
  Each one only means "look now": the account's plan is read back from
  RevenueCat, the same way billing re-reads a Stripe subscription.
* **Two pipes, one tier.** Stripe never takes away what a store subscription
  still pays for, and the other way round. ``billing._set_tier`` asks
  ``live_tier`` here; this module asks Stripe.
* **A lost webhook costs an hour, not a plan.** ``store_until`` is the end of
  the paid period. Once it passes, the sweeper reads RevenueCat again, so a
  cancelled plan ends and a renewed one goes on without any event at all.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.models.user import TIER_ADMIN, TIER_ENTHUSIAST, TIER_FULL, TIER_STARTER, User
from app.services import plan_lapse
from app.services.tier_grants import as_utc, clear_grant

logger = structlog.get_logger()

API = "https://api.revenuecat.com/v2"
TIMEOUT_S = 10

# What the app sells, best first. The key is the plan key the web checkout
# uses; the store product is "flapp_" + key, and the RevenueCat package in the
# offering is the key itself (mobile/bridge/store.js).
PRODUCT_PREFIX = "flapp_"
PLANS: dict[str, str] = {
    "full_monthly": TIER_FULL, "full_yearly": TIER_FULL,
    "enthusiast_monthly": TIER_ENTHUSIAST, "enthusiast_yearly": TIER_ENTHUSIAST,
}
# Only the yearly Full includes an Expert Review, as on the web.
REVIEW_PLAN = "full_yearly"

_RANK = {TIER_STARTER: 0, TIER_ENTHUSIAST: 1, TIER_FULL: 2, "coach": 3, TIER_ADMIN: 4}

# Where a customer changes or cancels what a store bills.
MANAGE_URLS = {
    "app_store": "https://apps.apple.com/account/subscriptions",
    "play_store": "https://play.google.com/store/account/subscriptions",
}

# A renewal lands a few minutes around the end of the period, and Apple retries
# a failed card for days while the plan stays open.
RENEWAL_SLACK = timedelta(hours=24)
GRACE_RECHECK = timedelta(hours=6)


class StoreError(RuntimeError):
    """RevenueCat could not be read. Nothing was changed."""


@dataclass(frozen=True)
class StorePlan:
    tier: str
    until: datetime
    store: str
    sandbox: bool


def _now() -> datetime:
    return datetime.now(timezone.utc)


def rank(tier: str | None) -> int:
    return _RANK.get(tier or "", 0)


def configured() -> bool:
    return bool(settings.revenuecat_secret_key and settings.revenuecat_webhook_auth)


def sells_to(user: Any) -> bool:
    """Whether the app offers plans to this account.

    ``STORE_IAP``: "off" (the default), "on", or a comma-separated list of
    emails while the purchase is being tried on real phones.
    """
    who = (settings.store_iap or "off").strip().lower()
    if not configured() or who == "off":
        return False
    return who == "on" or str(user.email or "").lower() in {e.strip() for e in who.split(",")}


def plan_of(product_id: str | None) -> str | None:
    """Our plan key for a store product id. Google appends ":<base plan>"."""
    key = str(product_id or "").split(":", 1)[0].removeprefix(PRODUCT_PREFIX)
    return key if key in PLANS else None


def live_tier(user: Any) -> str | None:
    """The tier a store subscription still pays for, else None."""
    tier, until = getattr(user, "store_tier", None), as_utc(getattr(user, "store_until", None))
    if not tier or until is None or _now() > until + RENEWAL_SLACK:
        return None
    return tier


def manage_url(user: Any) -> str:
    return MANAGE_URLS.get(user.store_name or "", MANAGE_URLS["app_store"])


def best(*tiers: str | None) -> str:
    """The highest of the tiers given; the free plan when there are none."""
    return max((t for t in tiers if t), key=rank, default=TIER_STARTER)


def customer_id(user: User) -> str:
    """The id this account has at RevenueCat, made on first use.

    Random, not the account number: the app's RevenueCat key is public, and
    anyone who can guess another customer's id can read their purchases.
    """
    if not user.store_customer_id:
        user.store_customer_id = f"flapp-{uuid.uuid4().hex}"
    return user.store_customer_id


# --------------------------------------------------------------------------
# Reading RevenueCat
# --------------------------------------------------------------------------
def _fetch_subscriptions(customer: str) -> list[dict[str, Any]]:
    """Every subscription RevenueCat holds for a customer. Blocking."""
    out: list[dict[str, Any]] = []
    url: str | None = (
        f"{API}/projects/{settings.revenuecat_project}/customers/"
        f"{urllib.parse.quote(customer, safe='')}/subscriptions?limit=100"
    )
    while url:
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {settings.revenuecat_secret_key}",
            "Accept": "application/json",
            "User-Agent": "Flapp/1.0 (+https://getflapp.com)",
        })
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
                page = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:    # signed in, never bought: RevenueCat has no such customer
                return out
            raise StoreError(f"revenuecat returned {e.code}") from e
        except (OSError, ValueError) as e:
            raise StoreError(f"revenuecat unreachable: {e}") from e
        out += page.get("items") or []
        nxt = page.get("next_page")
        url = urllib.parse.urljoin(API, nxt) if nxt else None
    return out


def _tier_of(sub: dict[str, Any]) -> str | None:
    ents = sub.get("entitlements") or {}
    items = ents.get("items") if isinstance(ents, dict) else ents
    keys = {str((e or {}).get("lookup_key") or "") for e in items or []}
    return TIER_FULL if TIER_FULL in keys else TIER_ENTHUSIAST if TIER_ENTHUSIAST in keys else None


def current_plan(subs: list[dict[str, Any]], now: datetime | None = None) -> StorePlan | None:
    """The best plan these subscriptions give right now, or None.

    ``gives_access`` is RevenueCat's own answer and covers the card-retry
    period, cancelled-but-paid-for and refunds. Sandbox counts: App Review
    buys in the sandbox on the live server, and only test accounts can.
    """
    now = now or _now()
    found: list[StorePlan] = []
    for sub in subs:
        tier, store = _tier_of(sub), str(sub.get("store") or "").lower()
        if not sub.get("gives_access") or tier is None:
            continue
        if store == "test_store" and not settings.store_allow_test:
            continue
        ends = sub.get("ends_at") or sub.get("current_period_ends_at")
        until = datetime.fromtimestamp(ends / 1000, timezone.utc) if ends else now
        # Open past its period (the card is being retried): look again soon.
        until = max(until, now + GRACE_RECHECK) if until <= now else until
        found.append(StorePlan(tier, until, store,
                               str(sub.get("environment") or "").lower() != "production"))
    return max(found, key=lambda p: (rank(p.tier), p.until), default=None)


# --------------------------------------------------------------------------
# Applying it
# --------------------------------------------------------------------------
def _place(user: User, tier: str) -> None:
    """Put the account on ``tier``, under a running grant that is as good.

    A bought plan never shortens a gift: the gift runs out on its own date and
    the account lands on what it pays for."""
    if user.tier == TIER_ADMIN:
        return
    if user.tier_until is not None and rank(user.tier) >= rank(tier):
        user.tier_after_grant = None if tier == TIER_STARTER else tier
        return
    user.tier = tier
    clear_grant(user)


async def sync(db: AsyncSession, user: User) -> StorePlan | None:
    """Read the account's store subscription and apply it. The caller commits.

    Raises StoreError when RevenueCat cannot be read; the account is untouched.
    """
    if not user.store_customer_id:
        return None
    plan = current_plan(await run_in_threadpool(_fetch_subscriptions, user.store_customer_id))
    had = user.store_tier
    if plan is None and not had:
        return None              # nothing bought here: a web plan or a gift stays as it is
    was = user.tier
    if plan is not None:
        user.store_tier, user.store_until, user.store_name = plan.tier, plan.until, plan.store
    else:
        user.store_tier = user.store_until = user.store_name = None
    from app.api.billing import stripe_tier

    tier = best(plan.tier if plan else None, await stripe_tier(user))
    _place(user, tier)
    if plan is None:
        await plan_lapse.record_lapse(db, user, was)
    if (plan.tier if plan else None) != had:
        logger.info("STORE_PLAN_CHANGED", user_id=user.id, was=had,
                    now=plan.tier if plan else None, tier=user.tier,
                    sandbox=plan.sandbox if plan else None)
    return plan


async def reconcile_due(db: AsyncSession, now: datetime | None = None, limit: int = 50) -> int:
    """Read again every store plan whose paid period is over. Returns how many
    were read. This, not the webhook, is what guarantees a plan ends."""
    if not settings.revenuecat_secret_key:
        return 0
    rows = (await db.execute(
        select(User).where(User.store_tier.is_not(None), User.store_until <= (now or _now()))
        .order_by(User.store_until).limit(limit)
    )).scalars().all()
    done = 0
    for user in rows:
        try:
            await sync(db, user)
            await db.commit()
            done += 1
        except StoreError as e:
            logger.warning("STORE_RECONCILE_FAILED", user_id=user.id, err=str(e))
            return done          # their outage: the next sweep tries again
    return done
