"""Plans bought in the store app (services/store_billing, api/store).

The second billing pipe: RevenueCat's webhook and the app's own "sync now"
both end in one read of the customer's subscriptions, so most of this is about
what that read does to an account that may also pay by card, hold a gift, or
be somebody else's by tomorrow (a restore on another account).
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select

from app.api import billing, store
from app.api.auth import _user_out, get_current_user
from app.core.config import settings
from app.core.db import get_session
from app.models.store import StoreEvent
from app.models.user import TIER_ADMIN, TIER_COACH, TIER_ENTHUSIAST, TIER_FULL, TIER_STARTER, PlanLapse
from app.services import store_billing as sb
from app.services.tier_grants import apply_grant, as_utc, expire_tier_grants

NOW = datetime.now(timezone.utc)
AUTH = "Bearer hook"


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def sub(tier="full", *, access=True, days=30, store_name="app_store", env="production"):
    end = ms(NOW + timedelta(days=days))
    return {"object": "subscription", "gives_access": access, "store": store_name,
            "environment": env, "current_period_ends_at": end, "ends_at": None,
            "entitlements": {"items": [{"lookup_key": tier}]}}


def event(etype="INITIAL_PURCHASE", eid="e1", cid="c1", product="flapp_full_monthly",
          env="PRODUCTION", **kw):
    return {"id": eid, "type": etype, "app_user_id": cid, "original_app_user_id": cid,
            "aliases": [cid], "product_id": product, "environment": env, "store": "APP_STORE",
            "price": 13.0, "transaction_id": f"t-{eid}", **kw}


@pytest.fixture
def rc(monkeypatch):
    """RevenueCat: customer id -> the subscriptions it would answer with."""
    held: dict[str, list] = {}
    cfg = dataclasses.replace(settings, revenuecat_secret_key="sk", revenuecat_webhook_auth=AUTH,
                              store_iap="on")
    monkeypatch.setattr(sb, "settings", cfg)
    monkeypatch.setattr(store, "settings", cfg)
    monkeypatch.setattr(sb, "_fetch_subscriptions", lambda cid: held.get(cid, []))
    monkeypatch.setattr(store.analytics, "capture_bg", lambda *a, **k: None)
    return held


async def apply(db, ev):
    return await store.apply_event(db, ev["id"], ev["type"], ev)


# -- buying ------------------------------------------------------------------
async def test_a_purchase_opens_the_plan_and_is_announced_once(db, make_user, rc):
    u = await make_user(store_customer_id="c1")
    rc["c1"] = [sub("full")]
    sale = await apply(db, event())
    assert u.tier == TIER_FULL and u.store_name == "app_store"
    assert sale["plan"] == "full_monthly" and sale["amount_total"] == 1300
    assert await apply(db, event()) is None, "a redelivery must not announce the sale again"
    assert await db.scalar(select(func.count()).select_from(StoreEvent)) == 1


async def test_a_sandbox_purchase_opens_the_plan_but_is_not_money(db, make_user, rc):
    """App Review buys in the sandbox on the live server: without the plan
    opening, the review fails; with a sale email, Artur hears of money that
    does not exist."""
    u = await make_user(store_customer_id="c1")
    rc["c1"] = [sub("full", env="sandbox")]
    assert await apply(db, event(product="flapp_full_yearly", env="SANDBOX")) is None
    assert u.tier == TIER_FULL and (u.expert_credits or 0) == 0


async def test_the_test_store_opens_nothing_in_production(db, make_user, rc):
    u = await make_user(store_customer_id="c1")
    rc["c1"] = [sub("full", store_name="test_store", env="sandbox")]
    await apply(db, event(env="SANDBOX"))
    assert u.tier == TIER_STARTER


async def test_only_yearly_full_includes_a_review_once_per_payment(db, make_user, rc):
    u = await make_user(store_customer_id="c1")
    rc["c1"] = [sub("full", days=365)]
    sale = await apply(db, event(eid="m", product="flapp_full_monthly"))
    assert "credit_granted" not in sale and (u.expert_credits or 0) == 0
    sale = await apply(db, event(eid="y", product="flapp_full_yearly"))
    assert sale["credit_granted"] and u.expert_credits == 1
    assert await apply(db, event("RENEWAL", eid="y2", product="flapp_full_yearly")) is None
    assert u.expert_credits == 2


# -- ending ------------------------------------------------------------------
async def test_cancelling_keeps_the_plan_until_the_period_ends(db, make_user, rc):
    u = await make_user(store_customer_id="c1")
    rc["c1"] = [sub("enthusiast")]
    await apply(db, event())
    await apply(db, event("CANCELLATION", eid="e2"))      # still gives access
    assert u.tier == TIER_ENTHUSIAST
    rc["c1"] = [sub("enthusiast", access=False, days=-1)]
    await apply(db, event("EXPIRATION", eid="e3"))
    assert u.tier == TIER_STARTER and u.store_tier is None
    assert (await db.get(PlanLapse, u.id)).from_tier == TIER_ENTHUSIAST


async def test_a_late_event_does_not_bring_a_cancelled_plan_back(db, make_user, rc):
    u = await make_user(store_customer_id="c1")
    rc["c1"] = [sub(access=False, days=-1)]
    await apply(db, event("RENEWAL", eid="late"))
    assert u.tier == TIER_STARTER


async def test_a_plan_ends_without_any_webhook(db, make_user, rc):
    u = await make_user(TIER_FULL, store_customer_id="c1", store_tier=TIER_FULL,
                        store_name="app_store", store_until=NOW - timedelta(minutes=5))
    rc["c1"] = [sub(access=False, days=-1)]
    assert await sb.reconcile_due(db) == 1
    assert u.tier == TIER_STARTER
    assert await sb.reconcile_due(db) == 0


async def test_a_card_being_retried_keeps_access_and_is_looked_at_again(db, make_user, rc):
    u = await make_user(TIER_FULL, store_customer_id="c1", store_tier=TIER_FULL,
                        store_name="app_store", store_until=NOW - timedelta(minutes=5))
    rc["c1"] = [sub("full", days=-1)]                      # past its period, still open
    await sb.reconcile_due(db)
    assert u.tier == TIER_FULL and as_utc(u.store_until) > NOW


async def test_an_outage_changes_nothing(db, make_user, rc, monkeypatch):
    u = await make_user(TIER_FULL, store_customer_id="c1", store_tier=TIER_FULL,
                        store_name="app_store", store_until=NOW - timedelta(minutes=5))

    def down(_cid):
        raise sb.StoreError("down")

    monkeypatch.setattr(sb, "_fetch_subscriptions", down)
    assert await sb.reconcile_due(db) == 0
    assert u.tier == TIER_FULL


# -- two pipes, gifts, staff -------------------------------------------------
async def test_losing_the_stripe_plan_leaves_the_store_plan(db, make_user, rc):
    u = await make_user(TIER_FULL, stripe_customer_id="cus_1", subscription_status="active",
                        store_customer_id="c1", store_tier=TIER_ENTHUSIAST, store_name="app_store",
                        store_until=NOW + timedelta(days=20))
    await billing._apply_event(db, {"type": "customer.subscription.deleted",
                                    "data": {"object": {"customer": "cus_1", "status": "canceled"}}})
    assert u.tier == TIER_ENTHUSIAST


async def test_losing_the_store_plan_leaves_the_stripe_plan(db, make_user, rc, monkeypatch):
    u = await make_user(TIER_FULL, stripe_customer_id="cus_1", subscription_status="active",
                        store_customer_id="c1", store_tier=TIER_FULL, store_name="app_store",
                        store_until=NOW - timedelta(minutes=5))

    async def card(_user):
        return TIER_ENTHUSIAST

    monkeypatch.setattr(billing, "stripe_tier", card)
    await sb.reconcile_due(db)
    assert u.tier == TIER_ENTHUSIAST and await db.get(PlanLapse, u.id) is None


async def test_stripe_tier_reads_the_live_subscription(make_user, monkeypatch):
    class Listing:
        def __str__(self):
            return ('{"data":[{"status":"canceled","items":{"data":[{"price":{"id":"%s"}}]}},'
                    '{"status":"active","items":{"data":[{"price":{"id":"%s"}}]}}]}'
                    % (settings.stripe_price_full_m, settings.stripe_price_enthusiast_m))

    monkeypatch.setattr(billing, "settings", dataclasses.replace(settings, stripe_secret_key="sk"))
    monkeypatch.setattr(billing.stripe.Subscription, "list", lambda **_k: Listing())
    u = await make_user(stripe_customer_id="cus_1", subscription_status="active")
    assert await billing.stripe_tier(u) == TIER_ENTHUSIAST
    assert await billing.stripe_tier(await make_user()) is None


async def test_buying_under_a_gift_keeps_the_gift_to_its_date(db, make_user, rc):
    u = await make_user(store_customer_id="c1")
    apply_grant(u, TIER_FULL, NOW + timedelta(days=60))
    rc["c1"] = [sub("enthusiast", days=90)]
    await apply(db, event(product="flapp_enthusiast_monthly"))
    assert u.tier == TIER_FULL and u.tier_until is not None
    await db.commit()
    await expire_tier_grants(db, NOW + timedelta(days=61))
    await db.refresh(u)
    assert u.tier == TIER_ENTHUSIAST


async def test_a_gift_over_a_store_plan_returns_to_it(make_user):
    u = await make_user(TIER_ENTHUSIAST, store_tier=TIER_ENTHUSIAST, store_name="app_store",
                        store_until=NOW + timedelta(days=20))
    apply_grant(u, TIER_COACH, NOW + timedelta(days=5))
    assert u.tier_after_grant == TIER_ENTHUSIAST


async def test_a_plan_from_elsewhere_is_not_touched_by_an_empty_answer(db, make_user, rc):
    """Opening the app's plans makes a customer id; it must not end a gift."""
    u = await make_user(TIER_FULL, store_customer_id="c1")
    await sb.sync(db, u)
    assert u.tier == TIER_FULL


async def test_an_admin_is_never_moved(db, make_user, rc):
    u = await make_user(TIER_ADMIN, store_customer_id="c1")
    rc["c1"] = [sub("enthusiast")]
    await apply(db, event())
    assert u.tier == TIER_ADMIN


async def test_a_restore_on_another_account_moves_the_plan(db, make_user, rc):
    old = await make_user(TIER_FULL, store_customer_id="c1", store_tier=TIER_FULL,
                          store_name="app_store", store_until=NOW + timedelta(days=9))
    new = await make_user(store_customer_id="c2")
    rc["c2"] = [sub("full")]
    ev = {"id": "t", "type": "TRANSFER", "environment": "PRODUCTION",
          "transferred_from": ["c1"], "transferred_to": ["c2"]}
    await apply(db, ev)
    assert (old.tier, new.tier) == (TIER_STARTER, TIER_FULL)


# -- who bills, and where it is managed --------------------------------------
async def test_a_store_plan_is_managed_at_the_store(make_user):
    u = await make_user(TIER_FULL, store_tier=TIER_FULL, store_name="app_store",
                        store_until=NOW + timedelta(days=20))
    out = _user_out(u)
    assert out.subscribed and out.billed_by == "app_store"
    assert (await billing.customer_portal(None, u, None))["url"].startswith("https://apps.apple.com/")


async def test_the_web_never_sells_a_second_plan_on_top(make_user, db, monkeypatch):
    monkeypatch.setattr(billing, "settings", dataclasses.replace(settings, stripe_secret_key="sk"))
    monkeypatch.setattr(billing, "_base_url", lambda _r: "https://x")
    u = await make_user(TIER_FULL, store_tier=TIER_FULL, store_name="app_store",
                        store_until=NOW + timedelta(days=20))
    out = await billing.start_checkout(billing.CheckoutIn(plan="full_monthly"), None, u, db)
    assert out["mode"] == "portal" and "apple.com" in out["url"]


async def test_who_is_offered_plans(make_user, monkeypatch):
    u = await make_user(email="A@x.com")

    def cfg(**kw):
        monkeypatch.setattr(sb, "settings", dataclasses.replace(settings, **kw))

    keys = {"revenuecat_secret_key": "sk", "revenuecat_webhook_auth": "a"}
    assert not sb.sells_to(u), "off by default"
    cfg(store_iap="on")
    assert not sb.sells_to(u), "never without the keys that deliver the plan"
    cfg(store_iap="on", **keys)
    assert sb.sells_to(u)
    cfg(store_iap="b@x.com, a@x.com", **keys)
    assert sb.sells_to(u)
    cfg(store_iap="b@x.com", **keys)
    assert not sb.sells_to(u)


# -- the HTTP layer ----------------------------------------------------------
@pytest.fixture
async def client(db, make_user, rc):
    app = FastAPI()
    app.include_router(store.router)
    user = await make_user()
    app.dependency_overrides[get_session] = lambda: db
    app.dependency_overrides[get_current_user] = lambda: user
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://t") as c:
        c.user = user
        yield c


async def test_the_webhook_wants_its_secret(client):
    body = {"event": {"id": "x", "type": "TEST"}}
    assert (await client.post("/billing/revenuecat", json=body)).status_code == 401
    ok = await client.post("/billing/revenuecat", json=body, headers={"Authorization": AUTH})
    assert ok.status_code == 200
    bad = await client.post("/billing/revenuecat", content=b"{", headers={"Authorization": AUTH})
    assert bad.status_code == 400


async def test_an_outage_asks_for_a_redelivery(client, db, monkeypatch):
    client.user.store_customer_id = "c1"
    await db.commit()

    def down(_cid):
        raise sb.StoreError("down")

    monkeypatch.setattr(sb, "_fetch_subscriptions", down)
    r = await client.post("/billing/revenuecat", json={"event": event()}, headers={"Authorization": AUTH})
    assert r.status_code == 503
    await db.rollback()
    assert await db.scalar(select(func.count()).select_from(StoreEvent)) == 0


async def test_buy_then_sync_opens_the_plan_at_once(client, rc):
    s = (await client.get("/billing/store")).json()
    assert s["enabled"] and s["customer_id"].startswith("flapp-")
    assert str(client.user.id) != s["customer_id"].removeprefix("flapp-")
    assert (await client.get("/billing/store")).json()["customer_id"] == s["customer_id"]
    rc[s["customer_id"]] = [sub("enthusiast")]
    r = (await client.post("/billing/store/sync")).json()
    assert r == {"tier": "enthusiast", "billed_by": "app_store"}


def test_product_ids_map_to_plans():
    assert sb.plan_of("flapp_full_yearly") == "full_yearly"
    assert sb.plan_of("flapp_enthusiast_monthly:monthly") == "enthusiast_monthly"
    assert sb.plan_of("flapp_coach_monthly") is None and sb.plan_of(None) is None
