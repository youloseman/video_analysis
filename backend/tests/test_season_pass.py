"""The season pass (services/season_pass): Full to the season's end, paid
once, then Full monthly by itself. Opened by a team or club code only."""

from __future__ import annotations

import dataclasses
from datetime import date, datetime, timezone

import pytest
from fastapi import HTTPException

from app.api import billing
from app.api.billing import CheckoutIn, create_checkout, tier_for_plan
from app.core.config import settings
from app.models.user import TIER_ENTHUSIAST, TIER_FULL, TIER_STARTER
from app.services import season_pass
from tests.test_unlock_credit import DAY, NOW, _FakeRequest, _order, _stripe_fakes

TODAY = date(2027, 1, 10)


def _season(monkeypatch, **more):
    s = dataclasses.replace(settings, **{
        "stripe_secret_key": "sk_test_x", "stripe_price_full_m": "price_full_m",
        "stripe_price_season": "price_season", "stripe_coupon_unlock_credit": "UNLOCK_CREDIT_4",
        "season_codes": "BYEBEAST, rmtc", "season_until": "2027-04-30",
        "season_sale_until": "2027-02-15", **more,
    })
    for mod in (billing, season_pass, billing.unlock_credit):
        monkeypatch.setattr(mod, "settings", s)
    return s


class _U:
    def __init__(self, code="BYEBEAST", tier=TIER_STARTER):
        self.promo_code, self.tier = code, tier


# --------------------------------------------------------------------------
# Who is offered it
# --------------------------------------------------------------------------
def test_a_team_or_club_code_opens_it_case_blind(monkeypatch):
    _season(monkeypatch)
    for code in ("BYEBEAST", "RMTC", "rmtc"):
        o = season_pass.offer(_U(code), False, TODAY)
        assert o["plan"] == "full_season" and o["code"] == code.upper()
        assert (o["price"], o["then"], o["until"]) == (3900, 1300, "2027-04-30")


def test_anyone_else_is_not_offered_it(monkeypatch):
    _season(monkeypatch)
    assert season_pass.offer(_U("RIDE10"), False, TODAY) is None     # another code
    assert season_pass.offer(_U(None), False, TODAY) is None          # no code
    assert season_pass.offer(_U(), True, TODAY) is None               # already paying
    assert season_pass.offer(_U(tier="coach"), False, TODAY) is None
    # Full on a grant pays nothing: offered, and buying ends the grant.
    assert season_pass.offer(_U(tier=TIER_FULL), False, TODAY) is not None
    assert season_pass.offer(_U(), False, date(2027, 2, 16)) is None  # sale closed
    assert season_pass.offer(_U(), False, date(2027, 2, 15)) is not None


def test_unconfigured_it_is_never_offered(monkeypatch):
    _season(monkeypatch, stripe_price_season=None)
    assert season_pass.offer(_U(), False, TODAY) is None
    _season(monkeypatch, season_sale_until="2027-05-01")   # sale past the season: a slip
    assert season_pass.offer(_U(), False, TODAY) is None


def test_the_season_ends_on_the_last_second_of_its_day_utc():
    ts = season_pass.trial_end(date(2027, 4, 30))
    assert datetime.fromtimestamp(ts, timezone.utc) == datetime(
        2027, 4, 30, 23, 59, 59, tzinfo=timezone.utc,
    )


def test_it_is_full():
    assert tier_for_plan("full_season") == "full"
    assert not billing.includes_review("full_season")


# --------------------------------------------------------------------------
# Checkout
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_checkout_is_full_monthly_with_the_season_paid_up_front(db, make_user, monkeypatch):
    _season(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    monkeypatch.setattr(season_pass, "on_sale", lambda code, today=None: code == "BYEBEAST")
    user = await make_user(TIER_STARTER)
    user.promo_code = "BYEBEAST"
    await db.commit()
    await create_checkout(CheckoutIn(plan="full_season"), _FakeRequest(), user, db)
    assert calls["mode"] == "subscription"
    assert calls["line_items"] == [
        {"price": "price_full_m", "quantity": 1}, {"price": "price_season", "quantity": 1},
    ]
    assert calls["subscription_data"]["trial_end"] == season_pass.trial_end(date(2027, 4, 30))
    # Already the team price: no code on top, which would discount May too.
    assert "allow_promotion_codes" not in calls and "discounts" not in calls
    assert calls["metadata"]["plan"] == "full_season" and calls["metadata"]["tier"] == "full"
    # Named on the Stripe side, not only "Subscription creation"
    assert calls["subscription_data"]["description"] == "Flapp Early Season Pass"


@pytest.mark.asyncio
async def test_the_4_dollar_credit_does_not_ride_on_the_season(db, make_user, monkeypatch):
    _season(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    monkeypatch.setattr(season_pass, "on_sale", lambda code, today=None: True)
    user = await make_user(TIER_STARTER)
    user.promo_code = "BYEBEAST"
    await db.commit()
    await _order(db, user, at=NOW - DAY)
    await create_checkout(CheckoutIn(plan="full_season"), _FakeRequest(), user, db)
    assert "discounts" not in calls


@pytest.mark.asyncio
async def test_without_the_code_checkout_refuses(db, make_user, monkeypatch):
    _season(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    user = await make_user(TIER_STARTER)
    user.promo_code = "RIDE10"
    await db.commit()
    with pytest.raises(HTTPException) as e:
        await create_checkout(CheckoutIn(plan="full_season"), _FakeRequest(), user, db)
    assert e.value.status_code == 400 and calls == {}


@pytest.mark.asyncio
async def test_a_subscriber_goes_to_the_portal_not_a_second_subscription(db, make_user, monkeypatch):
    _season(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    user = await make_user(TIER_ENTHUSIAST)
    user.promo_code, user.stripe_customer_id, user.subscription_status = "BYEBEAST", "cus_1", "active"
    await db.commit()

    async def fake_portal(customer, ret):
        return "https://billing.stripe.test/p"

    monkeypatch.setattr(billing, "_portal_url", fake_portal)
    out = await create_checkout(CheckoutIn(plan="full_season"), _FakeRequest(), user, db)
    assert out["mode"] == "portal" and calls == {}


@pytest.mark.asyncio
async def test_the_paid_checkout_puts_the_account_on_full(db, make_user):
    user = await make_user(TIER_STARTER)
    await billing._on_checkout_completed(db, {
        "id": "cs_season", "mode": "subscription", "client_reference_id": str(user.id),
        "customer": "cus_s", "amount_total": 3900, "currency": "usd",
        "metadata": {"plan": "full_season", "tier": "full"},
    })
    assert user.tier == TIER_FULL and (user.expert_credits or 0) == 0


def test_the_owner_email_names_the_pass_not_the_tier():
    from app.services import notify
    subject, text, _ = notify.sale_email(
        {"plan": "full_season", "mode": "subscription", "tier": "full", "amount_total": 3900,
         "currency": "usd", "email": "b@x.com", "paid_ms": 1}, "u")
    assert subject == "New sale: Early Season Pass · 39.00 USD"


def test_the_first_payment_gets_the_plan_name_in_stripe(monkeypatch):
    from types import SimpleNamespace as NS
    modified = []
    payments = NS(data=[NS(payment=NS(type="payment_intent", payment_intent="pi_1"))])
    monkeypatch.setattr(billing.stripe.InvoicePayment, "list",
                        lambda **kw: payments if kw["invoice"] == "in_1" else NS(data=[]))
    monkeypatch.setattr(billing.stripe.PaymentIntent, "modify",
                        lambda pi, **kw: modified.append((pi, kw["description"])))
    billing._label_payment("in_1", "Early Season Pass")
    assert modified == [("pi_1", "Flapp Early Season Pass")]


def test_a_failed_label_never_breaks_the_sale(monkeypatch):
    def boom(**kw):
        raise RuntimeError("stripe down")
    monkeypatch.setattr(billing.stripe.InvoicePayment, "list", boom)
    billing._label_payment("in_1", "Coach monthly")   # no raise


# --------------------------------------------------------------------------
# What the app says
# --------------------------------------------------------------------------
def test_the_app_says_the_whole_deal_before_stripe_opens():
    spa = (billing.Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(
        encoding="utf-8")
    assert "startCheckout('full_season')" in spa
    assert "a month, cancel anytime in Account" in spa
    assert "auth.season_offer" in spa
