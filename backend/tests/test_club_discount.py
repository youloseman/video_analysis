"""A club member's 20% goes on the checkout by itself (services/club_discount).

Club letters of 2026-12-08: one code gives members free reports and 20% off
the first year of any plan. The 20% is a Stripe promotion code named like the
club code; checkout finds it from the account's redeemed code, so a member
who forgot the code still gets it.
"""

from __future__ import annotations

import pytest
import stripe

from app.api import billing
from app.api.billing import CheckoutIn, create_checkout
from app.models.user import TIER_STARTER
from app.services import club_discount
from tests.test_unlock_credit import DAY, NOW, _FakeRequest, _on, _order, _stripe_fakes

NOW_S = NOW // 1000


def _promos(monkeypatch, *items, fail=False):
    """Stripe's promotion codes, by name (case-insensitive, as Stripe matches them)."""
    asked = []

    def fake_list(**kw):
        asked.append(kw)
        if fail:
            raise stripe.APIConnectionError("down")
        return {"data": [p for p in items if p["code"].lower() == kw["code"].lower()]}

    monkeypatch.setattr(club_discount.stripe.PromotionCode, "list", fake_list)
    return asked


def _pc(code="ESCAPEV", **more):
    return {"id": f"promo_{code}", "code": code, "expires_at": None,
            "max_redemptions": 100, "times_redeemed": 0, **more}


# --------------------------------------------------------------------------
# The lookup
# --------------------------------------------------------------------------
def test_a_live_code_of_that_name_is_found(monkeypatch):
    asked = _promos(monkeypatch, _pc())
    assert club_discount.promotion_code_id("escapev", now=NOW_S) == "promo_ESCAPEV"
    assert asked[0]["active"] is True


@pytest.mark.parametrize("pc", [
    _pc(expires_at=NOW_S - 1),                     # past its end date
    _pc(max_redemptions=100, times_redeemed=100),  # used up
])
def test_an_expired_or_used_up_code_is_not(monkeypatch, pc):
    _promos(monkeypatch, pc)
    assert club_discount.promotion_code_id("ESCAPEV", now=NOW_S) is None


def test_no_code_no_twin_or_stripe_down_is_none_and_never_raises(monkeypatch):
    asked = _promos(monkeypatch, _pc())
    assert club_discount.promotion_code_id(None) is None
    assert club_discount.promotion_code_id("  ") is None
    assert asked == []                             # no call without a code
    assert club_discount.promotion_code_id("RIDE10", now=NOW_S) is None
    _promos(monkeypatch, fail=True)
    assert club_discount.promotion_code_id("ESCAPEV", now=NOW_S) is None


# --------------------------------------------------------------------------
# Checkout
# --------------------------------------------------------------------------
async def _member(make_user, db, code="ESCAPEV"):
    user = await make_user(TIER_STARTER)
    user.promo_code = code
    await db.commit()
    return user


@pytest.mark.asyncio
async def test_a_members_plan_checkout_carries_the_club_code(db, make_user, monkeypatch):
    _on(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    _promos(monkeypatch, _pc())
    user = await _member(make_user, db)
    for plan in ("enthusiast_monthly", "full_yearly"):
        calls.clear()
        await create_checkout(CheckoutIn(plan=plan), _FakeRequest(), user, db)
        assert calls["discounts"] == [{"promotion_code": "promo_ESCAPEV"}]
        assert "allow_promotion_codes" not in calls   # Stripe refuses both at once
        assert calls["metadata"]["club_promo"] == "ESCAPEV"


@pytest.mark.asyncio
async def test_a_one_time_purchase_keeps_the_box(db, make_user, monkeypatch):
    """The letter promises 20% off a plan, not off a $4 report or a review."""
    from tests.test_unlock import store

    _on(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    asked = _promos(monkeypatch, _pc())
    user = await _member(make_user, db)
    await store(db, user, client_id="h2")
    await create_checkout(CheckoutIn(plan="unlock", analysis_client_id="h2"),
                          _FakeRequest(), user, db)
    assert calls["allow_promotion_codes"] is True and "discounts" not in calls
    assert asked == []


@pytest.mark.asyncio
async def test_the_4_dollar_credit_keeps_its_place(db, make_user, monkeypatch):
    _on(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    _promos(monkeypatch, _pc())
    user = await _member(make_user, db)
    await _order(db, user, at=NOW - DAY)
    await create_checkout(CheckoutIn(plan="enthusiast_monthly"), _FakeRequest(), user, db)
    assert calls["discounts"] == [{"coupon": "UNLOCK_CREDIT_4"}]
    assert calls["metadata"]["club_promo"] == ""


@pytest.mark.asyncio
async def test_a_code_with_no_stripe_twin_checks_out_as_before(db, make_user, monkeypatch):
    _on(monkeypatch)
    calls = _stripe_fakes(monkeypatch)
    _promos(monkeypatch, _pc())
    user = await _member(make_user, db, code="RIDE10")
    await create_checkout(CheckoutIn(plan="enthusiast_monthly"), _FakeRequest(), user, db)
    assert calls["allow_promotion_codes"] is True and "discounts" not in calls
    assert calls["metadata"]["club_promo"] == ""


@pytest.mark.asyncio
async def test_a_code_stripe_refuses_still_sells_the_plan(db, make_user, monkeypatch):
    _on(monkeypatch)
    _promos(monkeypatch, _pc())
    sessions = []

    def fake_create(**kw):
        sessions.append(kw)
        if "discounts" in kw:
            raise stripe.InvalidRequestError("This promotion code cannot be redeemed.", "discounts")

        class _S:
            url = "https://checkout.stripe.test/s"

        return _S()

    _stripe_fakes(monkeypatch)
    monkeypatch.setattr(billing.stripe.checkout.Session, "create", fake_create)
    user = await _member(make_user, db)
    out = await create_checkout(CheckoutIn(plan="full_yearly"), _FakeRequest(), user, db)
    assert out["url"] == "https://checkout.stripe.test/s"
    assert len(sessions) == 2
    assert sessions[1]["allow_promotion_codes"] is True and "discounts" not in sessions[1]
    assert sessions[1]["metadata"]["club_promo"] == ""


# --------------------------------------------------------------------------
# Stripe's real objects, not dicts (2026-12-10)
# --------------------------------------------------------------------------
def test_a_real_stripe_list_object_is_read(monkeypatch):
    """stripe-python 15 objects have no ``.get``; the fakes above are dicts,
    so they never showed it. Prod: every checkout of an account holding a
    promo code answered 500 (John Bye, Coach yearly)."""
    def fake_list(**kw):
        return stripe.StripeObject.construct_from(
            {"object": "list", "data": [dict(_pc(), object="promotion_code")]}, "sk_test")

    monkeypatch.setattr(club_discount.stripe.PromotionCode, "list", fake_list)
    assert club_discount.promotion_code_id("ESCAPEV", now=NOW_S) == "promo_ESCAPEV"


def test_an_unreadable_answer_costs_the_discount_not_the_checkout(monkeypatch):
    class Odd:
        def __str__(self):
            return "not json"

    monkeypatch.setattr(club_discount.stripe.PromotionCode, "list", lambda **kw: Odd())
    assert club_discount.promotion_code_id("ESCAPEV", now=NOW_S) is None
