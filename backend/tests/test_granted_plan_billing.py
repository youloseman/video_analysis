"""A plan granted by hand has no subscription to manage, and can be bought.

John Bye, on a Coach grant for the pilot, asked to pay (2026-12-09): the Coach
card showed "Your current plan · manage", which opens the Stripe portal, and
the portal answered "No billing account yet. Subscribe first." He had no way
to pay. Every granted Full (his athletes) had the same "Manage subscription".
"""
from __future__ import annotations

import re
from pathlib import Path

from app.api.auth import _user_out
from app.models.user import TIER_COACH, TIER_FULL

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")


async def test_a_granted_plan_is_not_subscribed(make_user):
    assert _user_out(await make_user(TIER_COACH)).subscribed is False
    assert _user_out(await make_user(TIER_FULL)).subscribed is False


async def test_a_paying_plan_is_subscribed(make_user):
    u = await make_user(TIER_FULL, stripe_customer_id="cus_1", subscription_status="active")
    assert _user_out(u).subscribed is True


def test_manage_buttons_need_a_subscription():
    # The price card: manage only with a live subscription, else the checkout.
    assert "if(cur && cur===card.tier && auth.subscribed) return CURRENT_BADGE+MANAGE_BTN;" in SPA
    assert "Keep it: subscribe" in SPA
    # The Coach card: same rule.
    assert "auth&&auth.tier==='coach'&&auth.subscribed ? '<button class=\"pr-btn-s\" type=\"button\" onclick=\"openPortal()\">" in SPA
    # Account: the portal button shows only with something to manage.
    assert re.search(r"\$\('#acctPortal'\).*toggle\('hidden', !\(auth&&auth\.subscribed\)\)", SPA)
