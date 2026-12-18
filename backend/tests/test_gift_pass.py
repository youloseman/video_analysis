"""The Season Pass as a gift (services/gift_pass): paid once without an
account, a code, Full to the season's end on whoever applies it, nothing that
renews."""

from __future__ import annotations

import dataclasses
import re
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.api import billing
from app.core.config import settings
from app.models.gift import GIFT_PAID, GIFT_REDEEMED, GIFT_VOID, Gift
from app.models.user import TIER_COACH, TIER_FULL, TIER_STARTER
from app.services import gift_pass, notify, season_pass

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
TODAY = date(2026, 12, 20)
NOW = datetime(2026, 12, 25, 9, 30, tzinfo=timezone.utc)


def _on(monkeypatch, **more):
    s = dataclasses.replace(settings, **{
        "stripe_secret_key": "sk_test_x", "stripe_price_season": "price_season",
        "stripe_price_full_m": "price_full_m", "season_until": "2027-04-30",
        "season_sale_until": "2027-02-15", "gift_sale_until": "2027-02-15", **more,
    })
    for mod in (billing, season_pass, gift_pass):
        monkeypatch.setattr(mod, "settings", s)
    return s


def _session(sid="cs_gift_1", **meta):
    m = {"kind": "gift", "plan": "season_gift", "for": "gift",
         "recipient_email": "friend@example.com", "recipient_name": "Sam",
         "from_name": "Alex", "message": "Merry Christmas", "send_at_ms": "", "ph": "ph123"}
    m.update(meta)
    return {"type": "checkout.session.completed", "data": {"object": {
        "id": sid, "mode": "payment", "payment_status": "paid", "amount_total": 3900,
        "currency": "usd", "customer_email": "Buyer@Example.com", "metadata": m,
    }}}


# --------------------------------------------------------------------------
# On sale, codes, the session
# --------------------------------------------------------------------------
def test_on_sale_until_its_own_date(monkeypatch):
    _on(monkeypatch)
    assert gift_pass.on_sale(TODAY) and gift_pass.on_sale(date(2027, 2, 15))
    assert not gift_pass.on_sale(date(2027, 2, 16))
    # Its own date, not the club pass's: the two are different products.
    _on(monkeypatch, season_sale_until="2026-12-01")
    assert gift_pass.on_sale(TODAY)
    _on(monkeypatch, stripe_price_season=None)
    assert not gift_pass.on_sale(TODAY)
    d = gift_pass.describe(TODAY)
    assert (d["price"], d["months"], d["plan"]) == (3900, 4, "season_gift")


def test_four_calendar_months():
    f = gift_pass.add_months
    assert f(datetime(2026, 12, 25, tzinfo=timezone.utc), 4) == datetime(2027, 4, 25, tzinfo=timezone.utc)
    assert f(datetime(2026, 10, 31, tzinfo=timezone.utc), 4) == datetime(2027, 2, 28, tzinfo=timezone.utc)
    assert f(datetime(2027, 9, 15, tzinfo=timezone.utc), 4) == datetime(2028, 1, 15, tzinfo=timezone.utc)


def test_codes_are_typeable_and_read_back_however_typed():
    for _ in range(200):
        c = gift_pass.new_code()
        assert re.fullmatch(r"[A-HJ-KM-NP-Z2-9]{4}-[A-HJ-KM-NP-Z2-9]{4}", c), c
    assert gift_pass.normalize("abcd efgh") == gift_pass.normalize("ABCD-EFGH") == "ABCD-EFGH"


def test_the_checkout_is_one_payment_of_the_season_price(monkeypatch):
    _on(monkeypatch)
    p = gift_pass.checkout_params(
        base="https://getflapp.com", buyer_email="b@x.com", recipient_email="f@x.com",
        recipient_name="Sam", from_name="Alex", message="Hi", send_at_ms=123, distinct_id="ph",
        utm={"utm_content": "xmas_a", "evil": "x"})
    assert p["mode"] == "payment" and "subscription_data" not in p
    assert p["adaptive_pricing"] == {"enabled": False}   # US dollars, as on the page
    # $39 inline, never the club pass's price: Stripe would show its "then $13 a month"
    (item,) = p["line_items"]
    assert "price" not in item and item["quantity"] == 1
    pd = item["price_data"]
    assert (pd["currency"], pd["unit_amount"]) == ("usd", 3900)
    assert pd["product_data"]["name"] == "Flapp Season Pass, a gift"
    text = pd["product_data"]["description"]
    assert "4 months" in text and "nothing renews" in text and "they apply" in text
    assert "monthly" not in text and "April" not in text and "—" not in text
    me = gift_pass.checkout_params(
        base="https://getflapp.com", buyer_email="b@x.com", recipient_email=None,
        recipient_name=None, from_name=None, message=None, send_at_ms=None, distinct_id=None)
    me_pd = me["line_items"][0]["price_data"]["product_data"]
    assert me_pd["name"] == "Flapp Season Pass" and "you apply" in me_pd["description"]
    assert p["metadata"]["kind"] == "gift" and p["metadata"]["utm_content"] == "xmas_a"
    assert "evil" not in p["metadata"]
    assert "allow_promotion_codes" not in p and "discounts" not in p
    assert all(len(str(v)) <= 500 for v in p["metadata"].values())


def test_the_letter_text_cannot_carry_marks_or_links():
    assert gift_pass.clean_text("**big** [x](y) <b>", 60) == "big x(y) b"
    with pytest.raises(HTTPException):
        gift_pass.check_message("see https://evil.example")
    with pytest.raises(HTTPException):
        gift_pass.check_message("www.evil.example")
    assert gift_pass.check_message("Merry  Christmas\n\nride well") == "Merry Christmas ride well"


def test_the_letter_goes_when_asked_but_never_in_the_past_or_a_year_out():
    now = 1_000_000
    assert gift_pass.send_time(None, now) == now
    assert gift_pass.send_time(now - 1, now) == now
    assert gift_pass.send_time(now + 5_000, now) == now + 5_000
    assert gift_pass.send_time(now + gift_pass.SEND_AHEAD_MAX_MS + 1, now) == now


# --------------------------------------------------------------------------
# The webhook
# --------------------------------------------------------------------------
async def test_a_paid_gift_makes_one_code_once(db, monkeypatch):
    _on(monkeypatch)
    sale = await billing._apply_event(db, _session())
    assert sale["plan"] == "season_gift" and sale["user_id"] is None
    assert sale["email"] == "buyer@example.com" and sale["gift_to"] == "friend@example.com"
    gift = (await db.execute(select(Gift))).scalar_one()
    assert gift.status == GIFT_PAID and gift.send_at_ms and gift.amount_total == 3900
    # Stripe retries: no second code, no second announcement.
    assert await billing._apply_event(db, _session()) is None
    assert len((await db.execute(select(Gift))).scalars().all()) == 1


async def test_a_pass_for_me_has_no_recipient_letter(db, monkeypatch):
    _on(monkeypatch)
    await billing._apply_event(db, _session("cs_me", recipient_email="", **{"for": "me"}))
    gift = (await db.execute(select(Gift))).scalar_one()
    assert gift.recipient_email is None and gift.send_at_ms is None


async def test_an_unpaid_completion_makes_nothing(db, monkeypatch):
    _on(monkeypatch)
    ev = _session("cs_late")
    ev["data"]["object"]["payment_status"] = "unpaid"
    assert await billing._apply_event(db, ev) is None
    assert (await db.execute(select(Gift))).first() is None


def test_the_owner_hears_it_is_a_gift():
    subject, _, _ = notify.sale_email({"plan": "season_gift", "mode": "payment", "amount_total": 3900,
                                       "currency": "usd", "email": "b@x.com", "gift_to": "f@x.com",
                                       "paid_ms": 1_800_000_000_000}, "https://x")
    assert "Season Pass" in subject and "GIFT" in subject


# --------------------------------------------------------------------------
# Redeeming
# --------------------------------------------------------------------------
async def _gift(db, **kw) -> Gift:
    g = Gift(code=kw.pop("code", "ABCD-EFGH"), stripe_session_id=kw.pop("sid", "cs_1"),
             status=kw.pop("status", GIFT_PAID), buyer_email="b@x.com", created_at_ms=1, **kw)
    db.add(g)
    await db.commit()
    return g


def _utc(dt):
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


async def test_it_puts_full_on_for_four_months_from_that_day(db, make_user, monkeypatch):
    _on(monkeypatch)
    await _gift(db)
    u = await make_user()
    out = await gift_pass.redeem(db, u, "abcd efgh", NOW)
    assert out["tier"] == TIER_FULL and out["until"] == "2027-04-25"
    await db.refresh(u)
    assert u.tier == TIER_FULL
    assert _utc(u.tier_until) == datetime(2027, 4, 25, 9, 30, tzinfo=timezone.utc)
    # Nothing to bill: no Stripe customer, no subscription.
    assert not u.stripe_customer_id and u.subscription_status in (None, "", "none")
    gift = (await db.execute(select(Gift))).scalar_one()
    assert gift.status == GIFT_REDEEMED and gift.redeemed_by == u.id
    # Twice on the same account is fine; on another it is taken.
    again = await gift_pass.redeem(db, u, "ABCD-EFGH", NOW)
    assert again["already"] and again["until"] == "2027-04-25"
    other = await make_user()
    with pytest.raises(HTTPException) as e:
        await gift_pass.redeem(db, other, "ABCD-EFGH", NOW)
    assert e.value.status_code == 409


async def test_a_code_kept_for_summer_still_works(db, make_user, monkeypatch):
    _on(monkeypatch, gift_sale_until="2027-02-15")
    await _gift(db)
    u = await make_user()
    out = await gift_pass.redeem(db, u, "ABCD-EFGH", datetime(2027, 6, 1, tzinfo=timezone.utc))
    assert out["until"] == "2027-10-01"


async def test_a_second_pass_starts_where_the_first_ends(db, make_user, monkeypatch):
    _on(monkeypatch)
    await _gift(db)
    await _gift(db, code="WXYZ-2345", sid="cs_2")
    u = await make_user()
    await gift_pass.redeem(db, u, "ABCD-EFGH", NOW)
    out = await gift_pass.redeem(db, u, "WXYZ-2345", datetime(2027, 1, 10, tzinfo=timezone.utc))
    assert out["until"] == "2027-08-25"


async def test_who_cannot_use_it(db, make_user, monkeypatch):
    _on(monkeypatch)
    await _gift(db)
    coach = await make_user(tier=TIER_COACH)
    payer = await make_user(tier=TIER_STARTER, stripe_customer_id="cus_1", subscription_status="active")
    for u in (coach, payer):
        with pytest.raises(HTTPException) as e:
            await gift_pass.redeem(db, u, "ABCD-EFGH", NOW)
        assert e.value.status_code == 409
    u = await make_user()
    with pytest.raises(HTTPException) as e:
        await gift_pass.redeem(db, u, "ZZZZ-ZZZZ", NOW)
    assert e.value.status_code == 404
    await _gift(db, code="VOID-VOID", sid="cs_v", status=GIFT_VOID)
    with pytest.raises(HTTPException) as e:
        await gift_pass.redeem(db, u, "VOID-VOID", NOW)
    assert e.value.status_code == 404


# --------------------------------------------------------------------------
# Letters
# --------------------------------------------------------------------------
async def test_recipient_letters_go_once_when_due(db, monkeypatch):
    _on(monkeypatch)
    sent: list[str] = []
    monkeypatch.setattr(gift_pass.notify, "send_email",
                        lambda to, *a, **k: sent.append(to) or True)
    await _gift(db, recipient_email="f@x.com", send_at_ms=1000)
    await _gift(db, code="LATE-LATE", sid="cs_2", recipient_email="g@x.com", send_at_ms=10_000)
    assert await gift_pass.send_due(db, now_ms=5000) == 1
    assert await gift_pass.send_due(db, now_ms=6000) == 0
    assert sent == ["f@x.com"]
    assert await gift_pass.send_due(db, now_ms=20_000) == 1


async def test_a_failed_letter_waits_for_the_next_sweep(db, monkeypatch):
    _on(monkeypatch)
    monkeypatch.setattr(gift_pass.notify, "send_email", lambda *a, **k: False)
    await _gift(db, recipient_email="f@x.com", send_at_ms=1000)
    assert await gift_pass.send_due(db, now_ms=5000) == 0
    g = (await db.execute(select(Gift))).scalar_one()
    await db.refresh(g)
    assert g.sent_at_ms is None


def test_the_letters_carry_the_code_and_the_house_rules(monkeypatch):
    _on(monkeypatch)
    g = Gift(code="ABCD-EFGH", stripe_session_id="s", status=GIFT_PAID, buyer_email="b@x.com",
             recipient_email="f@x.com", recipient_name="Sam", from_name="Alex",
             message="Ride well", amount_total=3900, currency="usd", created_at_ms=1,
             send_at_ms=1)
    for subject, text, html in (gift_pass.recipient_letter(g), gift_pass.buyer_letter(g)):
        assert "ABCD-EFGH" in text and "ABCD-EFGH" in html
        assert "/app?gift=ABCD-EFGH" in text
        assert "4 months of every Flapp feature" in text
        assert "April" not in text
        assert "—" not in text + html + subject
    s, text, _ = gift_pass.recipient_letter(g)
    assert s == "Alex gave you a season of Flapp" and "Ride well" in text
    g.recipient_email = None
    s, text, _ = gift_pass.buyer_letter(g)
    assert "Start my season" in text


# --------------------------------------------------------------------------
# The page and the app
# --------------------------------------------------------------------------
def test_the_gift_page_is_a_landing_page_with_the_pixel_allowed():
    from app import main

    assert main.LANDING_PAGES["/gift"] == "landing-gift.html"
    page = (STATIC / "landing-gift.html").read_text(encoding="utf-8")
    assert "<!--HEAD-->" in page and "<!--BODY-->" in page and "/gift/checkout" in page
    assert "—" not in page
    for h in re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", page, re.S):
        assert not re.sub(r"<[^>]+>", "", h).strip().endswith("."), h
    assert "/app#signup" not in page


def test_the_terms_say_how_the_gift_works():
    terms = (STATIC / "terms.html").read_text(encoding="utf-8")
    assert "Season Pass bought as a gift" in terms
    assert "four months from the day it is applied" in terms and "does not expire" in terms


def test_the_app_applies_a_gift_link_on_the_web_only():
    spa = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/gift/redeem" in spa and "searchParams.delete('gift')" in spa
    fn = spa[spa.index("async function applyPendingGift"):]
    assert "flapp-native" in fn[:400]


def test_a_signed_in_visitor_can_read_the_gift_page():
    """The landing sends a stored session to /app. /gift sits on the same host
    document, so it has to be named as an exception: on 2026-12-15 every signed-in
    phone bounced off it, the return from Stripe included."""
    host = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    rule = next(line for line in host.splitlines() if "localStorage.getItem('flapp_token') &&" in line)
    assert "location.pathname!=='/gift'" in rule


def test_the_gift_page_preview_picture_is_an_absolute_url():
    from app.main import _render_shell

    page, _, _ = _render_shell("landing-gift.html", "/gift", "https://getflapp.com")
    assert page.count('content="https://getflapp.com/media/gift/og.jpg"') == 2
