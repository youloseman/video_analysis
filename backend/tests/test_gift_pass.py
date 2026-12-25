"""The Season Pass as a gift (services/gift_pass): paid once without an
account, a code, Full to the season's end on whoever applies it, nothing that
renews."""

from __future__ import annotations

import dataclasses
import re
from datetime import date, datetime, timedelta, timezone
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


async def test_account_names_the_pass_and_its_last_day_not_a_price(db, make_user, monkeypatch):
    """A Season Pass holder pays nothing monthly: Account says "Season Pass,
    until <day>" (Artur 2026-12-18). A grant by hand gets the day, no label."""
    from app.api import auth as auth_api
    from app.services.tier_grants import apply_grant

    _on(monkeypatch)
    await _gift(db)
    u = await make_user()
    out = await gift_pass.redeem(db, u, "ABCD-EFGH")
    me = await auth_api.me(u, db)
    assert me.plan_until == out["until"] and me.plan_label == "Season Pass"
    assert auth_api._user_out(u).plan_label == ""          # sign-in answers: no query
    tester = await make_user()
    apply_grant(tester, TIER_FULL, datetime.now(timezone.utc) + timedelta(days=30))
    await db.commit()
    me = await auth_api.me(tester, db)
    assert me.plan_until and me.plan_label == ""
    paying = await make_user(tier=TIER_FULL)
    assert (await auth_api.me(paying, db)).plan_until is None
    spa = (STATIC / "index.html").read_text(encoding="utf-8")
    acct = spa[spa.index("function renderAccount"):][:1600]
    assert "auth.plan_label" in acct and "`until ${seasonDay(given)}" in acct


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
    from datetime import date
    s, text, _ = gift_pass.recipient_letter(g, today=date(2027, 2, 1))   # outside the holidays
    assert s == "Alex gave you a season of Flapp" and "Ride well" in text
    g.recipient_email = None
    s, text, _ = gift_pass.buyer_letter(g)
    assert "Start my season" in text


def test_every_letter_says_where_to_type_the_code(monkeypatch):
    """A code with no link (an account that exists, a code on a card) goes in
    by hand under Account (Artur 2026-12-18)."""
    _on(monkeypatch)
    g = Gift(code="ABCD-EFGH", stripe_session_id="s", status=GIFT_PAID, buyer_email="b@x.com",
             recipient_email="f@x.com", recipient_name="Sam", from_name="Alex",
             created_at_ms=1, send_at_ms=1)
    letters = [gift_pass.recipient_letter(g), gift_pass.buyer_letter(g)]
    g.recipient_email = None
    letters.append(gift_pass.buyer_letter(g))
    for _, text, html in letters:
        assert "Account, Gift code" in text and 'href="https://getflapp.com/app"' in html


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


def test_the_site_does_not_lead_to_the_gift_page():
    """Hidden after Christmas (Artur 2026-12-25): no menu, footer or home card.
    The page stays, for a letter, the Terms or a link someone kept."""
    from app.services.academy.renderer import _guest_nav

    for name in ("landing-v3", "landing-how", "landing-research", "landing-run", "landing-coach"):
        page = (STATIC / f"{name}.html").read_text(encoding="utf-8")
        shown = re.sub(r'<section id="season"[^>]*\shidden>.*?</section>', "", page, flags=re.S)
        assert 'href="/gift"' not in shown, name
    assert "/gift" not in _guest_nav("academy")


def test_the_terms_say_how_the_gift_works():
    terms = (STATIC / "terms.html").read_text(encoding="utf-8")
    assert "Season Pass bought as a gift" in terms
    assert "four months from the day it is applied" in terms and "does not expire" in terms


def test_the_app_applies_a_gift_link_on_the_web_only():
    spa = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "/gift/redeem" in spa and "searchParams.delete('gift')" in spa
    fn = spa[spa.index("async function applyPendingGift"):]
    assert "isNative()" in fn[:200]
    assert "classList.contains('flapp-native')" in spa[spa.index("function isNative"):][:120]


def test_a_gift_code_can_be_typed_in_account_and_at_sign_up():
    spa = (STATIC / "index.html").read_text(encoding="utf-8")
    # Account: a field, hidden in the iPhone app and on the Coach plan.
    assert 'id="acctGiftCode"' in spa and 'id="acctGiftGo"' in spa
    row = spa[spa.index("function renderGiftRow"):][:200]
    assert "isNative()" in row and "hasCoachPlan()" in row
    assert "redeemGift(code,'account')" in spa
    # Sign-up: the typed code is read before closeAuth() resets the form ...
    sub = spa[spa.index("await post('/auth/register'"):]
    assert sub.index("promoRemember(pc)") < sub.index("renderAuth(); closeAuth();")
    # ... and a code the promo list doesn't know, shaped like a gift, is tried as one.
    promo = spa[spa.index("async function applyPendingPromo"):][:900]
    assert "giftShaped(code)" in promo and "applyPendingGift('signup')" in promo
    shape = re.search(r"function giftShaped\(c\)\{ return /\^\[([^\]]+)\]\{(\d+)\}", spa)
    assert shape and shape.group(2) == str(gift_pass.CODE_LEN)
    letters = set(re.sub(r"(.)-(.)", lambda m: "".join(chr(c) for c in range(ord(m[1]), ord(m[2]) + 1)),
                         shape.group(1)))
    assert letters == set(gift_pass.ALPHABET)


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


def test_the_note_in_the_recipient_letter_is_quoted_and_signed():
    from types import SimpleNamespace
    g = SimpleNamespace(code="MF2K-X2QJ", from_name="Alex", recipient_name="Sam",
                        message="Ride well", recipient_email="f@x.com")
    _subject, text, html = gift_pass.recipient_letter(g)
    assert "\u201cRide well\u201d" in text and "from Alex" in text
    assert text.index("Ride well") < text.index("gave you the Flapp Season Pass")
    _s, text2, _h = gift_pass.recipient_letter(SimpleNamespace(**{**vars(g), "message": None}))
    assert "\u201c" not in text2


def test_the_recipient_letter_greets_by_the_season_it_goes_out_in():
    from datetime import date
    from types import SimpleNamespace
    g = SimpleNamespace(code="MF2K-X2QJ", from_name="Alex", recipient_name="Sam",
                        message="Ride well", recipient_email="f@x.com")
    assert gift_pass.letter_season(date(2026, 12, 25)) == "christmas"
    assert gift_pass.letter_season(date(2026, 12, 26)) == "christmas"
    assert gift_pass.letter_season(date(2026, 12, 31)) == "new_year"
    assert gift_pass.letter_season(date(2027, 1, 10)) == "new_year"
    assert gift_pass.letter_season(date(2027, 1, 11)) == "plain"
    subject, text, html = gift_pass.recipient_letter(g, today=date(2026, 12, 25))
    assert "Christmas" in subject and "Merry Christmas, Sam" in text
    assert gift_pass.GIFT_CARD_IMG in html and "2027 full of new PRs" in text
    assert "Happy training," in text and "Best regards" not in text
    _s, text_ny, _h = gift_pass.recipient_letter(g, today=date(2027, 1, 3))
    assert "Happy New Year, Sam" in text_ny and "2027 full of new PRs" in text_ny
    s_plain, text_plain, html_plain = gift_pass.recipient_letter(g, today=date(2027, 2, 1))
    assert "Christmas" not in s_plain + text_plain and "New Year" not in text_plain
    assert gift_pass.GIFT_CARD_IMG not in html_plain and "Hi Sam," in text_plain
    for t in (text, text_ny, text_plain):
        assert "\u2014" not in t and "MF2K-X2QJ" in t
