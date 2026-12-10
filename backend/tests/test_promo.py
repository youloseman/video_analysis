"""Promo codes: free full reports, once per account, until the end date."""
from __future__ import annotations

from datetime import date

import pytest

from app.services import promo

RAW = "RIDE10:10:2026-11-18, OLD5:5:2026-01-01, bad entry, x:1:2026-12-01"


def test_codes_parse_from_the_variable_and_skip_junk():
    c = promo.codes(RAW)
    assert c["RIDE10"] == {"credits": 10, "until": date(2026, 11, 18)}
    assert "OLD5" in c and "X" not in c and len(c) == 2


def test_a_code_works_until_its_day_once_per_account_any_case():
    assert promo.check(" ride10 ", already=None, today=date(2026, 11, 18), raw=RAW) == (10, "RIDE10")
    with pytest.raises(ValueError, match="expired"):
        promo.check("RIDE10", already=None, today=date(2026, 11, 19), raw=RAW)
    with pytest.raises(ValueError, match="already used"):
        promo.check("RIDE10", already="OLD5", today=date(2026, 10, 20), raw=RAW)
    with pytest.raises(ValueError, match="doesn't exist"):
        promo.check("NOPE", already=None, today=date(2026, 10, 20), raw=RAW)


async def test_redeeming_adds_the_reports_and_a_second_try_is_refused(db, make_user, monkeypatch):
    from fastapi import HTTPException

    from app.api.me import PromoIn, redeem_promo

    monkeypatch.setenv("PROMO_CODES", "RIDE10:10:2099-01-01")
    user = await make_user()
    out = await redeem_promo(PromoIn(code="ride10"), user, db)
    assert out == {"code": "RIDE10", "added": 10, "unlock_credits": 10, "season_offer": None}
    await db.refresh(user)
    assert user.unlock_credits == 10 and user.promo_code == "RIDE10"
    with pytest.raises(HTTPException) as e:
        await redeem_promo(PromoIn(code="RIDE10"), user, db)
    assert e.value.status_code == 400 and user.unlock_credits == 10


async def test_a_visitor_can_see_what_a_code_gives_before_signing_up(monkeypatch):
    from fastapi import HTTPException

    from app.api.me import promo_info

    monkeypatch.setenv("PROMO_CODES", "RIDE10:10:2099-01-01,OLD5:5:2020-01-01")
    assert await promo_info("ride10") == {
        "code": "RIDE10", "credits": 10, "until": "2099-01-01", "season": None,
    }
    for bad, words in (("OLD5", "expired"), ("NOPE", "doesn't exist")):
        with pytest.raises(HTTPException) as e:
            await promo_info(bad)
        assert e.value.status_code == 404 and words in e.value.detail


async def test_a_season_code_opens_the_pass_on_an_account_that_used_another_code(
        db, make_user, monkeypatch):
    """A club member (RMTC10, ten reports) or anyone with an older code who
    opens the team's link gets the season offer, not "already used"; no
    second batch of reports."""
    import dataclasses

    from app.api.me import PromoIn, redeem_promo
    from app.core.config import settings
    from app.services import season_pass

    s = dataclasses.replace(settings, stripe_price_full_m="price_full_m",
                            stripe_price_season="price_season", season_codes="BYEBEAST,RMTC10",
                            season_until="2099-04-30", season_sale_until="2099-02-15")
    monkeypatch.setattr(season_pass, "settings", s)
    monkeypatch.setenv("PROMO_CODES", "RIDE10:10:2099-01-01,BYEBEAST:0:2099-02-15")
    user = await make_user()
    await redeem_promo(PromoIn(code="RIDE10"), user, db)
    out = await redeem_promo(PromoIn(code="byebeast"), user, db)
    assert out["code"] == "BYEBEAST" and out["added"] == 0 and out["unlock_credits"] == 10
    assert out["season_offer"]["plan"] == "full_season"
    await db.refresh(user)
    assert user.promo_code == "BYEBEAST" and user.unlock_credits == 10
    # The same season code again is no error either, and adds nothing.
    again = await redeem_promo(PromoIn(code="BYEBEAST"), user, db)
    assert again["added"] == 0 and again["season_offer"] is not None
    # A plain code on top is still refused.
    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        await redeem_promo(PromoIn(code="RIDE10"), user, db)
