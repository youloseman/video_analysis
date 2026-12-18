"""The customer-journey map answered by mail (services/lifecycle.py).

Artur, 2026-12-03: the letters go to every registered account, old and new,
except that an account shown the "news and offers" box at sign-up which left it
empty gets the help letters and no offers; they are sent by an engine that
re-asks each rule at the moment of sending; and the accounts that were here
before it are placed on the map in daily waves, not in one afternoon.
"""

from __future__ import annotations

import dataclasses
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import select

from app.core.config import settings
from app.models.analysis import Analysis
from app.models.lifecycle import STATE_PENDING, STATE_SENT, STATE_SKIPPED, LifecycleMail
from app.models.order import ORDER_PAID, Order
from app.models.user import TIER_ADMIN, TIER_ENTHUSIAST, TIER_FULL, TIER_STARTER, PlanLapse
from app.services import lifecycle as L
from app.services import newsletter, notify

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
# 2026-12-07 18:00 UTC: a Monday, inside the sending hours.
NOW = int(datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
DAY, HOUR = L.DAY_MS, L.HOUR_MS
ACCEPTED = datetime(2026, 11, 1, tzinfo=timezone.utc)


@pytest.fixture
def outbox(monkeypatch):
    """Mode on, the provider replaced by a list, no pause between letters."""
    sent: list[dict] = []

    def fake_send(to, subject, text, html, **kw):
        sent.append({"to": to, "subject": subject, "text": text, "html": html, **kw})
        return True

    monkeypatch.setattr(L, "settings", dataclasses.replace(settings, lifecycle_mail="on"))
    monkeypatch.setattr(notify, "send_email", fake_send)
    monkeypatch.setattr(L, "SEND_GAP_S", 0)
    return sent


@pytest.fixture
def person(make_user):
    n = {"i": 0}

    async def _make(tier=TIER_STARTER, **kw):
        n["i"] += 1
        kw.setdefault("email", f"athlete{n['i']}@flapp-athletes.io")
        return await make_user(tier, **kw)

    return _make


async def _analysis(db, user, *, at, score=78, sport="bike", cid=None):
    cid = cid or f"h{at}"
    db.add(Analysis(user_id=user.id, client_id=cid, job_id=cid, created_at_ms=at,
                    sport=sport, kind="video", score=score, data={"id": cid},
                    result={"fit_plan": {"diagnostics": [{"metric_name": "knee_at_bdc"}]}}))
    await db.commit()


async def _rows(db, user=None):
    q = select(LifecycleMail)
    if user is not None:
        q = q.where(LifecycleMail.user_id == user.id)
    return (await db.execute(q.order_by(LifecycleMail.id))).scalars().all()


def _same_session(monkeypatch, db):
    class _Same:
        async def __aenter__(self):
            return db

        async def __aexit__(self, *a):
            return False

    async def fake():
        return _Same()

    monkeypatch.setattr(L, "_session", fake)


# --------------------------------------------------------------------------
# The letters themselves
# --------------------------------------------------------------------------
@pytest.mark.parametrize("name", L.TEMPLATES)
def test_every_letter_renders_whole_and_keeps_the_house_rules(name):
    subject, text, html = L.render(name, L.sample_context(name), unsubscribe="https://getflapp.com/unsubscribe?x=1")
    for part in (subject, text, html):
        assert "{{" not in part and "}}" not in part       # no empty slot reaches a reader
        assert "—" not in part                         # no em dash (brandbook, Text)
    assert subject and not subject.endswith(".")
    # The way out and who is writing, in both parts.
    assert "unsubscribe?x=1" in text and "unsubscribe?x=1" in html
    assert "Clariva" in text and settings.mail_address in text
    # A CTA never opens the sign-up form: the reader already has an account.
    assert "#signup" not in html
    # Every link into the app says which letter it came from.
    for link in re.findall(r'href="(https://getflapp\.com/(?:app|examples)[^"]*)"', html):
        assert f"utm_campaign={name}" in link and link.index("utm_") < (link.index("#") if "#" in link else 10**6)


def test_the_set_of_templates_is_the_set_of_files():
    files = {p.stem for p in L.CONTENT_DIR.glob("*.md")}
    assert files == set(L.TEMPLATES)


def test_help_letters_carry_no_price():
    """A price in a help letter makes it an offer; the accounts that declined
    offers still get these."""
    for name in L.TEMPLATES:
        base = "plan_welcome" if name.startswith("plan_welcome") else "welcome" if name.startswith("welcome") else name
        if L.LETTERS[base].cls == L.HELP:
            # offer_line is the one priced part a help letter has, and decide
            # leaves it empty for an account that does not take offers.
            ctx = {**L.sample_context(name), "offer_line": ""}
            _s, text, _h = L.render(name, ctx, unsubscribe="u")
            assert "$" not in text, name


def test_the_offer_in_the_first_report_letter_is_priced_from_the_catalogue():
    """Daria, 2026-12-03: the welcome after a first report says where to go
    next, what it costs and why it is worth it."""
    from app.services import pricing

    line = L.next_report_offer("welcome_report")
    assert pricing.money(pricing.UNLOCK_AMOUNT) in line and pricing.headline_price("enthusiast") in line
    assert "utm_campaign=welcome_report" in line and "—" not in line


@pytest.mark.parametrize("name", L.TEMPLATES)
def test_every_letter_wears_the_house_layout_and_says_unsubscribe(name):
    """Artur, 2026-12-03: no letter goes out bare, the ones asking for a reply
    included; it is signed by the team; and the way out is called Unsubscribe."""
    _s, text, html = L.render(name, L.sample_context(name), unsubscribe="https://getflapp.com/unsubscribe?x=1")
    assert "rule.png" in html and "icon-192" in html
    assert "Flapp team" in html and "Flapp team" in text and "Founder" not in html
    assert ">Unsubscribe</a>" in html and "Unsubscribe (https://getflapp.com/unsubscribe?x=1)" in text


# --------------------------------------------------------------------------
# The switch
# --------------------------------------------------------------------------
async def test_off_queues_nothing_and_sends_nothing(db, person):
    user = await person()
    assert L.mode() == "off"
    assert await L.queue(db, user.id, "welcome") is False
    assert await L.tick(db, NOW) == {}
    assert await _rows(db) == []


async def test_dry_works_it_out_and_marks_nothing(db, person, outbox, monkeypatch):
    monkeypatch.setattr(L, "settings", dataclasses.replace(settings, lifecycle_mail="dry"))
    user = await person()
    await L.queue(db, user.id, "welcome", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    assert outbox == []
    assert [r.state for r in await _rows(db, user)] == [STATE_PENDING]
    plan = await L.plan(db, NOW)
    assert plan["mode"] == "dry"
    assert plan["due_now"][0]["template"] == "welcome_no_clip"


async def test_a_newsletter_batch_counts_against_the_daily_cap(db, person, outbox, monkeypatch):
    user = await person()
    await L.queue(db, user.id, "welcome", now=NOW - HOUR)
    await db.commit()
    monkeypatch.setattr(newsletter, "sent_in_last_day", lambda now_s=None, folder=None: L.DAILY_CAP)
    await L.tick(db, NOW)
    assert outbox == []
    assert [r.state for r in await _rows(db, user)] == [STATE_PENDING]
    monkeypatch.setattr(newsletter, "sent_in_last_day", lambda now_s=None, folder=None: 0)
    await L.tick(db, NOW + HOUR)
    assert [m["to"] for m in outbox] == [user.email]


# --------------------------------------------------------------------------
# A new account
# --------------------------------------------------------------------------
async def test_the_welcome_says_what_the_account_looks_like_by_then(db, person, outbox, monkeypatch):
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    nothing, report, failed = await person(), await person(), await person()
    for u in (nothing, report, failed):
        await L.on_signup(db, u)
    await _analysis(db, report, at=NOW - 5 * 60_000)
    await L.queue(db, failed.id, "fail_help", ref="w", delay_ms=HOUR)
    await db.commit()
    await L.tick(db, NOW + 16 * 60_000)
    got = {m["to"]: m["subject"] for m in outbox}
    assert got[nothing.email] == "Find what is holding your ride or run back"
    assert got[report.email].startswith("Your ride scored 78")
    assert got[failed.email].startswith("Your clip did not go through")
    assert {r.note for r in await _rows(db) if r.kind == "welcome"} == {
        "welcome_no_clip", "welcome_report", "welcome_failed"}


async def test_the_first_report_letter_prices_the_next_step_only_for_offers(db, person, outbox, monkeypatch):
    """Daria, 2026-12-03: after a first report, say where to go next and what
    it costs. An account that left the offers box empty gets the same welcome
    without the price."""
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    takes = await person()
    declined = await person(privacy_accepted_at=ACCEPTED, marketing_opt_in=False)
    for u in (takes, declined):
        await L.on_signup(db, u)
        await _analysis(db, u, at=NOW - 5 * 60_000)
    await db.commit()
    await L.tick(db, NOW + 16 * 60_000)
    text = {m["to"]: m["text"] for m in outbox}
    assert "$4" in text[takes.email] and "See the plans" in text[takes.email]
    assert "$" not in text[declined.email] and "Open my report" in text[declined.email]


async def test_a_100_is_never_told_to_raise_it(db, person, outbox, monkeypatch):
    """Nuno, 2026-12-14: "If its 100 out 100 and dont need to raise nothing".
    At 100 the welcome says how to keep it, names no finding and lists no fix;
    an A says what is left, never "fix first"."""
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    top, a, mid = await person(), await person(), await person()
    for u, score in ((top, 100), (a, 94), (mid, 78)):
        await L.on_signup(db, u)
        await _analysis(db, u, at=NOW - 5 * 60_000, score=score)
    await db.commit()
    await L.tick(db, NOW + 16 * 60_000)
    got = {m["to"]: m for m in outbox}
    t = got[top.email]
    assert t["subject"] == "Your ride scored 100. Here is how to keep it"
    for bad in ("raise", "fix first", "flagged", "puts first", "progress"):
        assert bad not in t["text"].lower(), bad
    assert "top of the scale" in t["text"] and "whether it holds" in t["text"]
    assert got[a.email]["subject"] == "Your ride scored 94. Here is what is left"
    assert "fix first" not in got[a.email]["text"].lower()
    assert "close to the top" in got[a.email]["text"]
    assert got[mid.email]["subject"] == "Your ride scored 78. Here is how to raise it"
    assert "what to fix first and how" in got[mid.email]["text"]


async def test_the_week_on_letter_at_100_asks_whether_it_held(db, person, outbox):
    user = await person()
    await _analysis(db, user, at=NOW - 8 * DAY, score=100)
    await L.queue(db, user.id, "reshoot_7d", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    assert [m["subject"] for m in outbox] == ["A week on: still at 100?"]
    text = outbox[0]["text"]
    assert "Is it still 100?" in text and "whether it held" in text
    assert "did the change work" not in text.lower() and "If you worked on it" not in text


async def test_a_letter_is_never_sent_twice(db, person, outbox):
    user = await person()
    assert await L.queue(db, user.id, "welcome", now=NOW) is True
    assert await L.queue(db, user.id, "welcome", now=NOW) is False
    await db.commit()
    await L.tick(db, NOW + HOUR)
    await L.tick(db, NOW + 2 * HOUR)
    assert len(outbox) == 1


async def test_help_after_a_failed_clip_is_dropped_once_a_clip_works(db, person, outbox, monkeypatch):
    _same_session(monkeypatch, db)
    stuck, fixed = await person(), await person()
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    await L.note_failure(stuck.id)
    await L.note_failure(fixed.id)
    await _analysis(db, fixed, at=NOW + 20 * 60_000)
    await L.tick(db, NOW + HOUR + 60_000)
    assert [m["to"] for m in outbox] == [stuck.email]
    assert outbox[0]["subject"] == "Still stuck on that clip? Four fixes get most of them scored"
    state = {(r.user_id, r.kind): (r.state, r.note) for r in await _rows(db)}
    assert state[(fixed.id, "fail_help")] == (STATE_SKIPPED, "recovered")
    # The personal offer to look at the clip follows three days on, to the one still stuck.
    await L.tick(db, NOW + 3 * DAY + 2 * HOUR)
    assert [m["subject"] for m in outbox][-1] == "Want us to look at your clip?"
    assert outbox[-1]["to"] == stuck.email


async def test_three_days_without_a_clip_and_a_week_after_the_only_report(db, person, outbox, monkeypatch):
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    idle, once = await person(), await person()
    for u in (idle, once):
        await L.on_signup(db, u)
    await db.commit()
    start = NOW - 8 * DAY
    for r in await _rows(db):
        r.created_at_ms, r.due_at_ms = start, start + 15 * 60_000
    await db.commit()
    await _analysis(db, once, at=start + 10 * 60_000)
    await L.tick(db, start + HOUR)                       # the two welcomes
    await L.tick(db, NOW)                                # the scan, eight days on
    subjects = {(m["to"], m["subject"]) for m in outbox}
    assert (idle.email, "Where your ride or run is losing speed and comfort") in subjects
    assert (once.email, "A week on: did the change work?") in subjects


# --------------------------------------------------------------------------
# Who gets what
# --------------------------------------------------------------------------
def test_everyone_gets_offers_except_whoever_said_no():
    from types import SimpleNamespace as U

    before_the_box = U(marketing_opt_in=False, privacy_accepted_at=None, news_opt_out=False)
    left_it_empty = U(marketing_opt_in=False, privacy_accepted_at=ACCEPTED, news_opt_out=False)
    ticked = U(marketing_opt_in=True, privacy_accepted_at=ACCEPTED, news_opt_out=False)
    unsubscribed = U(marketing_opt_in=True, privacy_accepted_at=None, news_opt_out=True)
    assert newsletter.gets_offers(before_the_box) and newsletter.gets_offers(ticked)
    assert not newsletter.gets_offers(left_it_empty)
    assert not newsletter.gets_offers(unsubscribed)


async def test_an_empty_offers_box_gets_help_and_no_offers(db, person, outbox):
    user = await person(privacy_accepted_at=ACCEPTED, marketing_opt_in=False)
    await L.queue(db, user.id, "welcome", now=NOW - HOUR)           # help
    await L.queue(db, user.id, "noclip_3d", now=NOW - HOUR)         # offer class
    await db.commit()
    await L.tick(db, NOW)
    assert [m["subject"] for m in outbox] == ["Find what is holding your ride or run back"]
    skipped = [r for r in await _rows(db, user) if r.kind == "noclip_3d"][0]
    assert skipped.state == STATE_SKIPPED and "box" in skipped.note


async def test_an_unsubscribe_stops_every_letter(db, person, outbox):
    user = await person(news_opt_out=True)
    await L.queue(db, user.id, "welcome", now=NOW - HOUR)
    await L.queue(db, user.id, "paid_checkin", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    assert outbox == []
    assert {r.state for r in await _rows(db, user)} == {STATE_SKIPPED}


async def test_staff_and_test_addresses_are_not_written_to(db, person, outbox, make_user):
    admin = await person(TIER_ADMIN)
    probe = await make_user()                      # u1@example.com: the suite's own address
    for u in (admin, probe):
        await L.queue(db, u.id, "welcome", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    assert outbox == []


async def test_every_letter_carries_the_one_click_header_and_goes_out_as_artur(db, person, outbox):
    user = await person()
    await L.queue(db, user.id, "welcome", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    m = outbox[0]
    assert m["sender"] == settings.lifecycle_from and m["reply_to"] == settings.lifecycle_reply_to
    link = m["headers"]["List-Unsubscribe"].strip("<>")
    assert link.endswith("&list=news") and notify.unsubscribe_token(user.id, "news") in link
    assert m["headers"]["List-Unsubscribe-Post"] == "List-Unsubscribe=One-Click"
    assert link in m["text"]


# --------------------------------------------------------------------------
# The guards
# --------------------------------------------------------------------------
async def test_two_letters_nobody_asked_for_are_three_days_apart(db, person, outbox):
    user = await person(TIER_ENTHUSIAST)
    await L.queue(db, user.id, "paid_checkin", now=NOW - HOUR)
    await L.queue(db, user.id, "paid_no_clip", ref="enthusiast", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    assert len(outbox) == 1
    await L.tick(db, NOW + DAY)
    assert len(outbox) == 1                        # still waiting
    await L.tick(db, NOW + 3 * DAY + HOUR)
    assert len(outbox) == 2


async def test_no_offer_in_the_week_after_a_purchase(db, person, outbox):
    user = await person()
    await _analysis(db, user, at=NOW - 30 * DAY)
    db.add(Order(user_id=user.id, stripe_session_id="cs_1", plan="unlock", amount_total=400,
                 currency="usd", status=ORDER_PAID, created_at_ms=NOW - DAY, updated_at_ms=NOW - DAY))
    await L.queue(db, user.id, "reshoot_7d", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    assert outbox == []
    await L.tick(db, NOW + 7 * DAY)
    assert [m["subject"] for m in outbox] == ["A week on: did the change work?"]


async def test_letters_that_can_wait_keep_to_the_sending_hours(db, person, outbox):
    user = await person(TIER_ENTHUSIAST)
    night = int(datetime(2026, 12, 7, 6, 0, tzinfo=timezone.utc).timestamp() * 1000)
    await L.queue(db, user.id, "paid_checkin", now=night - HOUR)
    await L.queue(db, user.id, "welcome", now=night - HOUR)         # answers an action: goes at once
    await db.commit()
    await L.tick(db, night)
    assert [m["subject"] for m in outbox] == ["Find what is holding your ride or run back"]


async def test_a_welcome_three_days_late_is_not_sent(db, person, outbox):
    user = await person()
    await L.queue(db, user.id, "welcome", now=NOW - 3 * DAY)
    await db.commit()
    await L.tick(db, NOW)
    assert outbox == []
    assert (await _rows(db, user))[0].note == "stale"


# --------------------------------------------------------------------------
# A purchase
# --------------------------------------------------------------------------
async def test_what_a_buyer_hears(db, person, outbox, monkeypatch):
    _same_session(monkeypatch, db)
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    unlocker, member, reviewed = await person(), await person(TIER_FULL, expert_credits=1), await person()
    await L.on_sale({"user_id": unlocker.id, "mode": "payment", "plan": "unlock", "analysis_client_id": "h9"})
    await L.on_sale({"user_id": member.id, "mode": "subscription", "plan": "full_yearly", "tier": "full",
                     "credit_granted": True})
    await L.on_sale({"user_id": reviewed.id, "mode": "payment", "plan": "notes", "analysis_client_id": "h3"})
    await L.on_sale({"user_id": reviewed.id, "mode": "payment", "plan": "notes", "guest": True})   # theirs is guest.py's
    await L.tick(db, NOW + 60_000)
    by = {m["to"]: m for m in outbox}
    assert by[unlocker.email]["subject"] == "Your report is open"
    assert "#history=h9" in by[unlocker.email]["html"]
    assert by[member.email]["subject"] == "Full is on: what is open now"
    assert "includes an Expert Review" in by[member.email]["text"]
    assert by[reviewed.email]["subject"] == "We have your order for Coach Notes"
    queued = {(r.user_id, r.kind) for r in await _rows(db)}
    assert {(member.id, "paid_no_clip"), (member.id, "review_unused")} <= queued


async def test_a_member_who_filmed_is_not_asked_to_film(db, person, outbox):
    user = await person(TIER_ENTHUSIAST)
    await L.queue(db, user.id, "paid_no_clip", ref="enthusiast", now=NOW - 3 * DAY, delay_ms=3 * DAY)
    await db.commit()
    await _analysis(db, user, at=NOW - DAY)
    await L.tick(db, NOW)
    assert outbox == [] and (await _rows(db, user))[0].note == "has a clip"


# --------------------------------------------------------------------------
# The accounts that were here before the letters
# --------------------------------------------------------------------------
async def test_an_existing_account_is_met_where_it_stands(db, person):
    nothing, once, often = await person(), await person(), await person()
    payer, review, lapsed = await person(TIER_ENTHUSIAST), await person(TIER_FULL, expert_credits=1), await person()
    await _analysis(db, once, at=NOW - 40 * DAY)
    await _analysis(db, often, at=NOW - 40 * DAY, cid="a")
    await _analysis(db, often, at=NOW - 30 * DAY, cid="b")
    db.add(PlanLapse(user_id=lapsed.id, from_tier="enthusiast", lapsed_at_ms=NOW - 20 * DAY, emails_sent=2))
    await db.commit()
    got = {u.id: await L.entry_kind(db, u) for u in (nothing, once, often, payer, review, lapsed)}
    assert got == {
        nothing.id: "entry_no_clip", once.id: "entry_one", often.id: "entry_many",
        payer.id: "entry_payer", review.id: "entry_review", lapsed.id: "entry_lapsed",
    }


async def test_the_base_goes_out_in_daily_waves_most_valuable_first(db, person, outbox, monkeypatch):
    monkeypatch.setattr(L, "ENTRY_PER_DAY", 3)
    free = [await person() for _ in range(5)]
    payer = await person(TIER_ENTHUSIAST)
    declined = await person(privacy_accepted_at=ACCEPTED, marketing_opt_in=False)
    await L.tick(db, NOW)
    first = [m["to"] for m in outbox]
    assert len(first) == 3 and payer.email in first            # the payer is in the first wave
    assert declined.email not in first
    await L.tick(db, NOW + 2 * HOUR)
    assert len(outbox) == 3                                    # the day's share is spent
    await L.tick(db, NOW + DAY + HOUR)
    await L.tick(db, NOW + 2 * DAY + 2 * HOUR)
    assert {m["to"] for m in outbox} == {u.email for u in free} | {payer.email}
    held = [r for r in await _rows(db, declined)]
    assert [r.state for r in held] == [STATE_SKIPPED]          # written down once, never weighed again
    plan = await L.plan(db, NOW + 3 * DAY)
    assert plan["base_to_place"] == {} and plan["base_held_no_offers"] == 0


async def test_a_new_account_is_not_also_treated_as_the_old_base(db, person, outbox, monkeypatch):
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    user = await person()
    await L.on_signup(db, user)
    await db.commit()
    await L.tick(db, NOW)
    assert outbox == []                                        # the welcome is not due yet, and no entry letter
    assert [r.kind for r in await _rows(db, user)] == ["welcome"]


async def test_the_plan_counts_the_base_without_touching_it(db, person, outbox):
    for _ in range(4):
        await person()
    await person(privacy_accepted_at=ACCEPTED, marketing_opt_in=False)
    plan = await L.plan(db, NOW)
    assert plan["base_to_place"] == {"entry_no_clip": 4}
    assert plan["base_held_no_offers"] == 1 and plan["base_days"] == 1
    assert await _rows(db) == [] and outbox == []


async def test_too_many_refused_letters_stop_the_engine(db, person, outbox, monkeypatch):
    users = [await person() for _ in range(8)]
    monkeypatch.setattr(notify, "send_email", lambda *a, **k: False)
    for u in users:
        await L.queue(db, u.id, "welcome", now=NOW - HOUR)
    await db.commit()
    await L.tick(db, NOW)
    late = await person()
    await L.queue(db, late.id, "welcome", now=NOW)
    await db.commit()
    await L.tick(db, NOW + HOUR)
    assert (await _rows(db, late))[0].state == STATE_PENDING     # held, not burnt


# --------------------------------------------------------------------------
# The promises around it
# --------------------------------------------------------------------------
def test_the_sign_up_form_says_the_mail_comes_and_has_no_second_box():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    form = html[html.index('id="authConsent"'):]
    form = form[:form.index('id="authErr"')]
    assert 'id="authPrivacy"' in form and 'id="authMarketing"' not in form
    assert "filming tips, news and offers" in form and "One click" in form
    assert "const marketing=mode==='register';" in html


def test_the_policy_says_what_is_sent_and_how_it_stops():
    policy = (STATIC / "privacy.html").read_text(encoding="utf-8")
    block = policy[policy.index('id="emails"'):][:1800]
    assert "only if you said yes" not in block
    assert "Filming tips, news and offers" in block and "one-click unsubscribe" in block
    assert "left it empty" in block


def test_the_engine_is_wired_where_things_happen():
    app = Path(L.__file__).resolve().parents[1]
    assert "await lifecycle.on_signup(db, user)" in (app / "api" / "auth.py").read_text(encoding="utf-8")
    assert "background.add_task(lifecycle.on_sale, sale)" in (app / "api" / "billing.py").read_text(encoding="utf-8")
    main = (app / "main.py").read_text(encoding="utf-8")
    assert main.count("_lifecycle_failure(job)") == 2 and '@app.post("/unsubscribe"' in main
    sweeper = (app / "services" / "tier_grants.py").read_text(encoding="utf-8")
    assert "await lifecycle.tick(db)" in sweeper
    # Every half hour (Artur, 2026-12-03), inside a loop that turns every ten minutes.
    assert L.SWEEP_EVERY_S == 30 * 60
    assert "if time.monotonic() - letters_at >= lifecycle.SWEEP_EVERY_S:" in sweeper
    assert STATE_SENT == "sent"


async def test_history_says_who_got_which_letter_and_when(db, person, outbox, monkeypatch):
    """Artur, 2026-12-04: the record of what went out, per day and one by one,
    from our own table (whole, where PostHog is a floor)."""
    monkeypatch.setattr(L, "now_ms", lambda: NOW)
    a, b = await person(), await person()
    for u in (a, b):
        await L.on_signup(db, u)
    await db.commit()
    await L.tick(db, NOW + 16 * 60_000)
    got = await L.history(db, NOW + HOUR)
    assert got["total"] == 2 and got["by_template"] == {"welcome_no_clip": 2}
    assert sum(sum(d.values()) for d in got["by_day"].values()) == 2
    assert {e["email"] for e in got["log"]} == {a.email, b.email}
    assert all(e["template"] == "welcome_no_clip" and e["state"] == "sent" and e["at"] for e in got["log"])
    plan = await L.plan(db, NOW + HOUR)
    assert plan["sent"]["total"] == 2


# --------------------------------------------------------------------------
# The monthly letter: the big changes from content/changelog (major: yes)
# --------------------------------------------------------------------------
# 2027-01-05 18:00 UTC: the January issue, inside the sending hours.
JAN = int(datetime(2027, 1, 5, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
OLD = datetime(2026, 10, 1, tzinfo=timezone.utc)


def test_an_issue_covers_the_month_before_and_the_first_one_november_too():
    assert L.digest_issue(JAN)[0] == "2027-01"
    assert L.digest_issue(JAN)[1:] == ("2026-11-01", "2027-01-01", "November and December")
    feb = int(datetime(2027, 2, 3, 18, tzinfo=timezone.utc).timestamp() * 1000)
    assert L.digest_issue(feb)[1:] == ("2027-01-01", "2027-02-01", "January")


async def test_the_monthly_letter_says_what_changed_for_each_reader(db, person, outbox):
    rider = await person(created_at=OLD)
    runner = await person(created_at=OLD)
    newcomer = await person(created_at=datetime(2026, 12, 20, tzinfo=timezone.utc))
    declined = await person(created_at=OLD, privacy_accepted_at=ACCEPTED, marketing_opt_in=False)
    nov12 = int(datetime(2026, 11, 12, 18, tzinfo=timezone.utc).timestamp() * 1000)
    await _analysis(db, rider, at=nov12, score=78, sport="bike")
    await _analysis(db, runner, at=JAN - DAY, score=90, sport="run")   # filmed after the change
    assert await L._digest_wave(db, JAN) == 2
    await db.commit()
    await L._send_due(db, JAN, dry=False)
    by = {m["to"]: m for m in outbox}
    assert set(by) == {rider.email, runner.email}
    ride = by[rider.email]
    assert ride["subject"] == "Your last ride was scored before these changes"
    assert "scored 78 on 12 November, before these changes" in ride["text"]
    assert "The closed hip counts in the bike score" in ride["html"]
    assert "Run score: a fast stride is not a fault" not in ride["html"]
    assert "utm_campaign=digest" in ride["html"]
    run = by[runner.email]
    assert run["subject"].startswith("New in Flapp: ")          # filmed after the change: no rescore line
    assert "Run score: a fast stride is not a fault" in run["html"]
    assert "closed hip" not in run["html"].lower()
    notes = {(r.user_id, r.note) for r in await _rows(db) if r.kind == "digest" and r.state == STATE_SKIPPED}
    assert (newcomer.id, "nothing for them") in notes
    assert (declined.id, "left the offers box empty") in notes
    # once an issue: the next sweep finds nobody new
    assert await L._digest_wave(db, JAN + HOUR) == 0


async def test_no_monthly_letter_after_the_twentieth_or_without_a_big_change(db, person, outbox):
    await person(created_at=OLD)
    late = int(datetime(2027, 1, 21, 18, tzinfo=timezone.utc).timestamp() * 1000)
    assert await L._digest_wave(db, late) == 0
    december = int(datetime(2026, 12, 5, 18, tzinfo=timezone.utc).timestamp() * 1000)   # before the first issue
    assert await L._digest_wave(db, december) == 0


async def test_a_month_without_a_big_change_sends_nothing(db, person, outbox):
    await person(created_at=OLD)
    feb = int(datetime(2027, 2, 3, 18, tzinfo=timezone.utc).timestamp() * 1000)
    if not L.digest_entries("2027-01-01", "2027-02-01"):
        assert await L._digest_wave(db, feb) == 0
    plan = L._digest_plan(JAN)
    assert plan["issue"] == "2027-01" and plan["covers"] == "November and December"
    assert {e["title"] for e in plan["entries"]} >= {"The closed hip counts in the bike score"}
