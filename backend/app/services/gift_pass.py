"""The Season Pass as a gift: paid once, a code to pass on, four months of
Full from the day it is applied, nothing that renews.

Artur, 2026-12-14: the club Season Pass (services/season_pass) is a
subscription on the buyer's own card, $39 now and Full monthly from May. That
cannot be given to anybody, and it stays as it is: a different product. For
Christmas the pass is sold as a thing you can hand over: one payment, a code,
and whoever applies it gets Full for MONTHS months from that day. Then the plan
simply ends (services/tier_grants takes it back) and the app offers to carry
on; no card is charged by itself.

The code does not expire and is not refunded (Artur, same day: "somebody may
keep it for the summer"). A code without an end date also keeps clear of the
rules many places have against gift cards that run out.

The same purchase serves "for me": the code comes to the buyer, and the link in
the letter applies it.

The flow:

* ``/gift`` (a public page, the ad pixel allowed) posts the form to
  ``POST /gift/checkout``. No account is needed to pay: a present is often
  bought by somebody who will never film a clip.
* Stripe Checkout in ``payment`` mode, $39 set inline with its own name and
  line. Not the club pass's price object: Stripe shows that price's product text
  ("Full through April 30. Then Full monthly at $13"), which is the club
  subscription, not a one-time code (Artur 2026-12-17). ``STRIPE_PRICE_SEASON``
  only opens the sale. Everything about the gift rides in the metadata.
* The webhook (api/billing) hands a session marked ``kind=gift`` to
  ``record_paid``: one row, one code, the buyer's letter now, the recipient's
  letter at the time the buyer chose (``send_due``, on the grant sweeper).
* ``/app?gift=CODE`` applies it after sign-in (``redeem``). Web only: an iOS
  app may not unlock features with a code bought outside the App Store.
"""
from __future__ import annotations

import re
import secrets
from dataclasses import replace
from datetime import date, datetime, timezone
from typing import Any

import structlog
from fastapi import HTTPException, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.models.gift import GIFT_PAID, GIFT_REDEEMED, GIFT_VOID, Gift
from app.models.user import TIER_ADMIN, TIER_COACH, TIER_FULL, User
from app.services import email_layout, notify, season_pass
from app.services.tier_grants import apply_grant, as_utc

logger = structlog.get_logger()

PLAN = "season_gift"
KIND = "gift"
PRICE_CENTS = season_pass.PRICE_CENTS
# No 0/O, 1/I/L: a code read off a card or a phone screen and typed in.
ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LEN = 8
MONTHS = 4
MESSAGE_MAX = 300
UTM_KEYS = ("utm_source", "utm_campaign", "utm_content")
NAME_MAX = 60
# How far ahead a letter may be dated. Christmas morning is the use; a typo in
# a year should not park a paid gift for twelve months.
SEND_AHEAD_MAX_MS = 60 * 24 * 3600 * 1000

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_LINKISH = re.compile(r"(https?://|www\.|\]\()", re.I)


def _now_ms() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)


# --------------------------------------------------------------------------
# What is on sale
# --------------------------------------------------------------------------
def on_sale(today: date | None = None) -> bool:
    """Open while the one-time price is set, until GIFT_SALE_UNTIL."""
    today = today or datetime.now(timezone.utc).date()
    sale_until = season_pass._day(settings.gift_sale_until)
    return bool(settings.stripe_price_season and sale_until and today <= sale_until)


def describe(today: date | None = None) -> dict[str, Any]:
    return {
        "plan": PLAN, "price": PRICE_CENTS, "then": season_pass.THEN_CENTS,
        "months": MONTHS, "sale_until": settings.gift_sale_until,
        "on_sale": on_sale(today),
    }


def add_months(dt: datetime, months: int) -> datetime:
    """The same day ``months`` later, or the month's last day (Oct 31 + 4 =
    Feb 28): a calendar month, the way a person counts it."""
    import calendar

    y, m = divmod(dt.month - 1 + months, 12)
    year, month = dt.year + y, m + 1
    return dt.replace(year=year, month=month, day=min(dt.day, calendar.monthrange(year, month)[1]))


# --------------------------------------------------------------------------
# Codes and the text that travels with them
# --------------------------------------------------------------------------
def new_code() -> str:
    raw = "".join(secrets.choice(ALPHABET) for _ in range(CODE_LEN))
    return f"{raw[:4]}-{raw[4:]}"


def normalize(code: str | None) -> str:
    """``abcd efgh``, ``ABCDEFGH`` and ``ABCD-EFGH`` are one code."""
    raw = re.sub(r"[^A-Za-z0-9]", "", code or "").upper()
    return f"{raw[:4]}-{raw[4:]}" if len(raw) == CODE_LEN else raw


def clean_email(raw: str | None, *, required: bool = True) -> str | None:
    v = (raw or "").strip().lower()
    if not v and not required:
        return None
    if not _EMAIL_RE.match(v) or len(v) > 320:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Enter a valid email address.")
    return v


def clean_text(raw: str | None, limit: int) -> str | None:
    """A name or a message as it goes into a letter: one line, no marks.

    The letters are rendered from a small markup (services/email_layout), so a
    star or a bracket typed by the buyer must not become bold or a link."""
    v = re.sub(r"[\[\]*<>#`]", "", raw or "")
    v = re.sub(r"\s+", " ", v).strip()
    return v[:limit] or None


def check_message(raw: str | None) -> str | None:
    """A message is words to a friend. A link in it would be a link sent from
    getflapp.com by somebody we know nothing about."""
    if raw and _LINKISH.search(raw):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "Leave links out of the message, please.")
    return clean_text(raw, MESSAGE_MAX)


def send_time(requested_ms: Any, now_ms: int) -> int:
    """When the recipient's letter goes: the time the buyer picked (Christmas
    morning in their own time zone, worked out by their browser), or now.
    Never in the past, never more than SEND_AHEAD_MAX_MS ahead."""
    try:
        at = int(requested_ms)
    except (TypeError, ValueError):
        return now_ms
    return now_ms if at <= now_ms or at > now_ms + SEND_AHEAD_MAX_MS else at


def redeem_url(code: str) -> str:
    return f"{notify.base_url()}/app?gift={code}"


# --------------------------------------------------------------------------
# Checkout
# --------------------------------------------------------------------------
def checkout_params(*, base: str, buyer_email: str, recipient_email: str | None,
                    recipient_name: str | None, from_name: str | None, message: str | None,
                    send_at_ms: int | None, distinct_id: str | None,
                    utm: dict[str, str | None] | None = None) -> dict[str, Any]:
    """The Stripe Checkout Session for one pass. Pure: the route calls Stripe."""
    gift = bool(recipient_email)
    return {
        "mode": "payment",
        "customer_email": buyer_email,
        "line_items": [{"quantity": 1, "price_data": {
            "currency": "usd", "unit_amount": PRICE_CENTS,
            "product_data": {
                "name": "Flapp Season Pass" + (", a gift" if gift else ""),
                "description": f"{MONTHS} months of Full from the day "
                               + ("they apply" if gift else "you apply")
                               + " the code. Paid once, nothing renews",
            },
        }}],
        # US$39 as on the page: Stripe's Adaptive Pricing showed a Canadian buyer
        # CA$58.47 at checkout, a number the page never gave (Artur 2026-12-17)
        "adaptive_pricing": {"enabled": False},
        "success_url": f"{base}/gift?paid=1",
        "cancel_url": f"{base}/gift?cancelled=1",
        "payment_intent_data": {
            "description": "Flapp Season Pass" + (" (gift)" if gift else ""),
        },
        "metadata": {
            "kind": KIND, "plan": PLAN, "for": "gift" if gift else "me",
            "recipient_email": recipient_email or "",
            "recipient_name": recipient_name or "",
            "from_name": from_name or "",
            "message": message or "",
            "send_at_ms": str(send_at_ms or ""),
            # The visitor's analytics id from the page, so the purchase joins
            # the visit (and its utm_content) in PostHog.
            "ph": (distinct_id or "")[:200],
            **{k: (v or "")[:100] for k, v in (utm or {}).items() if k in UTM_KEYS},
        },
    }


def is_gift_session(obj: Any) -> bool:
    return str((obj.get("metadata") or {}).get("kind") or "") == KIND


async def record_paid(db: AsyncSession, obj: Any) -> dict[str, Any] | None:
    """A paid gift session: the row and its code, once. Returns the sale to
    announce on the first delivery, None on a retry."""
    session_id = str(obj.get("id") or "")
    if not session_id:
        logger.warning("GIFT_NO_SESSION_ID")
        return None
    if obj.get("payment_status") not in (None, "paid"):
        # Stripe marks a delayed method "unpaid" at completion; nothing is
        # owed until the money is in.
        logger.info("GIFT_NOT_PAID_YET", session=session_id, status=obj.get("payment_status"))
        return None
    found = await db.scalar(select(Gift.id).where(Gift.stripe_session_id == session_id))
    if found is not None:
        return None
    meta = obj.get("metadata") or {}
    details = obj.get("customer_details") or {}
    buyer = (str(obj.get("customer_email") or details.get("email") or "")).strip().lower()
    recipient = (str(meta.get("recipient_email") or "")).strip().lower() or None
    now = _now_ms()
    code = new_code()
    while await db.scalar(select(Gift.id).where(Gift.code == code)) is not None:
        code = new_code()
    gift = Gift(
        code=code, stripe_session_id=session_id, status=GIFT_PAID,
        buyer_email=buyer or "unknown", recipient_email=recipient,
        recipient_name=clean_text(meta.get("recipient_name"), NAME_MAX),
        from_name=clean_text(meta.get("from_name"), NAME_MAX),
        message=clean_text(meta.get("message"), MESSAGE_MAX),
        amount_total=obj.get("amount_total"), currency=obj.get("currency") or None,
        created_at_ms=now,
        send_at_ms=send_time(meta.get("send_at_ms"), now) if recipient else None,
    )
    db.add(gift)
    await db.flush()
    logger.info("GIFT_PAID", gift_id=gift.id, session=session_id,
                to_someone=bool(recipient), send_at_ms=gift.send_at_ms)

    from app.services import analytics

    revenue = (obj.get("amount_total") or 0) / 100
    analytics.capture_bg(
        str(meta.get("ph") or "") or f"gift:{session_id}", "purchase_completed",
        {"plan": PLAN, "kind": "payment", "gift": bool(recipient),
         "revenue": revenue, "$revenue": revenue,
         **{k: str(meta.get(k) or "") or None for k in UTM_KEYS},
         "currency": (obj.get("currency") or "").upper() or None},
    )
    return {
        "user_id": None, "email": buyer, "mode": "payment", "plan": PLAN,
        "amount_total": obj.get("amount_total"), "currency": obj.get("currency"),
        "gift_id": gift.id, "gift_to": recipient, "paid_ms": now,
    }


# --------------------------------------------------------------------------
# Redeeming
# --------------------------------------------------------------------------
async def lookup(db: AsyncSession, code: str) -> Gift | None:
    key = normalize(code)
    if len(key) != CODE_LEN + 1:
        return None
    return (await db.execute(select(Gift).where(Gift.code == key))).scalar_one_or_none()


async def redeem(db: AsyncSession, user: User, code: str,
                 now: datetime | None = None) -> dict[str, Any]:
    """Full on this account for MONTHS months from now. Raises HTTPException
    with a sentence for the person when it cannot.

    A second pass on an account that already has Full by a grant starts where
    the first one ends: nobody loses months for applying a code early."""
    from app.api.billing import pays_for_plan

    gift = await lookup(db, code)
    if gift is None or gift.status == GIFT_VOID:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That gift code isn't valid. Check it and try again.")
    if gift.status == GIFT_REDEEMED:
        if gift.redeemed_by == user.id:
            until = as_utc(user.tier_until)
            return {"code": gift.code, "tier": user.tier,
                    "until": until.date().isoformat() if until else None, "already": True}
        raise HTTPException(status.HTTP_409_CONFLICT, "This gift code has already been used.")
    now = now or datetime.now(timezone.utc)
    if user.tier == TIER_ADMIN:
        raise HTTPException(status.HTTP_409_CONFLICT, "An admin account can't use a gift code.")
    if user.tier == TIER_COACH:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Your Coach plan already includes everything in Full. "
                            "Pass the code on to one of your athletes.")
    if pays_for_plan(user):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "You already pay for a plan, so the pass would add nothing. "
                            "Pass the code on, or cancel your plan in Account and use it then.")
    current = as_utc(user.tier_until)
    start = current if user.tier == TIER_FULL and current is not None and current > now else now
    until = add_months(start, MONTHS)
    apply_grant(user, TIER_FULL, until)
    gift.status, gift.redeemed_by, gift.redeemed_at_ms = GIFT_REDEEMED, user.id, _now_ms()
    await db.commit()
    logger.info("GIFT_REDEEMED", gift_id=gift.id, user_id=user.id, until=until.isoformat())
    from app.services import analytics

    analytics.capture_bg(analytics.person_id(user), "gift_redeemed",
                         {"plan": PLAN, "own": gift.recipient_email is None})
    return {"code": gift.code, "tier": TIER_FULL, "until": until.date().isoformat(),
            "already": False}


# --------------------------------------------------------------------------
# Letters (both on the letterhead: services/email_layout)
# --------------------------------------------------------------------------
def _send_words(ms: int | None) -> str:
    if not ms:
        return "now"
    d = datetime.fromtimestamp(ms / 1000, timezone.utc)
    return f"on {d.strftime('%B')} {d.day}"


TERM = f"{MONTHS} months of every Flapp feature"
# The way in for a code with no link: an account that already exists, or a
# code written on a card. The web app only: the iPhone app may not unlock
# features with a code bought outside the store.
BY_HAND = ("Already on Flapp, or typing the code from a card? Sign in at "
           f"[getflapp.com/app]({email_layout.SITE}/app), then Account, Gift code.")
FOOTER = ("Flapp is operated by Clariva, {address}. "
          "Questions about this pass: reply to this letter or write to support@getflapp.com.")


def buyer_letter(gift: Gift) -> tuple[str, str, str]:
    """(subject, text, html) for the person who paid."""
    link = redeem_url(gift.code)
    paid = (f"{gift.amount_total / 100:.2f} {(gift.currency or '').upper()}".strip()
            if isinstance(gift.amount_total, int) else "")
    if gift.recipient_email:
        who = gift.recipient_name or gift.recipient_email
        subject = "Your Flapp Season Pass gift is booked"
        when = ("We've just sent it" if not gift.send_at_ms or gift.send_at_ms <= _now_ms() + 60_000
                else f"We'll send it {_send_words(gift.send_at_ms)}")
        body = [
            "# Thank you. Your gift is booked",
            f"{when} to **{who}** ({gift.recipient_email}), with your message. "
            f"It gives **{TERM}** from the day the code is applied. The code doesn't expire, "
            "nothing renews and no card is needed.",
            f"> Gift code: **{gift.code}**",
            "The code is the whole gift: whoever applies it first gets the pass. "
            "If you'd rather hand it over yourself, forward this letter or write the code on a card. "
            f"It's applied with [this link]({link}), or typed in at "
            f"[getflapp.com/app]({email_layout.SITE}/app) under Account, Gift code.",
        ]
    else:
        subject = "Your Flapp Season Pass: start it with one tap"
        body = [
            "# Thank you. Your season is ready",
            f"The Season Pass gives **{TERM}** from the day you apply the code: every report, "
            "the overlay video, before and after for every angle, and the AI that answers questions "
            "about a report. Apply it now or keep it for later: the code doesn't expire. "
            "Nothing renews: when the four months are up, you choose whether to carry on.",
            f"[Start my season]({link})",
            f"> Code: **{gift.code}**",
            "The button applies the code after you sign in or create a free account. " + BY_HAND,
            "Changed your mind and want to give it instead? Forward this letter: "
            "whoever applies the code first gets the pass.",
        ]
    if paid:
        body.append(f"Paid: {paid}. Stripe sends the receipt separately.")
    text, html = email_layout.render(
        "\n\n".join(body), kicker="Season Pass",
        preheader=f"Code {gift.code}: {TERM}, starting when you choose",
        footer=FOOTER.format(address=settings.mail_address),
    )
    return subject, text, html


GIFT_CARD_IMG = f"{email_layout.SITE}/media/email/gift-card-xmas.jpg"


def letter_season(today: date | None = None) -> str:
    """Which greeting a recipient letter carries on the day it goes out: the pass
    sells to mid-February, and a "Merry Christmas" in January reads like a
    mistake. Christmas to Boxing Day, New Year to Jan 10, then none."""
    today = today or datetime.now(timezone.utc).date()
    if today.month == 12 and today.day <= 26:
        return "christmas"
    if (today.month == 12 and today.day >= 27) or (today.month == 1 and today.day <= 10):
        return "new_year"
    return "plain"


def recipient_letter(gift: Gift, today: date | None = None) -> tuple[str, str, str]:
    """(subject, text, html) for the person it is for. At Christmas and New Year
    it is a greeting card first (Artur 2026-12-18: "no hint of Christmas"): the
    card the buyer saw on /gift, the greeting, the giver's note, then the pass."""
    today = today or datetime.now(timezone.utc).date()
    season = letter_season(today)
    year = today.year + 1 if today.month == 12 else today.year
    link = redeem_url(gift.code)
    giver = gift.from_name or "A friend"
    name = gift.recipient_name
    festive = season != "plain"
    if season == "christmas":
        subject = f"A Christmas gift from {giver}: a season of Flapp"
        kicker, title = "A Christmas gift", f"Merry Christmas{', ' + name if name else ''}"
    elif season == "new_year":
        subject = f"A New Year gift from {giver}: a season of Flapp"
        kicker, title = "A New Year gift", f"Happy New Year{', ' + name if name else ''}"
    else:
        subject = f"{giver} gave you a season of Flapp"
        kicker, title = "A gift for you", f"A season of Flapp, from {giver}"
    body: list[str] = []
    if festive:
        body.append(f"![Flapp Season Pass, a gift card: 4 months of Flapp]({GIFT_CARD_IMG})")
    body.append(f"# {title}")
    if not festive:
        body.append(f"Hi {name}," if name else "Hi,")
    if gift.message:
        # In quotes and signed: alone in the panel, a one-word note read like a
        # broken heading (Artur's test letter, 2026-12-18)
        body.append(f"> \u201c{gift.message}\u201d\n> from {giver}")
    body += [
        f"{giver} gave you the Flapp Season Pass: **{TERM}**, paid in full. The four months "
        "start the day you apply the code, so start now or keep it for the race season. "
        "Nothing renews and no card is needed.",
        "- **Your bike position:** what to change first, and by how much\n"
        "- **Your running form:** overstride, cadence and the shin at touchdown\n"
        "- **Proof on video:** film again after each change and see if it worked",
        f"[Start my season]({link})",
        f"> Gift code: **{gift.code}**",
        "The button applies the code after you sign in or create a free account. " + BY_HAND,
        "Film from the side, at hip height, with your whole body in frame.",
    ]
    if festive:
        body.append(f"~ From all of us at Flapp: healthy legs, good miles and a {year} full of new PRs.\n"
                    "~ We hope Flapp helps you reach the goals you set for the season.")
    else:
        body.append("~ We hope Flapp helps you reach the goals you set for the season, "
                    "with a few new PRs on the way.")
    signature = replace(email_layout.ARTUR, closing="Happy training,")
    text, html = email_layout.render(
        "\n\n".join(body), kicker=kicker, signature=signature,
        preheader=f"{TERM}: film one clip, see what to change",
        footer=FOOTER.format(address=settings.mail_address),
    )
    return subject, text, html


async def send_buyer_letter(gift_id: int) -> bool:
    from app.core.db import SessionLocal

    async with SessionLocal() as db:
        gift = await db.get(Gift, gift_id)
        if gift is None:
            return False
        subject, text, html = buyer_letter(gift)
        to = gift.buyer_email
    sent = await run_in_threadpool(notify.send_email, to, subject, text, html,
                                   reply_to="support@getflapp.com")
    logger.info("GIFT_BUYER_LETTER", gift_id=gift_id, sent=sent)
    return sent


async def send_due(db: AsyncSession, now_ms: int | None = None) -> int:
    """Send every recipient letter whose time has come. Returns how many went.

    Each row is claimed before its letter goes (``sent_at_ms`` set where it was
    empty), so two sweeps that overlap send it once. A letter that fails is
    put back for the next sweep."""
    now = now_ms or _now_ms()
    due = (await db.execute(
        select(Gift).where(Gift.recipient_email.is_not(None), Gift.sent_at_ms.is_(None),
                           Gift.send_at_ms <= now, Gift.status != GIFT_VOID)
        .order_by(Gift.send_at_ms).limit(50)
    )).scalars().all()
    sent = 0
    for gift in due:
        claimed = await db.execute(
            update(Gift).where(Gift.id == gift.id, Gift.sent_at_ms.is_(None)).values(sent_at_ms=now))
        await db.commit()
        if not claimed.rowcount:
            continue
        subject, text, html = recipient_letter(gift)
        ok = await run_in_threadpool(notify.send_email, gift.recipient_email, subject, text, html,
                                     reply_to="support@getflapp.com")
        if ok:
            sent += 1
        else:
            await db.execute(update(Gift).where(Gift.id == gift.id).values(sent_at_ms=None))
            await db.commit()
        logger.info("GIFT_RECIPIENT_LETTER", gift_id=gift.id, sent=ok)
    return sent


async def send_due_now() -> int:
    """After the webhook: a letter dated "now" should not wait for the sweep."""
    from app.core.db import SessionLocal

    async with SessionLocal() as db:
        return await send_due(db)


__all__ = [
    "KIND", "PLAN", "buyer_letter", "checkout_params", "describe", "is_gift_session", "lookup",
    "new_code", "normalize", "on_sale", "record_paid", "recipient_letter", "redeem",
    "send_buyer_letter", "send_due", "send_due_now",
]
