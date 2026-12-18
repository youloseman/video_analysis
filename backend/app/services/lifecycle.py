"""The customer-journey map, answered by mail.

The map (docs/CJM_IMPLEMENTATION_PLAN_RU.md) says what an athlete does and how
Flapp answers. This module is the mail half of it: every node that answers with
a letter is a rule here -- who it is for, when, and what makes it moot.

How a letter comes to be sent:

* something happens (a sign-up, a failed analysis, a payment) and the code that
  saw it calls ``queue``; or the half-hourly sweep finds an account in a state a
  rule answers (three days without a clip, a week after the only report);
* the row waits in ``lifecycle_mail`` until it is due;
* at that moment the rule is asked AGAIN. An athlete who uploaded a clip during
  the fifteen minutes is not told to upload one. This re-check is the whole
  difference between this and a timer;
* the guards that hold for every letter are applied in one place (``_gate``):
  an unsubscribe, the quiet days after a purchase, the spacing between letters,
  the daily cap that stays under the provider's.

Who gets what (Artur, 2026-12-03). Every registered account gets the letters,
old and new, with one exception: an account that was shown the "send me news
and offers" box and left it empty gets the help letters and no offers. A
one-click unsubscribe in every letter stops all of them, at once and for good;
mail about an athlete's own analyses and purchases is not sent from here and
is not affected.

Accounts that existed before this was switched on never had a "signed up
fifteen minutes ago". They are placed on the map once, by what the database
says about them today, with one entry letter each, in daily waves
(``_entry_wave``) -- never the whole base in an afternoon, because a sending
domain that mails two hundred half-forgotten addresses at once is a domain
whose password resets land in spam.

``LIFECYCLE_MAIL`` is the switch: ``off`` (nothing is queued or sent), ``dry``
(everything is worked out and logged, nothing is sent or marked) and ``on``.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.security import is_guest
from app.models.analysis import Analysis
from app.models.lifecycle import (
    STATE_FAILED,
    STATE_PENDING,
    STATE_SENT,
    STATE_SKIPPED,
    LifecycleMail,
)
from app.models.order import ORDER_REFUNDED, Order
from app.models.user import (
    TIER_ADMIN,
    TIER_COACH,
    TIER_ENTHUSIAST,
    TIER_FULL,
    TIER_STARTER,
    PlanLapse,
    User,
    tier_limit,
)
from app.services import analytics, email_layout, newsletter, notify, pricing, result_gating
from app.services.changelog.parser import get_entries as changelog_entries

logger = structlog.get_logger()

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content" / "email" / "lifecycle"

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS

HELP = "help"      # no price in it: how to film, what went wrong, "tell us"
OFFER = "offer"    # news, a nudge back, anything with a price

# How often the sweep runs (services/tier_grants.grant_sweeper_loop). Half an
# hour (Artur, 2026-12-03): the welcome is due fifteen minutes after a sign-up,
# so it lands fifteen to forty-five minutes after it.
SWEEP_EVERY_S = 30 * 60

# ---- the guards, as numbers -------------------------------------------------
SPACING_MS = 3 * DAY_MS             # between two letters nobody asked for
QUIET_AFTER_PURCHASE_MS = 7 * DAY_MS
DAILY_CAP = 60                      # Resend's free tier is 100 a day; the rest is
#                                     for receipts, resets and "your report is ready"
ENTRY_PER_DAY = 40                  # the existing base, per day
DIGEST_PER_DAY = 40                 # the monthly letter, per day: room left for the event letters
DIGEST_LAST_DAY = 20                # no "what changed last month" after the 20th
# The first issue (January 2027) also covers November, when the big changes
# this letter is for began (Artur, 2026-12-04).
DIGEST_FIRST = ("2027-01", "2026-11-01")
PER_SWEEP = 20                      # and never a burst: the provider allows two a second
SEND_GAP_S = 0.6
SEND_WINDOW_UTC = (14, 2)           # 14:00-02:00 UTC: morning to evening in North
#                                     America, the evening in Europe
STALE_EVENT_MS = 2 * DAY_MS         # "welcome" three days late is not a welcome
STALE_MS = 14 * DAY_MS
PAUSE_FAILED = 5                    # this many refused in a day, and a fifth of
PAUSE_SHARE = 0.2                   # everything tried: stop and let a person look

PAID = (TIER_ENTHUSIAST, TIER_FULL)


@dataclass(frozen=True)
class Letter:
    kind: str
    cls: str = HELP
    # Answers something the person did a moment ago: goes at once, outside the
    # sending hours and the spacing rule.
    event: bool = False


LETTERS: dict[str, Letter] = {letter.kind: letter for letter in (
    # -- a new account ------------------------------------------------------
    Letter("welcome", event=True),             # no clip yet | report | failed
    Letter("fail_help", event=True),           # an hour after a failed analysis
    Letter("fail_reply"),                      # three days on: "send us the clip"
    Letter("noclip_3d", cls=OFFER),
    Letter("reshoot_7d", cls=OFFER),
    # -- a purchase ---------------------------------------------------------
    Letter("unlock_thanks", event=True),
    Letter("review_ordered", event=True),
    Letter("plan_welcome", event=True),        # enthusiast | full
    Letter("paid_no_clip"),
    Letter("paid_checkin"),
    Letter("review_unused"),
    # -- the accounts that were here before the letters ----------------------
    Letter("entry_review"),
    Letter("entry_payer"),
    Letter("entry_lapsed", cls=OFFER),
    Letter("entry_many", cls=OFFER),
    Letter("entry_one", cls=OFFER),
    Letter("entry_no_clip", cls=OFFER),
    # -- the big changes, once a month (content/changelog, ``major: yes``) ----
    Letter("digest", cls=OFFER),
)}

ENTRY_KINDS = tuple(k for k in LETTERS if k.startswith("entry_"))
# Most valuable first; the rest of the base goes newest first.
ENTRY_PRIORITY = {"entry_review": 0, "entry_payer": 1, "entry_lapsed": 2}

REVIEW_PLANS = {
    "notes": ("Coach Notes", "within 72 hours"),
    "expert": ("your Expert Review", "within five days"),
    "expert_recheck": ("your follow-up review", "within five days"),
}

# The finding the paywall card names, in the words the app uses for it.
FINDING_LABELS = {
    "knee_at_bdc": "Knee at the bottom of the stroke", "knee_at_tdc": "Knee at the top of the stroke",
    "hip_at_tdc": "Hip at the top of the stroke", "trunk_angle": "Trunk angle",
    "elbow_angle": "Elbow angle", "shoulder_angle": "Shoulder angle",
    "forearm_tilt": "Forearm tilt", "trunk_lean": "Trunk lean", "cadence": "Cadence",
    "overstride": "Overstride", "knee_flexion": "Knee flexion",
    "saddle_too_low": "Saddle height", "saddle_too_high": "Saddle height",
    "heel_strike": "Foot strike", "vertical_oscillation": "Vertical oscillation",
}


# What changed in the report lately, said for the sport the reader films.
SPORT_NEWS = {
    "bike": "**Saddle changes in millimeters** wherever the report asks for one",
    "run": "**Run scores no longer lose points for a fast stride**",
}


def mode() -> str:
    return settings.lifecycle_mail if settings.lifecycle_mail in ("off", "dry", "on") else "off"


def now_ms() -> int:
    return int(time.time() * 1000)


# --------------------------------------------------------------------------
# Who may be written to
# --------------------------------------------------------------------------
# Addresses that cannot take a letter. Resend, 2026-12-04..07: 9 of the first
# 126 letters bounced (7%; a provider starts to worry at 4%), every one a
# sign-up nobody confirms: gmail names under 6 characters (gmail gives none),
# a one-letter yahoo, a 10-minute mailbox, a domain with a null MX, one of our
# own. Asked before every letter; a DNS failure is not the address's fault,
# so it lets the letter go and is not remembered.
_MIN_LOCAL = {"gmail.com": 6, "googlemail.com": 6, "yahoo.com": 4}
_DISPOSABLE_MX = (
    "10minutemail", "mailinator", "guerrillamail", "sharklasers", "yopmail", "temp-mail",
    "tempmail", "trashmail", "dispostable", "maildrop", "getnada", "mohmal", "emailondeck",
)
_domain_ok: dict[str, bool] = {}


def address_shape_ok(email: str | None) -> bool:
    local, _, domain = (email or "").strip().lower().rpartition("@")
    if not local or not domain or domain == "getflapp.com":
        return False
    need = _MIN_LOCAL.get(domain)
    return not (need and len(local.split("+")[0].replace(".", "")) < need)


async def domain_takes_mail(domain: str) -> bool:
    if os.environ.get("LIFECYCLE_MX_CHECK", "1") == "0":
        return True
    if domain in _domain_ok:
        return _domain_ok[domain]
    try:
        import dns.asyncresolver
        import dns.resolver
    except ImportError:
        return True
    try:
        answer = await dns.asyncresolver.resolve(domain, "MX", lifetime=4)
        hosts = [str(r.exchange).rstrip(".").lower() for r in answer]
        ok = any(hosts) and not any(d in h for h in hosts for d in _DISPOSABLE_MX)
    except dns.resolver.NXDOMAIN:
        ok = False
    except dns.resolver.NoAnswer:
        ok = True          # no MX record: mail goes to the A record (RFC 5321)
    except Exception:
        return True
    _domain_ok[domain] = ok
    return ok


async def deliverable(email: str | None) -> bool:
    return address_shape_ok(email) and await domain_takes_mail((email or "").strip().lower().rpartition("@")[2])


def reachable(user: Any) -> bool:
    """An address a letter can go to at all: a person's, and not one that said stop."""
    return bool(
        user is not None
        and getattr(user, "email", None)
        and not getattr(user, "news_opt_out", False)
        and getattr(user, "tier", None) != TIER_ADMIN
        and not newsletter.is_test_address(user.email)
    )


# --------------------------------------------------------------------------
# The queue
# --------------------------------------------------------------------------
async def queue(
    db: AsyncSession, user_id: int, kind: str, *, ref: str = "",
    delay_ms: int = 0, now: int | None = None,
) -> bool:
    """Put one letter in line. False when it was already there, or the switch is off.

    Does not commit: the caller's transaction owns the row, so a sign-up that
    rolls back takes its welcome with it.
    """
    if mode() == "off" or kind not in LETTERS:
        return False
    at = now if now is not None else now_ms()
    exists = await db.scalar(
        select(LifecycleMail.id).where(
            LifecycleMail.user_id == user_id, LifecycleMail.kind == kind,
            LifecycleMail.ref == ref[:64],
        )
    )
    if exists:
        return False
    try:
        async with db.begin_nested():
            db.add(LifecycleMail(
                user_id=user_id, kind=kind, ref=ref[:64], created_at_ms=at,
                due_at_ms=at + delay_ms, state=STATE_PENDING,
            ))
    except IntegrityError:
        return False      # two requests raced; the unique key kept one
    return True


async def _session():
    from app.core.db import SessionLocal

    return SessionLocal()


async def on_signup(db: AsyncSession, user: User) -> None:
    """A new account: the welcome, fifteen minutes on, says what the account
    looks like by then (a report, a failed clip, or nothing yet)."""
    if is_guest(user):
        return        # made by a coach order; services/guest.py writes to them
    await queue(db, user.id, "welcome", delay_ms=15 * 60_000)


async def note_failure(user_id: int | None) -> None:
    """An analysis failed or would not publish a score. Help in an hour, a
    personal offer to look at the clip in three days -- each only if no good
    analysis has arrived by then."""
    if not user_id or mode() == "off":
        return
    at = now_ms()
    week = datetime.fromtimestamp(at / 1000, timezone.utc).strftime("%G-%V")
    async with await _session() as db:
        await queue(db, user_id, "fail_help", ref=week, delay_ms=HOUR_MS, now=at)
        await queue(db, user_id, "fail_reply", delay_ms=3 * DAY_MS, now=at)
        await db.commit()


async def on_sale(sale: dict[str, Any]) -> None:
    """A payment arrived (billing webhook, first delivery only)."""
    if mode() == "off" or not sale.get("user_id") or sale.get("guest"):
        return
    uid, plan = int(sale["user_id"]), str(sale.get("plan") or "")
    at = now_ms()
    async with await _session() as db:
        if sale.get("mode") == "subscription":
            tier = str(sale.get("tier") or "")
            if tier in PAID:
                await queue(db, uid, "plan_welcome", ref=tier, now=at)
                await queue(db, uid, "paid_no_clip", ref=tier, delay_ms=3 * DAY_MS, now=at)
                if sale.get("credit_granted"):
                    await queue(db, uid, "review_unused", ref=tier, delay_ms=14 * DAY_MS, now=at)
        elif plan == "unlock":
            await queue(db, uid, "unlock_thanks", ref=str(sale.get("analysis_client_id") or ""), now=at)
        elif plan in REVIEW_PLANS:
            await queue(db, uid, "review_ordered",
                        ref=f"{plan}:{sale.get('analysis_client_id') or ''}", now=at)
        await db.commit()


# --------------------------------------------------------------------------
# What the database says about one account
# --------------------------------------------------------------------------
_SCORED = (Analysis.score.is_not(None), Analysis.athlete_id.is_(None))


async def _scored_count(db: AsyncSession, user_id: int) -> int:
    return int(await db.scalar(
        select(func.count()).select_from(Analysis).where(Analysis.user_id == user_id, *_SCORED)
    ) or 0)


async def _any_analysis_after(db: AsyncSession, user_id: int, after_ms: int, *, scored: bool) -> bool:
    cond = [Analysis.user_id == user_id, Analysis.created_at_ms > after_ms]
    if scored:
        cond += list(_SCORED)
    return bool(await db.scalar(select(Analysis.id).where(*cond).limit(1)))


async def _latest_scored(db: AsyncSession, user_id: int) -> Analysis | None:
    return (await db.execute(
        select(Analysis).where(Analysis.user_id == user_id, *_SCORED)
        .order_by(Analysis.created_at_ms.desc()).limit(1)
    )).scalar_one_or_none()


async def _has_row(db: AsyncSession, user_id: int, kinds: tuple[str, ...], states: tuple[str, ...] | None = None) -> bool:
    cond = [LifecycleMail.user_id == user_id, LifecycleMail.kind.in_(kinds)]
    if states:
        cond.append(LifecycleMail.state.in_(states))
    return bool(await db.scalar(select(LifecycleMail.id).where(*cond).limit(1)))


def sport_word(sport: str | None) -> str:
    return {"bike": "ride", "run": "run"}.get(sport or "", "clip")


TOP_SCORE = 100   # nothing left to raise
GRADE_A = 90      # an A: "Worth a look", never "Fix first" (grade-a rule, 2026-12-03)


def band(score) -> str:
    """Where a score sits for the letters: "top" (100), "a" (90-99) or "fix"."""
    try:
        n = int(score)
    except (TypeError, ValueError):
        return "fix"
    return "top" if n >= TOP_SCORE else "a" if n >= GRADE_A else "fix"


def score_lines(score) -> dict[str, str]:
    """The lines of the report letters that depend on the score. A rider at
    100 was told "here is how to raise it" and "what to fix first" (Nuno,
    2026-12-14: "If it's 100 out of 100 and don't need to raise nothing")."""
    b = band(score)
    if b == "top":
        return {
            "subject_next": "Here is how to keep it",
            "preheader_next": "with what is already right",
            "report_line": "That is the top of the scale. The report shows what is already right, "
                           "so you know what to keep.",
            "steps": "1. Note what the report says is already right\n"
                     "2. Film again after any change to the bike, the shoes or the fit\n"
                     "3. Film again when a new training block starts and see whether the score held",
            "reshoot_subject": "A week on: still at {score}?",
            "reshoot_title": "Is it still {score}?",
            "reshoot_line": "A score holds while nothing changes. A new saddle, new shoes, a fit or a hard "
                            "block of training can move it, and a second clip shows whether it held.",
        }
    first = ("1. Read what the report says is left and whether it is worth a change" if b == "a"
             else "1. Read the change the report puts first and make it")
    return {
        "subject_next": "Here is what is left" if b == "a" else "Here is how to raise it",
        "preheader_next": "with what is left between you and 100" if b == "a"
                          else "with the one change to make first",
        "report_line": ("That is an A, close to the top. The report shows what is left between you and 100."
                        if b == "a" else "The report is waiting for you, with what to fix first and how."),
        "steps": f"{first}\n2. Ride or run with it for a week\n"
                 "3. Film again from the same side and see whether the score moved",
        "reshoot_subject": "A week on: did the change work?",
        "reshoot_title": "Did the change work?",
        "reshoot_line": "If you worked on it, a second clip shows whether it moved: the new score, "
                        "and which angles changed.",
    }


def finding_line(row: Analysis | None) -> str:
    """One sentence naming the finding the report leads with, never its value:
    the number is what a report is for, and for a free reader it is behind the
    lock (result_gating.lock_summary)."""
    if row is None or not isinstance(row.result, dict):
        return ""
    worst = result_gating.lock_summary(row.result).get("worst") or {}
    metric = str(worst.get("metric") or "")
    if not metric:
        return ""
    label = FINDING_LABELS.get(metric) or str(worst.get("label") or metric).replace("_", " ").capitalize()
    return f"The first thing it flagged: **{label}**."


# --------------------------------------------------------------------------
# Links
# --------------------------------------------------------------------------
def url(path: str, campaign: str) -> str:
    """A link into Flapp that says which letter it came from. The tags go
    before the ``#``: a fragment never reaches the server or the analytics."""
    head, sep, frag = path.partition("#")
    tags = f"utm_source=email&utm_medium=lifecycle&utm_campaign={campaign}"
    return f"{notify.base_url()}{head}{'&' if '?' in head else '?'}{tags}{sep}{frag}"


def unsubscribe_url(user_id: int) -> str:
    token = notify.unsubscribe_token(user_id, "news")
    return f"{notify.base_url()}/unsubscribe?u={user_id}&t={token}&list=news"


FOOTER = (
    "You are getting this because you have a Flapp account. "
    "Flapp is operated by Clariva, {address}.\n"
    "Don't want these emails? [Unsubscribe]({unsubscribe}). "
    "Mail about your own analyses and purchases keeps coming."
)


# --------------------------------------------------------------------------
# Templates: content/email/lifecycle/<name>.md
# --------------------------------------------------------------------------
_SLOT = re.compile(r"\{\{\s*([a-z_]+)\s*\}\}")
_cache: dict[str, tuple[dict[str, str], str]] = {}


def load_template(name: str) -> tuple[dict[str, str], str]:
    if name not in _cache:
        raw = (CONTENT_DIR / f"{name}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
        meta: dict[str, str] = {}
        body = raw
        if raw.startswith("---\n"):
            head, _, body = raw[4:].partition("\n---\n")
            for line in head.splitlines():
                key, sep, val = line.partition(":")
                if sep:
                    meta[key.strip().lower()] = val.strip()
        if not meta.get("subject"):
            raise ValueError(f"lifecycle template {name}: no subject")
        _cache[name] = (meta, body.strip())
    return _cache[name]


def _fill(text: str, ctx: dict[str, str]) -> str:
    """Every slot must be given: a letter that says ``{{score}}`` to a customer
    is worse than a letter that was not sent."""
    return _SLOT.sub(lambda m: str(ctx[m.group(1)]), text)


def render(name: str, ctx: dict[str, str], *, unsubscribe: str) -> tuple[str, str, str]:
    """(subject, text, html) of one letter for one person."""
    meta, body = load_template(name)
    footer = FOOTER.format(address=settings.mail_address, unsubscribe=unsubscribe)
    full = dict(ctx)
    full.setdefault("app_url", url("/app", name))
    full.setdefault("history_url", url("/app#history", name))
    full.setdefault("pricing_url", url("/app#pricing", name))
    full.setdefault("examples_url", url("/examples", name))
    full.setdefault("unlock_price", pricing.money(pricing.UNLOCK_AMOUNT))
    full.setdefault("plan_price", pricing.headline_price("enthusiast"))
    full.setdefault("plan_clips", str(tier_limit(TIER_ENTHUSIAST)[0]))
    subject = _fill(meta["subject"], full)
    markup = _fill(body, full)
    pre = _fill(meta["preheader"], full) if meta.get("preheader") else None
    # Every letter wears the house layout (Artur, 2026-12-03): the ones that
    # ask for a reply too.
    text, html = email_layout.render(
        markup, kicker=meta.get("kicker") or "Run & bike technique",
        preheader=pre, footer=footer,
    )
    return subject, text, html


TEMPLATES = (
    "welcome_no_clip", "welcome_report", "welcome_failed", "fail_help", "fail_reply",
    "noclip_3d", "reshoot_7d", "unlock_thanks", "review_ordered",
    "plan_welcome_enthusiast", "plan_welcome_full", "paid_no_clip", "paid_checkin",
    "review_unused", "entry_payer", "entry_lapsed", "entry_many", "entry_one", "entry_no_clip",
    "digest",
)


def next_report_offer(name: str, *, top: bool = False) -> str:
    """The way on from a first free report, with what it costs and why it is
    worth it (Daria's read, 2026-12-03: the letter that says "film again" must
    say where and for how much). Only for accounts that take offers: with it
    the welcome would be an offer, and the ones who declined still get the
    welcome."""
    card = pricing.CARD_BY_ID["enthusiast"]
    year = next((p.amount for p in card.prices if p.interval == "year"), None)
    year_line = (f" A single session with a bike fitter or a running coach usually costs more "
                 f"than a year of Enthusiast ({pricing.money(year)})." if year else "")
    lead = ("Your second clip shows whether it holds." if top
            else "Your second clip is where you see progress.")
    return (
        f"**{lead}** Its score is free, and the full report "
        f"opens for {pricing.money(pricing.UNLOCK_AMOUNT)}. Enthusiast at "
        f"{pricing.headline_price('enthusiast')} a month opens every report, {tier_limit(TIER_ENTHUSIAST)[0]} "
        f"clips a month, with the overlay video and before and after for every angle."
        f"{year_line} [See the plans]({url('/app#pricing', name)})"
    )


def sample_context(name: str) -> dict[str, str]:
    """A believable reader for a template: the preview page, the sample send
    and the test that every slot in every letter is filled."""
    return {
        "sport_word": "ride", "score": "78",
        "finding_line": "The first thing it flagged: **Knee at the bottom of the stroke**.",
        "sport_news": SPORT_NEWS["bike"],
        "report_url": url("/app#history=sample", name),
        "what": "Coach Notes", "when": "within 72 hours",
        "offer_line": next_report_offer(name) if name == "welcome_report" else "",
        **{k: v.format(score=78) for k, v in score_lines(78).items()},
        # the monthly letter, for a rider whose last ride came before a score change
        "subject_line": "Your last ride was scored before these changes", "period": "November and December",
        "rescore_line": ("Your last ride scored **78** on 12 November, before these changes. "
                         "A new clip from the same side shows where you stand now."),
        "items": "\n\n".join(f"## {e.title}\n\n{(e.email or e.summary).rstrip('.')}." for e in
                              digest_entries("2026-11-01", "2027-01-01") if "run" not in e.audience),
        "preheader_line": "A hip closed past its range now costs points, and the saddle card gives millimeters",
        "cta": f"[Film a new clip]({url('/app', name)})", "changelog_url": url("/changelog", name),
        "review_line": ("**Your plan includes an Expert Review.** Pick your best clip in the app "
                        "and a coach writes back within five days." if name.endswith("_full") else ""),
    }


# --------------------------------------------------------------------------
# The rules: asked again at the moment of sending
# --------------------------------------------------------------------------
SEND, SKIP, WAIT = "send", "skip", "wait"


async def _report_ctx(db: AsyncSession, user: User, name: str) -> dict[str, str] | None:
    row = await _latest_scored(db, user.id)
    if row is None:
        return None
    lines = {k: v.format(score=row.score) for k, v in score_lines(row.score).items()}
    return {
        "sport_word": sport_word(row.sport),
        "score": str(row.score),
        # At 100 there is no finding to lead with: "the first thing it flagged"
        # would contradict the score.
        "finding_line": "" if band(row.score) == "top" else finding_line(row),
        "sport_news": SPORT_NEWS.get(row.sport or "", SPORT_NEWS["bike"]),
        "report_url": url(f"/app#history={row.client_id}", name),
        **lines,
    }


async def entry_kind(db: AsyncSession, user: User) -> str | None:
    """Where an existing account stands today, as the letter that meets it there."""
    if not reachable(user) or is_guest(user) or user.tier not in (TIER_STARTER, *PAID):
        return None
    if (user.expert_credits or 0) > 0:
        return "entry_review"
    if user.tier in PAID:
        return "entry_payer"
    if await db.get(PlanLapse, user.id) is not None:
        return "entry_lapsed"
    scored = await _scored_count(db, user.id)
    if scored >= 2:
        return "entry_many"
    return "entry_one" if scored == 1 else "entry_no_clip"


async def decide(db: AsyncSession, user: User, row: LifecycleMail) -> tuple[str, str, dict[str, str]]:
    """(SEND, template, context) or (SKIP, reason, {}) for one queued letter."""
    kind = row.kind

    if kind == "welcome":
        ctx = await _report_ctx(db, user, "welcome_report")
        if ctx:
            ctx["offer_line"] = (next_report_offer("welcome_report", top=band(ctx["score"]) == "top")
                                 if newsletter.gets_offers(user) else "")
            return SEND, "welcome_report", ctx
        if await _has_row(db, user.id, ("fail_help",)):
            return SEND, "welcome_failed", {}
        return SEND, "welcome_no_clip", {}

    if kind in ("fail_help", "fail_reply"):
        if await _any_analysis_after(db, user.id, row.created_at_ms, scored=True):
            return SKIP, "recovered", {}
        if kind == "fail_help":
            # The welcome already was the help, if it went out about this failure.
            covered = await db.scalar(select(LifecycleMail.id).where(
                LifecycleMail.user_id == user.id, LifecycleMail.kind == "welcome",
                LifecycleMail.note == "welcome_failed",
                LifecycleMail.sent_at_ms > row.created_at_ms - 3 * DAY_MS,
            ).limit(1))
            if covered:
                return SKIP, "welcome covered it", {}
        return SEND, kind, {}

    if kind == "noclip_3d":
        if await _any_analysis_after(db, user.id, 0, scored=False):
            return SKIP, "has a clip", {}
        return SEND, kind, {}

    if kind == "reshoot_7d":
        if user.tier != TIER_STARTER:
            return SKIP, "on a plan", {}
        if await _scored_count(db, user.id) != 1:
            return SKIP, "filmed again", {}
        ctx = await _report_ctx(db, user, kind)
        return (SEND, kind, ctx) if ctx else (SKIP, "no report", {})

    if kind == "unlock_thanks":
        target = f"/app#history={row.ref}" if row.ref else "/app#history"
        return SEND, kind, {"report_url": url(target, kind)}

    if kind == "review_ordered":
        plan = row.ref.partition(":")[0]
        what, when = REVIEW_PLANS.get(plan, REVIEW_PLANS["notes"])
        return SEND, kind, {"what": what, "when": when}

    if kind == "plan_welcome":
        if user.tier != row.ref or row.ref not in PAID:
            return SKIP, "plan changed", {}
        review = ("**Your plan includes an Expert Review.** Pick your best clip in the app "
                  "and a coach writes back within five days."
                  if (user.expert_credits or 0) > 0 else "")
        return SEND, f"plan_welcome_{row.ref}", {"review_line": review}

    if kind == "paid_no_clip":
        if user.tier not in PAID:
            return SKIP, "plan ended", {}
        if await _any_analysis_after(db, user.id, row.created_at_ms, scored=False):
            return SKIP, "has a clip", {}
        review = ("Your Expert Review is already paid for, too: the coach needs one clip to start."
                  if (user.expert_credits or 0) > 0 else "")
        return SEND, kind, {"review_line": review}

    if kind == "paid_checkin":
        return (SEND, kind, {}) if user.tier in PAID else (SKIP, "plan ended", {})

    if kind in ("review_unused", "entry_review"):
        return (SEND, "review_unused", {}) if (user.expert_credits or 0) > 0 else (SKIP, "review used", {})

    if kind == "digest":
        _key, since, until, period = digest_issue(row.created_at_ms)
        entries = await digest_for(db, user, since, until)
        if not entries:
            return SKIP, "nothing for them", {}
        return SEND, kind, await _digest_ctx(db, user, entries, period)

    if kind in ENTRY_KINDS:
        if await entry_kind(db, user) != kind:
            return SKIP, "moved on", {}
        if kind in ("entry_one", "entry_many"):
            ctx = await _report_ctx(db, user, kind)
            return (SEND, kind, ctx) if ctx else (SKIP, "no report", {})
        return SEND, kind, {}

    return SKIP, "unknown kind", {}


# --------------------------------------------------------------------------
# The guards every letter passes
# --------------------------------------------------------------------------
def in_send_window(at_ms: int) -> bool:
    hour = datetime.fromtimestamp(at_ms / 1000, timezone.utc).hour
    start, end = SEND_WINDOW_UTC
    return hour >= start or hour < end


async def _gate(db: AsyncSession, user: User | None, row: LifecycleMail, now: int) -> tuple[str, str]:
    """(SEND | SKIP | WAIT, why). SKIP is final; WAIT is asked again next sweep."""
    letter = LETTERS.get(row.kind)
    if letter is None:
        return SKIP, "unknown kind"
    if user is None or not reachable(user):
        return SKIP, "not reachable"
    if is_guest(user):
        return SKIP, "guest account"
    if not await deliverable(user.email):
        return SKIP, "address takes no mail"
    if letter.cls == OFFER and not newsletter.is_recipient(user):
        return SKIP, "left the offers box empty"
    if now - row.due_at_ms > (STALE_EVENT_MS if letter.event else STALE_MS):
        return SKIP, "stale"
    if letter.event:
        return SEND, ""
    if not in_send_window(now):
        return WAIT, "outside sending hours"
    # Counted against every letter that went, the ones that answered an
    # action too: a welcome on Monday is a reason to hold a nudge till Thursday.
    recent = await db.scalar(
        select(func.max(LifecycleMail.sent_at_ms)).where(
            LifecycleMail.user_id == user.id, LifecycleMail.state == STATE_SENT,
        )
    )
    if recent and now - recent < SPACING_MS:
        return WAIT, "another letter went this week"
    if letter.cls == OFFER:
        bought = await db.scalar(
            select(func.max(Order.created_at_ms)).where(
                Order.user_id == user.id, Order.status != ORDER_REFUNDED,
                (Order.amount_total.is_(None)) | (Order.amount_total > 0),
            )
        )
        if bought and now - bought < QUIET_AFTER_PURCHASE_MS:
            return WAIT, "quiet after a purchase"
    return SEND, ""


# --------------------------------------------------------------------------
# The sweep
# --------------------------------------------------------------------------
async def _scan(db: AsyncSession, now: int) -> int:
    """Queue what no single event announces: time passing with nothing done."""
    queued = 0
    # Three days after the welcome, still no clip.
    rows = (await db.execute(
        select(LifecycleMail.user_id).where(
            LifecycleMail.kind == "welcome", LifecycleMail.state == STATE_SENT,
            LifecycleMail.created_at_ms <= now - 3 * DAY_MS,
            LifecycleMail.created_at_ms >= now - 14 * DAY_MS,
        )
    )).scalars().all()
    for uid in rows:
        if not await _any_analysis_after(db, uid, 0, scored=False):
            queued += await queue(db, uid, "noclip_3d", now=now)

    # A week after the only report. Only for a report made since the account
    # was first written to: an older one is what the entry letter is about.
    week = (await db.execute(
        select(Analysis.user_id, func.max(Analysis.created_at_ms), func.count())
        .where(*_SCORED).group_by(Analysis.user_id)
        .having(func.count() == 1,
                func.max(Analysis.created_at_ms) <= now - 7 * DAY_MS,
                func.max(Analysis.created_at_ms) >= now - 21 * DAY_MS)
    )).all()
    for uid, last_ms, _n in week:
        anchor = await db.scalar(
            select(func.min(LifecycleMail.created_at_ms)).where(
                LifecycleMail.user_id == uid,
                LifecycleMail.kind.in_(("welcome", *ENTRY_KINDS)),
            )
        )
        if anchor is not None and last_ms > anchor - HOUR_MS:
            queued += await queue(db, uid, "reshoot_7d", now=now)

    # Three days after the first report on a plan.
    paid = (await db.execute(
        select(LifecycleMail.user_id, LifecycleMail.created_at_ms).where(
            LifecycleMail.kind == "plan_welcome", LifecycleMail.state == STATE_SENT,
            LifecycleMail.created_at_ms >= now - 45 * DAY_MS,
        )
    )).all()
    for uid, since in paid:
        first = await db.scalar(
            select(func.min(Analysis.created_at_ms)).where(
                Analysis.user_id == uid, Analysis.created_at_ms > since, *_SCORED,
            )
        )
        if first and now - first >= 3 * DAY_MS:
            queued += await queue(db, uid, "paid_checkin", now=now)
    return queued


async def _base_candidates(db: AsyncSession) -> list[tuple[User, str]]:
    """Accounts that were here before the letters and have not been placed yet,
    each with the entry letter that fits it, most valuable first."""
    # Any letter queued or sent means the account is already on the map: it
    # signed up, bought or hit a failure since the letters began, and the rules
    # for that are talking to it. Only an account nothing has been said to is
    # placed here -- including one whose welcome went stale unsent.
    placed = select(LifecycleMail.user_id).where(
        LifecycleMail.state.in_((STATE_PENDING, STATE_SENT)),
    )
    # A skipped entry row is a decision too ("left the box empty").
    decided = select(LifecycleMail.user_id).where(LifecycleMail.kind.in_(ENTRY_KINDS))
    users = (await db.execute(
        select(User).where(User.id.not_in(placed), User.id.not_in(decided))
        .order_by(User.created_at.desc())
    )).scalars().all()
    out: list[tuple[User, str]] = []
    for user in users:
        kind = await entry_kind(db, user)
        if kind:
            out.append((user, kind))
    out.sort(key=lambda p: ENTRY_PRIORITY.get(p[1], 9))   # stable: newest first inside a rank
    return out


async def _entry_wave(db: AsyncSession, now: int) -> int:
    """Today's share of the existing base."""
    used = int(await db.scalar(
        select(func.count()).select_from(LifecycleMail).where(
            LifecycleMail.kind.in_(ENTRY_KINDS), LifecycleMail.state.in_((STATE_PENDING, STATE_SENT)),
            LifecycleMail.created_at_ms > now - DAY_MS,
        )
    ) or 0)
    room = ENTRY_PER_DAY - used
    if room <= 0:
        return 0
    queued = 0
    for user, kind in await _base_candidates(db):
        if LETTERS[kind].cls == OFFER and not newsletter.is_recipient(user):
            # Written down, so the account is not weighed again every sweep.
            db.add(LifecycleMail(
                user_id=user.id, kind=kind, ref="", created_at_ms=now, due_at_ms=now,
                state=STATE_SKIPPED, note="left the offers box empty",
            ))
            continue
        if queued >= room:
            break
        queued += await queue(db, user.id, kind, now=now)
    return queued


# --------------------------------------------------------------------------
# The monthly letter: the big changes (Artur, 2026-12-04: "once a month")
# --------------------------------------------------------------------------
def digest_issue(now: int) -> tuple[str, str, str, str]:
    """(issue "YYYY-MM", first day covered, first day not covered, what the
    period is called) for the month ``now`` falls in, Vancouver time. The
    issue of month M covers the changes of month M-1."""
    today = datetime.fromtimestamp(now / 1000, tz=LOCAL_TZ).date()
    until = today.replace(day=1)
    prev = (until - timedelta(days=1)).replace(day=1)
    key = until.strftime("%Y-%m")
    since = date.fromisoformat(DIGEST_FIRST[1]) if key == DIGEST_FIRST[0] else prev
    months = []
    d = since
    while d < until:
        months.append(d.strftime("%B"))
        d = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    return key, since.isoformat(), until.isoformat(), " and ".join(months)


def digest_entries(since: str, until: str) -> list[Any]:
    return [e for e in changelog_entries() if e.major and since <= e.date < until]


async def _sports(db: AsyncSession, user_id: int) -> set[str]:
    return {s for s in (await db.execute(
        select(Analysis.sport).where(Analysis.user_id == user_id, Analysis.athlete_id.is_(None)).distinct()
    )).scalars() if s}


async def digest_for(db: AsyncSession, user: User, since: str, until: str) -> list[Any]:
    """The big changes this person has a stake in: their sports (or everyone's
    when they never filmed), and only what changed after they joined."""
    sports = await _sports(db, user.id)
    if user.tier == TIER_COACH:
        sports.add("coaches")
    joined = user.created_at.date().isoformat() if getattr(user, "created_at", None) else ""
    return [e for e in digest_entries(since, until)
            if e.date >= joined and ("everyone" in e.audience or sports & set(e.audience))]


async def _digest_ctx(db: AsyncSession, user: User, entries: list[Any], period: str) -> dict[str, str]:
    items = "\n\n".join(f"## {e.title}\n\n{(e.email or e.summary).rstrip('.')}." for e in entries)
    rescore, subject = "", f"New in Flapp: {entries[0].title}"
    last = await _latest_scored(db, user.id)
    if last is not None:
        changed = [e.date for e in entries if e.rescores
                   and ("everyone" in e.audience or (last.sport or "") in e.audience)]
        taken = datetime.fromtimestamp(last.created_at_ms / 1000, tz=LOCAL_TZ).date()
        if changed and taken.isoformat() < max(changed):
            word = sport_word(last.sport)
            rescore = (f"Your last {word} scored **{last.score}** on {taken.day} {taken.strftime('%B')}, "
                       f"before these changes. A new clip from the same side shows where you stand now.")
            subject = f"Your last {word} was scored before these changes"
    cta = "Film a new clip" if rescore else "Open Flapp"
    return {
        "subject_line": subject, "period": period, "items": items, "rescore_line": rescore,
        "preheader_line": (entries[0].email or entries[0].summary).rstrip("."),
        "cta": f"[{cta}]({url('/app', 'digest')})", "changelog_url": url("/changelog", "digest"),
    }


async def _digest_wave(db: AsyncSession, now: int) -> int:
    """Today's share of this month's letter. Queued a day's worth at a time, so
    a new athlete's welcome is never stuck behind the whole list."""
    key, since, until, _period = digest_issue(now)
    day = datetime.fromtimestamp(now / 1000, tz=LOCAL_TZ).day
    if key < DIGEST_FIRST[0] or day > DIGEST_LAST_DAY or not digest_entries(since, until):
        return 0
    used = int(await db.scalar(
        select(func.count()).select_from(LifecycleMail).where(
            LifecycleMail.kind == "digest", LifecycleMail.ref == key,
            LifecycleMail.created_at_ms > now - DAY_MS,
        )
    ) or 0)
    room = DIGEST_PER_DAY - used
    if room <= 0:
        return 0
    done = select(LifecycleMail.user_id).where(LifecycleMail.kind == "digest", LifecycleMail.ref == key)
    users = (await db.execute(
        select(User).where(User.id.not_in(done)).order_by(User.created_at)
    )).scalars().all()
    queued = 0
    for user in users:
        if queued >= room:
            break
        if not reachable(user) or is_guest(user) or user.tier not in (TIER_STARTER, *PAID, TIER_COACH):
            continue
        why = ("left the offers box empty" if not newsletter.is_recipient(user)
               else "" if await digest_for(db, user, since, until) else "nothing for them")
        if why:
            # Written down, so the account is not weighed again every sweep.
            db.add(LifecycleMail(user_id=user.id, kind="digest", ref=key, created_at_ms=now,
                                 due_at_ms=now, state=STATE_SKIPPED, note=why))
            continue
        queued += await queue(db, user.id, "digest", ref=key, now=now)
    return queued


async def _paused(db: AsyncSession, now: int) -> bool:
    """Too many refused by the provider in a day: stop, and say so in the log."""
    rows = (await db.execute(
        select(LifecycleMail.state, func.count()).where(
            LifecycleMail.sent_at_ms > now - DAY_MS,
            LifecycleMail.state.in_((STATE_SENT, STATE_FAILED)),
        ).group_by(LifecycleMail.state)
    )).all()
    n = dict(rows)
    failed, tried = int(n.get(STATE_FAILED, 0)), int(n.get(STATE_FAILED, 0)) + int(n.get(STATE_SENT, 0))
    return failed >= PAUSE_FAILED and failed / max(tried, 1) >= PAUSE_SHARE


def _compose(user: User, name: str, ctx: dict[str, str]) -> tuple[str, str, str, dict[str, str]]:
    unsub = unsubscribe_url(user.id)
    subject, text, html = render(name, ctx, unsubscribe=unsub)
    headers = {
        "List-Unsubscribe": f"<{unsub}>",
        "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
    }
    return subject, text, html, headers


_dry_seen: set[int] = set()


async def _send_due(db: AsyncSession, now: int, *, dry: bool) -> int:
    sent_today = int(await db.scalar(
        select(func.count()).select_from(LifecycleMail).where(
            LifecycleMail.state == STATE_SENT, LifecycleMail.sent_at_ms > now - DAY_MS,
        )
    ) or 0)
    # A newsletter going out in daily batches shares the same 100 a day.
    sent_today += newsletter.sent_in_last_day(now / 1000)
    due = (await db.execute(
        select(LifecycleMail).where(
            LifecycleMail.state == STATE_PENDING, LifecycleMail.due_at_ms <= now,
        ).order_by(LifecycleMail.due_at_ms).limit(200)
    )).scalars().all()
    if due and not dry and await _paused(db, now):
        logger.error("LIFECYCLE_PAUSED", reason="too many letters refused by the provider today")
        return 0
    sent = 0
    for row in due:
        user = await db.get(User, row.user_id)
        verdict, why = await _gate(db, user, row, now)
        template, ctx = "", {}
        if verdict == SEND:
            verdict, template, ctx = await decide(db, user, row)
            why = template if verdict == SKIP else ""
        if verdict == SEND and (sent_today + sent >= DAILY_CAP or sent >= PER_SWEEP):
            verdict, why = WAIT, "daily cap"
        if dry:
            if row.id not in _dry_seen:
                _dry_seen.add(row.id)
                logger.info("LIFECYCLE_DRY", user_id=row.user_id, kind=row.kind,
                            would=verdict, template=template or None, why=why or None)
            continue
        if verdict == WAIT:
            continue
        if verdict == SKIP:
            row.state, row.note = STATE_SKIPPED, why[:80]
            continue
        # Marked before it leaves: a crash between the two loses one letter,
        # the other order would send one twice.
        row.state, row.note, row.sent_at_ms = STATE_SENT, template, now
        await db.commit()
        subject, text, html, headers = _compose(user, template, ctx)
        ok = await run_in_threadpool(
            notify.send_email, user.email, subject, text, html,
            sender=settings.lifecycle_from, reply_to=settings.lifecycle_reply_to, headers=headers,
        )
        await asyncio.sleep(SEND_GAP_S)
        if not ok:
            row.state = STATE_FAILED
            await db.commit()
            continue
        sent += 1
        analytics.capture_bg(
            analytics.person_id(user), "lifecycle_mail_sent",
            {"kind": row.kind, "template": template, "class": LETTERS[row.kind].cls},
        )
        logger.info("LIFECYCLE_SENT", user_id=user.id, kind=row.kind, template=template)
    await db.commit()
    return sent


async def tick(db: AsyncSession, now: int | None = None) -> dict[str, int]:
    """One sweep. Run every ``SWEEP_EVERY_S`` by the grant sweeper; safe to run more often."""
    current = mode()
    if current == "off":
        return {}
    at = now if now is not None else now_ms()
    queued = await _scan(db, at)
    if current == "on":
        queued += await _entry_wave(db, at)
        queued += await _digest_wave(db, at)
    await db.commit()
    sent = await _send_due(db, at, dry=current != "on")
    return {"queued": queued, "sent": sent}


# --------------------------------------------------------------------------
# What would happen: for the admin page and scripts/lifecycle.py
# --------------------------------------------------------------------------
async def plan(db: AsyncSession, now: int | None = None) -> dict[str, Any]:
    """The whole picture without sending anything: how the existing base falls
    on the map, what is queued, and what would go out right now."""
    at = now if now is not None else now_ms()
    base: dict[str, int] = {}
    held = 0
    for user, kind in await _base_candidates(db):
        if LETTERS[kind].cls == OFFER and not newsletter.is_recipient(user):
            held += 1
            continue
        base[kind] = base.get(kind, 0) + 1
    states = (await db.execute(
        select(LifecycleMail.kind, LifecycleMail.state, func.count())
        .group_by(LifecycleMail.kind, LifecycleMail.state)
    )).all()
    due = (await db.execute(
        select(LifecycleMail).where(
            LifecycleMail.state == STATE_PENDING, LifecycleMail.due_at_ms <= at,
        ).order_by(LifecycleMail.due_at_ms).limit(200)
    )).scalars().all()
    now_list = []
    for row in due:
        user = await db.get(User, row.user_id)
        verdict, why = await _gate(db, user, row, at)
        template = ""
        if verdict == SEND:
            verdict, template, _ctx = await decide(db, user, row)
            why = template if verdict == SKIP else ""
        now_list.append({"user_id": row.user_id, "kind": row.kind, "would": verdict,
                         "template": template or None, "why": why or None})
    return {
        "mode": mode(),
        "base_to_place": base,
        "base_held_no_offers": held,
        "base_days": -(-sum(base.values()) // ENTRY_PER_DAY) if base else 0,
        "queue": [{"kind": k, "state": s, "n": n} for k, s, n in states],
        "due_now": now_list,
        "sent": await history(db, at),
        "digest": _digest_plan(at),
    }


def _digest_plan(at: int) -> dict[str, Any]:
    """This month's issue as it stands: which big changes it is made of."""
    key, since, until, period = digest_issue(at)
    first = key >= DIGEST_FIRST[0]
    entries = digest_entries(since, until) if first else []
    return {"issue": key, "covers": period if first else None, "first_issue": DIGEST_FIRST[0],
            "entries": [{"date": e.date, "title": e.title, "audience": list(e.audience),
                         "rescores": e.rescores} for e in entries]}


LOCAL_TZ = ZoneInfo("America/Vancouver")   # the owner's day, as the analytics report counts it


async def history(db: AsyncSession, now: int | None = None, days: int = 14, log: int = 200) -> dict[str, Any]:
    """What went out (Artur, 2026-12-04: "who got which letter, when, and how
    many"): letters a day by template over ``days`` Vancouver days, and the
    latest ``log`` letters one by one. Read from our own table, so it is whole
    where PostHog is a floor (ad-blockers)."""
    at = now if now is not None else now_ms()
    since = at - days * DAY_MS
    rows = (await db.execute(
        select(LifecycleMail, User.email).join(User, User.id == LifecycleMail.user_id)
        .where(LifecycleMail.state.in_((STATE_SENT, STATE_FAILED)), LifecycleMail.sent_at_ms >= since)
        .order_by(LifecycleMail.sent_at_ms.desc())
    )).all()
    by_day: dict[str, dict[str, int]] = {}
    totals: dict[str, int] = {}
    entries = []
    for row, email in rows:
        when = datetime.fromtimestamp(row.sent_at_ms / 1000, tz=LOCAL_TZ)
        name = row.note or row.kind
        if row.state == STATE_SENT:
            day = by_day.setdefault(when.date().isoformat(), {})
            day[name] = day.get(name, 0) + 1
            totals[name] = totals.get(name, 0) + 1
        if len(entries) < log:
            entries.append({"at": when.strftime("%Y-%m-%d %H:%M"), "user_id": row.user_id, "email": email,
                            "template": name, "state": row.state})
    return {
        "days": days, "timezone": "America/Vancouver",
        "total": sum(totals.values()), "by_template": dict(sorted(totals.items(), key=lambda kv: -kv[1])),
        "by_day": dict(sorted(by_day.items(), reverse=True)), "log": entries,
    }


__all__ = [
    "HELP", "LETTERS", "OFFER", "TEMPLATES", "decide", "entry_kind", "load_template", "mode",
    "history", "note_failure", "on_sale", "on_signup", "plan", "queue", "reachable", "render",
    "sample_context", "tick", "url",
]
