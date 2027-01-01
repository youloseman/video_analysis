"""The price list: one definition, every consumer.

Prices used to exist as literal strings in four places -- the SPA's pricing
markup, the SPA's billing-period toggle (which rewrites the same numbers a
second time), the landing page, and the Terms of Service. That is how the
pricing footer came to advertise **USD** while the Terms promised **CAD**: a
~37% difference between the two documents a customer reads before paying, in
one of which we are the party making the promise. Anything that names a price
now reads it from here.

What this module is NOT: the authority on what a card is actually charged.
Stripe holds that, in the Price object behind each ``plan`` key (see
``settings.plan_price_map``). These amounts are the *display* copy, and the two
have to be moved together by hand when a price changes. ``/billing/plans``
reports, per price, whether its Stripe id is configured -- so the failure mode
of forgetting one is a plan that renders without a Buy button, rather than a
customer meeting an error at the end of checkout.

The rule that governs the feature lists: **a bullet is a promise the code
keeps.** A card may only claim what a paying customer receives today. The Full
tier advertised multi-bike profiles, a branded PDF report and an included
Expert Review while none of the three existed anywhere in the codebase, which
is a refund conversation waiting to be had. It is deliberately short here
instead; each bullet comes back the day it becomes true.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from app.models.user import TIER_ENTHUSIAST, TIER_FULL, tier_limit
from app.services.report_chat import CHAT_LIMITS

# Everything is priced in one currency, and it is stated in exactly one place.
CURRENCY = "usd"
CURRENCY_LABEL = "USD"

# Shown under the tier grid. Names the biller because the Stripe statement
# descriptor says Clariva, not Flapp -- an unrecognised line on a card
# statement is a chargeback in waiting.
FOOTNOTE = (
    f"Prices in {CURRENCY_LABEL} · cancel anytime · secure checkout by Stripe "
    f"· billed by Clariva"
)


@dataclass(frozen=True)
class Price:
    """One purchasable price on a card.

    ``plan`` is the checkout key the frontend posts to ``/billing/checkout``;
    it must exist in ``settings.plan_price_map``. The free tier has no plan
    key (nothing to buy), which is why it is optional.
    """

    amount: int                 # minor units, like Stripe reports them
    per: str                    # the small text beside the amount
    note: str                   # the sub-line under the price
    interval: str               # "month" | "year" | "once" | "forever"
    plan: str | None = None


@dataclass(frozen=True)
class Feature:
    """One bullet. ``on=False`` renders as a struck-through 'not included'."""

    text: str                   # may contain <b>, and only <b>
    on: bool = True
    note: str = ""              # the grey line under it
    # "year" / "month": the bullet is true on that billing period only (the
    # Full plan's included review is a yearly-plan promise).
    period: str | None = None
    new: bool = False


@dataclass(frozen=True)
class Card:
    id: str
    name: str
    tagline: str
    prices: tuple[Price, ...]
    features: tuple[Feature, ...]
    # "tier"   -> a subscription plan, matched against ``user.tier``
    # "addon"  -> a one-time purchase that grants no tier, sold on the pricing page
    # "single" -> a one-time purchase sold in context, never on the pricing page
    kind: str = "tier"
    tier: str | None = None
    badge: str | None = None
    # The landing page is static marketing and cannot know who is signed in, so
    # its buttons always point into the app. The SPA renders its own CTA from
    # the caller's tier (current-plan badge, Manage subscription, Checkout) and
    # ignores these two.
    cta_label: str = ""
    # The label on the monthly side when it should differ from cta_label.
    cta_label_month: str = ""
    cta_href: str = "/app#pricing"
    # Who the plan is for, as pills under its name ("Recommended for" Runner,
    # Cyclist), and the one-word version for the phone's three-column overview.
    fits: tuple[str, ...] = ()
    fits_lead: str = "Recommended for"
    fits_short: str = ""
    # The plan's bullets are what it ADDS to the one below it.
    plus_from: str = ""
    # The single line the phone's overview shows under the price.
    key: str = ""
    key_month: str = ""


# --------------------------------------------------------------------------
# The catalogue.
# --------------------------------------------------------------------------
# The one-time amounts, named because the plans' bullets quote them.
UNLOCK_AMOUNT = 400
EXPERT_AMOUNT = 3900
RECHECK_AMOUNT = 2700
# The order bump: an Expert Review added to an Enthusiast checkout, at a
# first-purchase price. The plans it rides on live in billing.BUMP_PLANS.
# It is also what an Enthusiast pays for a review later.
REVIEW_BUMP_AMOUNT = 3500
# The Expert Review for Full subscribers (yearly ones once their included review
# is spent; monthly ones always).
REVIEW_MEMBER_AMOUNT = 2900


def money(amount: int) -> str:
    """Minor units as display copy: ``$9``, ``$69``, ``$4.50``.

    Trailing ``.00`` is dropped -- every price we sell is a whole number of
    dollars, and "$9.00" on a pricing card reads like a form field.
    """
    whole, cents = divmod(int(amount), 100)
    return f"${whole}" if cents == 0 else f"${whole}.{cents:02d}"


def usd(amount: int) -> str:
    """``US$9``: the pricing page names the currency on every amount, because
    its readers are mostly in Canada, where a bare ``$`` means something else."""
    return "US" + money(amount)


CARDS: tuple[Card, ...] = (
    Card(
        id="starter",
        name="Starter",
        tier="starter",
        tagline="See the tech work and try the process.",
        prices=(
            Price(amount=0, per="forever", note="No card required",
                  interval="forever"),
        ),
        # What a free account gets, said plainly. The monthly allowance is not
        # on it (Artur, 2026-10-25): after the first report a free analysis is
        # a score and a skeleton, and "10 analyses" read as ten reports.
        features=(
            Feature("1 full report, free",
                    note=f"what's off and why · drills and angles for {usd(UNLOCK_AMOUNT)}"),
            Feature("A score on every clip"),
            Feature("AI coach notes", note="in your free report"),
            Feature("Move the hip and knee by hand", note="on a cycling photo"),
            # Signed-in free accounts have always had cloud history -- /me
            # never checked the tier -- while this card said they did not.
            # Promising less than you deliver is not the safe direction of a
            # mistake: it costs an upgrade argument and makes the rest of the
            # card look approximate.
            Feature("Your history, synced across devices"),
        ),
        cta_label="Start free",
        # /app, never /app#signup: the app is explored before any sign-up
        cta_href="/app",
        fits=("Just curious",),
        fits_lead="Good for",
        fits_short="Just curious",
        key="1 full report",
    ),
    Card(
        id="enthusiast",
        name="Enthusiast",
        tier="enthusiast",
        # "Recommended", not "Most popular": the badge is a claim about other
        # buyers, and with the customer base this small it is not one the
        # numbers can back. Which tier we recommend is ours to say.
        badge="Recommended",
        tagline="The full analysis for one discipline.",
        prices=(
            Price(plan="enthusiast_monthly", amount=900, per="/ month",
                  note="billed monthly", interval="month"),
            Price(plan="enthusiast_yearly", amount=6900, per="/ year",
                  note="billed annually", interval="year"),
        ),
        features=(
            Feature(f"Every clip, up to <b>{tier_limit('enthusiast')[0]}</b> analyses a month"),
            Feature("Overlay video, frame by frame"),
            Feature("Every angle against the healthy range",
                    note="ranges from research and pro-athlete measures"),
            # Cycling only: the corrections endpoints refuse a run clip
            # (main._correction_access), so the bullet says so.
            Feature("Drag any joint by hand",
                    note="cycling photo and video · the angles recalculate"),
            Feature("Before / after, and trends of every angle"),
            Feature("Your earlier reports open in full"),
            Feature("<b>2</b> saved setups", note="the gear you ride and run with"),
            Feature("Easy-read file for AI"),
            Feature(f"Expert Review for {usd(REVIEW_BUMP_AMOUNT)}",
                    note=f"member price, instead of {usd(EXPERT_AMOUNT)}"),
        ),
        cta_label="Fix my technique",
        fits=("Runner", "Cyclist"),
        fits_short="Run or ride",
        plus_from="Starter",
        key=f"{tier_limit('enthusiast')[0]} clips a month",
    ),
    Card(
        id="full",
        name="Full",
        tier="full",
        tagline="Every setup you ride, and a human in the loop.",
        prices=(
            Price(plan="full_monthly", amount=1300, per="/ month",
                  note="billed monthly · Expert Review on the yearly plan",
                  interval="month"),
            Price(plan="full_yearly", amount=9900, per="/ year",
                  note="billed annually", interval="year"),
        ),
        # These came off the card when it turned out none of them existed,
        # and go back one at a time as each becomes true. Every line here now
        # has code and a test behind it:
        #   profiles      -> models/profile.py, PROFILE_LIMITS
        #   crank         -> biomechanics/hip_over_bb, gated by crank_access
        #   comparison    -> the "Two setups" mode, which needs two profiles
        #                    and is therefore gated by the limit above rather
        #                    than by a check we could forget
        #   PDF           -> the print stylesheet
        #   Expert Review -> users.expert_credits, granted on purchase and on
        #                    renewal, spent without touching Stripe
        features=(
            Feature(f"Up to <b>{tier_limit('full')[0]}</b> analyses a month"),
            Feature("Hip over the crank", new=True,
                    note="how far forward you sit over the crank axle, against the Kona pros"),
            Feature("<b>10</b> saved setups", note="every bike and every pair of shoes"),
            Feature("Compare two bikes or setups"),
            Feature("1 Expert Review a year, included", period="year",
                    note=f"a {usd(EXPERT_AMOUNT)} value · every other one {usd(REVIEW_MEMBER_AMOUNT)}"),
            Feature(f"Expert Review for {usd(REVIEW_MEMBER_AMOUNT)}", period="month",
                    note="member price · one a year is included on the yearly plan"),
            Feature("Branded PDF report", note="to keep, or to hand to a coach"),
        ),
        # The pro review is included on the yearly plan only, so the monthly
        # button does not promise a coach (Artur 2026-11-26). Yearly says what is
        # in it, one review, not "a coach" (2026-12-01).
        cta_label="Every bike + a pro review",
        cta_label_month="Track every bike",
        fits=("Triathlete", "Road + TT bike"),
        fits_short="Triathlete",
        plus_from="Enthusiast",
        key=f"{tier_limit('full')[0]} clips + a pro review",
        key_month=f"{tier_limit('full')[0]} clips + every bike",
    ),
    # Not a card: the unlock is offered on the blurred report itself, at the
    # moment somebody is looking at their own score and wants the rest. A
    # pricing page is where you go to compare plans, which is a different
    # errand and a worse moment to interrupt with $4.
    Card(
        id="unlock",
        name="Unlock this report",
        kind="single",
        tagline=(
            "The measurements and the drills for one analysis. No plan, "
            "no card kept."
        ),
        prices=(
            Price(plan="unlock", amount=UNLOCK_AMOUNT, per="once",
                  note="per report", interval="once"),
        ),
        features=(
            Feature("Every joint angle we measured, against its range"),
            Feature("The corrective drills for what we found"),
            # Said out loud, because the fence IS the product boundary: one
            # report cannot be compared with anything, and comparison is what a
            # subscription is actually for.
            Feature("Trends, before / after and the overlay video", on=False),
        ),
        cta_label="Unlock this report",
    ),
    # Not a card either: offered after a delivered Coach Notes or Expert Review,
    # to somebody who changed what the coach said and filmed again. The review
    # is the same product; the lower price is for the second look at the same
    # athlete. Who may buy it, and once per delivery, is the checkout's rule.
    Card(
        id="recheck",
        name="Expert Review · re-check",
        kind="single",
        tagline=(
            "A full Expert Review of the clip you film after making the changes, "
            "open for a limited time after your last review or Coach Notes."
        ),
        prices=(
            Price(plan="expert_recheck", amount=RECHECK_AMOUNT, per="once",
                  note="per re-check", interval="once"),
        ),
        features=(
            Feature("The same full review, on the clip you filmed after the changes"),
            Feature("What moved, what did not, and what to try next"),
        ),
        cta_label="Book the re-check",
    ),
    # The rung under the Expert Review. Sold on the report itself, at the
    # moment somebody has read the AI's notes and wants a person's; also on
    # the pricing page so the ladder (AI -> Notes -> Review) is visible. What
    # makes it a different product rather than a cheaper one is the FORMAT --
    # see services/expert_review.py NOTES_SECTIONS.
    Card(
        id="notes",
        name="Coach Notes",
        kind="addon",
        badge="Add-on · any plan",
        tagline=(
            "A coach reads this analysis and writes back three things, "
            "on the report, within 72 hours."
        ),
        prices=(
            Price(plan="notes", amount=1200, per="once",
                  note="per report", interval="once"),
        ),
        features=(
            Feature("The first thing to change, in one line"),
            Feature("Three notes: what a coach sees that the numbers didn't"),
            Feature("Written on your report: prints and exports with it"),
            # The fence, said out loud: those are the Expert Review's, and a
            # buyer who wanted them should know before paying a third.
            Feature("Trust judgement, a four-week plan, position trade-offs", on=False),
        ),
        cta_label="Add Coach Notes",
    ),
    Card(
        id="expert",
        name="Expert Review",
        kind="addon",
        badge="Add-on · any plan",
        tagline=(
            "A real triathlete reads your analysis and tells you which single "
            "thing to change."
        ),
        prices=(
            Price(plan="expert", amount=EXPERT_AMOUNT, per="once",
                  note="per review · included with Full", interval="once"),
        ),
        # These are the report's actual sections (services/expert_review.py),
        # not a wishlist: the sample shown next to this card is rendered by the
        # same code that renders a delivered review, so the card, the sample
        # and the deliverable cannot drift apart.
        features=(
            Feature("A verdict, and which numbers to trust"),
            Feature("What's already working, so you don't &quot;fix&quot; it"),
            Feature("Ranked priorities with drills and a re-test date"),
            Feature("Position changes with their trade-offs (cycling)"),
        ),
        cta_label="Add Expert Review",
    ),
)

CARD_BY_ID = {c.id: c for c in CARDS}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def annual_saving_pct(card_id: str = "enthusiast") -> int:
    """How much the yearly price saves against paying monthly, rounded down.

    Computed rather than written down: the "save ~X%" badge on the billing
    toggle and the sub-line under the yearly price are the same claim as the
    two numbers above them, and a hand-maintained third copy of it is how a
    discount ends up advertised at a percentage it no longer is.
    """
    card = CARD_BY_ID.get(card_id)
    if card is None:
        return 0
    monthly = next((p for p in card.prices if p.interval == "month"), None)
    yearly = next((p for p in card.prices if p.interval == "year"), None)
    if not monthly or not yearly or monthly.amount <= 0:
        return 0
    full_year = monthly.amount * 12
    return max(0, int((1 - yearly.amount / full_year) * 100))


def _price_note(card: Card, price: Price) -> str:
    """The sub-line, with the computed saving appended to a yearly price."""
    if price.interval == "year":
        saved = annual_saving_pct(card.id)
        if saved > 0:
            return f"{price.note} · save ~{saved}%"
    return price.note


def _price_out(card: Card, price: Price, plan_price_map: dict[str, Any]) -> dict[str, Any]:
    # A plan we advertise but have no Stripe price for is not purchasable. Say
    # so in the payload so the client can render an explanation instead of a
    # button that 503s when pressed.
    available = price.plan is None or bool(plan_price_map.get(price.plan))
    return {
        "plan": price.plan,
        "amount": price.amount,
        "display": money(price.amount),
        "per": price.per,
        "interval": price.interval,
        "note": _price_note(card, price),
        "available": available,
    }


def review_bump(price_id: str | None) -> dict[str, Any]:
    """What the Enthusiast card offers as its checkbox, and whether it can."""
    full = CARD_BY_ID["expert"].prices[0].amount
    return {
        "amount": REVIEW_BUMP_AMOUNT,
        "display": money(REVIEW_BUMP_AMOUNT),
        "was": money(full),
        "available": bool(price_id),
    }


def review_member(price_id: str | None) -> dict[str, Any]:
    """What a Full subscriber pays for an Expert Review, and whether it is live."""
    return {
        "amount": REVIEW_MEMBER_AMOUNT,
        "display": money(REVIEW_MEMBER_AMOUNT),
        "was": money(CARD_BY_ID["expert"].prices[0].amount),
        "available": bool(price_id),
    }


def catalog(
    plan_price_map: dict[str, Any] | None = None, bump_price_id: str | None = None,
    member_price_id: str | None = None,
) -> dict[str, Any]:
    """The whole price list, JSON-safe. Served by ``GET /billing/plans``."""
    plan_price_map = plan_price_map or {}
    return {
        "currency": CURRENCY,
        "review_bump": review_bump(bump_price_id),
        "review_member": review_member(member_price_id),
        "currency_label": CURRENCY_LABEL,
        "annual_saving_pct": annual_saving_pct(),
        "footnote": FOOTNOTE,
        # The Coach plan has no column in the table; the app fills its two
        # buttons from this (pricing._coach_plan_app).
        "coach_plan": {p: bool(plan_price_map.get(p)) for p in ("coach_monthly", "coach_yearly")},
        # The whole pricing block, rendered here like the landing page's, with
        # placeholders the app fills for whoever is signed in.
        "html": render_pricing("app"),
        "cards": [
            {
                "id": c.id,
                "kind": c.kind,
                "tier": c.tier,
                # The analysis allowance, from the tier table rather than from
                # the bullet text beside it. The client renders "4 of 10 left"
                # from this, and used to hold its own copy of the numbers --
                # which was wrong for two tiers at once by the time anyone
                # noticed.
                "quota": (
                    {"limit": tier_limit(c.tier)[0], "window": tier_limit(c.tier)[1]}
                    if c.tier else None
                ),
                "name": c.name,
                "tagline": c.tagline,
                "badge": c.badge,
                "cta_label": c.cta_label,
                "cta_href": c.cta_href,
                "prices": [_price_out(c, p, plan_price_map) for p in c.prices],
                "features": [{"text": f.text, "on": f.on} for f in c.features],
            }
            for c in CARDS
        ],
    }


# --------------------------------------------------------------------------
# Landing-page rendering.
#
# The landing page is served as one inlined static document for SEO and for a
# first paint that does not wait on an API call, so its prices cannot be
# fetched at runtime like the SPA's are. They are rendered into the shell on
# the way out instead (see main._serve_shell) -- same catalogue, no JavaScript,
# no second copy of the numbers.
# --------------------------------------------------------------------------
# Where the rendered block is spliced into landing.html.
LANDING_TOKEN = "<!--PRICING-->"
# The free allowance mentioned in landing-page prose (hero trust line, FAQ).
# Rendered from the tier table -- the number the server actually enforces --
# because the last hardcoded copy said "3" for a month after the limit became 10.
FREE_LIMIT_TOKEN = "<!--FREE-LIMIT-->"


def starter_monthly_limit() -> int:
    """Starter's analysis allowance, for prose mentions outside the cards."""
    return tier_limit("starter")[0]
# A price mentioned in running prose rather than on a card (the landing page
# points at the Expert Review mid-page, before the pricing section). Same
# catalogue, so an amount cannot be updated in one of the two and not the other.
EXPERT_PRICE_TOKEN = "<!--EXPERT-PRICE-->"
NOTES_PRICE_TOKEN = "<!--NOTES-PRICE-->"


# The plan table inside the Terms of Service. That document is the one where a
# stale price is not a typo but a contradicted promise -- it is where "$59 /
# year" and "prices are in Canadian dollars" both outlived the truth.
TERMS_TOKEN = "<!--PLANS-TABLE-->"

# The landing page's SoftwareApplication JSON-LD names its offers in schema.org
# terms (price as a plain decimal string, priceCurrency as an ISO code) -- a
# third shape for the same three numbers, so it reads from this catalogue too
# rather than becoming a fifth place a price can go stale.
SEO_OFFERS_TOKEN = "<!--SEO-OFFERS-->"
_SEO_OFFER_PLANS = {"starter": None, "enthusiast": "enthusiast_monthly", "full": "full_monthly"}


def seo_offers_json() -> str:
    """JSON array of schema.org ``Offer`` objects for the landing page's
    structured data -- one offer per tier, at its monthly (or free) price."""
    offers = []
    for card in CARDS:
        if card.id not in _SEO_OFFER_PLANS:
            continue
        plan = _SEO_OFFER_PLANS[card.id]
        price = next((p for p in card.prices if p.plan == plan), None)
        if price is None:
            continue
        offers.append({
            "@type": "Offer",
            "name": card.name,
            "price": f"{price.amount / 100:.2f}",
            "priceCurrency": CURRENCY_LABEL,
        })
    return json.dumps(offers, ensure_ascii=False)

_INTERVAL_WORD = {"month": "Monthly", "year": "Yearly"}


def headline_price(card_id: str) -> str:
    """Display amount of a card's first price -- for prose mentions."""
    card = CARD_BY_ID.get(card_id)
    return money(card.prices[0].amount) if card and card.prices else ""


def render_terms_table() -> str:
    """The plan/billing table for the Terms, rendered from this catalogue."""
    rows = ["<tr><th>Plan</th><th>Billing</th></tr>"]
    for card in CARDS:
        for price in card.prices:
            if price.interval == "forever":
                rows.append(
                    f"<tr><td>{card.name} (free)</td>"
                    f"<td>No charge. A small monthly analysis quota.</td></tr>"
                )
            elif price.interval == "once":
                rows.append(
                    f"<tr><td>{card.name}</td><td>{money(price.amount)}, "
                    f"one-time (per review).</td></tr>"
                )
            else:
                cycle = _INTERVAL_WORD.get(price.interval, price.interval)
                rows.append(
                    f"<tr><td>{card.name} ({cycle})</td>"
                    f"<td>{money(price.amount)} / {price.interval}, "
                    f"recurring.</td></tr>"
                )
    return '<table class="data">' + "".join(rows) + "</table>"

# --------------------------------------------------------------------------
# The pricing block: one renderer for the landing page and the app.
#
# Desktop reads it as a table: the three plans as columns, every row a thing
# you get. A phone cannot hold three readable columns, so there it is three
# plans at a glance, one card per plan listing what it adds to the one below,
# and a comparison of any two plans the reader picks. Both layouts are in the
# markup; a container query shows one, so the app's narrower pane (beside its
# sidebar) switches on its own width rather than the window's.
#
# The app gets the same markup over /billing/plans and fills the parts that
# depend on who is looking -- the buttons, the bump, the review's price -- into
# the ``pr-slot`` placeholders. The landing page cannot know who is looking, so
# there those are plain links into the app.
#
# Interaction is inline attributes, not a script: markup inserted with
# innerHTML does not run <script>, but it does run onclick.
# --------------------------------------------------------------------------
YES, NO = "yes", "no"


@dataclass(frozen=True)
class Cell:
    text: str
    note: str = ""


@dataclass(frozen=True)
class Row:
    label: str
    sub: str
    # Starter, Enthusiast, Full. A value is YES, NO, plain text, a Cell, or a
    # {"year": ..., "month": ...} dict when the answer depends on the period.
    cells: tuple[Any, Any, Any]
    new: bool = False
    # A source, said once under the desktop table and pointed to by number.
    fn: str = ""


_E_LIMIT = tier_limit("enthusiast")[0]
_F_LIMIT = tier_limit("full")[0]
_S_LIMIT = tier_limit("starter")[0]

COMPARE: tuple[tuple[str, tuple[Row, ...]], ...] = (
    ("What's off and what to change", (
        Row("Full reports", "", (
            Cell("<b>1 free report</b>",
                 f"drills and angles: <b>{usd(UNLOCK_AMOUNT)}</b>"),
            Cell("<b>Every clip</b>", f"up to <b>{_E_LIMIT}</b> clips a month"),
            Cell("<b>Every clip</b>", f"up to <b>{_F_LIMIT}</b> clips a month"),
        )),
        Row("Score and angles", "", (
            Cell("Score on every clip", f"up to <b>{_S_LIMIT}</b> clips a month"), YES, YES)),
        Row("Overlay video, frame by frame", "", (NO, YES, YES)),
        Row("AI coach notes and tips to improve", "", (
                "Notes only",
                YES, YES),
            fn="Healthy ranges come from published research and pro-athlete measures."),
        # The report chat: the limits are the chat's own (report_chat.CHAT_LIMITS;
        # video reports only; Starter sees it locked).
        Row("Ask the AI about your report", "a chat that answers from your video report's numbers", (
                NO,
                f"<b>{CHAT_LIMITS[TIER_ENTHUSIAST]}</b> questions a month",
                f"<b>{CHAT_LIMITS[TIER_FULL]}</b> questions a month"),
            new=True),
        Row("Adjust landmarks manually",
            "cycling · drag a point and the angles recalculate", (
                Cell("Only hip and knee", "on a photo"),
                Cell("Every joint", "photo and video"),
                Cell("Every joint", "photo and video"))),
        Row("Your earlier reports open too", "subscribe and your history opens in full",
            (NO, YES, YES)),
    )),
    ("See that it worked", (
        Row("Before / after analysis", "", (NO, YES, YES)),
        Row("History / trends over time", "", ("Score only", "Every angle", "Every angle")),
    )),
    ("Your bikes and setups", (
        Row("Hip over the crank", "how far forward you sit over the crank axle",
            (NO, NO, YES), new=True),
        Row("Saved setups", "the gear you ride and run with", (NO, "2", "<b>10</b>")),
        Row("Compare two bikes or setups", "", (NO, NO, YES)),
    )),
    ("Advice from a person", (
        Row("Expert Review", "a personal plan for the next weeks", (
            usd(EXPERT_AMOUNT),
            Cell(usd(REVIEW_BUMP_AMOUNT), "member price"),
            {"year": Cell("<b>1 a year included</b>",
                          f"every other one {usd(REVIEW_MEMBER_AMOUNT)}"),
             "month": Cell(usd(REVIEW_MEMBER_AMOUNT),
                           "member price · 1 a year free on yearly")},
        )),
    )),
    ("Keep and share", (
        Row("Easy-read file for AI", "",
            ("With an unlocked report", YES, YES)),
        Row("Branded PDF report", "", (NO, NO, YES)),
    )),
)

# The human add-ons, said as when to take each and what arrives.
COACH_TITLE = "A pro triathlete watches your clip"
# Each tile: a picture, one line, price and time, one button.
COACH_NOTES_LINE = "The first thing to change, plus 3 short notes inside your report"
COACH_EXPERT_LINE = "What to fix, in what order, for 4 weeks, with drills in a PDF to keep"
# Who writes them. A name and verifiable results, nothing added.
COACH_BY = "Bogdan Kovalenko"
COACH_BY_LINE = "Pro triathlete · 2nd at Challenge Gunsan 2026 · Kazakhstan's top-ranked pro (PTO)"
SAMPLE_REVIEW_PDF = "/media/expert-review-sample.pdf"
# Under the Expert Review price, in both shells (index.html fills the app's
# slot with the same words). It used to be "see a sample" at the end of the
# small "Arrives as" line, where a reader looking for exactly this missed it
# (David, 2026-11-29).
SAMPLE_LINK_TEXT = "See a sample review"
# the top of that PDF's first page, drawn sliding out of the Expert card
SAMPLE_REVIEW_THUMB = "/media/expert-review-thumb.webp"
SUPPORT_EMAIL = "support@getflapp.com"

_TIERS = ("starter", "enthusiast", "full")
_COL = dict(zip(_TIERS, "SEF"))
def _one(v: Any) -> str:
    if v == YES:
        return '<span class="pr-yes" role="img" aria-label="Included">✓</span>'
    if v == NO:
        return '<span class="pr-no" role="img" aria-label="Not included">—</span>'
    if isinstance(v, Cell):
        note = f"<small>{v.note}</small>" if v.note else ""
        return f"<span>{v.text}</span>{note}"
    return f"<span>{v}</span>"


def _value(v: Any) -> str:
    if isinstance(v, dict):
        return f'<span class="py">{_one(v["year"])}</span><span class="pm">{_one(v["month"])}</span>'
    return _one(v)


def _same(a: Any, b: Any) -> bool:
    """The same answer on both billing periods -- what "only the differences"
    may hide."""
    def at(v: Any, period: str) -> Any:
        return v[period] if isinstance(v, dict) else v
    return all(at(a, p) == at(b, p) for p in ("year", "month"))


def _pair_classes(cells: tuple[Any, Any, Any]) -> str:
    s, e, f = cells
    out = []
    if _same(s, e):
        out.append("same-SE")
    if _same(s, f):
        out.append("same-SF")
    if _same(e, f):
        out.append("same-EF")
    return " ".join(out)


def _prices(card: Card) -> tuple[Price | None, Price | None]:
    return (next((p for p in card.prices if p.interval == "year"), None),
            next((p for p in card.prices if p.interval == "month"), None))


def _price_html(card: Card) -> str:
    """The headline amount as a per-month figure on both periods, so the three
    plans are always in one unit, and what is actually billed under it."""
    yearly, monthly = _prices(card)
    if not yearly or not monthly:
        # the third line keeps the free column level with the two that say "a clip"
        return (f'<span class="pr-amt">{usd(card.prices[0].amount)}</span>'
                f'<span class="pr-billed">free forever</span><span class="pr-clip">no card needed</span>')
    # The plan in a clip's money, the way the coach plan says "a client" (2026-11-30):
    # the price over the plan's own monthly limit, so it moves with tier_limit.
    n = tier_limit(card.tier)[0] if card.tier else 0
    per = ""
    if n:
        def clip(cents: float) -> str:
            return f"US${cents / 100:.2f}"
        per = (f'<span class="pr-clip"><span class="py">{clip(yearly.amount / 12 / n)}</span>'
               f'<span class="pm">{clip(monthly.amount / n)}</span> a clip, up to {n} a month</span>')
    return (
        f'<span class="pr-amt"><span class="py">{usd(round(yearly.amount / 12))}</span>'
        f'<span class="pm">{usd(monthly.amount)}</span><span class="pr-per"> /mo</span></span>'
        f'<span class="pr-billed"><span class="py">billed yearly as {usd(yearly.amount)}</span>'
        f'<span class="pm">billed monthly</span></span>{per}'
    )


def _cta(card: Card, mode: str) -> str:
    cls = f"pr-btn pr-btn-{card.id}"
    if mode == "app":
        yearly, monthly = _prices(card)
        if not yearly or not monthly:
            return f'<span class="pr-slot" data-slot="cta" data-card="{card.id}"></span>'
        return (f'<span class="pr-slot py" data-slot="cta" data-card="{card.id}" data-cycle="year"></span>'
                f'<span class="pr-slot pm" data-slot="cta" data-card="{card.id}" data-cycle="month"></span>')
    if card.cta_label_month:
        return (f'<a class="{cls} py" href="{card.cta_href}">{card.cta_label}</a>'
                f'<a class="{cls} pm" href="{card.cta_href}">{card.cta_label_month}</a>')
    return f'<a class="{cls}" href="{card.cta_href}">{card.cta_label}</a>'


def _fits(card: Card) -> str:
    pills = "".join(f'<span class="pr-pill">{f}</span>' for f in card.fits)
    return (f'<span class="pr-lead">{card.fits_lead}</span>'
            f'<span class="pr-pills">{pills}</span>')


def _bump(mode: str) -> str:
    if mode == "app":
        return '<span class="pr-slot" data-slot="bump"></span>'
    # Not advertised before checkout can honour it: without its Stripe price
    # the app shows no box, and the landing page must not promise one.
    from app.core.config import settings

    if not settings.stripe_price_expert_bump:
        return ""
    return (
        '<p class="pr-bump pr-bump-info"><span class="pr-plus" aria-hidden="true">+</span>'
        "<span><b>Add a pro's review of your first clip</b> · "
        f'<b class="pr-good">{usd(REVIEW_BUMP_AMOUNT)}</b> '
        f"<span class=\"pr-soft\">instead of {usd(EXPERT_AMOUNT)} · tick it when you choose "
        "Enthusiast</span></span></p>"
    )


def _period_toggle(saved: int | None = None, first: str = "month") -> str:
    def btn(per: str, label: str, pressed: bool) -> str:
        js = ("var r=this.closest('.pr');r.dataset.period='" + per + "';"
              "r.querySelectorAll('[data-per]').forEach(function(b){"
              "b.setAttribute('aria-pressed',String(b.dataset.per===r.dataset.period))})")
        return (f'<button type="button" data-per="{per}" aria-pressed="{str(pressed).lower()}" '
                f'onclick="{js}">{label}</button>')
    if saved is None:
        saved = annual_saving_pct()
    badge = f' <span class="pr-save">Save {saved}%</span>' if saved else ""
    # Monthly is pressed first. Yearly used to be, because it put all three
    # plans in one unit -- and the checkouts it opened were abandoned: to
    # 2026-10-28, 25 yearly checkouts produced 3 payments against 4 of 6
    # monthly ones. $69 up front is the wrong first step for someone holding
    # their first report; the saving stays on the button for whoever wants it.
    return (
        '<div class="pr-period" role="group" aria-label="Billing period">'
        + btn("month", "Monthly", first == "month") + btn("year", f"Yearly{badge}", first == "year")
        + "</div>"
    )


def _scroll_to(target: str) -> str:
    return (f"event.preventDefault();var t=document.getElementById('{target}');"
            "if(t)t.scrollIntoView({behavior:'smooth',block:'start'})")


def _desk_table(tiers: list[Card], mode: str) -> str:
    heads = "".join(
        f'<th scope="col" class="pr-col-{c.id}"><div class="pr-head">'
        f'<span class="pr-name">{c.name}</span>{_fits(c)}'
        f"{_price_html(c)}{_cta(c, mode)}</div></th>"
        for c in tiers
    )
    body, notes = [], []
    for title, rows in COMPARE:
        body.append(f'<tr class="pr-grp"><th colspan="4" scope="colgroup">{title}</th></tr>')
        for r in rows:
            new = '<span class="pr-new">New</span>' if r.new else ""
            sub = f"<small>{r.sub}</small>" if r.sub else ""
            fn = ""
            if r.fn:
                notes.append(r.fn)
                fn = f'<sup class="pr-fn">{len(notes)}</sup>'
            cells = "".join(f"<td>{_value(v)}</td>" for v in r.cells)
            body.append(f'<tr><th scope="row">{r.label}{fn}{new}{sub}</th>{cells}</tr>')
    fns = "".join(f" ({i}) {n}" for i, n in enumerate(notes, 1))
    return (
        '<div class="pr-desk"><div class="pr-tablewrap"><table class="pr-table">'
        f'<thead><tr><th class="pr-what"><span>What you get</span></th>{heads}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>'
        f'<p class="pr-tnotes">Notes: ✓ included; — not included.{fns}</p></div>'
        f'<div class="pr-bumprow">{_bump(mode)}</div></div>'
    )


def _feature_li(f: Feature) -> str:
    cls = f' class="{"py" if f.period == "year" else "pm"}"' if f.period else ""
    new = '<span class="pr-new">New</span>' if f.new else ""
    note = f"<small>{f.note}</small>" if f.note else ""
    return f'<li{cls}><span class="pr-tick" aria-hidden="true">✓</span><span>{f.text}{new}{note}</span></li>'


def _mob(tiers: list[Card], mode: str) -> str:
    tiles = []
    for c in tiers:
        key = (f'<span class="py">{c.key}</span><span class="pm">{c.key_month}</span>'
               if c.key_month else c.key)
        tiles.append(
            f'<a class="pr-tile pr-col-{c.id}" href="#pr-{c.id}" onclick="{_scroll_to("pr-" + c.id)}">'
            f'<span class="pr-name">{c.name}</span><span class="pr-short">{c.fits_short}</span>'
            f"{_price_html(c)}<span class=\"pr-key\">{key}</span></a>"
        )
    cards = []
    for c in tiers:
        plus = f'<p class="pr-plusfrom">Everything in {c.plus_from}, plus</p>' if c.plus_from else ""
        bump = _bump(mode) if c.id == "enthusiast" else ""
        cards.append(
            f'<div class="pr-card pr-col-{c.id}" id="pr-{c.id}">'
            f'<div class="pr-cardhead"><span class="pr-name">{c.name}</span>{_fits(c)}</div>'
            f'<div class="pr-cardprice">{_price_html(c)}</div>{plus}'
            f'<ul class="pr-list">{"".join(_feature_li(f) for f in c.features)}</ul>'
            f"{bump}{_cta(c, mode)}</div>"
        )
    return (
        '<div class="pr-mob">'
        f'<div class="pr-tiles">{"".join(tiles)}</div>'
        '<p class="pr-tilenote">Each plan has everything in the one before it · tap one to see it all</p>'
        f'<a class="pr-tocompare" href="#pr-compare" onclick="{_scroll_to("pr-compare")}">'
        "Compare plans side by side</a>"
        f'{"".join(cards)}{_compare(tiers)}</div>'
    )


def _compare(tiers: list[Card]) -> str:
    """Any two plans, side by side, only where they differ unless asked."""
    def chip(c: Card) -> str:
        x = _COL[c.id]
        js = ("var r=this.closest('.pr'),p=r.dataset.pick.split(',');"
              f"if(p.indexOf('{x}')<0){{p=[p[1],'{x}'];r.dataset.pick=p.join(',');"
              "r.dataset.hide='SEF'.replace(p[0],'').replace(p[1],'');"
              "r.querySelectorAll('[data-chip]').forEach(function(b){"
              "b.setAttribute('aria-pressed',String(b.dataset.chip!==r.dataset.hide))})}")
        return (f'<button type="button" class="pr-chip pr-chip-{x}" data-chip="{x}" '
                f'aria-pressed="{str(x != "S").lower()}" onclick="{js}">{c.name}</button>')

    def row(label: str, cells: tuple[Any, Any, Any]) -> str:
        vals = "".join(f'<span class="pr-v" data-t="{x}">{_value(v)}</span>'
                       for x, v in zip("SEF", cells))
        return (f'<div class="pr-crow {_pair_classes(cells)}"><span class="pr-clabel">{label}</span>'
                f'<div class="pr-vs">{vals}</div></div>')

    price_cells = []
    for c in tiers:
        yearly, monthly = _prices(c)
        price_cells.append(
            {"year": usd(round(yearly.amount / 12)), "month": usd(monthly.amount)}
            if yearly and monthly else usd(c.prices[0].amount)
        )
    rows = [row("Price a month", tuple(price_cells))]
    rows += [row(r.label, r.cells) for _, group in COMPARE for r in group]
    heads = "".join(f'<span class="pr-v pr-vhead pr-col-{c.id}" data-t="{_COL[c.id]}">{c.name}</span>'
                    for c in tiers)
    return (
        '<div class="pr-compare" id="pr-compare">'
        '<h3 class="pr-h3">Compare plans</h3><p class="pr-soft">Pick any two.</p>'
        f'<div class="pr-chips">{"".join(chip(c) for c in tiers)}</div>'
        f'<div class="pr-cbox"><div class="pr-vs pr-chead">{heads}</div>{"".join(rows)}'
        '<label class="pr-all"><input type="checkbox" '
        "onchange=\"this.closest('.pr').classList.toggle('pr-showall',this.checked)\">"
        "<span>Show every row, not only the differences</span></label></div></div>"
    )


def _coach(mode: str) -> str:
    notes, expert = CARD_BY_ID["notes"], CARD_BY_ID["expert"]
    if mode == "app":
        e_price = '<span class="pr-slot" data-slot="expert-price"></span>'
        n_cta = '<span class="pr-slot" data-slot="notes-cta"></span>'
        e_cta = '<span class="pr-slot" data-slot="expert-cta"></span>'
        n_sub = '<span class="pr-slot" data-slot="notes-sub"></span>'
        e_sub = '<span class="pr-slot" data-slot="expert-sub"></span>'
        e_member = ""
        one_off = ""  # the app can show "Included" in the price slot
        open_pdf = 'href="#" onclick="event.preventDefault();openSampleReport()"'
        sample = '<span class="pr-slot pr-sample" data-slot="sample"></span>'
    else:
        e_price = usd(expert.prices[0].amount)
        # No account needed: the form takes the clip, the email and the
        # payment in one go (services/guest.py; landing.html opens it).
        n_cta = ('<button class="pr-btn-s pr-btn-s-quiet" type="button" data-guest-order="notes">'
                 "Send a clip for notes</button>")
        e_cta = ('<button class="pr-btn-s pr-btn-s-main" type="button" data-guest-order="expert">'
                 "Send a clip for a review</button>")
        # The re-check (billing.recheck_offer): a full review of a NEW clip at
        # RECHECK_AMOUNT, open for recheck_window_days (45) after the notes are
        # delivered, once per delivery -- so the notes plus it cost the review.
        n_sub = f"A full review of your next clip is then {usd(RECHECK_AMOUNT)}, within 45 days"
        e_sub = "Included once a year with Full, on the yearly plan"
        e_member = (f'<small class="pr-cmember">{usd(REVIEW_MEMBER_AMOUNT)}–'
                    f"{usd(REVIEW_BUMP_AMOUNT).replace('US$', '')} for members</small>")
        one_off = '<small class="pr-ccone">one-off</small>'
        open_pdf = f'href="{SAMPLE_REVIEW_PDF}" target="_blank" rel="noopener"'
        sample = (f'<a class="pr-sample" href="{SAMPLE_REVIEW_PDF}" target="_blank" rel="noopener">'
                  f"{SAMPLE_LINK_TEXT}</a>")
    n_price = usd(notes.prices[0].amount)

    def card(name: str, price: str, badge: str, line: str, cta: str, sub: str, extra: str = "",
             cls: str = "", member: str = "") -> str:
        return (
            f'<article class="pr-ccard{cls}">'
            f'<div class="pr-cctop"><div><h4 class="pr-ccname">{name}</h4><span class="pr-ccbadge">{badge}</span></div>'
            f'<span class="pr-ccpr"><span class="pr-ccamt"><b class="pr-ccprice">{price}</b>{one_off}</span>{member}</span></div>'
            f'<p class="pr-ccline">{line}</p>'
            f'<div class="pr-cccta">{cta}</div><small class="pr-ccsub">{sub}</small>{extra}</article>'
        )

    # a real page of the sample, sliding out of the card: what you get, not a promise
    page = (f'<a class="pr-ccpage" {open_pdf} aria-label="Open the sample Expert Review PDF">'
            f'<img src="{SAMPLE_REVIEW_THUMB}" alt="" loading="lazy" width="360" height="285"></a>')
    cards = (
        '<div class="pr-ccgrid">'
        + card("Coach Notes", n_price, "Ready in 72 hours", COACH_NOTES_LINE, n_cta, n_sub)
        + card("Expert Review", e_price, "Ready in 5 days", COACH_EXPERT_LINE,
               e_cta, f'<span class="pr-good-sub">{e_sub}</span>', page, " pr-ccard-main",
               e_member + sample)
        + '</div>'
    )
    # one hand-drawn stroke under the verb: the mark of a person, not a model
    title = COACH_TITLE.replace(
        "watches",
        '<span class="pr-hand">watches<svg viewBox="0 0 200 16" preserveAspectRatio="none" aria-hidden="true">'
        '<path pathLength="1" d="M4 11 C 42 5, 96 3, 138 6 S 188 12, 196 6"/></svg></span>', 1)
    return (
        '<section class="pr-coach" aria-label="Advice from a person">'
        '<div class="pr-cohead"><div><p class="pr-eyebrow"><span class="pr-human">A person, not AI</span>'
        ' Optional · on top of any plan</p>'
        f'<h3 class="pr-ctitle">{title}</h3></div>'
        '<p class="pr-cby"><span class="pr-bk" aria-hidden="true">BK</span>'
        f'<span><b>{COACH_BY}</b><small>{COACH_BY_LINE}</small></span></p></div>'
        f'{cards}{_swim_row() if mode == "app" else ""}</section>'
    )


# Swimming, said on its own and marked new rather than folded into the rows
# above: it is the one product here with no automatic analysis behind it, and
# a line in a table would not say so. Coach-only -- nothing measures a swimmer
# yet (services/swim.py).
SWIM_TITLE = "Your swim stroke, watched by a pro"
SWIM_NOTES_LINE = "The first thing to change in your stroke, plus 3 short notes"
SWIM_EXPERT_LINE = "Body line, breathing, the catch, the kick: what to fix, in what order, with drills"
SWIM_BY_LINE = "A swimmer first, now a pro triathlete"
SWIM_FILM = "Film it underwater, from the side, 15–60 s"
SWIM_HONEST = ("Not part of a plan: there is no automatic analysis for swimming yet, so a person "
               "watches every clip and it is paid per clip")
# A subscriber's two reasons to stay on the plan for a swim clip.
SWIM_MEMBERS = (f"<b>Full members</b> pay {usd(REVIEW_MEMBER_AMOUNT)} for the review, and the review "
                "included with yearly Full covers a swim clip")
_SWIMMER = (
    '<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.3" '
    'stroke-linecap="round" stroke-linejoin="round"><circle cx="17.5" cy="7" r="2"/>'
    '<path d="M3 12.5l4.5-3.2 3.8 1.6 2.7-2.4 3.5 2.2"/>'
    '<path d="M2 17c1.5 0 1.5-1 3-1s1.5 1 3 1 1.5-1 3-1 1.5 1 3 1 1.5-1 3-1 1.5 1 3 1"/>'
    '<path d="M2 20.5c1.5 0 1.5-1 3-1s1.5 1 3 1 1.5-1 3-1 1.5 1 3 1 1.5-1 3-1 1.5 1 3 1"/></svg>'
)


SWIM_ROW_TITLE = "Swim stroke too, at the same prices"
SWIM_ROW_HOW = f"{SWIM_FILM} · nothing is charged at upload"
SWIM_ROW_HONEST = ("No automatic analysis for swimming yet, so a person watches every clip · "
                   "member prices and the review included with yearly Full apply")


def _swim_row() -> str:
    """Swimming in the app's price list: one row at the foot of the coach block.

    Both buttons of the old band opened the same upload (openSwim) and the
    product is picked after it, so one button says all of it. Keeps the id the
    band had: links to #pr-swim still land on swimming. Forty-eight days after
    the launch seven people had opened the swim tile and none had sent a clip
    (PostHog, 2026-12-18), so it is no longer marked new either."""
    return (
        '<div class="pr-swrow" id="pr-swim">'
        f'<span class="pr-bk pr-swbk" aria-hidden="true">{_SWIMMER}</span>'
        f'<p class="pr-swtxt"><b>{SWIM_ROW_TITLE}</b><span>{SWIM_ROW_HOW}</span>'
        f'<small>{SWIM_ROW_HONEST}</small></p>'
        '<button class="pr-btn-s" type="button" onclick="openSwim()">Send a swim clip</button>'
        '</div>'
    )


def _swim(mode: str) -> str:
    """The swim band in the coach block's own shape (Artur 2026-11-30): eyebrow,
    a title with the hand-drawn stroke, Bogdan's plate, the same two cards.

    The landing only. In the app it stood right under the coach block and said
    the same thing twice -- same person, same two products, same prices (Artur,
    2026-12-18) -- so there it is one row inside that block (_swim_row)."""
    if mode == "app":
        return ""
    notes, expert = CARD_BY_ID["notes"], CARD_BY_ID["expert"]
    n_price = usd(notes.prices[0].amount)
    # The app fills the review's price for whoever is looking (member price,
    # or "Included"), the same slot the coach table above uses.
    e_price = ('<span class="pr-slot" data-slot="expert-price"></span>' if mode == "app"
               else usd(expert.prices[0].amount))
    one_off = "" if mode == "app" else '<small class="pr-ccone">one-off</small>'
    if mode == "app":
        # the app's own buttons, as in the coach block above (its light theme has
        # no quiet variant: the outline one would print white on white)
        n_cta = '<button class="pr-btn-s" type="button" onclick="openSwim()">Send a swim clip</button>'
        e_cta = ('<button class="pr-btn-s" type="button" onclick="openSwim()">'
                 "Send a swim clip for a review</button>")
    else:
        n_cta = ('<button class="pr-btn-s pr-btn-s-quiet" type="button" data-guest-order="notes" '
                 'data-guest-sport="swim">Send a swim clip</button>')
        e_cta = ('<button class="pr-btn-s pr-btn-s-main" type="button" data-guest-order="expert" '
                 'data-guest-sport="swim">Send a swim clip for a review</button>')

    def card(name: str, price: str, badge: str, line: str, cta: str, sub: str, cls: str = "") -> str:
        return (
            f'<article class="pr-ccard{cls}">'
            f'<div class="pr-cctop"><div><h4 class="pr-ccname">{name}</h4><span class="pr-ccbadge">{badge}</span></div>'
            f'<span class="pr-ccpr"><span class="pr-ccamt"><b class="pr-ccprice">{price}</b>{one_off}</span></span></div>'
            f'<p class="pr-ccline">{line}</p>'
            f'<div class="pr-cccta">{cta}</div><small class="pr-ccsub">{sub}</small></article>'
        )

    cards = (
        '<div class="pr-ccgrid">'
        + card("Coach Notes", n_price, "Ready in 72 hours", SWIM_NOTES_LINE, n_cta,
               "Nothing is charged at upload")
        + card("Expert Review", e_price, "Ready in 5 days", SWIM_EXPERT_LINE, e_cta,
               f'<span class="pr-good-sub">{SWIM_MEMBERS}</span>', " pr-ccard-main")
        + '</div>'
    )
    title = SWIM_TITLE.replace(
        "watched",
        '<span class="pr-hand">watched<svg viewBox="0 0 200 16" preserveAspectRatio="none" aria-hidden="true">'
        '<path pathLength="1" d="M4 11 C 42 5, 96 3, 138 6 S 188 12, 196 6"/></svg></span>', 1)
    return (
        '<section class="pr-swim" id="pr-swim" aria-label="Swim technique review">'
        '<div class="pr-coach pr-coach-swim">'
        '<div class="pr-cohead"><div><p class="pr-eyebrow"><span class="pr-swnew">New</span>'
        ' Swim · coach review</p>'
        f'<h3 class="pr-ctitle">{title}</h3></div>'
        f'<p class="pr-cby"><span class="pr-bk pr-swbk" aria-hidden="true">{_SWIMMER}</span>'
        f'<span><b>{COACH_BY}</b><small>{SWIM_BY_LINE}</small></span></p></div>'
        f'{cards}<p class="pr-swhonest">{SWIM_FILM} · {SWIM_HONEST}</p></div></section>'
    )


def _coach_plan_app(mode: str) -> str:
    """The Coach plan in the app's price list, in the landing's own card.

    From 2026-12-03 it was a section in the shape of the advice block under it
    (eyebrow, a paragraph, two price cards) and read as one more block of the
    same kind. Artur, 2026-12-18: the plan is a feature of ours and is not set
    apart at all; the landing's card is the look he likes. So the same card
    (_coach_teaser: the headline, two real screens, the four facts drawn), and
    where the landing has links the app has the two prices with their buttons.
    The buttons are slots the app fills: checkout when the plan's Stripe price
    is set (catalog "coach_plan"), the current plan for a coach, else a mail."""
    if mode != "app" or not COACH_PLAN_PREVIEW:
        return ""
    from app.models.user import TIER_COACH, athlete_limit

    seats = athlete_limit(TIER_COACH)
    saved = round((1 - COACH_PLAN_YEAR / (COACH_PLAN_MONTH * 12)) * 100)

    def option(name: str, price: str, per: str, terms: str, plan: str, cls: str = "") -> str:
        return (
            f'<div class="pr-capp-opt{cls}"><h4>{name}</h4>'
            f'<span class="pr-ct-amt">{price}<small>{per}</small></span>'
            f'<small class="pr-capp-terms">{terms}</small>'
            f'<span class="pr-slot" data-slot="coachplan-cta" data-plan="{plan}"></span></div>'
        )

    return (
        '<section class="pr-ct pr-ct-rich pr-ct-app" id="pr-coachplan" aria-label="Flapp Coach">'
        '<div class="pr-ct-top"><div class="pr-ct-txt">'
        '<p class="pr-cp-eye">For coaches &amp; bike fitters <span class="pr-cp-new">New</span></p>'
        '<h3 class="pr-cph"><span>Flapp Coach.</span> <span class="dim">Your whole squad, one screen</span></h3>'
        '<p class="pr-ct-lede">Send your athletes one link. Their clips land on your board with the score '
        'and every angle, and you see who needs you first</p>'
        '<div class="pr-capp-opts">'
        + option("Monthly", usd(COACH_PLAN_MONTH), "/mo", "cancel anytime", "coach_monthly")
        + option("Yearly", usd(COACH_PLAN_YEAR), "/yr",
                 f"save {saved}% · {usd(round(COACH_PLAN_YEAR / 12))} a month", "coach_yearly", " main")
        + '</div>'
        '<p class="pr-capp-foot"><b>Full</b> for you included · '
        f'<a class="pr-ct-alt" href="{COACH_PAGE_HREF}" target="_blank" rel="noopener">See the coach area</a></p>'
        '</div>'
        '<div class="pr-ct-art" aria-hidden="true">'
        '<img class="a" src="/media/v3/app-home.webp" alt="" loading="lazy" width="540" height="1169">'
        '<img class="b" src="/media/v3/cam-go.webp" alt="" loading="lazy" width="540" height="1169">'
        '</div></div>'
        f'<div class="pr-cp-bento">{_coach_bento()}</div>'
        f'<p class="pr-cp-club">{seats} clients included · more than that? '
        f'<a href="mailto:{SUPPORT_EMAIL}?subject=Coach%20plan%20for%20a%20club">Write to us</a></p>'
        '</section>'
    )


# ---- The Coach plan (PROTOTYPE, landing draft only, 2026-11-16) ----
# Artur asked to see the price on the landing before it goes anywhere. The
# amounts are the ones core/config.py names for STRIPE_PRICE_COACH_M / _Y; the
# limits are read from models/user.py and services/retention.py so the panel
# cannot drift from what the plan does. Since 2026-12-03 the app's block sells it
# too (_coach_plan_app), through STRIPE_PRICE_COACH_M / _Y when they are set.
COACH_PLAN_PREVIEW = True
# Artur 2026-12-02: US$39 a month, US$349 a year (save 25%).
COACH_PLAN_MONTH = 3900
COACH_PLAN_YEAR = 34900
COACH_PLAN_HREF = "/app?goal=coach"


def _coach_bento() -> str:
    """The coach plan's four facts as tiles, each drawn: the clients, the clips,
    the coach's own logo, CdA per setup. Shared by the plan card (/coach) and
    the landing's coach card."""
    from app.models.user import TIER_COACH, athlete_limit

    seats = athlete_limit(TIER_COACH)
    clips, per = tier_limit(TIER_COACH)
    # the pictures: what each heading says, drawn rather than explained
    tones = ("a", "b", "c", "a", "d", "b", "a", "c", "d", "a", "b", "c", "a", "d", "b")
    v_seats = ('<div class="pr-cpv pr-cpv-seats" aria-hidden="true">'
               + "".join(f'<i class="t-{t}" style="--i:{i}"></i>' for i, t in enumerate(tones[:seats]))
               + '</div>')
    frames = ("jonas", "maya", "sam")
    v_clips = ('<div class="pr-cpv pr-cpv-clips" aria-hidden="true">'
               + "".join(f'<img src="/media/v3/cs-t-{f}.webp" alt="" loading="lazy" style="--i:{i}">'
                         for i, f in enumerate(frames))
               + '</div>')
    v_brand = ('<div class="pr-cpv pr-cpv-brand" aria-hidden="true"><div class="pg">'
               '<span class="lg">Your logo</span><span class="rg"></span>'
               '<i></i><i></i><i class="s"></i></div></div>')
    # the same two setups the coach board shows above (Maya, X-Lab TT)
    v_cda = ('<div class="pr-cpv pr-cpv-cda" aria-hidden="true">'
             '<div class="br"><span>Setup 1</span><i style="--w:100%"></i><b>0.268</b></div>'
             '<div class="br now"><span>Setup 2</span><i style="--w:93%"></i><b>0.249</b></div>'
             '<em>−7%</em></div>')
    cards = (
        (v_seats, '<span class="pr-cpn">' + str(seats) + '</span>', "clients you film for", ""),
        (v_clips, '<span class="pr-cpn">' + str(clips) + '</span>', f"clips a {per}", ""),
        (v_brand, "", "Your name and logo", ""),
        # the coach's own field test (power meter, track, AeroLab): Flapp logs and
        # compares it per setup, it does not measure drag from the video
        (v_cda, '<span class="pr-cpn">CdA</span>', "from your field test, per setup", " pr-cpc-hot"),
    )
    return "".join(f'<div class="pr-cpc{hot}">{v}<div class="pr-cpk">{n}<h4>{t}</h4></div></div>'
                   for v, n, t, hot in cards)


def _coach_plan(mode: str, tour: bool = True) -> str:
    if mode != "landing" or not COACH_PLAN_PREVIEW:
        return ""
    from app.models.user import TIER_COACH, athlete_limit

    seats = athlete_limit(TIER_COACH)
    saved = round((1 - COACH_PLAN_YEAR / (COACH_PLAN_MONTH * 12)) * 100)
    bento = _coach_bento()
    return (
        '<div class="pr-cp" id="pr-coachplan">'
        '<p class="pr-cp-eye">For coaches &amp; bike fitters <span class="pr-cp-new">New</span></p>'
        '<h3 class="pr-cph"><span>Flapp Coach.</span> <span class="dim">Your whole squad, one screen</span></h3>'
        f'<div class="pr-cp-bento">{bento}</div>'
        '<div class="pr-cp-offer">'
        '<div class="pr-cp-price">'
        f'<span class="pr-amt"><span class="py">{usd(round(COACH_PLAN_YEAR / 12))}</span>'
        f'<span class="pm">{usd(COACH_PLAN_MONTH)}</span><span class="pr-per"> /mo</span></span>'
        f'<span class="pr-cp-terms"><span class="py">billed yearly as {usd(COACH_PLAN_YEAR)} · save {saved}% · '
        f'{usd(round(COACH_PLAN_YEAR / 12 / seats))} a client</span>'
        # no review on the coach plan's year (Artur 2026-12-02); Full yearly keeps its one
        f'<span class="pm">billed monthly · {usd(round(COACH_PLAN_MONTH / seats))} a client</span> · <b>Full</b> included'
        '</span>'
        '</div>'
        '<div class="pr-cp-act">'
        f'<a class="pr-btn pr-btn-enthusiast" href="{COACH_PLAN_HREF}">Start with your squad</a>'
        + ('<a class="pr-cp-tour" href="#coaches">Explore the dashboard ↓</a>' if tour else '') +
        '</div></div>'
        f'<p class="pr-cp-club">More than {seats} clients? <a href="mailto:{SUPPORT_EMAIL}?subject=Coach%20plan%20for%20a%20club">Write to us</a></p>'
        '</div>'
    )


COACH_PAGE_HREF = "/coach"
COACH_PLAN_TOKEN = "<!--COACH-PLAN-->"


def coach_page_prices() -> dict[str, str]:
    """The amounts /coach quotes in its words (its board scene), so they are
    the plan's own and cannot drift from the price panel under them. One
    price on the page: the yearly plan the panel opens on, per month."""
    from app.models.user import TIER_COACH, athlete_limit

    seats = athlete_limit(TIER_COACH)
    return {
        # the scene's big number: the bare amount fits its column; the line under it names US$
        "<!--COACH-YM-BIG-->": money(round(COACH_PLAN_YEAR / 12)),
        "<!--COACH-Y-->": usd(COACH_PLAN_YEAR),
        "<!--COACH-PCY-->": usd(round(COACH_PLAN_YEAR / 12 / seats)),
    }


def _coach_teaser(mode: str) -> str:
    """The landing's way to the coach page. Since 2026-11-30 (Artur: "too thin")
    it carries the plan itself: how it works in a line, the price with its
    terms, the four facts as the coach plan draws them, and two ways on."""
    if mode != "landing" or not COACH_PLAN_PREVIEW:
        return ""
    from app.models.user import TIER_COACH, athlete_limit

    seats = athlete_limit(TIER_COACH)
    saved = round((1 - COACH_PLAN_YEAR / (COACH_PLAN_MONTH * 12)) * 100)
    arrow = ('<svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M4 10h12m0 0l-5-5m5 5l-5 5" '
             'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
    return (
        '<div class="pr-ct pr-ct-rich" id="pr-coachplan">'
        '<div class="pr-ct-top"><div class="pr-ct-txt">'
        '<p class="pr-cp-eye">For coaches &amp; bike fitters <span class="pr-cp-new">New</span></p>'
        '<h3 class="pr-cph"><span>Flapp Coach.</span> <span class="dim">Your whole squad, one screen</span></h3>'
        '<p class="pr-ct-lede">Send your athletes one link. Their clips land on your board with the score '
        'and every angle, and you see who needs you first</p>'
        '<p class="pr-ct-sub"><span class="pr-ct-amt">'
        f'<span class="py">{usd(round(COACH_PLAN_YEAR / 12))}</span><span class="pm">{usd(COACH_PLAN_MONTH)}</span>'
        '<small>/mo</small></span><span class="pr-ct-terms">'
        f'<span class="py">billed yearly as {usd(COACH_PLAN_YEAR)} · save {saved}% · </span>'
        f'<span class="pm">billed monthly · </span><b>Full</b> for you included</span></p>'
        '<div class="pr-ct-act">'
        f'<a class="pr-ct-go" href="{COACH_PAGE_HREF}">See the coach area{arrow}</a>'
        f'<a class="pr-ct-alt" href="{COACH_PLAN_HREF}">Start with your squad</a>'
        '</div></div>'
        '<div class="pr-ct-art" aria-hidden="true">'
        '<img class="a" src="/media/v3/app-home.webp" alt="" loading="lazy" width="540" height="1169">'
        '<img class="b" src="/media/v3/cam-go.webp" alt="" loading="lazy" width="540" height="1169">'
        '</div></div>'
        f'<div class="pr-cp-bento">{_coach_bento()}</div>'
        f'<p class="pr-cp-club">{seats} clients included · more than that? '
        f'<a href="mailto:{SUPPORT_EMAIL}?subject=Coach%20plan%20for%20a%20club">Write to us</a></p>'
        '</div>'
    )


def render_coach_plan() -> str:
    """The coach plan on its own, for /coach: the same card and prices the
    landing used to carry, with the period switch that drives them -- its
    badge the coach plan's own saving, not the athlete plans'. Yearly first here
    (Artur 2026-11-29): the board's last step already says the yearly price,
    and a coach buys for a season, unlike an athlete holding a first report."""
    coach_saved = round((1 - COACH_PLAN_YEAR / (COACH_PLAN_MONTH * 12)) * 100)
    return (
        f"<style>{PRICING_CSS}</style>"
        '<div class="pr pr-only-cp" data-mode="landing" data-period="year">'
        f"{_period_toggle(coach_saved, first='year')}{_coach_plan('landing', tour=False)}"
        f'<p class="pr-foot">{FOOTNOTE}</p></div>'
    )


def _ask() -> str:
    return (
        '<div class="pr-ask"><div><h3 class="pr-h3">Not sure which plan fits?</h3>'
        "<p>Ask before you pay. A real person reads every question and writes back to you.</p></div>"
        f'<a class="pr-btn-o" href="mailto:{SUPPORT_EMAIL}">{SUPPORT_EMAIL}</a></div>'
    )


def _research() -> str:
    return (
        '<div class="pr-research"><h3 class="pr-h3">Built on our own research</h3><div>'
        '<a href="/academy/kona-2026-pro-bike-positions"><b>80 pro bike positions, measured</b>'
        "<span>The same tool you get, run on the Kona 2026 field. Read the study →</span></a>"
        '<a href="/academy/kona-2026-hip-over-crank"><b>Kona pros don\'t sit higher. They sit '
        'further forward</b><span>31 pros and 68 age-groupers: the pros\' hips sit 4–5 cm '
        "further over the crank. Read the study →</span></a></div></div>"
    )


def render_pricing(mode: str = "landing") -> str:
    """The whole pricing block for ``mode`` "landing" (links) or "app" (slots)."""
    tiers = [CARD_BY_ID[t] for t in _TIERS]
    research = _research() if mode == "app" else ""
    # The landing page opens on Yearly (Artur 2026-11-30): a visitor there is
    # choosing a plan, and US$5.75 a month is the price that reads. The app stays
    # on Monthly, where the abandoned yearly checkouts were (see _period_toggle).
    first = "year" if mode == "landing" else "month"
    return (
        f"<style>{PRICING_CSS}</style>"
        f'<div class="pr" data-mode="{mode}" data-period="{first}" data-pick="E,F" data-hide="S">'
        f"{_period_toggle(first=first)}{_desk_table(tiers, mode)}{_mob(tiers, mode)}"
        f"{_coach_plan_app(mode)}{_coach(mode)}{_swim(mode)}{_coach_teaser(mode)}{_ask()}{research}"
        f'<p class="pr-foot">{FOOTNOTE}</p></div>'
    )


def render_landing_pricing() -> str:
    """The landing page's pricing block (see render_pricing), and the form its
    coach buttons open."""
    return render_pricing("landing") + guest_dialog()


# The coach order from the home page, without signing up (services/guest.py).
# Rendered here so its prices are the price list's; landing.html drives it.
GUEST_TIPS = {
    "bike": "Side-on, the whole bike in frame, camera at hip height. 15–30 s of steady pedalling.",
    "run": "Side-on, the whole body in frame, 10 s or more of steady running. A treadmill is fine.",
    "swim": "Underwater from the side, 30–60 cm deep, 3–5 m away, two or three lengths. "
            "Ask the pool first, and film only your own lane.",
}
GUEST_POSITIONS = (("road_hoods", "Road · hoods"), ("road_drops", "Road · drops"),
                   ("tt_aero", "Time trial"), ("triathlon", "Triathlon"), ("casual", "Casual"))
GUEST_STROKES = (("freestyle", "Freestyle"), ("breaststroke", "Breaststroke"),
                 ("backstroke", "Backstroke"), ("butterfly", "Butterfly"))


# What a guest gets, shown before they pay: Coach Notes as they land on the
# report (the first thing, three notes); the Expert Review shows the app's
# whole sample. Notes wording is ours, shown unsigned; swap in Bogdan's own
# once he writes them
# (Artur, 2026-11-01).
GUEST_NOTES_EXAMPLES = {
    "bike": (
        "Slide the saddle forward 1–1.5 cm and bring the bars with it. You're sitting behind the bike, mate.",
        ("Your hips are well behind the cranks, so your arms just rest on the pads with no weight on them. "
         "Moving forward puts you over the pedals and takes the load off your lower back.",
         "Once the saddle's forward, check the height again. Forward makes it effectively lower, "
         "so it may want 3–5 mm up.",
         "Your knee comes close to your chest at the top of the stroke. Not urgent, but if it still feels "
         "jammed after the move, shorter cranks are the next thing to try."),
    ),
    "run": (
        "Stop reaching with the front foot. Land under your hips.",
        ("Your foot lands well ahead of you with the knee nearly straight, so every step brakes a little. "
         "You can see the body check on each contact.",
         "Cadence will come up by itself once the step is shorter. Don't chase 180 with a metronome yet.",
         "Posture and arms are good: relaxed shoulders, a slight lean from the ankles. Leave them alone."),
    ),
    "swim": (
        "Get your head down, mate. Look at the bottom of the pool, not ahead.",
        ("Because you look forward, your hips and legs sink and you drag them behind you. "
         "Head down and the legs come up on their own.",
         "When you breathe you lift the whole head. Turn it with the body and keep one goggle in the water.",
         "Nice high elbow on the right arm. The left one crosses the centre line at entry: "
         "put it in in front of the shoulder."),
    ),
}


def _guest_examples() -> str:
    """Every example, hidden but the one for the picked sport and product."""
    def by(sport: str) -> str:
        # Unsigned until the coach has written his own: these words are ours,
        # so they must not carry his name. Nothing measures a swimmer.
        seen = "watching your clip" if sport == "swim" else "watching your clip and reading the analysis"
        return f'<p class="go-exby">Illustrative wording. Yours is written by the coach after {seen}.</p>'

    out = []
    for sport, (first, notes) in GUEST_NOTES_EXAMPLES.items():
        lis = "".join(f"<li>{n}</li>" for n in notes)
        out.append(
            f'<div class="go-excard" data-plan="notes" data-sport="{sport}" hidden>'
            '<p class="go-exeye">Coach Notes · example, not your clip</p>'
            f'<p class="go-exfirst"><span>First thing to change</span>{first}</p>'
            f"<ol>{lis}</ol>{by(sport)}</div>")
    out.append(_review_sample())
    return "".join(out)


def _review_sample() -> str:
    """The whole sample Expert Review, the one the app's pricing page shows,
    for every sport until the coach's own bike sample is approved. Unsigned,
    and no PDF promised (Artur, 2026-11-01)."""
    from app.services.expert_review import SAMPLE_CONTEXT, SAMPLE_REPORT
    from app.services.review_pdf import _e, _md

    r = SAMPLE_REPORT

    def sec(title: str, body: str) -> str:
        return f'<div class="go-exsec"><span>{title}</span>{body}</div>' if body else ""

    prios = "".join(
        f'<div class="go-expri"><b>Priority {i} · {_e(p["title"])}</b>'
        f'<p><i>What I see</i>{_e(p["why"])}</p><p><i>What to do</i>{_e(p["change"])}</p>'
        f'<p><i>How you\'ll know</i>{_e(p["check"])}</p></div>'
        for i, p in enumerate(r["priorities"], 1))
    return (
        '<div class="go-excard" data-plan="expert" data-sport="any" hidden>'
        f'<p class="go-exeye">Expert Review · sample · {_e(SAMPLE_CONTEXT["when"])}</p>'
        f'<div class="go-exverdict"><span>The verdict</span>{_md(r["verdict"])}</div>'
        + sec("What I see", _md(r["seen"]))
        + sec("What's already working", _md(r["working"]))
        + sec("Fix these, in this order", prios)
        + sec("The next four weeks", _md(r["plan"]))
        + sec("Don't change this", _md(r["dont_change"]))
        + sec("When to film again", _md(r["retest"]))
        + '<p class="go-exby">A sample. Yours is written for your own clip.</p></div>')


def guest_dialog() -> str:
    n_price = usd(CARD_BY_ID["notes"].prices[0].amount)
    e_price = usd(CARD_BY_ID["expert"].prices[0].amount)
    sports = "".join(
        f'<label><input type="radio" name="sport" value="{v}"{" checked" if v == "bike" else ""}>'
        f"<span>{t}</span></label>"
        for v, t in (("bike", "Bike"), ("run", "Run"), ("swim", "Swim")))
    plans = (
        f'<label class="go-plan"><input type="radio" name="plan" value="notes" checked data-price="{n_price}">'
        f"<span><b>Coach Notes · {n_price}</b><small>The first thing to change and 3 notes · 72 hours</small></span></label>"
        f'<label class="go-plan"><input type="radio" name="plan" value="expert" data-price="{e_price}">'
        f"<span><b>Expert Review · {e_price}</b><small>What to fix in what order, with drills · 5 days</small></span></label>"
    )
    opts = lambda pairs: "".join(f'<option value="{v}">{t}</option>' for v, t in pairs)  # noqa: E731
    tips = "".join(f'<p class="go-tip" data-for="{k}"{" hidden" if k != "bike" else ""}>{v}</p>'
                   for k, v in GUEST_TIPS.items())
    return f"""<style>{GUEST_CSS}</style>
<dialog class="go" id="guestOrder" aria-labelledby="goTitle">
<form class="go-form" id="goForm" novalidate>
  <div class="go-head"><div><p class="go-eye">No account needed</p>
    <h3 id="goTitle">Send your clip to the coach</h3></div>
    <button class="go-x" type="button" id="goClose" aria-label="Close">&times;</button></div>
  <fieldset class="go-seg"><legend>What is in the clip</legend>{sports}</fieldset>
  <fieldset class="go-plans"><legend>What you get</legend>{plans}</fieldset>
  <details class="go-ex" id="goEx"><summary>See an example of what you get</summary>{_guest_examples()}</details>
  {tips}
  <label class="go-field" data-only="bike">Position<select id="goPosition">{opts(GUEST_POSITIONS)}</select></label>
  <label class="go-field" data-only="swim" hidden>Stroke<select id="goStroke">{opts(GUEST_STROKES)}</select></label>
  <label class="go-field">Your clip<input type="file" id="goFile" accept="video/*" required></label>
  <label class="go-field"><span>What should the coach look at? <i>optional</i></span>
    <textarea id="goFocus" maxlength="200" rows="2" placeholder="e.g. My knee hurts after an hour"></textarea></label>
  <label class="go-field">Your email<input type="email" id="goEmail" autocomplete="email" required></label>
  <p class="go-fine">We make a Flapp account with this email so you can read the answer: after paying you get a link to set a password.</p>
  <label class="go-check"><input type="checkbox" id="goPrivacy" required>
    <span>I agree to the <a href="/terms" target="_blank" rel="noopener">Terms</a> and the
    <a href="/privacy" target="_blank" rel="noopener">Privacy Policy</a>.</span></label>
  <label class="go-check"><input type="checkbox" id="goMarketing">
    <span>Send me training tips and product news. <i>Optional</i></span></label>
  <button class="go-go" type="submit" id="goGo">Upload and pay {n_price}</button>
  <div class="go-prog" id="goProg" hidden><div class="go-bar"><i id="goBar"></i></div><span id="goProgTxt"></span></div>
  <p class="go-err" id="goErr" role="alert"></p>
  <p class="go-fine">The clip is taken as it is. If the coach can't read it, we'll ask you to film it again or refund you.</p>
</form>
</dialog>
<div class="go-done" id="goDone" role="status" hidden><p id="goDoneTxt"></p>
  <button type="button" class="go-x" id="goDoneX" aria-label="Close">&times;</button></div>"""


GUEST_CSS = """
.go{margin:auto;overflow:auto;overscroll-behavior:contain;border:0;padding:0;border-radius:var(--radius-xl,16px);width:min(560px,calc(100vw - 32px));max-height:calc(100dvh - 32px);background:var(--c-bg);color:var(--c-ink);box-shadow:var(--shadow-lg)}
.go::backdrop{background:rgba(11,24,47,.6)}
.go [hidden],.go-done[hidden]{display:none!important}
.go-form{display:flex;flex-direction:column;gap:14px;padding:24px 24px 20px;font:15px/1.5 var(--f-body)}
.go-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px}
.go-eye{margin:0 0 4px;font:500 11px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--c-coral)}
.go h3{margin:0;font:900 italic 24px/1.15 var(--f-brand);letter-spacing:-.01em}
.go-x{border:0;background:transparent;font-size:26px;line-height:1;color:var(--c-ink-faint);cursor:pointer;padding:2px 6px}
.go fieldset{border:0;margin:0;padding:0;display:flex;gap:8px;flex-wrap:wrap}
.go legend{font:500 11px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink-faint);margin-bottom:6px;padding:0}
.go-seg label{flex:1 1 0;min-width:80px}
.go-seg input,.go-plan input{position:absolute;opacity:0;pointer-events:none}
.go-seg span{display:block;text-align:center;padding:9px 10px;border:1px solid var(--c-line-strong);border-radius:8px;font-weight:600;cursor:pointer}
.go-seg input:checked+span{background:var(--c-brand-navy);border-color:var(--c-brand-navy);color:#fff}
.go-plans{flex-direction:column}
.go-plan span{display:flex;flex-direction:column;padding:10px 14px;border:1px solid var(--c-line-strong);border-radius:10px;cursor:pointer}
.go-plan small{color:var(--c-ink-soft);font-size:13px}
.go-plan input:checked+span{border-color:var(--c-coral-btn);box-shadow:inset 0 0 0 1px var(--c-coral-btn);background:var(--c-panel)}
.go-seg input:focus-visible+span,.go-plan input:focus-visible+span{box-shadow:var(--ring)}
.go-ex{border:1px solid var(--c-line);border-radius:10px;background:var(--c-panel)}
.go-ex summary{cursor:pointer;padding:10px 14px;font-weight:600;font-size:14px;color:var(--c-blue);list-style:none}
.go-ex summary::-webkit-details-marker{display:none}
.go-ex summary::after{content:" ▾"}
.go-ex[open] summary::after{content:" ▴"}
.go-excard{display:flex;flex-direction:column;gap:10px;margin:0 10px 10px;padding:14px 16px;border-radius:8px;background:var(--c-bg);border:1px solid var(--c-line);font-size:14px;line-height:1.5}
.go-excard p{margin:0}
.go-exeye{font:500 10.5px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--c-ink-faint)}
.go-exfirst,.go-exverdict{font-weight:600;color:var(--c-ink)}
.go-exfirst span,.go-exverdict span{display:block;font:500 10.5px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--c-coral);margin-bottom:2px}
.go-excard ol{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:6px;color:var(--c-ink-soft)}
.go-expri{display:flex;flex-direction:column;gap:4px;padding:10px 12px;border-left:3px solid var(--c-coral-btn);background:var(--c-panel);border-radius:0 6px 6px 0}
.go-expri p{color:var(--c-ink-soft)}
.go-expri i{font-style:normal;font-weight:600;color:var(--c-ink);margin-right:6px}
.go-exmore{color:var(--c-ink-soft);font-size:13px}
.go-exby{color:var(--c-ink-faint);font-size:13px}
.go-exby b{color:var(--c-ink);font-weight:600}
.go-exverdict{font-weight:500}
.go-exsec{display:flex;flex-direction:column;gap:6px;color:var(--c-ink-soft)}
.go-exsec>span{font:500 10.5px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink-faint)}
.go-exsec b,.go-exverdict b{color:var(--c-ink)}
.go-exverdict p+p,.go-exsec p+p{margin-top:6px}
.go-tip{margin:0;padding:10px 12px;border-radius:8px;background:var(--c-panel);font-size:13.5px;color:var(--c-ink-soft)}
.go-field{display:flex;flex-direction:column;gap:5px;font-weight:600;font-size:14px}
.go-field i,.go-check i{font-style:normal;font-weight:400;color:var(--c-ink-faint)}
.go-field input,.go-field select,.go-field textarea{font:400 15px var(--f-body);padding:10px 12px;border:1px solid var(--c-line-strong);border-radius:8px;background:var(--c-bg);color:var(--c-ink);width:100%;box-sizing:border-box}
.go-check{display:flex;gap:10px;align-items:flex-start;font-size:14px}
.go-check input{margin-top:4px;flex:none}
.go-fine{margin:0;font-size:13px;color:var(--c-ink-faint)}
.go-go{min-height:48px;border:0;border-radius:8px;background:var(--c-coral-btn);color:#fff;font:700 16px var(--f-body);cursor:pointer}
.go-go:disabled{opacity:.6;cursor:default}
.go-prog{display:flex;align-items:center;gap:12px;font-size:13px;color:var(--c-ink-soft)}
.go-bar{flex:1;height:6px;background:var(--c-line);border-radius:999px;overflow:hidden}
.go-bar i{display:block;height:100%;width:0;background:var(--c-blue);transition:width .15s}
.go-err{margin:0;color:var(--c-coral-dk);font-size:14px}
.go-err:empty{display:none}
.go-done{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:60;display:flex;gap:12px;align-items:flex-start;width:min(560px,calc(100vw - 32px));padding:16px 18px;border-radius:12px;background:var(--c-brand-navy);color:#fff;box-shadow:var(--shadow-lg);font:15px/1.5 var(--f-body)}
.go-done p{margin:0}
.go-done .go-x{color:#fff}
"""


# Colours come from tokens.css, which both pages load; the tints are mixed from
# them so the block follows the app's dark theme too.
PRICING_CSS = """
.pr{container-type:inline-size;display:flex;flex-direction:column;gap:22px;color:var(--c-ink);font-family:var(--f-body);margin-top:24px}
.pr[data-period=year] .pm,.pr[data-period=month] .py{display:none}
.pr small{display:block;font-size:12.5px;line-height:1.4;color:var(--c-ink-faint);font-weight:400;margin-top:2px}
.pr b{font-weight:700}
.pr-soft{color:var(--c-ink-faint)}
.pr-good{color:var(--st-good-fill)}
.pr-new{display:inline-block;margin-left:6px;font:italic 600 12px var(--f-body);color:var(--c-coral-text)}
.pr-period{align-self:center;display:inline-flex;gap:4px;padding:4px;background:var(--c-bg);border:1px solid var(--c-line);border-radius:999px}
.pr-period button{font:600 14px var(--f-body);padding:10px 18px;min-height:44px;border:0;border-radius:999px;background:transparent;color:var(--c-ink-soft);cursor:pointer}
.pr-period button[aria-pressed=true]{background:var(--c-brand-navy);color:#fff}
.pr-save{display:inline-block;margin-left:4px;font:700 11px var(--f-body);padding:3px 7px;border-radius:999px;background:var(--st-good-bg);color:var(--st-good)}
.pr-name{font-weight:700;font-size:18px;color:var(--c-head)}
.pr-lead{font:500 11px var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--c-ink-faint)}
.pr-col-enthusiast .pr-lead{color:var(--c-coral-text)} .pr-col-full .pr-lead{color:var(--c-blue)}
.pr-pills{display:flex;flex-wrap:wrap;gap:6px;justify-content:center}
.pr-pill{font:600 13px/1.3 var(--f-body);color:var(--c-ink-soft);white-space:nowrap}
.pr-col-enthusiast .pr-pill{color:var(--c-coral-dk)}
.pr-col-full .pr-pill{color:var(--c-head)}
.pr-amt{font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:34px;line-height:1.05;color:var(--c-head)}
/* The plan we recommend: its price and its edge in the speed gradient. */
@supports ((-webkit-background-clip:text) or (background-clip:text)){
  .pr-col-full .pr-amt{color:var(--c-head)}
}
.pr-table thead th.pr-col-full{background:none}
.pr-per{font:400 13px var(--f-mono);font-style:normal;letter-spacing:0;color:var(--c-ink-faint)}
.pr-billed{font-size:13px;color:var(--c-ink-soft);font-weight:500}
.pr-clip{display:block;font:500 11.5px var(--f-mono);letter-spacing:.02em;color:var(--c-ink-faint);margin-top:2px}
.pr-tile .pr-clip{display:none}
.pr-btn{display:flex;align-items:center;justify-content:center;width:100%;box-sizing:border-box;min-height:48px;padding:12px 14px;border-radius:8px;font:700 15px var(--f-body);text-decoration:none;cursor:pointer;border:1.5px solid transparent;text-align:center}
.pr-btn-starter{background:var(--c-bg);color:var(--c-head);border-color:var(--c-head)}
.pr-btn-enthusiast{background:var(--c-coral-btn);color:#fff}
.pr-btn-full{background:var(--c-brand-navy);color:#fff}
.pr-btn:hover{filter:brightness(.93)}
.pr-btn-dead{background:var(--c-panel);color:var(--c-ink-disabled);cursor:default}
.pr-slot{display:block;width:100%}
.pr-slot[data-slot=expert-price],.pr-slot[data-slot=sample]{display:inline;width:auto}
.pr-btn-s-main{background:var(--c-coral-btn)!important;color:#fff}
/* two classes: .pr-btn-s (below) sets white text and would win on source order,
   which printed white on white wherever the page is light */
.pr-btn-s.pr-btn-s-quiet{background:transparent!important;color:var(--c-head);box-shadow:inset 0 0 0 1.5px var(--c-head)}
.pr-cmember{display:block;margin-top:4px;font:500 12px var(--f-body);color:var(--c-ink-soft)}
.pr-btn-s{display:inline-flex;align-items:center;justify-content:center;box-sizing:border-box;min-height:42px;padding:9px 18px;border-radius:999px;background:var(--c-brand-navy);color:#fff;font:700 14px var(--f-body);text-decoration:none;border:0;cursor:pointer}
.pr-btn-s:disabled{opacity:.45;cursor:default}
.pr-btn-o{display:inline-flex;align-items:center;justify-content:center;box-sizing:border-box;min-height:44px;padding:10px 18px;border-radius:8px;border:1.5px solid var(--c-head);color:var(--c-head);font:700 15px var(--f-body);text-decoration:none;background:var(--c-bg)}
.pr-yes{color:var(--c-ink);font-weight:600;font-size:15px}
.pr-no{color:var(--c-ink-faint)}
/* ---- desktop: the table, ruled like a research report: heavy rules top and
   bottom, a thin one under the heads, hairlines between rows ---- */
.pr-tablewrap{overflow-x:auto;background:var(--c-bg);padding:4px 24px 16px}
.pr-table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.4;font-variant-numeric:tabular-nums lining-nums;min-width:760px;table-layout:fixed;border-top:2px solid var(--c-brand-navy);border-bottom:2px solid var(--c-brand-navy)}
.pr-table th,.pr-table td{padding:9px 16px;text-align:center;vertical-align:top;border-bottom:1px solid var(--c-line)}
.pr-table thead th{vertical-align:bottom;padding:22px 14px 18px;border-bottom:1px solid var(--c-brand-navy)}
.pr-table tbody th{text-align:left;font-weight:500;width:31%}
.pr-table td{color:var(--c-ink)}
.pr-table small{font-size:12px;margin-top:1px}
.pr-table thead .pr-col-enthusiast,.pr-table tbody tr:not(.pr-grp)>:nth-child(3){background:color-mix(in srgb,var(--c-ink) 4%,var(--c-bg))}
.pr-table tr:last-child>*{border-bottom:0}
.pr-table .pr-what{text-align:left;vertical-align:bottom;font-size:13px;color:var(--c-ink-faint);font-weight:500}
.pr-table tr.pr-grp th{background:transparent;font:700 11.5px var(--f-body);letter-spacing:.06em;text-transform:uppercase;color:var(--c-head);padding:18px 16px 6px;border-bottom:1px solid color-mix(in srgb,var(--c-head) 30%,var(--c-bg))}
.pr-table .pr-new{color:var(--c-coral-text);background:none;padding:0}
.pr-fn{font-size:10px;font-weight:600;color:var(--c-blue);margin-left:2px}
.pr-tnotes{margin:10px 0 0;font-size:11.5px;line-height:1.55;color:var(--c-ink-faint)}
.pr-head{display:flex;flex-direction:column;gap:7px;align-items:center}
.pr-head .pr-pills{min-height:26px}
.pr-head .pr-billed{min-height:18px;margin-bottom:6px}
.pr-bumprow{display:flex;justify-content:center;margin-top:14px}
.pr-bump{display:flex;gap:12px;align-items:center;margin:0;padding:12px 16px;border:1.5px dashed var(--c-line-strong);border-radius:10px;background:var(--c-bg);font-size:14.5px;line-height:1.45;max-width:660px;box-sizing:border-box}
.pr-bump input{width:20px;height:20px;margin:0;flex:none;accent-color:var(--c-brand-navy)}
.pr-plus{flex:none;width:22px;height:22px;border-radius:999px;background:var(--c-panel);color:var(--c-head);font-weight:700;display:flex;align-items:center;justify-content:center}
/* ---- phone: three at a glance, a card per plan, compare any two ---- */
.pr-mob{display:none;flex-direction:column;gap:16px}
.pr-tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.pr-tile{display:flex;flex-direction:column;align-items:center;text-align:center;gap:3px;padding:14px 6px 12px;background:var(--c-bg);border:1.5px solid var(--c-line);border-radius:14px;text-decoration:none;color:inherit}
.pr-tile.pr-col-enthusiast{border-color:color-mix(in srgb,var(--c-coral-btn) 40%,var(--c-bg))}
.pr-tile.pr-col-full{border:2px solid var(--c-blue);background:color-mix(in srgb,var(--c-blue) 6%,var(--c-bg))}
.pr-tile .pr-name{font-size:15px}
.pr-short{font:500 10px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink-faint)}
.pr-col-enthusiast .pr-short{color:var(--c-coral-dk)} .pr-col-full .pr-short{color:var(--c-blue)}
.pr-tile .pr-amt{font-size:22px;margin-top:6px}
.pr-tile .pr-per{display:none}
.pr-tile .pr-billed{font-size:11.5px;color:var(--c-ink-faint);font-weight:400}
.pr-key{align-self:stretch;margin-top:8px;padding-top:8px;border-top:1px solid var(--c-line);font-size:13px;font-weight:600;line-height:1.3}
.pr-tilenote{margin:-6px 0 0;text-align:center;font-size:14px;color:var(--c-ink-faint)}
.pr-tocompare{align-self:center;display:inline-flex;align-items:center;min-height:44px;padding:0 18px;border:1.5px solid var(--c-head);border-radius:999px;font-size:15px;font-weight:700;color:var(--c-head);text-decoration:none;background:var(--c-bg)}
.pr-card{background:var(--c-bg);border:1px solid var(--c-line);border-radius:16px;padding:22px 20px;display:flex;flex-direction:column;gap:14px;scroll-margin-top:72px}
.pr-card.pr-col-enthusiast{border:2px solid color-mix(in srgb,var(--c-coral-btn) 40%,var(--c-bg))}
.pr-card.pr-col-full{border:2px solid var(--c-blue);background:var(--c-bg)}
.pr-cardhead{display:flex;flex-direction:column;gap:6px;align-items:flex-start}
.pr-cardhead .pr-name{font-size:22px}
.pr-cardhead .pr-pills{justify-content:flex-start}
.pr-cardprice{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 10px}
.pr-plusfrom{margin:0;padding-top:14px;border-top:1px solid var(--c-line);font-size:15px;font-weight:700;color:var(--c-head)}
.pr-list{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:12px}
.pr-list li{display:grid;grid-template-columns:22px minmax(0,1fr);gap:10px;font-size:16px;line-height:1.4}
.pr-list small{font-size:14px}
.pr-tick{color:var(--st-good-fill);font-weight:700;font-size:18px;line-height:1.3}
.pr-card .pr-bump{font-size:15px}
.pr-compare{display:flex;flex-direction:column;gap:12px;scroll-margin-top:72px;margin-top:8px}
.pr-h3{margin:0;font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:26px;line-height:1.1;color:var(--c-head)}
.pr-compare .pr-soft{margin:-6px 0 0;font-size:16px}
.pr-chips{display:flex;gap:8px}
.pr-chip{flex:1;min-height:46px;border-radius:999px;font:700 15px var(--f-body);cursor:pointer;background:var(--c-bg);color:var(--c-head);border:1.5px solid var(--c-line-strong)}
.pr-chip[aria-pressed=true]{background:var(--c-brand-navy);color:#fff;border-color:var(--c-brand-navy)}
.pr-chip[aria-pressed=true]::before{content:"✓ "}
.pr-chip[aria-pressed=false]::before{content:"+ "}
.pr-cbox{background:var(--c-bg);border-top:2px solid var(--c-brand-navy);border-bottom:2px solid var(--c-brand-navy);font-variant-numeric:tabular-nums lining-nums}
.pr-vs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
.pr[data-hide=S] [data-t=S],.pr[data-hide=E] [data-t=E],.pr[data-hide=F] [data-t=F]{display:none}
.pr-chead{border-bottom:1px solid var(--c-brand-navy)}
.pr-vhead{padding:12px 16px 8px;font-size:16px;font-weight:700;color:var(--c-head)}
.pr-crow{border-bottom:1px solid var(--c-line)}
.pr-clabel{display:block;padding:12px 16px 2px;font-size:13.5px;color:var(--c-ink-faint)}
.pr-v{padding:2px 16px 12px;font-size:16px;font-weight:600}
.pr-v .pr-yes{font-size:17px}
.pr-v .pr-no{font-weight:400}
.pr-v small{font-size:13px}
.pr:not(.pr-showall)[data-hide=F] .same-SE,.pr:not(.pr-showall)[data-hide=E] .same-SF,.pr:not(.pr-showall)[data-hide=S] .same-EF{display:none}
.pr-all{display:flex;align-items:center;gap:12px;padding:12px 16px;min-height:44px;box-sizing:border-box;font-size:15px;font-weight:600;color:var(--c-head);cursor:pointer}
.pr-all input{width:22px;height:22px;margin:0;flex:none;accent-color:var(--c-brand-navy)}
/* ---- the human add-ons ---- */
/* the human part is lit warm, where the plans above are cool blue */
.pr-coach{position:relative;display:flex;flex-direction:column;gap:16px;margin-top:22px;padding:24px 24px 22px;border-radius:22px;
  background:radial-gradient(70% 90% at 0% 0%,color-mix(in srgb,var(--c-coral-btn) 14%,transparent),transparent 60%),
    radial-gradient(50% 70% at 100% 100%,color-mix(in srgb,#E2A24A 10%,transparent),transparent 65%),
    color-mix(in srgb,var(--c-panel) 85%,transparent);
  border:1px solid color-mix(in srgb,var(--c-coral-btn) 22%,var(--c-line));box-shadow:0 30px 70px -36px rgba(3,10,24,.55)}
.pr-eyebrow{margin:0;font:500 11px var(--f-mono);letter-spacing:.1em;text-transform:uppercase;color:var(--c-blue)}
.pr-h2{margin:0;font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:30px;line-height:1.1;color:var(--c-head)}
.pr-cname{display:flex;align-items:baseline;gap:10px;white-space:nowrap;font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:24px;color:var(--c-head)}
.pr-cname span{font:inherit}
.pr-sample{display:inline-flex;align-items:center;min-height:32px;margin-top:4px;font-weight:700;font-size:14px;color:var(--c-blue);text-decoration:underline;text-underline-offset:3px}
.pr-sample a{color:inherit}
.pr-good-sub{color:var(--st-good-fill)!important;font-weight:600!important}
.pr-ccgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.pr-ccard{position:relative;overflow:hidden;display:flex;flex-direction:column;align-items:flex-start;gap:8px;background:var(--c-bg);border:1px solid var(--c-line);border-radius:16px;padding:18px 20px}
.pr-ccard-main{border-color:color-mix(in srgb,var(--c-coral-btn) 45%,var(--c-line))}
.pr-cctop{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;width:100%}
.pr-cctop>div{display:flex;flex-direction:column;align-items:flex-start;gap:8px}
.pr-ccname{white-space:nowrap;margin:0;font:700 19px/1.2 var(--f-body);color:var(--c-head)}
.pr-ccpr{display:flex;flex-direction:column;align-items:flex-end;gap:3px}
.pr-ccamt{display:flex;align-items:baseline;gap:6px}
.pr-ccprice{font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.03em;font-size:40px;line-height:.95;color:var(--c-head)}
.pr-ccone{white-space:nowrap;font:500 11px var(--f-mono);letter-spacing:.06em;text-transform:uppercase;color:var(--c-ink-faint)}
.pr-ccpr .pr-cmember{margin:0;text-align:right;white-space:nowrap}
.pr-ccpr .pr-sample{min-height:28px;margin-top:2px;font-size:13.5px;white-space:nowrap}
.pr-ccline{margin:0;font-size:14.5px;line-height:1.45;color:var(--c-ink-soft);max-width:34ch}
.pr-ccbadge{white-space:nowrap;font:500 13px var(--f-body);color:var(--c-ink-soft)}
.pr-ccbadge::before{content:none}
.pr-cccta{position:relative;z-index:1;display:flex;align-items:center;flex-wrap:wrap;gap:10px 18px;margin-top:auto;padding-top:6px}
.pr-ccsub{position:relative;z-index:1;font-size:12px;line-height:1.45;color:var(--c-ink-faint);max-width:44ch}
.pr-ccsub .pr-good-sub{font-size:12px}
/* a real page of the sample review, sliding out of the card's corner */
.pr-ccpage{position:absolute;right:14px;bottom:-30px;width:132px;transform:rotate(6deg);transform-origin:100% 100%;border-radius:6px;overflow:hidden;
  box-shadow:0 18px 36px -10px rgba(3,10,24,.6),0 0 0 1px rgba(255,255,255,.12);transition:transform .3s ease,bottom .3s ease}
.pr-ccpage img{display:block;width:100%;height:auto}
.pr-ccpage:hover{transform:rotate(2deg);bottom:-18px}
.pr-ccard-main .pr-ccline,.pr-ccard-main .pr-ccsub{max-width:calc(100% - 170px)}
/* the hand-drawn stroke under "watches"; drawn as it scrolls in where the browser can */
.pr-hand{position:relative;display:inline-block;white-space:nowrap}
.pr-hand svg{position:absolute;left:-2%;bottom:-.2em;width:104%;height:.38em;overflow:visible;pointer-events:none}
.pr-hand path{fill:none;stroke:var(--c-coral-btn);stroke-width:3.2;stroke-linecap:round;vector-effect:non-scaling-stroke;stroke-dasharray:1;stroke-dashoffset:0}
@supports (animation-timeline:view()){
  @media(prefers-reduced-motion:no-preference){
    .pr-hand path{animation:pr-draw linear both;animation-timeline:view();animation-range:entry 30% cover 45%}
  }
}
@keyframes pr-draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
.pr-coach .pr-eyebrow{display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px}
.pr-human{color:var(--c-coral-text);font-weight:600}
.pr-human::before{content:none}
.pr-cohead{display:flex;align-items:center;justify-content:space-between;gap:12px 32px;flex-wrap:wrap}
.pr-ctitle{margin:8px 0 0;font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:26px;line-height:1.1;color:var(--c-head)}
/* the coach, on a dark glass plate so the line does not hang in the air */
.pr-cby{display:flex;align-items:center;gap:12px;margin:0;max-width:430px;padding:8px 14px 8px 8px;border-radius:14px;
  background:color-mix(in srgb,var(--c-panel) 70%,transparent);border:1px solid rgba(255,255,255,.1);
  -webkit-backdrop-filter:blur(14px) saturate(1.2);backdrop-filter:blur(14px) saturate(1.2);box-shadow:0 10px 30px rgba(3,10,24,.25)}
.pr-cby .pr-bk{width:44px;height:44px;font-size:14px}
.pr-cby b{display:block;font-size:14px;color:var(--c-head)}
.pr-cby small{display:block;font-size:12.5px;line-height:1.4;color:var(--c-ink-soft)}
.pr-bk{width:32px;height:32px;flex:none;border-radius:999px;background:var(--c-brand-navy);color:#fff;display:flex;align-items:center;justify-content:center;font:italic 900 12px var(--f-brand)}
/* ---- swimming: new, so it stands apart -- a fixed navy band in both themes
   (the theme's navy turns light blue in dark mode), the coral of the app's
   one action for the badge and the button ---- */
.pr-swim{scroll-margin-top:100px;display:block}
.pr-swim .pr-coach{margin-top:0}
.pr-coach-swim .pr-swbk{background:var(--c-brand-navy)}
.pr-coach-swim .pr-swbk svg{width:26px;height:26px}
.pr-swhonest{margin:0;font-size:12.5px;line-height:1.5;color:var(--c-ink-faint)}
.pr-coach-swim .pr-ccard-main .pr-ccline,.pr-coach-swim .pr-ccard-main .pr-ccsub{max-width:none}/* no PDF page to clear */
.pr-swnew{font:italic 600 12px var(--f-body);color:var(--c-coral-text)}
.pr-swrow{scroll-margin-top:100px;display:grid;grid-template-columns:auto minmax(0,1fr) auto;align-items:center;gap:14px 16px;padding-top:16px;border-top:1px solid var(--c-line)}
.pr-swrow .pr-swbk{width:44px;height:44px}
.pr-swrow .pr-swbk svg{width:26px;height:26px}
.pr-swtxt{margin:0;display:flex;flex-direction:column;gap:2px}
@media(max-width:640px){
  .pr-swrow{grid-template-columns:auto minmax(0,1fr);align-items:start}
  .pr-swrow .pr-btn-s{grid-column:1/-1;justify-self:start}
}
.pr-swtxt b{font:700 15.5px/1.3 var(--f-body);color:var(--c-head)}
.pr-swtxt span{font-size:13.5px;line-height:1.45;color:var(--c-ink-soft)}
.pr-swtxt small{font-size:12px;line-height:1.45;color:var(--c-ink-faint)}
/* the coach plan: a pro surface, no frame -- a deeper ground, a hairline of
   light on top, a faint glow from above; four bento cards, one offer bar */
.pr-cp{position:relative;display:flex;flex-direction:column;gap:14px;padding:30px 28px 24px;margin-top:6px;border-radius:22px;
  background:radial-gradient(60% 55% at 50% 0%,rgba(61,123,240,.16),transparent 70%),radial-gradient(40% 40% at 85% 0%,rgba(241,85,63,.08),transparent 70%),#0B0D12;
  border:0;border-top:1px solid rgba(255,255,255,.15);box-shadow:0 30px 80px -30px rgba(0,0,0,.6),inset 0 0 0 1px rgba(255,255,255,.04)}
.pr-cp-eye{margin:0;display:flex;align-items:center;gap:8px;font:500 11px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:rgba(242,244,247,.6)}
.pr-cp-new{padding:2px 8px;border-radius:999px;background:var(--c-coral-btn);color:#fff;font-weight:600}
.pr-cph{margin:0 0 10px;font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:clamp(28px,3vw,40px);line-height:1.08;color:#fff}
.pr-cph .dim{color:rgba(206,212,224,.55)}
.pr-cp-bento{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.pr-cpc{display:flex;flex-direction:column;gap:14px;padding:18px 18px 16px;overflow:hidden;border-radius:18px;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.08)}
.pr-cpc-hot{background:linear-gradient(180deg,rgba(61,123,240,.12),rgba(255,255,255,.03));border-color:rgba(110,139,255,.35)}
.pr-cpn{font-family:var(--f-brand);font-style:italic;font-weight:900;letter-spacing:-.02em;font-size:44px;line-height:1;color:#fff}
.pr-cpc-hot .pr-cpn{color:#9DB8FF}
.pr-cpc h4{margin:4px 0 0;font:600 16px/1.3 var(--f-body);color:#fff}
.pr-cpk{display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-top:auto}
.pr-cpk h4{margin:0}
.pr-cpv{position:relative;height:84px;display:flex;align-items:center}
/* seats: the clients as fifteen athletes */
.pr-cpv-seats{display:grid;grid-template-columns:repeat(5,24px);grid-auto-rows:24px;gap:6px 9px;align-content:center}
.pr-cpv-seats i{display:block;width:24px;height:24px;border-radius:50%;overflow:hidden;box-shadow:inset 0 0 0 1px rgba(255,255,255,.18)}
.pr-cpv-seats i::before{content:"";display:block;width:8px;height:8px;margin:5px auto 0;border-radius:50%;background:rgba(255,255,255,.8)}
.pr-cpv-seats i::after{content:"";display:block;width:16px;height:10px;margin:2px auto 0;border-radius:8px 8px 0 0;background:rgba(255,255,255,.8)}
.pr-cpv-seats .t-a{background:#2F5FD0}.pr-cpv-seats .t-b{background:#3E8E5A}.pr-cpv-seats .t-c{background:#C2553F}.pr-cpv-seats .t-d{background:#8A6BD1}
/* clips: real board frames, fanned */
.pr-cpv-clips img{position:absolute;top:10px;left:calc(var(--i)*38px);width:84px;height:63px;object-fit:cover;border-radius:8px;
  transform:rotate(calc((var(--i) - 1)*7deg));box-shadow:0 10px 22px -8px rgba(0,0,0,.7),0 0 0 1px rgba(255,255,255,.14)}
.pr-cpv-clips b{position:absolute;left:170px;top:30px;padding:4px 9px;border-radius:999px;background:rgba(255,255,255,.1);font:600 12px var(--f-mono);color:#fff}
/* brand: a report page with your logo slot */
.pr-cpv-brand .pg{position:relative;width:118px;height:80px;margin-top:10px;border-radius:8px 8px 0 0;background:#F6F5F2;transform:rotate(-4deg);
  box-shadow:0 14px 28px -10px rgba(0,0,0,.7);padding:9px 10px;box-sizing:border-box;display:flex;flex-direction:column;gap:6px}
.pr-cpv-brand .lg{align-self:flex-start;padding:3px 6px;border:1.5px dashed #9AA3AF;border-radius:4px;font:700 8px var(--f-mono);letter-spacing:.1em;text-transform:uppercase;color:#5B6470}
.pr-cpv-brand .rg{position:absolute;right:10px;top:9px;width:20px;height:20px;border-radius:50%;border:3px solid #2E7D3A;border-right-color:#DEDBD4;box-sizing:border-box}
.pr-cpv-brand i{display:block;height:5px;border-radius:3px;background:#DEDBD4}
.pr-cpv-brand i.s{width:60%}
/* CdA: two measured setups, the second shorter */
.pr-cpv-cda{flex-direction:column;align-items:stretch;justify-content:center;gap:9px}
.pr-cpv-cda .br{display:grid;grid-template-columns:58px 1fr 44px;align-items:center;gap:8px;font:500 11px var(--f-mono);color:rgba(206,212,224,.65)}
.pr-cpv-cda .br i{display:block;height:10px;width:var(--w);border-radius:6px;background:rgba(255,255,255,.22)}
.pr-cpv-cda .br.now i{background:linear-gradient(90deg,#3D7BF0,#9DB8FF)}
.pr-cpv-cda .br b{font-weight:600;color:rgba(242,244,247,.75);text-align:right}
.pr-cpv-cda .br.now b{color:#fff}
.pr-cpv-cda em{position:absolute;right:0;top:-2px;padding:2px 8px;border-radius:999px;background:rgba(95,214,138,.16);color:#7FDB9E;font:700 11px var(--f-mono);font-style:normal}
/* each picture builds as it scrolls in, where the browser can */
@supports (animation-timeline:view()){
  @media(prefers-reduced-motion:no-preference){
    .pr-cpv-seats i{animation:pr-pop linear both;animation-timeline:view();animation-range:entry calc(var(--i)*3%) cover 35%}
    .pr-cpv-clips img{animation:pr-fan linear both;animation-timeline:view();animation-range:entry 10% cover 38%}
    .pr-cpv-cda .br i{animation:pr-bar linear both;animation-timeline:view();animation-range:entry 15% cover 40%}
  }
}
@keyframes pr-pop{from{opacity:0;transform:scale(.4)}to{opacity:1;transform:none}}
@keyframes pr-fan{from{left:38px;transform:rotate(0)}}
@keyframes pr-bar{from{width:0}}
.pr-cp-offer{display:flex;align-items:center;justify-content:space-between;gap:16px 28px;flex-wrap:wrap;margin-top:6px;padding:18px 20px;border-radius:18px;
  background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08)}
.pr-cp-price{display:flex;flex-direction:column;gap:4px}
.pr-cp-price .pr-amt{font-size:40px;color:#fff}
.pr-cp-terms{font-size:13px;color:rgba(206,212,224,.68)}
.pr-cp-terms b{color:#fff}
.pr-cp-act{display:flex;align-items:center;gap:12px 22px;flex-wrap:wrap}
.pr-cp-act .pr-btn{width:auto;padding:10px 22px}
.pr-cp-tour{font-weight:700;font-size:14px;color:#fff;text-decoration:none}
.pr-cp-tour:hover{text-decoration:underline;text-underline-offset:3px}
.pr-cp-club{margin:-4px 4px 0 0;text-align:right;font-size:12.5px;color:rgba(206,212,224,.55)}
.pr-cp-club a{color:rgba(242,244,247,.85)}
@container (max-width:960px){.pr-cp-bento{grid-template-columns:repeat(2,minmax(0,1fr))}}
@container (max-width:760px){.pr-cp{padding:24px 18px 18px}.pr-cp-bento{grid-template-columns:minmax(0,1fr)}.pr-cpn{font-size:36px}
  .pr-cp-act{flex-direction:column;align-items:stretch}.pr-cp-act .pr-btn{width:100%}.pr-cp-club{text-align:left}}
/* the landing's card to the coach page: the coach plan's ground, two real
   screens leaning out of it, the whole card one link */
.pr-ct{position:relative;display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:24px;align-items:center;overflow:hidden;
  padding:30px 32px;margin-top:6px;border-radius:22px;text-decoration:none;color:inherit;
  background:radial-gradient(60% 80% at 80% 0%,rgba(61,123,240,.22),transparent 70%),radial-gradient(40% 60% at 0% 100%,rgba(241,85,63,.12),transparent 70%),#0B0D12;
  border-top:1px solid rgba(255,255,255,.15);box-shadow:0 30px 80px -30px rgba(0,0,0,.6),inset 0 0 0 1px rgba(255,255,255,.05);
  transition:transform .25s,box-shadow .25s}
.pr-ct:hover{transform:translateY(-2px);box-shadow:0 36px 90px -30px rgba(0,0,0,.7),inset 0 0 0 1px rgba(157,184,255,.3)}
.pr-ct-txt{display:flex;flex-direction:column;align-items:flex-start;gap:10px}
.pr-ct .pr-cph{margin:0}
.pr-ct-sub{margin:0;display:flex;align-items:baseline;gap:6px 14px;flex-wrap:wrap;font-size:14px;color:rgba(206,212,224,.7)}
.pr-ct-amt{display:inline-flex;align-items:baseline;white-space:nowrap;font-family:var(--f-brand);font-style:italic;font-weight:900;font-size:34px;color:#fff;letter-spacing:-.02em}
.pr-ct-amt small{font:600 14px var(--f-body);color:rgba(206,212,224,.7);margin-left:2px}
.pr-ct-go{display:inline-flex;align-items:center;gap:10px;margin-top:8px;padding:12px 22px;border-radius:999px;background:var(--c-coral-btn);color:#fff;font-weight:700;font-size:15px}
.pr-ct-go svg{width:18px;height:18px;transition:transform .25s}
.pr-ct:hover .pr-ct-go svg{transform:translateX(4px)}
.pr-ct-art{position:relative;height:230px}
.pr-ct-art img{position:absolute;width:118px;height:auto;border-radius:18px;border:4px solid #05080F;box-shadow:0 0 0 1.5px rgba(255,255,255,.16),0 24px 50px -18px rgba(0,0,0,.9)}
.pr-ct-art .a{left:40px;top:6px;transform:rotate(-6deg)}
.pr-ct-art .b{left:150px;top:30px;transform:rotate(5deg)}
@container (max-width:760px){.pr-ct{grid-template-columns:minmax(0,1fr);padding:24px 20px}.pr-ct-art{display:none}.pr-ct-go{align-self:stretch;justify-content:center}}
/* the rich card (2026-11-30): no longer one link, so no lift; the text and the
   phones on top, the plan's four facts drawn underneath */
.pr-ct-rich{display:block;padding:30px 32px 22px}
.pr-ct-rich:hover{transform:none}
.pr-ct-top{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:24px;align-items:center}
.pr-ct-lede{margin:0;max-width:48ch;font-size:15px;line-height:1.5;color:rgba(206,212,224,.85)}
.pr-ct-terms{font-size:13.5px}
.pr-ct-terms b{color:#fff}
.pr-ct-act{display:flex;align-items:center;flex-wrap:wrap;gap:12px 22px;margin-top:4px}
.pr-ct-act .pr-ct-go{margin-top:0;text-decoration:none}
.pr-ct-go:hover svg{transform:translateX(4px)}
.pr-ct-alt{color:#fff;font-weight:600;font-size:15px;text-decoration:underline;text-underline-offset:4px;text-decoration-color:rgba(255,255,255,.35)}
.pr-ct-alt:hover{text-decoration-color:#fff}
.pr-ct-rich .pr-cp-bento{margin-top:22px}
.pr-ct-rich .pr-cp-club{margin:14px 0 0;font-size:13px;color:rgba(206,212,224,.7)}
.pr-ct-rich .pr-cp-club a{color:#fff}
@container (max-width:760px){.pr-ct-rich{padding:24px 18px 18px}.pr-ct-top{grid-template-columns:minmax(0,1fr)}
  .pr-ct-act{flex-direction:column;align-items:stretch;text-align:center}
  .pr-ct-rich .pr-cp-bento{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
  .pr-ct-rich .pr-cpc{padding:14px 12px 12px}.pr-ct-rich .pr-cpn{font-size:30px}.pr-ct-rich .pr-cpc h4{font-size:13.5px}
  .pr-ct-rich .pr-cpv{transform:scale(.8);transform-origin:0 50%}
  /* two tiles to a row leave the bars a few pixels beside their labels: the
     numbers name the setups well enough, so the labels go and the bars stay */
  .pr-ct-rich .pr-cpv-cda .br{grid-template-columns:1fr 44px}.pr-ct-rich .pr-cpv-cda .br span{display:none}}
/* the coach plan in the app (_coach_plan_app): the landing's card, and where
   that one has links, the two prices with their buttons */
.pr-ct-app{margin-top:22px;scroll-margin-top:100px}
.pr-capp-opts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;width:100%;max-width:540px;margin-top:6px}
.pr-capp-opt{display:flex;flex-direction:column;align-items:flex-start;gap:6px;padding:14px 16px 16px;border-radius:16px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.1)}
.pr-capp-opt.main{border-color:color-mix(in srgb,var(--c-coral-btn) 60%,transparent)}
.pr-capp-opt h4{margin:0;font:500 11px var(--f-mono);letter-spacing:.12em;text-transform:uppercase;color:rgba(206,212,224,.7)}
.pr-capp-opt .pr-ct-amt{font-size:30px}
.pr-capp-terms{font-size:12.5px;line-height:1.4;color:rgba(206,212,224,.7)}
.pr-capp-opt .pr-slot{margin-top:6px}
.pr-capp-opt .pr-btn-s{background:rgba(255,255,255,.12);color:#fff}
.pr-capp-opt.main .pr-btn-s{background:var(--c-coral-btn)}
.pr-capp-foot{margin:2px 0 0;font-size:13.5px;color:rgba(206,212,224,.7)}
.pr-capp-foot b{color:#fff}
.pr-capp-foot .pr-ct-alt{font-size:13.5px}
@container (max-width:760px){.pr-capp-opts{grid-template-columns:minmax(0,1fr)}.pr-capp-opt .pr-slot,.pr-capp-opt .pr-btn-s{width:100%}}
/* /coach: only the coach plan, the switch above it */
.pr-only-cp{gap:18px}
.pr-only-cp>.pr-period{align-self:center}
.pr-ask{display:flex;align-items:center;justify-content:space-between;gap:16px 28px;background:var(--c-bg);border:1px solid var(--c-line);border-radius:10px;padding:22px}
.pr-ask p{margin:6px 0 0;font-size:15px;line-height:1.5;color:var(--c-ink-soft)}
.pr-research{display:flex;flex-direction:column;gap:12px}
.pr-research>div{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
.pr-research a{display:flex;flex-direction:column;gap:4px;text-decoration:none;color:inherit;background:var(--c-bg);border:1px solid var(--c-line);border-radius:10px;padding:16px 18px}
.pr-research b{color:var(--c-head);font-size:15px}
.pr-research span{font-size:13.5px;color:var(--c-ink-soft)}
.pr-foot{margin:0;text-align:center;font:12px var(--f-mono);color:var(--c-ink-faint)}
/* Last, so it wins over the defaults above. */
@container (max-width:760px){
  .pr-desk{display:none}
  .pr-ccgrid{grid-template-columns:1fr}
  .pr-coach{padding:18px 14px 16px}
  .pr-ccard{padding:16px}
  .pr-ccprice{font-size:32px}
  .pr-ccamt{flex-direction:column;align-items:flex-end;gap:2px}
  .pr-ccname{font-size:17px}
  .pr-ccpr .pr-cmember{white-space:normal;max-width:13ch}
  .pr-ccpage{display:none}
  .pr-ccard-main .pr-ccline,.pr-ccard-main .pr-ccsub{max-width:none}
  .pr-ctitle{font-size:22px}
  .pr-mob{display:flex}
  .pr-h2{font-size:26px}
  .pr-ask{flex-direction:column;align-items:stretch}
  .pr-research>div{grid-template-columns:1fr}
}
"""
