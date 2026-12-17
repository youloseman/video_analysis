"""The native bundle shows none of the WEB's ways to buy (Apple 3.1.1 / Play Billing).

The plans are sold there by the store itself (``mobile/bridge/store.js``), once
the server says so. Two lists follow: what is never shown natively, because it
prints a web price or sells what the store does not, and the price-free ways to
the plans, hidden only until the store is on.

``mobile/bridge/bridge.js`` hides the web app's purchase surfaces by
selector. That list is only as complete as the last person to add an offer
remembered to make it: the Coach Notes card ($12) shipped into the native
bundle for two days before its container was added. This test names every
purchase surface the SPA renders, so a new one fails here until the bridge
knows about it.

When a new offer lands in the SPA: add its container to ``PURCHASE_SURFACES``
AND to the bridge's hide list, in the same commit.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / "mobile" / "bridge" / "bridge.js"
STORE = ROOT / "mobile" / "bridge" / "store.js"
SYNC = ROOT / "mobile" / "scripts" / "sync-www.mjs"
SPA = ROOT / "backend" / "app" / "static" / "index.html"

# selector in the bridge  ->  a string that proves the surface exists in the SPA
PURCHASE_SURFACES = {
    # The pricing screen whole -- a price list with no in-app way to buy is
    # the same rejection as a buy button -- and every link into it.
    "#pricing": 'id="pricing"',
    # "Open your last report for US$4" on the uploader.
    ".pf-last": 'class="pf-last"',
    # The web's price next to the plan's name on Account.
    "#acctPlanPrice": 'id="acctPlanPrice"',
    # The report's teaser card whole, and the per-report unlock wherever it is.
    ".upsell": 'class="upsell"',
    ".btn-unlock": "btn-unlock",
    # The Coach Notes / Expert Review card in every state (offer, booked,
    # delivered-with-upsell). Delivered notes render in .cnote, not here.
    ".notes-offer": 'class="notes-offer',
    # The re-check block: the review again, offered after delivered notes or a review.
    ".recheck-offer": 'class="cmp-next recheck-offer"',
    # The swim review's entry points: the analyze-form tile and the dashboard
    # announcement. Delivered swim reviews open from History and stay.
    "#whatSwim": 'id="whatSwim"',
    "#dashSwim": 'id="dashSwim"',
    # Anything else wired inline to a purchase function.
    # The season pass offer (services/season_pass) that a team or club code opens.
    ".season-offer": "season-offer",
    '[onclick*="startCheckout"]': "startCheckout(",
}

# Ways to the plans that carry no price: with the store on they open its sheet.
UNTIL_STORE = {
    "#navPricing": 'id="navPricing"',
    'a[href="#pricing"]': 'href="#pricing"',
    ".plans-link": 'class="plans-link"',
    '[onclick*="openPricing"]': "openPricing()",
    '[onclick*="openUpgrade"]': "openUpgrade",
}

# Things the bridge must NOT hide: they carry what a customer already paid
# for, and a stale selector once did exactly this (.addon-strip had become
# the orders box, so the store build hid delivered reviews).
MUST_STAY_VISIBLE = ("#ordersBox", ".addon-strip", "#history", ".cnote", "#coachNoteBlock")

# The functions every purchase path in the SPA ends in. Natively each is
# replaced: by the store's sheet where it sells the same thing, else by a toast
# -- so a call site the CSS list misses still never reaches Stripe.
PURCHASE_FUNCTIONS = ("openPricing", "openUpgrade", "startCheckout", "openPortal", "openSwim")


@pytest.fixture(scope="module")
def bridge() -> str:
    return BRIDGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def spa() -> str:
    return SPA.read_text(encoding="utf-8")


@pytest.mark.parametrize("selector,marker", sorted(PURCHASE_SURFACES.items()))
def test_every_purchase_surface_is_hidden_natively(bridge, spa, selector, marker):
    assert marker in spa, f"{selector}: the SPA no longer renders this -- drop it from both lists"
    assert f"'.flapp-native {selector}'" in bridge, (
        f"{selector} is sold in the SPA but not hidden by mobile/bridge/bridge.js"
    )


@pytest.mark.parametrize("selector,marker", sorted(UNTIL_STORE.items()))
def test_ways_to_the_plans_wait_for_the_store(bridge, spa, selector, marker):
    assert marker in spa
    assert f"'.flapp-native:not(.flapp-store) {selector}'" in bridge


def test_nothing_that_stays_open_with_the_store_prints_a_price(spa):
    """The second list is shown once the store is on, so no web price may sit
    in it: the store's own price is the only one on a phone."""
    import re

    for i, line in enumerate(spa.splitlines(), 1):
        for tag in re.findall(r'<(?:a|button)\b[^>]*(?:openPricing|openUpgrade)\(?[^>]*>.*?</(?:a|button)>', line):
            assert "$4" not in tag and "Price" not in re.sub(r"openPricing", "", tag), (
                f"index.html:{i} prints a web price on a button the store app shows: {tag[:120]}"
            )


def test_every_checkout_call_site_has_a_known_container(spa):
    """Each ``startCheckout('<plan>'`` in the markup sits in one of the
    containers above. Coarse on purpose: a call site whose nearest class
    attribute is not on the list is a new surface, and the answer is to add
    it, not to loosen this."""
    known = ("tier-cta", "cta-row", "solo-buy", "no-cta", "btn-unlock",
             "data-notesbuy", "data-recheck", "navPricing", "season-offer", "onclick=\"startCheckout")
    for i, line in enumerate(spa.splitlines(), 1):
        if "startCheckout('" not in line or "function startCheckout" in line:
            continue
        # A call site inside JS (an event handler wired by id) is covered by
        # the element it targets, which is listed above by id.
        if "onclick=" not in line and "data-" not in line:
            continue
        # Six lines before (the container the markup sits in) or twelve after
        # (a helper whose return value is dropped into one).
        lines = spa.splitlines()
        window = "\n".join(lines[max(0, i - 6):i + 12])
        assert any(k in window for k in known), (
            f"index.html:{i} sells something outside every container the "
            f"native bridge hides: {line.strip()[:120]}"
        )


@pytest.mark.parametrize("selector", MUST_STAY_VISIBLE)
def test_what_was_paid_for_is_not_hidden(bridge, selector):
    assert f"'.flapp-native {selector}'" not in bridge, (
        f"{selector} holds delivered purchases / history and must stay visible natively"
    )


def test_every_selector_in_the_bridge_is_accounted_for(bridge):
    """The other direction: a selector in the bridge that this file does not
    know is either a new surface (add it above) or a stale one (drop it)."""
    import re

    block = bridge.split("4. No purchase paths", 1)[1].split("5. Fit the phone", 1)[0]
    listed = set(re.findall(r"'\.flapp-native ([^']+)'", block))
    assert listed == set(PURCHASE_SURFACES), (
        f"bridge hides {sorted(listed - set(PURCHASE_SURFACES))} which this test "
        f"does not know, or is missing {sorted(set(PURCHASE_SURFACES) - listed)}"
    )
    waiting = set(re.findall(r"'\.flapp-native:not\(\.flapp-store\) ([^']+)'", block))
    assert waiting == set(UNTIL_STORE)


@pytest.mark.parametrize("name", PURCHASE_FUNCTIONS)
def test_every_purchase_function_is_neutralised_natively(bridge, spa, name):
    assert f"function {name}(" in spa, f"{name} is gone from the SPA -- drop it from PURCHASE_FUNCTIONS"
    assert f"'{name}'" in bridge, f"{name} is a purchase path in the SPA but the bridge does not override it"


def test_no_checkout_outside_the_named_functions(spa):
    """Every request to /billing/checkout or /billing/portal lives inside one
    of PURCHASE_FUNCTIONS, so overriding those four is overriding all of it."""
    lines = spa.splitlines()
    for i, line in enumerate(lines):
        if "'/billing/checkout'" not in line and "'/billing/portal'" not in line:
            continue
        if line.lstrip().startswith(("//", "*", "/*")) or "Checkout hits" in line:
            continue
        above = "\n".join(lines[max(0, i - 40):i])
        heads = [k for k in PURCHASE_FUNCTIONS if f"function {k}(" in above]
        assert heads, f"index.html:{i + 1} talks to billing outside every purchase function: {line.strip()[:100]}"


def test_the_store_client_prints_no_price_of_ours_and_names_no_website():
    """3.1.1: the sheet shows what the store charges and nothing else."""
    import re

    text = STORE.read_text(encoding="utf-8")
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    assert not re.search(r"\$\d|US\$|stripe\.com|getflapp\.com|website", code)
    assert "priceString" in code


def test_the_shipped_key_is_the_app_store_one():
    """The Test Store's key crashes a release build; it goes in by flag only."""
    import re

    text = SYNC.read_text(encoding="utf-8")
    assert re.search(r"\{ ios: 'appl_[A-Za-z]+' \}", text)
    assert not re.search(r"test_[A-Za-z0-9]{8,}", text)


def test_the_store_sells_what_the_server_can_grant():
    """The sheet's plan keys are tier + period; the server must know each."""
    from app.services import store_billing

    text = STORE.read_text(encoding="utf-8")
    assert "var TIERS = ['enthusiast', 'full'];" in text
    assert set(store_billing.PLANS) == {
        f"{t}_{p}" for t in ("enthusiast", "full") for p in ("monthly", "yearly")
    }


@pytest.mark.parametrize("hook", ["flappStore.card(id)", "flappStore.account(", "flappStore.authChanged(auth)"])
def test_the_spa_gives_the_store_its_places(spa, hook):
    assert hook in spa


def test_deleting_an_account_warns_that_a_store_plan_goes_on(spa):
    assert "deleting the account does not stop it" in spa
