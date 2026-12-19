"""The scroll-driven landing, previewed at /v3 until it replaces the live page.

String assertions on the file, like test_landing_order.py: what breaks here is
a number copied from the backend, a credit, or a link.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.video_analysis.biomechanics.aero_estimator import (
    _TT_REL_POINTS,
    PHYSICS,
    _rel_for_trunk,
    time_saved,
)

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
CREDIT = "Scott Flathouse"


@pytest.fixture(scope="module")
def html() -> str:
    return (STATIC / "landing-v3.html").read_text(encoding="utf-8")


def test_v3_is_the_home_page():
    """2026-12-03 (Artur: "Выкатывай лендинг на прод"): / is v3, its pages are
    indexed and in the sitemap, the old page stays one route away at /classic
    and the preview address /v3 sends people home."""
    with TestClient(app) as client:
        home, classic = client.get("/").text, client.get("/classic").text
        old = client.get("/v3", follow_redirects=False)
        pages = [client.get(p).text for p in ("/run", "/coach", "/how-it-works", "/research")]
        sitemap = client.get("/sitemap.xml").text
    assert 'class="hf hf-bike' in home and 'class="hf hf-bike' not in classic
    assert old.status_code == 301 and old.headers["location"] == "/"
    for page in [home] + pages:
        assert 'name="robots"' not in page
    for path in ("/run", "/coach", "/how-it-works", "/research"):
        assert f"{path}</loc>" in sitemap, path
    for page in ("landing-coach.html", "landing-run.html", "landing-how.html", "landing-research.html"):
        assert 'href="/v3' not in (STATIC / page).read_text(encoding="utf-8"), page


def test_the_route_renders_it_like_the_live_page():
    with TestClient(app) as client:
        page = client.get("/").text
    assert "Faster and pain-free" in page
    for token in ("<!--PRICING-->", "<!--FREE-LIMIT-->", "<!--NOTES-PRICE-->", "<!--EXPERT-PRICE-->", "ADPIXEL"):
        assert token not in page, token
    assert 'id="pr-swim"' in page


def test_the_home_page_is_indexed(html):
    assert 'name="robots"' not in html


def test_the_whole_product_then_prices_then_the_extras(html):
    """Artur's order, 2026-11-06 .. 2026-11-30: what it is worth on the bike and
    the run, the score moving before/after, the method and one season (why a
    plan, not one report), then the prices and the extras. The report scene is
    hidden for now."""
    ids = re.findall(r'<section id="([a-z]+)"', html)
    # the report chat ("ask") sits just before the Academy (Artur 2026-12-01);
    # one season ("method", its roadmap gone to /run) follows the runner (2026-12-02)
    # the Season Pass card is seasonal (Artur 2026-12-18): when it is on the
    # page it comes first, under the opener, and the order after it holds
    if ids and ids[0] == "season":
        ids = ids[1:]
    assert ids == ["figures", "report", "outcomes", "method", "proof", "pricing", "swim", "ask", "research", "faq"]
    assert 'class="cs-road"' not in html


def test_no_video_downloads_before_it_is_near(html):
    """autoplay or a src in the markup fetches the whole file on open."""
    assert not re.search(r"<video[^>]*\sautoplay", html)
    assert not re.search(r"<video[^>]*\ssrc=", html)
    # one: No lab's clip (the tripod fly-through left with How it works, 2026-11-29;
    # the closing band's phone is a still again since 2026-11-30)
    assert len(re.findall(r"<video[^>]*\sdata-src=", html)) == 1


def test_every_clip_on_the_page_reaches_the_deploy(html):
    """`railway up` honours .gitignore, which ignores every .mp4 but the ones it
    names, so a clip added with `git add -f` passes CI and is a 404 in production."""
    ignore = (STATIC.parents[2] / ".gitignore").read_text(encoding="utf-8")
    clips = set(re.findall(r'data-src="(media/[^"?]+\.mp4)', html))
    assert clips
    for clip in clips:
        assert f"!backend/app/static/{clip}" in ignore, clip


def test_the_hero_keeps_its_line_and_every_way_in(html):
    hero = html[html.index('<header class="hero">'):html.index("</header>")]
    assert "Faster and pain-free" in hero
    assert "Film again" not in hero
    goals = re.findall(r'class="goal-btn" id="\w+" href="/app\?goal=([a-z]+)"', hero)
    assert goals == ["knee", "race", "faster"]
    # the fourth way in is for coaches, with the New badge (Artur 2026-12-03)
    assert 'id="goalCoach" href="/coach"><span>I’m a coach <b class="nav-new">New</b>' in hero


def test_no_marketing_link_opens_the_sign_up_form(html):
    assert not re.search(r'<a [^>]*href="/app#signup"', html)


def test_speed_comes_before_pain_and_every_claim_has_a_source(html):
    sec = html[html.index('<section id="outcomes"'):]
    sec = sec[:sec.index("</section>")]
    tags = re.findall(r'class="out-tag (\w+)"', sec)
    assert tags == ["speed", "both"]          # the bike series, then the run (Artur 2026-11-27)
    for source in ("Heiderscheit", "Fintelman", "Kona 2026"):
        assert source in sec, source
    low = sec.lower()
    for promise in ("no more pain", "pain-free guaranteed", "prevent injur", "injury-free"):
        assert promise not in low, promise


def test_the_kona_study_is_one_link_away(html):
    """The wall of 12 pro frames and the calculator left the page on 2026-11-29
    (parked in docs/design-export); the study itself is the Academy article."""
    assert 'id="konaWall"' not in html
    assert 'href="/academy/kona-2026-pro-bike-positions"' in html


def test_scott_is_credited_wherever_his_frames_are_full_size(html):
    sections = re.findall(r"<(?:section|header)[^>]*>.*?</(?:section|header)>", html, flags=re.S)
    using = [s for s in sections if "media/v3/kona-" in s]
    assert len(using) == 1    # the bike series after No lab (since 2026-11-28 the speed beat opens it; the hero is AI-generated since 2026-11-17)
    for sec in using:
        assert CREDIT in sec


def test_every_local_media_file_exists(html):
    for src in re.findall(r'(?:src|poster)="(/?media/[^"?]+)', html):
        assert (STATIC / src.lstrip("/")).is_file(), src


def test_the_aero_tool_mirrors_the_backend(html):
    tool = html[html.index("/* The aero tool."):]
    assert "PTS=[[8,.80*.302/.335],[16,.80*.318/.335],[24,.80],[33,.87],[48,1]]" in tool
    assert [a for a, _ in _TT_REL_POINTS] == [8.0, 16.0, 24.0, 33.0, 48.0]
    assert _TT_REL_POINTS[0][1] == pytest.approx(0.80 * 0.302 / 0.335)
    assert _TT_REL_POINTS[1][1] == pytest.approx(0.80 * 0.318 / 0.335)
    assert (_TT_REL_POINTS[2][1], _TT_REL_POINTS[3][1], _TT_REL_POINTS[4][1]) == (0.80, 0.87, 1.00)
    assert PHYSICS == {"rho": 1.20, "crr": 0.004, "mass_kg": 84.0, "eta": 0.975, "cda": 0.26}
    assert "P={rho:1.20,crr:.004,mass:84,eta:.975,cda:.26}, SPEED=35, TARGET=20" in tool


def test_the_headline_minutes_are_the_model_s_own(html):
    drop = 1 - _rel_for_trunk(20) / _rel_for_trunk(30)
    minutes = time_saved(drop, 35, 90)["minutes"]
    assert f'<div class="big">{minutes}<small' in html    # the bike series opens on it
    # the calculator lives on /coach since 2026-11-29, and opens on the same number
    coach = (STATIC / "landing-coach.html").read_text(encoding="utf-8")
    assert f'<span id="aeroMin">{minutes}</span>' in coach


def test_motion_is_opt_in_and_never_takes_the_wheel(html):
    """No .m means plain blocks, and native scrolling stays native."""
    assert "prefers-reduced-motion: reduce" in html
    assert ".m .scene{" in html
    assert "html:not(.m)" in html
    for hijack in ("addEventListener('wheel'", 'addEventListener("wheel"', "preventDefault();scrollTo"):
        assert hijack not in html


def test_no_edited_race_photo_is_left(html):
    """Their rights stayed open since October; generated images replaced them."""
    assert "media/race-" not in html
    assert "Race photo" not in html


def test_no_picture_is_labelled_generated(html):
    """Artur 2026-11-25: the page does not caption its pictures as generated."""
    text = re.sub(r"<!--.*?-->|<script.*?</script>|<style.*?</style>", "", html, flags=re.S)
    assert "Generated image" not in text and "Generated scene" not in text
    assert "AI-generated" not in text


def test_no_reference_photo_ships(html):
    """media/v3/ref/ holds reference photos with rights pending, excluded from
    git (2026-11-14 draft). This fails while the page points at any of them, so
    CI blocks the deploy until each is licensed or replaced and moved out.
    The landing's own pages (/coach, /run, /how-it-works, /research) count too."""
    pages = [html] + [(STATIC / f).read_text(encoding="utf-8") for f in
                      ("landing-coach.html", "landing-run.html", "landing-how.html", "landing-research.html")]
    for page in pages:
        assert "media/v3/ref/" not in page


def test_swim_is_one_chapter_with_its_prices(html):
    """Twice on one page was a defect; the price list's block moves to the picture."""
    sec = html[html.index('<section id="swim"'):]
    sec = sec[:sec.index("</section>")]
    assert 'id="swimSlot"' in sec
    assert "slot.appendChild(block)" in html


def test_the_report_table_is_the_apps_reading_of_its_photo(html):
    """Every number on the report screen is what the app read on that photo
    (origin/main, 2026-11-25), in whole degrees as the app shows them."""
    data = json.loads((Path(__file__).parent / "data" / "landing_report_tt.json").read_text(encoding="utf-8"))
    ang = data["angles"]
    assert f'<div class="big">{data["score"]}<small> / 100</small></div>' in html
    assert data["cycling_position"] == "tt_aero"
    table = html[html.index('class="rp-table"'):]
    table = table[:table.index("</figure>")]
    assert table.count("<li ") == 7
    for key in ("elbow", "shoulder", "knee", "hip", "trunk", "forearm_tilt"):
        assert f'<div class="v">{int(ang[key]["value"] + 0.5)}°</div>' in table, key
    assert f'<div class="v">+{ang["helmet_above_back"]["value"]:.0f}%</div>' in table
    # the one red row and the one at the edge are the app's own verdicts
    assert ang["elbow"]["status"] == "needs_work" and ang["shoulder"]["status"] == "acceptable"
    assert sum(v["status"] in ("optimal", "acceptable") for v in ang.values()) == 6
    assert '<li class="out"' in table and table.count('<li class="near"') == 1
    assert "media/v3/report-tt.webp" in html and "report-road.webp" not in html


def test_every_full_size_scott_frame_links_to_his_events_page(html):
    """His terms: credit and the link, on each. The phone must not clip it."""
    for sec in re.findall(r"<(?:header|article|section)[^>]*>.*?</(?:header|article|section)>", html, flags=re.S):
        if "media/v3/kona-" in sec and "<article" in sec[:10]:
            assert "scottflathousephoto.com/events" in sec
    # the hero left his frame on 2026-11-17, the Kona wall on 2026-11-29: the
    # bike series is the one full-size frame left, and it links
    assert html.count('href="https://www.scottflathousephoto.com/events/"') >= 1


def test_pricing_is_dark_here_and_only_here(html):
    """The block is shared with the app. The dark version is its tokens restated
    in this page's own CSS, so the shared stylesheet stays light."""
    assert ".pr,.go,.pr-swim{--c-bg:#101318" in html
    shared = (STATIC.parents[0] / "services" / "pricing.py").read_text(encoding="utf-8")
    assert "#101318" not in shared


def test_one_ground_to_the_foot_of_the_page(html):
    for rule in (".pricing{background:var(--g)", ".faq{background:var(--g)", "footer{background:var(--g)}"):
        assert rule in html, rule


def test_the_coach_screens_live_on_their_own_page(html):
    """Artur, 2026-11-28: everything for coaches moved to /coach. The landing
    keeps one card in its prices that goes there, and /coach is the landing's
    own styles and scripts around the coach markup."""
    assert 'id="coaches"' not in html and 'href="#coaches"' not in html
    assert 'href="/coach"' in html
    with TestClient(app) as client:
        land, page = client.get("/").text, client.get("/coach").text
    # the card carries the plan since 2026-11-30; its main button goes to /coach
    assert 'class="pr-ct pr-ct-rich" id="pr-coachplan"' in land
    assert 'class="pr-ct-go" href="/coach"' in land
    assert "<title>Flapp Coach" in page and 'id="coaches"' in page and 'id="plan"' in page
    assert "Faster and pain-free" not in page  # the athlete hero is not on it
    for token in ("<!--COACH-PLAN-->", "<!--PRICING-->", "<!--HEAD-->", "<!--BODY-->", "ADPIXEL"):
        assert token not in page, token
    # same stylesheet as the landing: one copy of the board's look
    style = land[land.index("<style>"):land.index("</style>")]
    assert style in page


def test_the_coach_plan_on_the_page_is_the_plan_in_the_code():
    """The coaches scene leaves the plan's facts (roster, clips) to the panel
    under it, which renders them from the code: said once, never typed twice
    (review 2026-11-29)."""
    html = (STATIC / "landing-coach.html").read_text(encoding="utf-8")
    sec = html[html.index('<section id="coaches"'):]
    sec = sec[:sec.index("</section>")]
    assert "clients you film for" not in sec and "clips a month" not in sec
    assert 'href="/app#signup"' not in sec
    # the board is a scene of its own, with a step per camera stop
    assert sec.count('class="cs-step') == 5
    # every picture on the board is a file that ships
    pics = set(re.findall(r'src="(media/v3/(?:coach|cs)-[a-z-]+\.webp)"', sec))
    assert len(pics) >= 8
    for src in pics:
        assert (STATIC / src).is_file(), src


def test_the_coach_page_quotes_the_plan_prices_from_the_code():
    """Review 2026-11-29: /coach said $25 in its scene and US$16.58 in its panel.
    One price now: the yearly plan the panel opens on, per month. The scene's
    amounts are pricing.py's own (tokens filled by main.py), none typed in."""
    from app.services import pricing

    raw = (STATIC / "landing-coach.html").read_text(encoding="utf-8")
    assert "$25" not in raw and "$199" not in raw
    with TestClient(app) as client:
        page = client.get("/coach").text
    assert "<!--COACH-" not in page
    for amount in pricing.coach_page_prices().values():
        assert amount in page, amount
    # a range with a minus reads "-2 to 10", never "-2-10"
    assert not re.search(r"−\d+(?:\.\d+)?–", page)


def test_the_app_shows_the_coach_plan_as_the_landing_card():
    """Artur, 2026-12-18: in the app the Coach plan was one more block in the
    shape of the advice block under it and was not set apart at all; the
    landing's card is the look he likes. The app's block is that card -- the
    headline, the two screens, the four facts drawn -- and where the landing
    has links it has the two prices with their buttons."""
    from app.models import user as u
    from app.services import pricing

    land, app_ = pricing.render_pricing("landing"), pricing.render_pricing("app")
    card = app_[app_.index('id="pr-coachplan"'):]
    card = card[:card.index("</section>")]
    assert '<section class="pr-ct pr-ct-rich pr-ct-app" id="pr-coachplan"' in app_
    assert "pr-coach-plan" not in app_  # the old advice-block shape is gone
    # the landing's own words and pictures, not a second wording of them
    for shared in ('<h3 class="pr-cph"><span>Flapp Coach.</span> <span class="dim">Your whole squad, one screen</span></h3>',
                   "and you see who needs you first", pricing._coach_bento(),
                   'src="/media/v3/app-home.webp"', 'src="/media/v3/cam-go.webp"'):
        assert shared in card and shared in land
    # two prices, each with its own button; the yearly one is the marked one
    assert card.count('<div class="pr-capp-opt"') + card.count('<div class="pr-capp-opt main"') == 2
    assert card.count('data-slot="coachplan-cta"') == 2
    yearly = card[card.index('class="pr-capp-opt main"'):]
    assert 'data-plan="coach_yearly"' in yearly[:yearly.index("</div>")]
    saved = round((1 - pricing.COACH_PLAN_YEAR / (pricing.COACH_PLAN_MONTH * 12)) * 100)
    assert f"save {saved}% · {pricing.usd(round(pricing.COACH_PLAN_YEAR / 12))} a month" in card
    assert "<b>Full</b> for you included" in card and 'href="/coach"' in card
    assert f"{u.athlete_limit(u.TIER_COACH)} clients included" in card
    # the app never sends a signed-in coach to the sign-up link the landing uses
    assert pricing.COACH_PLAN_HREF not in card and "#signup" not in card
    # it comes before the advice from a person, right under the plans
    assert app_.index('id="pr-coachplan"') < app_.index('aria-label="Advice from a person"')


def test_the_coach_plan_panel_is_a_landing_preview_and_reads_the_code():
    """PROTOTYPE (2026-11-16): the Coach plan shows on the marketing pages only
    -- a card in the landing's prices, the full panel on /coach. The app's block
    must not offer a plan nobody can buy yet, and the panel's numbers are the
    ones the plan runs on."""
    from app.models import user as u
    from app.services import pricing

    land, app_ = pricing.render_pricing("landing"), pricing.render_pricing("app")
    assert 'id="pr-coachplan"' in land
    # The app sells it too since 2026-12-03: two prices, the buttons the app's
    # slots; catalog() says which price is set.
    app_card = app_[app_.index('id="pr-coachplan"'):]
    app_card = app_card[:app_card.index("</section>")]
    assert 'data-slot="coachplan-cta" data-plan="coach_monthly"' in app_card
    assert 'data-slot="coachplan-cta" data-plan="coach_yearly"' in app_card
    assert pricing.usd(pricing.COACH_PLAN_MONTH) in app_card and pricing.usd(pricing.COACH_PLAN_YEAR) in app_card
    assert pricing.catalog({"coach_monthly": "price_m"})["coach_plan"] == {"coach_monthly": True, "coach_yearly": False}
    spa = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "querySelectorAll('[data-slot=\"coachplan-cta\"]')" in spa
    card = land[land.index('id="pr-coachplan"'):land.index('class="pr-ask"')]
    assert 'href="/coach"' in card and pricing.usd(pricing.COACH_PLAN_MONTH) in card
    plan = pricing.render_coach_plan()
    panel = plan[plan.index('id="pr-coachplan"'):]
    saved = round((1 - pricing.COACH_PLAN_YEAR / (pricing.COACH_PLAN_MONTH * 12)) * 100)
    assert f"Save {saved}%" in plan  # the switch carries the coach plan's own saving
    clips, per = u.TIER_LIMITS[u.TIER_COACH]
    assert f'<span class="pr-cpn">{u.athlete_limit(u.TIER_COACH)}</span><h4>clients you film for</h4>' in panel
    assert f'<span class="pr-cpn">{clips}</span><h4>clips a {per}</h4>' in panel
    assert pricing.usd(pricing.COACH_PLAN_MONTH) in panel and pricing.usd(pricing.COACH_PLAN_YEAR) in panel
    # both periods are in the markup, so the page's Monthly/Yearly switch moves it
    assert 'class="py"' in panel and 'class="pm"' in panel
    assert 'href="/app#signup"' not in panel


# Artur, 2026-11-17: headings never end with a full stop, and the copy uses a
# plain hyphen, never an em dash. The pricing comparison table keeps its
# "not included" mark, which is a table symbol, not punctuation.
_HEADING = re.compile(r'<(h[1-6])\b[^>]*>(.*?)</\1>|<p class="h"[^>]*>(.*?)</p>', re.S)


def test_headings_have_no_closing_full_stop():
    with TestClient(app) as client:
        page = client.get("/").text
    for m in _HEADING.finditer(page):
        inner = m.group(2) if m.group(2) is not None else m.group(3)
        for line in re.split(r"<br\s*/?>", inner):
            text = re.sub(r"<[^>]+>", "", line).strip()
            assert not text.endswith("."), text


def test_no_em_dash_in_the_page_copy(html):
    assert "—" not in html and "&mdash;" not in html


def test_the_sample_window_may_frame_samples_and_nothing_else(html):
    """The hero opens /examples in a window over the page: only our own origin
    may frame a sample, and the app itself is never framed."""
    assert 'id="heroSample" href="/examples/bike-road"' in html
    with TestClient(app) as client:
        assert client.get("/examples/bike-road").headers["x-frame-options"] == "SAMEORIGIN"
        assert client.get("/app").headers["x-frame-options"] == "DENY"


# The blocks cut from the landing on 2026-11-29 live on pages of their own,
# composed inside landing-v3.html like /coach.
_PAGES = {"/run": ("landing-run.html", 'id="run"'), "/how-it-works": ("landing-how.html", 'id="how"'),
          "/research": ("landing-research.html", 'id="kona"')}


@pytest.mark.parametrize("path", sorted(_PAGES))
def test_each_cut_block_has_its_page(path):
    fname, marker = _PAGES[path]
    with TestClient(app) as client:
        page = client.get(path).text
    assert marker in page and f'<link rel="canonical" href="http://testserver{path}">' in page
    assert "Faster and pain-free" not in page          # not the landing's hero
    for token in ("<!--PRICING-->", "<!--FREE-LIMIT-->", "<!--HEAD-->", "<!--BODY-->", "ADPIXEL"):
        assert token not in page, token
    if path != "/research":  # off the menu since 2026-11-30, reached from the pages that cite it
        assert f'href="{path}" aria-current="page"' in page


def test_every_kona_frame_on_the_research_wall_is_credited():
    html = (STATIC / "landing-research.html").read_text(encoding="utf-8")
    wall = html[html.index('id="konaWall"'):]
    wall = wall[:wall.index("</div>")]
    frames = re.findall(r'<img [^>]*position-(\d\d)\.webp[^>]*>', wall)
    assert len(frames) == 12 and wall.count(CREDIT) == 12
    for n in frames:
        assert (STATIC / "media" / "academy" / "kona-2026" / f"position-{n}.webp").is_file(), n
    assert 'href="https://www.scottflathousephoto.com/events/"' in html


def test_the_run_page_says_what_each_picture_is():
    html = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    run = html[html.index('<section id="run"'):]
    run = run[:run.index("</section>")]
    assert run.count("<span>Illustration</span>") + run.count("<span>Reference photo") == 2
    assert "Lieberman" in run


def test_the_run_page_closes_on_the_loop():
    # Artur 2026-12-02: film, report, one thing, film again, repeat, before
    # the closing band. Our own cycle: no team or coach the product lacks.
    with TestClient(app) as client:
        html = client.get("/run").text
    loop = html[html.index('id="loop"'):html.index("FINAL CTA")]
    # drawn as the home page's roadmap (Artur 2026-12-02: "in the same style")
    assert 'class="cs-road"' in loop and 'class="cs-loop"' in loop
    steps = re.findall(r'</i><b>([^<]+)</b>', loop)
    assert steps == ["Film it", "Read your report", "Work on one thing", "Film it again", "See what moved"]
    assert "next thing to fix" in loop and 'id="rmGrad"' in loop  # the id the CSS strokes the road with
    assert "—" not in loop and "physio" not in loop.lower()


def test_navy_sections_keep_light_text():
    # Artur 2026-12-02 on /run: "It's the shin" read dark on navy. A section moved
    # onto the .nv ground had lost .dk, the class that turns its text light.
    for page in ("landing-run.html", "landing-coach.html", "landing-how.html", "landing-research.html"):
        html = (STATIC / page).read_text(encoding="utf-8")
        for cls in re.findall(r'<section[^>]*class="([^"]*)"', html):
            c = cls.split()
            if "nv" in c and "pricing" not in c:   # pricing sets its own ink
                assert {"dk", "on-dark"} & set(c), (page, cls)


def test_the_report_pin_leaves_on_its_last_step_not_a_blank_screen():
    # Artur 2026-12-02: the faded report pin left a screen of empty navy, then a
    # button that seemed to belong to nothing.
    css = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    assert not re.search(r"\.rp \.pin>\*\{opacity:calc", css)
    run = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    sec = run[run.index('<section id="runReport"'):]
    sec = sec[:sec.index("</section>")]
    # the phone's button row sits right after the scene, under its kicker
    assert sec.rstrip().endswith("</div>") and 'class="wrap pk pk-m"' in sec[sec.rindex("</div>\n  </div>"):]


def test_the_closing_band_photo_drifts_on_every_page():
    # Artur 2026-12-02: a parallax on the photo before the footer, on every tab.
    # The drift lives in landing-v3.html after /BODY, so every subpage gets it;
    # each photo is held taller than the drift so no edge ever shows.
    v3 = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    assert v3.index("--pyo',((t-.5)*.36*r.height)") > v3.index("<!--/BODY-->")
    assert "auto max(145%,calc(100vw / 1.79))" in v3          # .36/2 = 18% < (145-100)/2
    assert ".bk-tail .cta-band.has-photo::before{background-position-y:0,calc(60% + var(--pyo,0px))}" in v3
    for page in ("landing-run.html", "landing-coach.html", "landing-how.html", "landing-research.html"):
        assert 'class="cta-band has-photo' in (STATIC / page).read_text(encoding="utf-8"), page


def test_the_chat_is_held_for_a_few_scrolls():
    # Artur 2026-12-02: "the chat should hold for several scrolls, it goes by fast".
    # The scroll plays the exchange while the block is held; no timers.
    v3 = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    sec = v3[v3.index('<section id="ask"'):]
    sec = sec[:sec.index("</section>")]
    assert '<div class="ac-log" data-k="bike">' in sec and '<div class="ask-sp" aria-hidden="true"></div>' in sec
    # a switch at the top: one exchange on the bike fit, one on the run (Artur 2026-12-02)
    assert 'data-k="run" aria-selected="false">Running</button>' in sec and '<div class="ac-log" data-k="run" hidden>' in sec
    assert ".ask-sec.hold .ask{position:sticky;top:var(--at,80px)}" in v3
    assert "hold=Math.round(ih*2.2)" in v3 and "ask-chat.play" not in v3


def test_the_series_steps_say_little_and_link_the_studies(html):
    # Artur 2026-12-02: shorter lines; the knee step links the Kona study, the
    # hip-over-crank step its own article instead of a sample report.
    assert "Yours comes with the saddle fix" not in html and "stride by stride" not in html
    assert "Land the foot under your knee" in html
    assert 'id="bikeSeriesKona" href="/academy/kona-2026-pro-bike-positions"' in html
    assert 'id="bikeSeriesHoc" href="/academy/kona-2026-hip-over-crank"' in html


def test_the_sample_window_shows_the_apps_own_report(html):
    # Artur 2026-12-02: "real reports from the app, in the dark theme". The window
    # shows captures of the SPA's result screen (scripts/sample_report_shots.py),
    # never a frame of /app and no longer the thin /examples page.
    dlg = html[html.index('<dialog class="sdlg"'):html.index("</dialog>")]
    assert "<iframe" not in dlg and 'id="sdlgImg"' in dlg
    for slug in ("bike-road", "bike-aero", "run-treadmill"):
        assert f'data-sample="{slug}"' in dlg
        for v in "dm":
            assert (STATIC / "media" / "examples" / f"app-{slug}-{v}.webp").stat().st_size > 50_000, (slug, v)
    assert "'/media/examples/app-'+slug+'-d.webp'" in html


def test_every_run_report_screen_opens_the_sample():
    # Artur 2026-12-02: each of the /run report's screens links to the report itself.
    run = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    sec = run[run.index('<section id="runReport"'):]
    sec = sec[:sec.index("</section>")]
    steps = re.findall(r'<div class="rp-step[^"]*">.*?</div></div>', sec, re.S)
    assert len(steps) == 3
    for s in steps:
        assert 'data-sample="run-treadmill" data-sample-open' in s
    assert sec.count("data-sample-open") >= 5   # + Full report and the phone row


def test_run_has_a_wide_scene_for_wide_screens():
    # Artur 2026-12-02: the tall runner left half a wide screen empty. A landscape
    # runner for wide screens; phones keep the tall one. Each scene its own picture.
    run = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    tall = run[run.index('<div class="scene bk rn rnw"'):run.index('<div class="scene bk rn rnl"')]
    wide = run[run.index('<div class="scene bk rn rnl"'):]
    wide = wide[:wide.index("</section>")]
    # 2026-12-03: phones get the same lagoon runner as a portrait crop, its overlay
    # the wide one's under a viewBox on the same window (no black-and-white runner)
    assert "run-series-m-912.webp" in tall and "run-series-w" not in tall and 'id="runCamW"' in tall
    assert '<svg viewBox="263.2 0 414.1 558"' in tall
    assert 'src="media/v3/run-series-l-2200.webp"' in wide and 'id="runCamL"' in wide
    v3 = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    assert "@media(min-aspect-ratio:13/10){.scene.rnw{display:none}}" in v3
    assert "series('runCamL'" in v3


def test_the_run_report_scene_says_what_the_real_report_says():
    # Artur 2026-12-02: the sample reports must be the app's own, checked. The
    # sample clip run through the app reads 98 A, all in range, cadence
    # the one thing left; the scene had kept a fixture's 94 and overstride.
    run = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    sec = run[run.index('<section id="runReport"'):]
    sec = sec[:sec.index("</section>")]
    assert "94" not in re.sub(r"<!--.*?-->", "", sec, flags=re.S)
    assert "98<small> / 100</small>" in sec and "7 in range" in sec and "Cadence +5%" in sec
    for f in ("rr-frame", "rr-table", "rr-score", "rr-left"):
        assert f'media/v3/{f}.webp' in sec
        assert (STATIC / "media" / "v3" / f"{f}.webp").exists()
    v3 = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    assert "range 170–225, at the bottom" in v3 and "Treadmill · 98/100" in v3


def test_run_pair_draws_the_trunk_the_app_reads():
    """Artur 2026-12-02: the shin pair on /run shows the trunk the new way: the line
    through the middle of the shoulders and hips, the vertical it is read against,
    and its angle, as the app reads these two photos (reach -4 amber, under 0 green)."""
    run = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    pair = run[run.index('class="pair"'):run.index("Lieberman et al. 2015")]
    assert pair.count('class="pvx"') == 2
    assert pair.count("<em>TRUNK LEAN</em>") == 4           # columns + the phone stack, both photos
    assert '<span class="pc warn l sm"' in pair and "<em>TRUNK LEAN</em><b>−4°</b>" in pair
    assert "<em>TRUNK LEAN</em><b>0°</b>" in pair and "−0°" not in pair
    css = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    assert ".pov.on .pvx{opacity:1}" in css


def test_run_hero_scans_the_runner_then_reads_him():
    """Artur 2026-12-03: the /run hero shows the runner, a scan across him, then the
    app's reading. The points and numbers are analyze_photo on this photo."""
    run = (STATIC / "landing-run.html").read_text(encoding="utf-8")
    hero = run[run.index('<section class="open rev"'):run.index('id="outcomes"')]
    assert 'class="pov hero-pov" data-w="2000" data-h="1493"' in hero
    assert 'class="pscan"' in hero and hero.count('class="pm"') >= 20
    for chip in ("<em>TRUNK LEAN</em><b>3°</b>", "<em>HIP ANGLE</em><b>170°</b>", "<em>KNEE ANGLE</em><b>141°</b>"):
        assert chip in hero
    css = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    assert "@keyframes pscan" in css and ".pov.on .pscan{" in css
    assert "@media(prefers-reduced-motion:reduce){.pscan" in css
