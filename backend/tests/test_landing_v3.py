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


def test_the_route_renders_it_like_the_live_page():
    with TestClient(app) as client:
        page = client.get("/v3").text
    assert "Faster and pain-free" in page
    for token in ("<!--PRICING-->", "<!--FREE-LIMIT-->", "<!--NOTES-PRICE-->", "<!--EXPERT-PRICE-->", "ADPIXEL"):
        assert token not in page, token
    assert 'id="pr-swim"' in page  # the hero's news link lands somewhere


def test_the_preview_is_not_indexed(html):
    assert '<meta name="robots" content="noindex">' in html


def test_the_whole_product_then_prices_then_the_extras(html):
    """Artur's order, 2026-11-06, and 2026-11-25: the prices come straight after
    the proof (the report, then before/after), the chapters after them."""
    ids = re.findall(r'<section id="([a-z]+)"', html)
    assert ids == ["figures", "outcomes", "report", "proof", "pricing", "coaches", "bike", "run",
                   "how", "kona", "coach", "swim", "whynow", "faq"]


def test_no_video_downloads_before_it_is_near(html):
    """autoplay or a src in the markup fetches the whole file on open."""
    assert not re.search(r"<video[^>]*\sautoplay", html)
    assert not re.search(r"<video[^>]*\ssrc=", html)
    # four tags, two files: the tripod phone and the fly-through's full-size
    # hand-off play the same clip as No lab (cached by then)
    assert len(re.findall(r"<video[^>]*\sdata-src=", html)) == 4
    assert len(set(re.findall(r'<video[^>]*\sdata-src="([^"]+)"', html))) == 2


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
    assert goals == ["knee", "faster", "race", "run"]


def test_no_marketing_link_opens_the_sign_up_form(html):
    assert not re.search(r'<a [^>]*href="/app#signup"', html)


def test_speed_comes_before_pain_and_every_claim_has_a_source(html):
    sec = html[html.index('<section id="outcomes"'):]
    sec = sec[:sec.index("</section>")]
    tags = re.findall(r'class="out-tag (\w+)"', sec)
    assert tags == ["speed", "both", "pain"]
    for source in ("Heiderscheit", "Bini", "Fintelman", "Kona 2026"):
        assert source in sec, source
    low = sec.lower()
    for promise in ("no more pain", "pain-free guaranteed", "prevent injur", "injury-free"):
        assert promise not in low, promise


def test_every_kona_frame_on_the_wall_is_credited(html):
    wall = html[html.index('id="konaWall"'):]
    wall = wall[:wall.index("</div>")]
    frames = re.findall(r'<img [^>]*position-(\d\d)\.webp[^>]*>', wall)
    assert len(frames) == 12
    assert wall.count(CREDIT) == 12
    for n in frames:
        assert (STATIC / "media" / "academy" / "kona-2026" / f"position-{n}.webp").is_file(), n


def test_scott_is_credited_wherever_his_frames_are_full_size(html):
    sections = re.findall(r"<(?:section|header)[^>]*>.*?</(?:section|header)>", html, flags=re.S)
    using = [s for s in sections if "media/v3/kona-" in s]
    assert len(using) == 2    # the speed beat, the bike chapter (the hero is AI-generated since 2026-11-17)
    for sec in using:
        assert CREDIT in sec


def test_every_local_media_file_exists(html):
    for src in re.findall(r'(?:src|poster)="(/?media/[^"?]+)', html):
        assert (STATIC / src.lstrip("/")).is_file(), src


def test_the_aero_tool_mirrors_the_backend(html):
    tool = html[html.index("/* The aero tool."):]
    assert "PTS=[[8,.80*.302/.335],[16,.80*.318/.335],[24,.80],[33,.87]]" in tool
    assert [a for a, _ in _TT_REL_POINTS] == [8.0, 16.0, 24.0, 33.0]
    assert _TT_REL_POINTS[0][1] == pytest.approx(0.80 * 0.302 / 0.335)
    assert _TT_REL_POINTS[1][1] == pytest.approx(0.80 * 0.318 / 0.335)
    assert (_TT_REL_POINTS[2][1], _TT_REL_POINTS[3][1]) == (0.80, 0.87)
    assert PHYSICS == {"rho": 1.20, "crr": 0.004, "mass_kg": 84.0, "eta": 0.975, "cda": 0.26}
    assert "P={rho:1.20,crr:.004,mass:84,eta:.975,cda:.26}, SPEED=35, TARGET=20" in tool


def test_the_headline_minutes_are_the_model_s_own(html):
    drop = 1 - _rel_for_trunk(20) / _rel_for_trunk(30)
    minutes = time_saved(drop, 35, 90)["minutes"]
    assert f'<span id="aeroMin">{minutes}</span>' in html
    assert f'<div class="num">{minutes}<small' in html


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
    run = html[html.index('<section id="run"'):]
    run = run[:run.index("</section>")]
    # Each landing-pair frame says what it is: an illustration, or (draft) a
    # reference photo whose rights are still pending.
    assert run.count("<span>Illustration</span>") + run.count("<span>Reference photo") == 2
    assert "Lieberman" in run


def test_no_reference_photo_ships(html):
    """media/v3/ref/ holds reference photos with rights pending, excluded from
    git (2026-11-14 draft). This fails while the page points at any of them, so
    CI blocks the deploy until each is licensed or replaced and moved out."""
    assert "media/v3/ref/" not in html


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
    # the hero left his frame for an AI-generated rider on 2026-11-17
    assert html.count('href="https://www.scottflathousephoto.com/events/"') >= 3


def test_pricing_is_dark_here_and_only_here(html):
    """The block is shared with the app. The dark version is its tokens restated
    in this page's own CSS, so the shared stylesheet stays light."""
    assert ".pr,.go,.pr-swim{--c-bg:#101318" in html
    shared = (STATIC.parents[0] / "services" / "pricing.py").read_text(encoding="utf-8")
    assert "#101318" not in shared


def test_one_ground_to_the_foot_of_the_page(html):
    for rule in (".pricing{background:var(--g)", ".faq{background:var(--g)", "footer{background:var(--g)}"):
        assert rule in html, rule


def test_the_coach_plan_on_the_page_is_the_plan_in_the_code(html):
    """The coaches scene quotes the roster and the monthly clips; both live in
    models/user.py and the page must not drift from them."""
    from app.models import user as u

    sec = html[html.index('<section id="coaches"'):]
    sec = sec[:sec.index("</section>")]
    clips, per = u.TIER_LIMITS[u.TIER_COACH]
    assert f"{u.athlete_limit(u.TIER_COACH)} clients you film for, {clips} clips a {per}" in sec
    assert 'href="/app#signup"' not in sec
    # the board is a scene of its own, with a step per camera stop
    assert sec.count('class="cs-step') == 5
    # every picture on the board is a file that ships
    pics = set(re.findall(r'src="(media/v3/(?:coach|cs)-[a-z-]+\.webp)"', sec))
    assert len(pics) >= 8
    for src in pics:
        assert (STATIC / src).is_file(), src


def test_the_coach_plan_panel_is_a_landing_preview_and_reads_the_code():
    """PROTOTYPE (2026-11-16): the Coach plan shows in the landing's price list
    only. The app's block must not offer a plan nobody can buy yet, and the
    panel's numbers are the ones the plan runs on."""
    from app.models import user as u
    from app.services import pricing

    land, app_ = pricing.render_pricing("landing"), pricing.render_pricing("app")
    assert 'id="pr-coachplan"' in land and "pr-coachplan" not in app_
    panel = land[land.index('id="pr-coachplan"'):land.index('class="pr-ask"')]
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
        page = client.get("/v3").text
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
