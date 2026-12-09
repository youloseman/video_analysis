"""The Academy hub: one pinned study, studies in two columns, guides in three.

Artur, 2026-12-02: the hub "does not look good or clear". Cards came in three
widths packed with ``grid-auto-flow:dense``, every description was cut off
with an ellipsis, and the page ran to 6,000 px on a desktop.

Artur, 2026-12-03: "I don't like how it looks, let's redo it to best practice,
pin the Kona article, and make its preview the way the landing page has it".
The first pass had answered with a photograph band over the page, the newest
study as the lead and two mono numbers on every study card: three things
asking to be read first. Now the head is the app's page title, the Kona study
is pinned in the landing page's block (the whole frame beside the field's
medians drawn on their ranges), and a study card is a picture, what was
measured, the finding in sentence case and one line.
"""
from __future__ import annotations

import re

import pytest

from app.services.academy import get_all_articles, get_article, invalidate_cache
from app.services.academy.parser import CONTENT_DIR, _ranges
from app.services.academy.renderer import _cta_card, _others_picture, _pin_card, render_article, render_hub

BASE = "https://getflapp.com"


@pytest.fixture(scope="module")
def metas():
    invalidate_cache()
    return get_all_articles()


@pytest.fixture(scope="module")
def hub(metas):
    return render_hub(metas, BASE)


def _cards(page: str) -> list[str]:
    return re.findall(r'<a class="acard[^"]*" data-sport="[a-z]+" href="/academy/[a-z0-9-]+">.*?</a>', page, flags=re.S)


def test_every_article_is_on_the_hub_once_in_one_size_of_card(hub, metas):
    cards = _cards(hub)
    assert len(cards) == len(metas)
    for m in metas:
        assert hub.count(f'href="/academy/{m.slug}"') == 1, m.slug
    # the per-article widths and the dense packing that left holes are gone
    assert "grid-auto-flow" not in hub
    assert not re.search(r'class="acard[^"]*\bfull\b', hub)
    assert len(re.findall(r'class="acard study wide"', hub)) <= 1, "only an odd study out lies across the row"


def _body(slug: str) -> str:
    return (CONTENT_DIR / f"{slug}.md").read_text(encoding="utf-8").split("\n---", 1)[1]


def test_the_kona_study_is_pinned_and_the_rest_run_newest_first(hub, metas):
    studies = sorted((m for m in metas if m.kind == "research"), key=lambda m: m.published, reverse=True)
    pins = re.findall(r'<a class="acard pin" data-sport="[a-z]+" href="/academy/([a-z0-9-]+)"', hub)
    assert pins == ["kona-2026-pro-bike-positions"]
    assert [m.slug for m in metas if m.pinned] == pins, "one pinned article, and it is the one in the large card"
    order = re.findall(r'<a class="acard study[^"]*" data-sport="[a-z]+" href="/academy/([a-z0-9-]+)"', hub)
    assert order == [m.slug for m in studies if not m.pinned], "the other studies run newest first"
    assert hub.index('class="acard pin"') < hub.index('class="acard study')
    # the landing's own tag over it, and it is the page's share picture
    pin = hub[hub.index('<a class="acard pin"'):hub.index('<div class="grid studies">')]
    assert '<span class="kick">Our study · Kona 2026 · 32 pros, every joint checked by hand</span>' in pin
    assert '<span class="go">Read the study →</span>' in pin
    cover = next(m.cover for m in metas if m.pinned)
    assert f'<meta property="og:image" content="{BASE}{cover}">' in hub


def test_the_pinned_card_draws_the_field_the_way_the_landing_page_does(hub, metas):
    """Each row is one measure: the median as the number, the full range as
    the bar's ends, the middle half as the band. The landing page's block,
    built from the article's frontmatter instead of typed into the page."""
    m = next(m for m in metas if m.pinned)
    assert [r[0] for r in m.ranges] == ["Torso", "Shoulder", "Elbow", "Forearm tilt", "Helmet"]
    pin = hub[hub.index('<a class="acard pin"'):hub.index('<div class="grid studies">')]
    assert pin.count('class="kf-row"') == 5
    # torso: 11-29 in all, 17-23 the middle half, 20 the median (axle-levelled, 2026-12-08)
    assert 'style="--a:33.3%;--b:66.7%;--m:50.0%"' in pin
    assert '<b class="kf-v">20°</b><span class="kf-lo">11°</span>' in pin and '<span class="kf-hi">29°</span>' in pin
    assert '<b class="kf-v">18%</b>' in pin
    assert "The median pro" in pin and "band: middle half" in pin
    assert "<b>Not one of the 32 rode flat forearms</b> The flattest was tilted 19° up" in pin
    # the whole frame, uncropped, and no second credit over the one in the picture
    assert 'class="src"' not in pin
    assert ".pin .media img{height:auto;aspect-ratio:16/9;object-fit:contain}" in hub


def test_the_pinned_cards_numbers_are_the_articles_own(metas):
    """Nothing on the card is rounded or composed for it: every median, middle
    half and range is a cell of the article's table."""
    for m in metas:
        body = _body(m.slug)
        for _label, _sub, med, q1, q3, lo, hi, unit in m.ranges:
            for figure in (f"| {med:g}{unit} |", f"{q1:g}–{q3:g}{unit}", f"{lo:g}–{hi:g}{unit}"):
                assert figure in body, f"{m.slug}: {figure} is on the card but not in the article"
        if m.callout_note:
            for figure in re.findall(r"\d+[°%]", m.callout_note):
                assert figure in body, f"{m.slug}: {figure}"


def test_the_pinned_card_wears_the_landings_dress_in_both_themes(hub):
    """Artur, 2026-12-03, sending the landing's block beside the hub: "it
    should be shown this way". The first pass had redrawn it in the app's dress
    (Plex headline, mono figures, a grey note, a blue link). Now it is the
    landing's: Archivo italic for the headline and the medians, the finding in
    green, the way in coral, on a dark card whatever the theme -- so none of
    its colours may come from a token that turns with the theme."""
    css = hub[hub.index(".pin{--p-ink"):hub.index("@container (min-width:900px)")]
    assert "--p-blue:#3D7BF0;--p-sky:#9DB8FF;--p-good:#6BF08A;--p-coral:#FF6B57" in css, "the landing's --l-* values"
    assert ".pin h3{font-family:var(--f-brand);font-style:italic;font-weight:900" in css
    assert ".kf-v{font-family:var(--f-brand);font-style:italic;font-weight:900;font-size:24px" in css
    assert ".kf-note b{display:block;font-weight:600;color:var(--p-good)}" in css
    assert "color:var(--p-coral)" in css
    assert not re.search(r"var\(--(?:c|st)-", css), "a theme token would repaint the card in the light theme"
    # the band runs through the landing's two blues. The speed gradient, blue
    # to coral, never sits on a bar with a range (coral means out of range):
    # it is the page title's stripe and the card's top edge, nothing else.
    assert "background:linear-gradient(90deg,var(--p-blue),var(--p-sky))" in css
    assert hub.count("var(--g-speed)") == 2


def test_a_study_card_says_what_was_measured_and_carries_no_numbers(hub, metas):
    for m in metas:
        if m.kind != "research" or m.pinned:
            continue
        card = next(c for c in _cards(hub) if f'/academy/{m.slug}"' in c)
        assert m.sample, f"{m.slug}: a study says what was measured"
        assert f"Study · {m.sample}" in card.replace("&#x27;", "'")
        assert 'class="stat"' not in card and "kf-row" not in card
    assert "class=\"stats\"" not in hub


def test_a_card_says_the_title_in_sentence_case(hub, metas):
    """The page keeps its Title Case <h1>; a card says the finding the way the
    landing page does. A headline differs from the title in case or length,
    never by a claim the takeaway and the article do not carry."""
    for m in metas:
        assert m.headline, f"{m.slug}: no headline, the card would shout the title"
        assert not m.headline.endswith(".") and "—" not in m.headline, m.slug
        card = next(c for c in _cards(hub) if f'/academy/{m.slug}"' in c)
        text = card.replace("&#x27;", "'")
        assert f"<h3>{m.headline}</h3>" in text
        words = m.headline.replace(":", "").replace(".", "").split()
        shouting = [w for w in words[1:] if w.istitle() and w.lower() in ("the", "what", "why", "your", "and", "how", "it", "is", "actually")]
        assert not shouting, f"{m.slug}: {shouting}"


def test_the_ranges_drop_a_row_that_would_draw_wrong():
    ok = {"label": "Torso", "sub": "from horizontal", "median": 20, "q1": 19, "q3": 22, "min": 12, "max": 27, "unit": "°"}
    assert _ranges([ok]) == (("Torso", "from horizontal", 20.0, 19.0, 22.0, 12.0, 27.0, "°"),)
    assert _ranges([{**ok, "median": 30}]) == (), "a median outside its middle half"
    assert _ranges([{**ok, "min": 27}]) == ()
    assert _ranges([{k: v for k, v in ok.items() if k != "q3"}]) == ()
    assert _ranges([{**ok, "label": ""}, "text"]) == () and _ranges(None) == ()


def test_a_pinned_study_without_rows_still_has_its_line(metas):
    from dataclasses import replace

    m = replace(next(m for m in metas if m.pinned), ranges=(), callout="")
    card = _pin_card(m)
    assert f'<span class="take">{m.takeaway}</span>' in card and "kf-row" not in card


def test_an_odd_number_of_studies_gives_the_newest_the_row(metas):
    """Two columns: an odd study out would leave a hole, so the newest lies
    across the row. An even number leaves no hole and no wide card."""
    from dataclasses import replace

    def wide_cards(ms):
        return re.findall(r'<a class="acard study wide" data-sport="[a-z]+" href="/academy/([a-z0-9-]+)"',
                          render_hub(ms, BASE))

    def newest_first(ms):
        rest = [m for m in ms if m.kind == "research" and not m.pinned]
        return sorted(rest, key=lambda m: m.published, reverse=True)

    # as published, and with the oldest study taken out so the count flips
    for ms in (metas, [m for m in metas if m.slug != newest_first(metas)[-1].slug]):
        rest = newest_first(ms)
        assert wide_cards(ms) == ([rest[0].slug] if len(rest) % 2 else []), len(rest)
    # nothing pinned: no large card, and Marey's plate is the share picture with its credit
    plain = render_hub([replace(m, pinned=False) for m in metas], BASE)
    assert 'class="acard pin"' not in plain and "Wellcome Collection" in plain


def test_every_card_has_its_one_line_in_the_house_style(metas):
    for m in metas:
        assert m.takeaway, f"{m.slug}: no takeaway, the card would fall back to a cut-off description"
        assert len(m.takeaway) <= 110, f"{m.slug}: the line has to fit the card"
        assert not m.takeaway.endswith("."), f"{m.slug}: no period at the end of a card's line"
        for text in (m.takeaway, m.sample, m.callout, m.callout_note, m.ranges_title):
            assert "—" not in text, m.slug
            assert not text.endswith("."), f"{m.slug}: {text!r}"
        assert "—" not in m.ranges_key


def test_no_card_text_is_cut_off_mid_sentence(hub, metas):
    """The line on the card is the written takeaway, not the meta description."""
    for m in metas:
        card = next(c for c in _cards(hub) if f'/academy/{m.slug}"' in c)
        assert m.description[:60] not in card.replace("&#x27;", "'")


def test_the_sport_filter_counts_every_card(hub, metas):
    bike, run = sum(m.sport == "bike" for m in metas), sum(m.sport == "run" for m in metas)
    assert f'data-f="all" aria-pressed="true">All <span class="n">{len(metas)}</span>' in hub
    assert f'data-f="bike" aria-pressed="false">Cycling <span class="n">{bike}</span>' in hub
    assert f'data-f="run" aria-pressed="false">Running <span class="n">{run}</span>' in hub
    # it works by script, so it is hidden until the script shows it
    assert '<div class="fbar" id="acadFilter" role="group" aria-label="Filter by sport" hidden>' in hub
    assert "bar.hidden=false" in hub
    for m in metas:
        assert f'data-sport="{m.sport}" href="/academy/{m.slug}"' in hub


def test_cycling_comes_before_running(hub):
    assert hub.index('id="research"') < hub.index('id="cycling"') < hub.index('id="running"')


def test_the_call_to_action_completes_a_row_and_goes_into_the_app(hub, metas):
    # as wide as the cells its row has left: three columns (d) and two (t)
    assert 'class="acard cta d2 t2"' in _cta_card(4)
    assert 'class="acard cta d1 t1"' in _cta_card(5)
    assert 'class="acard cta d3 t2"' in _cta_card(6), "a full row of guides: the card takes a row of its own"
    assert hub.count('class="acard cta ') == 1
    cta = re.search(r'<a class="acard cta [^"]*" href="([^"]*)"', hub)
    assert cta.group(1) == "/app"
    # it sits in the first guides row that has cells left at three columns
    bike = [m for m in metas if m.kind != "research" and m.sport == "bike"]
    if len(bike) % 3:
        section = hub[hub.index('id="cycling"'):hub.index('id="running"')]
        assert f'class="acard cta d{3 - len(bike) % 3} ' in section


def test_a_picture_credit_sits_on_a_card_only_when_it_names_someone_else():
    assert _others_picture("Photo: Scott Flathouse (@scottflathousephoto)")
    assert _others_picture("Étienne-Jules Marey, 1883 · public domain")
    assert _others_picture("É.-J. Marey, c. 1885 · National Gallery of Art, CC0 · Flapp footage")
    assert _others_picture("Flapp, after Burke et al. 2026")
    for ours in ("Flapp footage", "Flapp footage · 60 fps", "Flapp footage + Flapp overlay",
                 "Illustration: Flapp", "Chart: Flapp", ""):
        assert not _others_picture(ours), ours


def test_the_head_is_the_apps_page_title_not_a_photograph(hub):
    """Archivo italic over the 72 px stripe, as every page title in the app;
    the filter sits beside it. No picture behind it: the pinned study is the
    first picture on the page."""
    head = hub[hub.index('<header class="hub-head">'):hub.index("</header>")]
    assert head.count("<h1>") == 1 and head.count("<p>") == 1 and len(re.search(r"<p>(.*?)</p>", head).group(1)) < 90
    assert "<img" not in head and 'id="acadFilter"' in head
    assert "acad-hero" not in hub and "marey-runner-1883" not in hub
    assert ".hub-head h1{font-family:var(--f-brand);font-weight:900;font-style:italic" in hub
    assert ".hub-head h1::after{content:\"\";display:block;height:4px;width:72px;border-radius:999px;background:var(--g-speed)" in hub


def test_keep_reading_uses_the_same_card(metas):
    page = render_article(get_article("overstriding"), BASE)
    more = page[page.index('<section class="more guides"'):]
    assert len(_cards(more)) == 3
    assert "/academy/overstriding" not in more.split("</section>")[0]


def test_a_widget_closes_every_bold_it_opens(metas):
    """The three calculators closed <b> with </span>. The browser then carried
    the open <b> through the rest of the page: every paragraph after the
    widget was bold, and "Keep reading" collapsed into one column because its
    three cards were wrapped in one <b>."""
    for m in metas:
        page = render_article(get_article(m.slug), BASE)
        assert len(re.findall(r"<b[ >]", page)) == page.count("</b>"), m.slug


def test_a_drawn_cover_sits_on_the_card_in_the_dark_theme(hub):
    """Artur, 2026-12-02: "adapt it for the dark theme so it is all of a piece".
    A chart or a drawing (cover_fit: contain) is white paper, the brightest
    thing on a dark page. In dark its lightness is turned over and its paper
    takes the card's colour; a photograph is never touched."""
    assert ':root[data-theme="dark"] .media.contain img{filter:invert(1) hue-rotate(180deg);mix-blend-mode:screen}' in hub
    assert ".media.contain{background:var(--c-bg)}" in hub
    assert not re.search(r'data-theme="dark"\] \.media img', hub), "photographs keep their colours"


def test_the_calculators_follow_the_theme():
    """Their cards were painted #fff under token-coloured text, so in the dark
    theme the labels and values were near-white on white."""
    from app.services.academy import widgets

    css = "".join(v for k, v in vars(widgets).items() if k.endswith("_CSS") and isinstance(v, str))
    assert css, "the widget stylesheets moved"
    assert "background:#fff" not in css.lower()
