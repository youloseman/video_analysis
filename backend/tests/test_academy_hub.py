"""The Academy hub: one size of card, studies with their numbers, a sport filter.

Artur, 2026-12-02: the hub "does not look good or clear", and the landing
page presents the same articles better. What was wrong, measured on the page:
cards came in three widths chosen per article and packed with
``grid-auto-flow:dense``, so five studies (four of them wide) left empty
columns and stretched cards; every description was cut off with an ellipsis;
the hero took half the first screen; and the page ran to 6,000 px on a desktop
and 7,700 px on a phone.

Now: a guide is one card in a grid of three (a row with a small picture on a
phone), a study is one card in a grid of two with what was measured and its
two numbers, the landing page's way of presenting our research, and the newest
study leads. Each card carries one written line instead of a truncated meta
description. The hub is about 3,600 px on a desktop and 4,900 px on a phone.
"""
from __future__ import annotations

import re

import pytest

from app.services.academy import get_all_articles, get_article, invalidate_cache
from app.services.academy.parser import CONTENT_DIR, _stats
from app.services.academy.renderer import _cta_card, _others_picture, render_article, render_hub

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
    assert not re.search(r'class="acard[^"]*\b(?:wide|full)\b', hub)


def test_the_newest_study_leads_and_only_it(hub, metas):
    studies = sorted((m for m in metas if m.kind == "research"), key=lambda m: m.published, reverse=True)
    leads = re.findall(r'<a class="acard study lead" data-sport="[a-z]+" href="/academy/([a-z0-9-]+)"', hub)
    assert leads == [studies[0].slug]
    order = re.findall(r'<a class="acard study[^"]*" data-sport="[a-z]+" href="/academy/([a-z0-9-]+)"', hub)
    assert order == [m.slug for m in studies], "studies run newest first"


def test_a_study_card_says_what_was_measured_and_shows_two_numbers(hub, metas):
    for m in metas:
        if m.kind != "research":
            continue
        card = next(c for c in _cards(hub) if f'/academy/{m.slug}"' in c)
        assert m.sample and len(m.stats) == 2, f"{m.slug}: a study needs its sample and two numbers"
        assert f"Study · {m.sample}" in card.replace("&#x27;", "'")
        assert card.count('class="stat"') == 2
        for num, vs, _label in m.stats:
            assert f'<span class="n">{num}' in card
            if vs:
                assert f"<small>vs {vs}</small>" in card


def test_a_cards_number_is_one_the_article_states(metas):
    """The numbers on a card are copied from the article, never rounded or
    composed for the card: each one appears in the article's own text."""
    for m in metas:
        body = (CONTENT_DIR / f"{m.slug}.md").read_text(encoding="utf-8").split("\n---", 1)[1]
        for num, vs, _label in m.stats:
            for figure in filter(None, (num, vs)):
                assert figure in body, f"{m.slug}: {figure} is on the card but not in the article"


def test_every_card_has_its_one_line_in_the_house_style(metas):
    for m in metas:
        assert m.takeaway, f"{m.slug}: no takeaway, the card would fall back to a cut-off description"
        assert len(m.takeaway) <= 110, f"{m.slug}: the line has to fit the card"
        assert not m.takeaway.endswith("."), f"{m.slug}: no period at the end of a card's line"
        for text in (m.takeaway, m.sample, *(label for _n, _v, label in m.stats)):
            assert "—" not in text, m.slug
            assert not text.endswith("."), f"{m.slug}: {text!r}"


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


def test_the_hero_no_longer_takes_half_the_first_screen(hub):
    hero = hub[hub.index('<header class="acad-hero">'):hub.index("</header>")]
    assert hero.count("<p>") == 1 and len(re.search(r"<p>(.*?)</p>", hero).group(1)) < 90
    assert "hchip" not in hub


def test_stats_keep_two_and_drop_a_half_made_one():
    full = {"num": "88°", "vs": "85°", "label": "Hip over the crank"}
    assert _stats([full, {"num": "1"}, {"label": "no number"}, "text", full, full]) == (
        ("88°", "85°", "Hip over the crank"), ("88°", "85°", "Hip over the crank"))
    assert _stats(None) == () and _stats("88°") == ()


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
