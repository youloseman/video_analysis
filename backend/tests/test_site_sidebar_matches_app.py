"""Examples, Academy and What's new carry the app's own sidebar for a signed-in
reader, item for item, and the app's theme.

Artur, 2026-12-01, on prod as admin: "on these tabs no dark theme, and a
different structure: Squad and the rest disappear". The server-rendered
sidebar was a hand copy of the app's and had fallen behind it (no Squad,
coach's My technique, Athletes, Upload several clips, theme switch). Pinned
here so the next item added to the app cannot be left out again.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.academy import renderer

SPA = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
PAGES = ["/examples", "/academy", "/changelog"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _labels(nav: str) -> list[str]:
    out = []
    for a in re.findall(r"<a [^>]*class=\"navlink[^\"]*\"[^>]*>(.*?)</a>", nav, re.S):
        spans = re.findall(r"<span(?: class=\"nav-lbl\")?>([^<]+)</span>", a)
        out.append(spans[-1].replace("’", "'").strip())
    return out


def _spa_sidebar() -> str:
    s = SPA[SPA.index('<aside class="sidebar"'):]
    return s[:s.index("</aside>")]


def _site_sidebar() -> str:
    s = renderer._sidebar("academy")
    s = s[s.index('<aside class="sidebar"'):]
    return s[:s.index("</aside>")]


def test_the_site_sidebar_lists_the_apps_items_in_its_order():
    spa = _labels(_spa_sidebar())
    assert "Athletes" in spa and "Dark theme" in spa
    assert _labels(_site_sidebar()) == spa


def test_every_app_link_in_the_site_sidebar_opens_its_view():
    for h in re.findall(r'href="/app#([a-z-]+)"', _site_sidebar()):
        assert f"location.hash==='#{h}'" in SPA, h


def test_the_coach_items_and_the_switch_are_gated_as_in_the_app():
    js = renderer._AUTH_JS
    assert "a.tier==='coach'||a.tier==='admin'" in js
    for id_ in ("acadMine", "acadAthletes", "acadBatch"):
        assert id_ in js
    assert "'Squad':'My technique'" in js
    spa_all = re.search(r"const THEME_FOR_ALL=(true|false);", SPA).group(1)
    assert renderer.THEME_FOR_ALL is (spa_all == "true")


@pytest.mark.parametrize("path", PAGES)
def test_the_chosen_theme_is_on_html_before_the_tokens_paint(client, path):
    html = client.get(path).text
    head = html[:html.index("</head>")]
    assert "t=localStorage.getItem('flapp_theme')" in head and "if(t!=='light')" in head
    assert head.index("flapp_theme") < head.index('href="/tokens.css"')
    assert 'id="acadTheme"' in html
