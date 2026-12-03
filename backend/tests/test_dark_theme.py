"""The dark theme (Artur 2026-12-01): the app in the landing's clothes, by choice.

Light stays the default and must not move; dark is a second set of values for
the same tokens, switched by an attribute on <html>. These pin the parts that
are easy to break without seeing it: the attribute is set before the first
paint, the switch exists, the dark set only redefines tokens the light set
knows, and navy keeps its three separate jobs.
"""
from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
TOKENS = (STATIC / "tokens.css").read_text(encoding="utf-8")
CSS = (STATIC / "app.css").read_text(encoding="utf-8")
SPA = (STATIC / "index.html").read_text(encoding="utf-8")


def _block(selector: str) -> str:
    i = TOKENS.index(selector + "{")
    return TOKENS[i:TOKENS.index("\n}", i)]


def _names(block: str) -> set[str]:
    return set(re.findall(r"(--[a-z0-9-]+)\s*:", block))


def test_dark_only_redefines_tokens_the_light_set_has():
    light = _names(TOKENS[: TOKENS.index(':root[data-theme="dark"]')]) | _names(TOKENS[TOKENS.rindex(":root{"):])
    dark = _names(_block(':root[data-theme="dark"]'))
    assert dark, "the dark set is gone"
    assert not dark - light, f"dark defines tokens light does not: {sorted(dark - light)}"


def test_dark_never_touches_footage_the_share_card_or_paper():
    dark = _names(_block(':root[data-theme="dark"]'))
    fixed = {n for n in dark if n.startswith(("--ov-", "--card-", "--print-"))} | (dark & {"--c-navy-ground"})
    assert not fixed, f"these stay the same in both themes: {sorted(fixed)}"


def test_the_theme_is_on_the_document_before_the_stylesheet():
    head = SPA[: SPA.index('<link rel="stylesheet" href="/app.css">')] if '<link rel="stylesheet" href="/app.css">' in SPA else SPA[: SPA.index("</head>")]
    assert "localStorage.getItem('flapp_theme')" in head
    assert "setAttribute('data-theme', 'dark')" in head


def test_dark_is_a_choice_not_the_system_setting():
    assert "prefers-color-scheme" not in TOKENS and "prefers-color-scheme" not in CSS


def test_the_switch_is_in_the_menu_and_on_the_more_page():
    assert 'id="navTheme"' in SPA
    assert "function setTheme(theme, src)" in SPA
    assert "go:'theme'" in SPA and "theme:()=>{ toggleTheme('more'); renderMore(); }" in SPA
    assert "track('theme_changed'" in SPA
    assert 'id="i-moon"' in SPA and 'id="i-sun"' in SPA


def test_navy_as_a_fill_is_never_a_text_colour_or_a_line():
    # --c-brand-navy turns into the brand blue on dark and is always under
    # white text: as a text colour it would vanish on light or shout on dark.
    # Words take --c-head, lines and marks --c-brand-line, surfaces --c-navy-ground.
    bad = re.findall(r"(?<![-\w])(?:color|border(?:-[a-z]+)*|accent-color|fill|stroke):[^;}]*var\(--c-brand-navy\)", CSS)
    allowed = [b for b in bad if b.startswith("border-color")]   # the border of a filled, chosen value
    assert bad == allowed, [b for b in bad if b not in allowed]


def test_coral_words_use_the_text_step():
    assert not re.findall(r"(?<![-\w])color:var\(--c-coral-btn\)", CSS)
    assert "--c-coral-text" in _block(':root[data-theme="dark"]')


def test_a_dark_app_prints_in_the_light_values():
    assert "addEventListener('beforeprint'" in SPA and "addEventListener('afterprint'" in SPA


def test_dark_is_the_default_and_everyone_has_the_switch():
    """2026-12-03 (Artur: "Включай тёмную тему по умолчанию"): no stored choice
    means dark; only an explicit 'light' from the switch stays light."""
    head = SPA[: SPA.index("</head>")]
    assert "if (t === 'light') return;" in head and "if (t !== 'dark') return;" not in head
    assert 'id="navTheme" class="navlink hidden"' in SPA
    assert "const THEME_FOR_ALL=true;" in SPA
    assert "function themeAllowed(){ return THEME_FOR_ALL || !!(auth && auth.tier==='admin'); }" in SPA
    assert "if(themeAllowed()) site.push(" in SPA
    assert "applyThemeGate();" in SPA
