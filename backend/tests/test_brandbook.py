"""The brandbook says what the code does (brandbook-v4.html, 2026-12-03).

Artur asked for a brandbook "so that later things match when we change
something". Every colour sample in it carries the token it shows and the set it
belongs to (light / dark / landing); this test reads tokens.css and the
landing's :root and fails when a token moves and the brandbook does not, or
the other way round.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "backend" / "app" / "static"
BOOK = (ROOT / "brandbook-v4.html").read_text(encoding="utf-8")


def _block(css: str, selector: str) -> str:
    start = css.index(selector + "{")
    return css[start:css.index("}", start)]


def _vars(block: str) -> dict[str, str]:
    return {k: v.strip().upper() for k, v in re.findall(r"(--[\w-]+):\s*(#[0-9A-Fa-f]{3,8})\b", block)}


def _sets() -> dict[str, dict[str, str]]:
    tokens = re.sub(r"/\*.*?\*/", "", (STATIC / "tokens.css").read_text(encoding="utf-8"), flags=re.S)
    light = _vars(_block(tokens, ":root"))
    dark = {**light, **_vars(_block(tokens, ':root[data-theme="dark"]'))}
    landing_css = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    landing = _vars(landing_css[landing_css.index(":root{--l-"):][:2000].split("}")[0])
    return {"light": light, "dark": dark, "landing": landing}


SAMPLES = re.findall(r'data-tok="(--[\w-]+)" data-set="(\w+)" data-hex="(#[0-9A-Fa-f]{6})"', BOOK)


def test_the_brandbook_has_its_samples():
    sets = {s for _, s, _ in SAMPLES}
    assert sets == {"light", "dark", "landing"}, sets
    assert len(SAMPLES) >= 50


def test_every_sample_is_the_value_in_the_code():
    sets = _sets()
    wrong = []
    for tok, which, hex_ in SAMPLES:
        have = sets[which].get(tok)
        if have != hex_.upper():
            wrong.append(f"{which} {tok}: brandbook {hex_}, code {have}")
    assert not wrong, "\n".join(wrong)


def test_every_landing_token_is_in_the_brandbook():
    shown = {tok for tok, which, _ in SAMPLES if which == "landing"}
    missing = set(_sets()["landing"]) - shown - {"--l-ink", "--l-neon-dim", "--l-sky-soft"}
    assert not missing, f"landing tokens with no sample in brandbook-v4.html: {sorted(missing)}"


def test_one_red_and_one_white_on_dark():
    """2026-12-03 (Artur: "своди к одному цвету"): the dark app and the landing read
    the same red and the same white; the bad fill is the one deeper step."""
    sets = _sets()
    dark, landing = sets["dark"], sets["landing"]
    for tok in ("--st-bad", "--st-bad-text", "--c-live-bad", "--m-out"):
        assert dark[tok] == landing["--l-bad"] == "#FF6B57", tok
    assert dark["--c-ink"] == landing["--l-text"] == "#F2F4F7"
    landing_css = (STATIC / "landing-v3.html").read_text(encoding="utf-8")
    # The landing's price list (the dark coach card) is rendered by pricing.py.
    landing_css += (ROOT / "backend" / "app" / "services" / "pricing.py").read_text(encoding="utf-8")
    for gone in ("--l-bad-soft", "#FF8E7C", "#E9ECF1", "#F4F3EF", "244,243,239", "233,236,241"):
        assert gone.lower() not in landing_css.lower(), gone
