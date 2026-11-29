"""The sample Expert Review sits under its price, in both shells.

It used to close the small grey "Arrives as" line ("... · see a sample"), and
a rider from the bike trade who looked for exactly what $35 buys walked past
it and asked for the link (David, 2026-11-29).
"""
from __future__ import annotations

from pathlib import Path

from app.services import pricing

SPA = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"


def test_the_landing_links_the_sample_under_the_review_price():
    html = pricing.render_landing_pricing()
    link = (f'<a class="pr-sample" href="{pricing.SAMPLE_REVIEW_PDF}" target="_blank" '
            f'rel="noopener">{pricing.SAMPLE_LINK_TEXT}</a>')
    # Desk table header and phone card, right after the name and price.
    assert html.count(link) == 2
    head = html[html.index("Expert Review <span>"):]
    assert head.index(link) < head.index("Take it when") or head.index(link) < head.index("Race coming")
    # No longer tucked into the "Arrives as" row.
    assert "see a sample" not in html


def test_the_app_fills_the_same_slot_with_the_same_words():
    html = pricing.render_pricing("app")
    assert html.count('data-slot="sample"') == 2
    spa = SPA.read_text(encoding="utf-8")
    assert f"openSampleReport()\">{pricing.SAMPLE_LINK_TEXT}</a>" in spa
