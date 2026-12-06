"""Academy Markdown: quote cards tied to a chart series, quote paragraphs, and
table rows marked by their own emphasis (AI saddle-height article, 2026-12)."""
from app.services.academy.parser import markdown_to_html


def test_plain_blockquote_unchanged():
    assert markdown_to_html("> **Note.** One line.") == "<blockquote><strong>Note.</strong> One line.</blockquote>"


def test_bare_quote_line_splits_paragraphs():
    html = markdown_to_html("> First part.\n>\n> Second part.")
    assert html == "<blockquote><p>First part.</p><p>Second part.</p></blockquote>"


def test_series_marker_colours_the_quote():
    html = markdown_to_html("> [!s2]\n> **GPT, -4 cm.** \"Looks fine.\"\n>\n> Flapp: raise 22 mm")
    assert html.startswith('<blockquote class="series s2"><p><strong>GPT, -4 cm.</strong>')
    assert "[!s2]" not in html
    assert html.endswith("<p>Flapp: raise 22 mm</p></blockquote>")


def test_unknown_series_marker_is_text():
    assert "[!s9]" in markdown_to_html("> [!s9]\n> text")


def _rows(md_rows: str) -> str:
    return markdown_to_html("| A | B |\n|---|---|\n" + md_rows)


def test_all_bold_row_is_highlighted():
    assert '<tr class="hl"><td><strong>Flapp</strong></td><td><strong>5 of 5</strong></td></tr>' in _rows(
        "| **Flapp** | **5 of 5** |")


def test_all_italic_row_is_a_reference_row():
    assert '<tr class="ref"><td><em>Always fine</em></td><td><em>12 of 30</em></td></tr>' in _rows(
        "| *Always fine* | *12 of 30* |")


def test_bold_label_cell_alone_changes_nothing():
    # cleat-position, overstriding and others bold the first cell as a row label
    assert "<tr><td><strong>Fore-aft</strong></td><td>text</td></tr>" in _rows("| **Fore-aft** | text |")


def test_h2_and_h3_get_anchors():
    assert markdown_to_html("## Why 2 cm low counts as fine") == (
        '<h2 id="why-2-cm-low-counts-as-fine">Why 2 cm low counts as fine</h2>')
    assert markdown_to_html('### Right less often than "looks fine"').startswith(
        '<h3 id="right-less-often-than-looks-fine">')
    assert markdown_to_html("#### Small") == "<h4>Small</h4>"


def test_caption_can_link_to_a_section():
    html = markdown_to_html("![Chart. [Why ↓](#why-2-cm-low-counts-as-fine)](/media/academy/x/a.webp)")
    assert '<a href="#why-2-cm-low-counts-as-fine">Why ↓</a>' in html
    assert 'alt="Chart. Why ↓"' in html
