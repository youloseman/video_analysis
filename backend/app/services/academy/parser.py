"""Parse Academy Markdown files into cached :class:`Article` objects.

Design goals
------------
* **File = article.** ``backend/content/academy/<slug>.md`` — YAML-ish
  frontmatter between ``---`` fences, then a Markdown body.
* **No external deps.** The project deliberately keeps ``requirements.txt``
  minimal (see ``core/config.py``), so this module ships its own tiny
  frontmatter reader and Markdown->HTML converter instead of pulling in
  ``python-frontmatter`` / ``markdown``. The converter supports exactly the
  subset the writing guide uses: ATX headings, paragraphs, ordered/unordered
  lists, GitHub-style tables, blockquotes, ``**bold**`` / ``*italic*`` /
  ``` `code` ``` and links -- plus a figure: a line of its own holding
  ``![caption](/media/...)``, our own media only (see ``_FIGURE``).
* **In-memory cache.** First access parses every file; subsequent calls are
  served from memory. Call :func:`invalidate_cache` (or restart the process /
  redeploy) to pick up edits.

Frontmatter fields (see ``content/academy/running-cadence.md`` for a full
example)::

    slug         str   required  URL id: /academy/<slug> (defaults to filename)
    title        str   required  <h1> + <title>
    description  str   required  meta description / OpenGraph (and the card, when there is no takeaway)
    category     str   required  one of _CATEGORIES
    sport        str   run|bike  accent colour + schema (default: run)
    read_time    int   opt       "X min read" (default: estimated from words)
    published    str   opt       ISO date (YYYY-MM-DD) for schema/sitemap
    featured     bool  opt       listed first in "Keep reading" and the page's item list
    sources      list  opt       [{author, year, title, finding}] bibliography
    updated      str   opt       ISO date of the last real revision (dateModified)
    kind         str   opt       guide | research (research gets its own hub row)
    takeaway     str   opt       the card's one line: what the reader will know after it (no final period)
    sample       str   opt       a study's tag on its card: what was measured ("31 pros, 68 age-groupers")
    headline     str   opt       the title as a card says it: sentence case, the finding (default: title)
    pinned       bool  opt       true: the study leads the hub in the large card, whatever its date
    ranges       list  opt       the pinned card's rows: [{label, sub, median, q1, q3, min, max, unit}]
    ranges_title str   opt       what the rows are ("The median pro")
    ranges_key   str   opt       how to read a row ("dashed: lowest to highest · band: middle half · line: median")
    callout      str   opt       the pinned card's one finding in bold
    callout_note str   opt       the line after it
    cover        str   opt       /media/... 16:9 picture: hub card, article head, og:image
    cover_alt    str   opt       what the cover shows, for alt text
    cover_credit str   opt       whose picture and under what licence, printed on it
    cover_badge  str   opt       a short overlay on the card ("180?"); "a|b" labels a split
    cover_credit_in_picture bool opt  true: the credit is already printed in the picture, so the hub card does not print it again
    cover_fit    str   opt       cover (default) | contain, for a chart or a drawing
    byline       bool  opt       false: no person under the title, only the date;
                                  "team": the Flapp team wrote it, not one person
    cta          str   opt       the call to action's sentence (in-article block and the end)
    cta_button   str   opt       its button label
    cta_href     str   opt       where it goes: a path into /app only (default /app)
    cta_bar      str   opt       the short line in the phone's sticky bar
    faq          list  opt       [{q, a}] rendered as FAQPage JSON-LD -- plain text, must match
                                  the body's own "## Fair questions" section word for word

A ``[[widget:cta]]`` line in the body puts the call to action mid-article.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# backend/content/academy/  (this file: backend/app/services/academy/parser.py)
CONTENT_DIR = Path(__file__).resolve().parents[3] / "content" / "academy"

# category key -> (human label, matching sport for the accent colour).
# The sport in a category is only a *default* tint; a file's own ``sport``
# frontmatter always wins.
_CATEGORIES: dict[str, dict[str, str]] = {
    "running-form": {"label": "Running Form", "sport": "run"},
    "running-economy": {"label": "Running Economy", "sport": "run"},
    "bike-position": {"label": "Bike Position", "sport": "bike"},
    "bike-aero": {"label": "Bike Aerodynamics", "sport": "bike"},
}

_WORDS_PER_MINUTE = 200  # for the read-time estimate fallback


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArticleMeta:
    """Lightweight metadata for hub cards / listings (no body HTML)."""

    slug: str
    title: str
    description: str
    category: str
    category_label: str
    sport: str  # run | bike
    read_time: int
    published: str | None
    featured: bool
    updated: str | None = None
    kind: str = "guide"  # guide | research
    cover: str | None = None
    cover_alt: str = ""
    cover_credit: str = ""
    cover_badge: str = ""
    cover_credit_in_picture: bool = False
    cover_fit: str = "cover"
    takeaway: str = ""
    sample: str = ""
    headline: str = ""
    pinned: bool = False
    # (label, sub, median, q1, q3, min, max, unit)
    ranges: tuple[tuple[str, str, float, float, float, float, float, str], ...] = ()
    ranges_title: str = ""
    ranges_key: str = ""
    callout: str = ""
    callout_note: str = ""
    byline: bool = True
    byline_team: bool = False
    cta: str = ""
    cta_button: str = ""
    cta_href: str = "/app"
    cta_bar: str = ""


@dataclass(frozen=True)
class Article:
    """A fully parsed article: metadata + rendered HTML body + sources."""

    meta: ArticleMeta
    body_html: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    faq: list[dict[str, Any]] = field(default_factory=list)


# In-memory cache. None => not loaded yet.
_cache: dict[str, Article] | None = None


# ---------------------------------------------------------------------------
# Frontmatter
# ---------------------------------------------------------------------------
def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split a ``---``-fenced frontmatter block from the Markdown body.

    Returns ``(metadata, body)``. If there is no frontmatter, metadata is empty
    and the whole text is the body.
    """
    text = text.lstrip("﻿")  # strip BOM if present
    if not text.startswith("---"):
        return {}, text
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
    if not m:
        return {}, text
    return _parse_yaml_ish(m.group(1)), m.group(2)


def _parse_yaml_ish(block: str) -> dict[str, Any]:
    """Parse the small YAML subset we allow in frontmatter.

    Supports ``key: value`` scalars, simple ``- item`` string lists, and
    lists of one-line ``key: value`` maps (used by ``sources``). Deliberately
    tiny — not a real YAML parser.
    """
    data: dict[str, Any] = {}
    lines = block.split("\n")
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        if not raw.strip() or raw.lstrip().startswith("#"):
            i += 1
            continue
        # top-level "key:" or "key: value"
        m = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", raw)
        if not m:
            i += 1
            continue
        key, val = m.group(1), m.group(2).strip()
        if val:  # inline scalar
            data[key] = _coerce_scalar(val)
            i += 1
            continue
        # block value: gather indented "- ..." lines
        items: list[Any] = []
        i += 1
        while i < n and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
            item_line = lines[i]
            i += 1
            stripped = item_line.strip()
            if not stripped:
                continue
            if stripped.startswith("- "):
                items.append(_start_list_item(stripped[2:], lines, i, n))
                # _start_list_item may consume continuation lines; recompute i
                i = _list_item_end
        data[key] = items
    return data


# _start_list_item communicates how many continuation lines it consumed via a
# module-level cursor to keep the caller loop simple.
_list_item_end = 0


def _start_list_item(first: str, lines: list[str], idx: int, n: int) -> Any:
    """Parse one ``- ...`` list item. Either a scalar string, or a map whose
    first ``key: value`` is inline after the dash and whose remaining
    ``key: value`` pairs are more-indented lines that follow.
    """
    global _list_item_end
    m = re.match(r"^([A-Za-z0-9_]+):\s*(.*)$", first)
    if not m:  # plain string item
        _list_item_end = idx
        return _coerce_scalar(first)
    obj: dict[str, Any] = {m.group(1): _coerce_scalar(m.group(2).strip())}
    j = idx
    # Continuation lines for this map are indented deeper than the "- ".
    while j < n:
        cont = lines[j]
        if not cont.strip():
            j += 1
            continue
        # A new "- " item or a dedent ends this map.
        if cont.lstrip().startswith("- ") or not cont.startswith(("    ", "\t\t", "\t ", "  ")):
            break
        cm = re.match(r"^\s+([A-Za-z0-9_]+):\s*(.*)$", cont)
        if not cm:
            break
        obj[cm.group(1)] = _coerce_scalar(cm.group(2).strip())
        j += 1
    _list_item_end = j
    return obj


def _coerce_scalar(val: str) -> Any:
    """Strip quotes and coerce obvious bools/ints; otherwise return the str."""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low in ("true", "false"):
        return low == "true"
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    return val


# ---------------------------------------------------------------------------
# Markdown -> HTML (small, dependency-free)
# ---------------------------------------------------------------------------
def markdown_to_html(md: str) -> str:
    """Convert the supported Markdown subset to HTML.

    Block grammar handled line-by-line: ATX headings (``##``/``###``), GitHub
    tables, ``>`` blockquotes, ``-``/``*``/``1.`` lists (one level), fenced
    ``` code blocks, and paragraphs. Inline formatting runs on every non-code
    text run via :func:`_inline`.
    """
    lines = md.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:  # blank line -> paragraph break
            i += 1
            continue

        # interactive widget marker: a line like ``[[widget:aero-calculator]]``.
        # Emit a placeholder the renderer swaps for the real widget markup, so
        # article content stays in Markdown while widget code stays in code.
        wm = re.match(r"^\[\[widget:([a-z0-9-]+)\]\]$", stripped)
        if wm:
            out.append(f'<div data-widget="{wm.group(1)}"></div>')
            i += 1
            continue

        # figure: ``![caption](/media/...)`` alone on a line. Only our own
        # /media/ paths -- an article never hotlinks or embeds someone
        # else's image. The caption is the alt text and the figcaption both.
        fg = _FIGURE.match(stripped)
        if fg:
            cap = fg.group(1).strip()
            out.append(
                '<figure><img src="' + html.escape(fg.group(2)) + '" alt="'
                + html.escape(_strip_inline(cap)) + '" loading="lazy" decoding="async">'
                + ("<figcaption>" + _inline(cap) + "</figcaption>" if cap else "")
                + "</figure>"
            )
            i += 1
            continue

        # fenced code block ``` ... ```
        if stripped.startswith("```"):
            i += 1
            code: list[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1  # skip closing fence
            out.append(
                "<pre><code>" + html.escape("\n".join(code)) + "</code></pre>"
            )
            continue

        # ATX heading
        h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h:
            level = len(h.group(1))
            text = h.group(2).strip()
            anchor = _heading_id(text) if level in (2, 3) else ""
            attr = f' id="{anchor}"' if anchor else ""
            out.append(f"<h{level}{attr}>{_inline(text)}</h{level}>")
            i += 1
            continue

        # table: a header row followed by a |---|---| separator
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
            block, i = _consume_table(lines, i, n)
            out.append(block)
            continue

        # blockquote. A bare ``>`` line splits it into paragraphs; a first line
        # ``[!s1]``..``[!s4]`` ties it to a chart series (the quote of the model
        # that series draws), coloured like the chart.
        if stripped.startswith(">"):
            quote: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            cls = ""
            if quote and (sm := _QUOTE_SERIES.match(quote[0])):
                cls = f' class="series s{sm.group(1)}"'
                quote = quote[1:]
            paras: list[list[str]] = [[]]
            for q in quote:
                if q:
                    paras[-1].append(q)
                elif paras[-1]:
                    paras.append([])
            paras = [p for p in paras if p]
            if len(paras) > 1:
                inner = "".join("<p>" + _inline(" ".join(p)) + "</p>" for p in paras)
            else:
                inner = _inline(" ".join(paras[0])) if paras else ""
            out.append(f"<blockquote{cls}>" + inner + "</blockquote>")
            continue

        # unordered list
        if re.match(r"^[-*]\s+", stripped):
            items, i = _consume_list(lines, i, n, ordered=False)
            out.append("<ul>" + items + "</ul>")
            continue

        # ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items, i = _consume_list(lines, i, n, ordered=True)
            out.append("<ol>" + items + "</ol>")
            continue

        # paragraph: gather consecutive non-blank, non-block lines
        para: list[str] = []
        while i < n and lines[i].strip() and not _is_block_start(lines, i, n):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + _inline(" ".join(para)) + "</p>")

    return "\n".join(_galleries(out))


GALLERY_MIN = 6


def _galleries(blocks: list[str]) -> list[str]:
    """A run of GALLERY_MIN or more figures in a row becomes one grid.

    The Kona study's 24 photographs, one under another, were most of the
    page's length. In a grid each still opens full size with its whole
    caption on a tap (the zoom script reads the figcaption); a pair or a
    trio of figures in the text stays full width.
    """
    out: list[str] = []
    run: list[str] = []
    for b in [*blocks, ""]:
        if b.startswith("<figure>"):
            run.append(b)
            continue
        if len(run) >= GALLERY_MIN:
            out.append('<div class="gallery">' + "".join(run) + "</div>")
        else:
            out.extend(run)
        run = []
        if b:
            out.append(b)
    return out


# the caption may carry links ([text](#anchor)), nothing else in brackets
_FIGURE = re.compile(r"^!\[((?:[^\[\]]|\[[^\[\]]*\]\([^)\s]+\))*)\]\((/media/[A-Za-z0-9_./-]+\.(?:webp|png|jpe?g))\)$")


def _strip_inline(text: str) -> str:
    """Caption text without Markdown markers, for an alt attribute."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # a link keeps its words
    return re.sub(r"[*`]", "", text)


def _is_block_start(lines: list[str], i: int, n: int) -> bool:
    """True if line ``i`` begins a non-paragraph block (so a paragraph stops)."""
    s = lines[i].strip()
    if s.startswith(("#", ">", "```")) or _FIGURE.match(s):
        return True
    if re.match(r"^[-*]\s+", s) or re.match(r"^\d+\.\s+", s):
        return True
    if "|" in lines[i] and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", lines[i + 1]):
        return True
    return False


def _consume_list(lines: list[str], i: int, n: int, ordered: bool) -> tuple[str, int]:
    pat = r"^\d+\.\s+(.*)$" if ordered else r"^[-*]\s+(.*)$"
    items: list[str] = []
    while i < n:
        m = re.match(pat, lines[i].strip())
        if not m:
            break
        items.append("<li>" + _inline(m.group(1).strip()) + "</li>")
        i += 1
    return "".join(items), i


def _heading_id(text: str) -> str:
    """An anchor for an h2/h3, so a caption or a shared link can point at a
    section ("#why-2-cm-low-counts-as-fine")."""
    plain = _strip_inline(text).lower().replace("−", "-")
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


_QUOTE_SERIES = re.compile(r"^\[!s([1-4])\]$")
_ALL_BOLD = re.compile(r"^\*\*[^*]+\*\*$")
_ALL_ITALIC = re.compile(r"^\*[^*]+\*$")


def _row_class(row_cells: list[str]) -> str:
    """A row whose every filled cell is bold is the one to read first (hl); every
    cell in italics is a reference row, set apart and quieter (ref). A bold first
    cell alone is just a row label and changes nothing."""
    filled = [c for c in row_cells if c]
    if filled and all(_ALL_BOLD.match(c) for c in filled):
        return ' class="hl"'
    if filled and all(_ALL_ITALIC.match(c) for c in filled):
        return ' class="ref"'
    return ""


def _td(cell: str) -> str:
    """``{t1}`` .. ``{t5}`` opening a cell shades it, fastest to slowest."""
    m = re.match(r"\{t([1-5])\}", cell)
    return f'<td class="t{m.group(1)}">{_inline(cell[m.end():])}</td>' if m else f"<td>{_inline(cell)}</td>"


def _consume_table(lines: list[str], i: int, n: int) -> tuple[str, int]:
    def cells(row: str) -> list[str]:
        row = row.strip()
        if row.startswith("|"):
            row = row[1:]
        if row.endswith("|"):
            row = row[:-1]
        return [c.strip() for c in row.split("|")]

    header = cells(lines[i])
    i += 2  # skip header + separator
    body_rows: list[str] = []
    while i < n and "|" in lines[i] and lines[i].strip():
        row_cells = cells(lines[i])
        tds = "".join(_td(c) for c in row_cells)
        body_rows.append(f"<tr{_row_class(row_cells)}>{tds}</tr>")
        i += 1
    wide = ' class="wide"' if len(header) > 8 else ""
    ths = "".join(f"<th>{_inline(c)}</th>" for c in header)
    return (
        f"<table{wide}><thead><tr>{ths}</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table>",
        i,
    )


def _inline(text: str) -> str:
    """Escape HTML, then apply inline Markdown: code, bold, italic, links."""
    # Protect inline `code` spans first so their content isn't escaped twice
    # or mangled by the bold/italic passes.
    code_spans: list[str] = []

    def _stash_code(m: re.Match) -> str:
        code_spans.append(html.escape(m.group(1)))
        return f"\x00{len(code_spans) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)
    text = html.escape(text)

    # links [text](url) — url is attribute-escaped by html.escape already
    text = re.sub(
        r"\[([^\]]+)\]\(([^)\s]+)\)",
        lambda m: f'<a href="{m.group(2)}">{m.group(1)}</a>',
        text,
    )
    # bold then italic (bold first so ** isn't eaten by the * rule)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", text)

    # restore code spans
    text = re.sub(r"\x00(\d+)\x00", lambda m: f"<code>{code_spans[int(m.group(1))]}</code>", text)
    return text


# ---------------------------------------------------------------------------
# Loading / cache
# ---------------------------------------------------------------------------
def _estimate_read_time(md_body: str) -> int:
    words = len(re.findall(r"\w+", md_body))
    return max(1, round(words / _WORDS_PER_MINUTE))


def _own_media(value: Any) -> str | None:
    """A cover is our own /media/ file or nothing -- same rule as a figure:
    the Academy never hotlinks someone else's picture."""
    v = str(value or "").strip()
    return v if re.fullmatch(r"/media/[A-Za-z0-9._/-]+\.(?:webp|jpg|jpeg|png)", v) and ".." not in v else None


def _app_href(value: Any) -> str:
    """A call to action goes into the app and nowhere else (CTAs lead to /app,
    never /app#signup): anything that is not a plain /app path falls back."""
    v = str(value or "").strip()
    ok = re.fullmatch(r"/app(?:\?[A-Za-z0-9_=&-]*)?", v) and "#signup" not in v
    return v if ok else "/app"


def _num(value: Any) -> float | None:
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def _ranges(value: Any) -> tuple[tuple[str, str, float, float, float, float, float, str], ...]:
    """The rows of a pinned study's card: one measure each, with the field's
    median, its middle half and its full range, drawn as a bar. A row whose
    numbers are missing or out of order (min <= q1 <= median <= q3 <= max) is
    dropped rather than drawn wrong."""
    out = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        nums = [_num(item.get(k)) for k in ("median", "q1", "q3", "min", "max")]
        if not label or any(n is None for n in nums):
            continue
        med, q1, q3, lo, hi = nums
        if not (lo <= q1 <= med <= q3 <= hi) or lo == hi:
            continue
        out.append((label, str(item.get("sub", "")).strip(), med, q1, q3, lo, hi, str(item.get("unit", "")).strip()))
    return tuple(out[:6])


def _parse_file(path: Path) -> Article | None:
    """Parse one ``.md`` file into an :class:`Article`; None if unusable.

    Drafts are skipped so unfinished articles never reach the public site:
    a ``*.DRAFT.md`` filename, or frontmatter ``draft: true`` /
    ``published: false``, is treated as not-yet-published.
    """
    if path.name.lower().endswith(".draft.md"):
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None

    fm, body = _split_frontmatter(text)
    if fm.get("draft") is True or fm.get("published") is False:
        return None
    slug = str(fm.get("slug") or path.stem).strip()
    title = str(fm.get("title") or "").strip()
    if not slug or not title:
        return None  # required fields missing -> skip

    category = str(fm.get("category") or "running-form").strip()
    cat_meta = _CATEGORIES.get(category, {"label": category.replace("-", " ").title(), "sport": "run"})
    sport = str(fm.get("sport") or cat_meta["sport"]).strip()
    if sport not in ("run", "bike"):
        sport = "run"

    read_time = fm.get("read_time")
    if not isinstance(read_time, int) or read_time <= 0:
        read_time = _estimate_read_time(body)

    meta = ArticleMeta(
        slug=slug,
        title=title,
        description=str(fm.get("description") or "").strip(),
        category=category,
        category_label=cat_meta["label"],
        sport=sport,
        read_time=read_time,
        published=str(fm["published"]).strip() if fm.get("published") else None,
        featured=bool(fm.get("featured", False)),
        updated=str(fm["updated"]).strip() if fm.get("updated") else None,
        kind="research" if str(fm.get("kind") or "").strip() == "research" else "guide",
        cover=_own_media(fm.get("cover")),
        cover_alt=str(fm.get("cover_alt") or "").strip(),
        cover_credit=str(fm.get("cover_credit") or "").strip(),
        cover_badge=str(fm.get("cover_badge") or "").strip(),
        cover_credit_in_picture=fm.get("cover_credit_in_picture") is True,
        cover_fit="contain" if str(fm.get("cover_fit") or "").strip() == "contain" else "cover",
        takeaway=str(fm.get("takeaway") or "").strip(),
        sample=str(fm.get("sample") or "").strip(),
        headline=str(fm.get("headline") or "").strip(),
        pinned=fm.get("pinned") is True,
        ranges=_ranges(fm.get("ranges")),
        ranges_title=str(fm.get("ranges_title") or "").strip(),
        ranges_key=str(fm.get("ranges_key") or "").strip(),
        callout=str(fm.get("callout") or "").strip(),
        callout_note=str(fm.get("callout_note") or "").strip(),
        byline=fm.get("byline") is not False,
        byline_team=str(fm.get("byline") or "").strip().lower() == "team",
        cta=str(fm.get("cta") or "").strip(),
        cta_button=str(fm.get("cta_button") or "").strip(),
        cta_href=_app_href(fm.get("cta_href")),
        cta_bar=str(fm.get("cta_bar") or "").strip(),
    )
    sources = fm.get("sources") if isinstance(fm.get("sources"), list) else []
    faq = fm.get("faq") if isinstance(fm.get("faq"), list) else []
    return Article(meta=meta, body_html=markdown_to_html(body), sources=sources, faq=faq)


def _load() -> dict[str, Article]:
    articles: dict[str, Article] = {}
    if not CONTENT_DIR.exists():
        return articles
    for path in sorted(CONTENT_DIR.glob("*.md")):
        article = _parse_file(path)
        if article is not None:
            articles[article.meta.slug] = article
    return articles


def _ensure_loaded() -> dict[str, Article]:
    global _cache
    if _cache is None:
        _cache = _load()
    return _cache


def get_all_articles() -> list[ArticleMeta]:
    """All article metadata, featured first then newest ``published`` first."""
    metas = [a.meta for a in _ensure_loaded().values()]
    metas.sort(key=lambda m: (not m.featured, m.published or "", m.title), reverse=False)
    # published desc within the non-featured group: re-sort by a composite key
    metas.sort(key=lambda m: (0 if m.featured else 1, _neg_date(m.published), m.title))
    return metas


def _neg_date(d: str | None) -> str:
    """Sort key that puts newer ISO dates first (undated go last)."""
    if not d:
        return "0000-00-00"
    # invert each char so lexical ascending == date descending
    return "".join(chr(255 - ord(c)) for c in d)


def get_article(slug: str) -> Article | None:
    return _ensure_loaded().get(slug)


def get_categories() -> dict[str, dict[str, Any]]:
    """Category keys -> {label, sport, count} for the hub filter chips."""
    counts: dict[str, int] = {}
    for meta in (a.meta for a in _ensure_loaded().values()):
        counts[meta.category] = counts.get(meta.category, 0) + 1
    result: dict[str, dict[str, Any]] = {}
    for key, info in _CATEGORIES.items():
        if counts.get(key):
            result[key] = {**info, "count": counts[key]}
    return result


def invalidate_cache() -> None:
    """Drop the in-memory cache (tests / hot-reload)."""
    global _cache
    _cache = None
