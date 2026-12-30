"""Render a drafted Academy article to a standalone HTML file you can open.

    python scripts/preview_draft.py ../docs/drafts/road-aero-test.md

Writes ``<draft>.preview.html`` next to the draft and prints the path.

Why this exists: a file in ``backend/content/academy/`` is a LIVE article the
moment it is there (the hub lists it, the sitemap carries it, and the cover and
date tests start demanding fields). A draft therefore lives in ``docs/drafts/``,
where nothing renders it. This runs the real Academy renderer over it anyway, so
what you look at is the page the site would serve, not an approximation.

The draft may start with an HTML comment holding its status and checklist; that
block is stripped before parsing. Root-relative asset links (``/media/...``,
``/tokens.css``) are rewritten to absolute file URLs so the page works from disk
without a server.
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.academy.parser import _parse_file  # noqa: E402
from app.services.academy.renderer import render_article  # noqa: E402

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"


def preview(draft: Path) -> Path:
    text = draft.read_text(encoding="utf-8")
    text = re.sub(r"^\s*<!--.*?-->\s*", "", text, count=1, flags=re.S)

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / draft.name
        staged.write_text(text, encoding="utf-8")
        article = _parse_file(staged)
    if article is None:
        raise SystemExit(f"{draft} did not parse as an article")

    html = render_article(article, "https://getflapp.com")
    base = STATIC.as_uri()
    html = html.replace('href="/tokens.css"', f'href="{base}/tokens.css"')
    html = html.replace('src="/media/', f'src="{base}/media/')
    html = html.replace('srcset="/media/', f'srcset="{base}/media/')

    out = draft.with_suffix(".preview.html")
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for arg in sys.argv[1:]:
        print(preview(Path(arg).resolve()))


if __name__ == "__main__":
    main()
