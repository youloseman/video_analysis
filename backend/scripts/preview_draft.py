"""Render a drafted Academy article and look at it, on a laptop or a phone.

Run from ``backend/``::

    python scripts/preview_draft.py ../docs/drafts/road-aero-test.md
    python scripts/preview_draft.py --serve ../docs/drafts/road-aero-test*.md

Without ``--serve`` it writes ``<draft>.preview.html`` next to the draft and
prints the path: open it in a desktop browser.

With ``--serve`` it stages the same pages inside ``app/static`` and serves that
folder on every network interface, so a phone on the same Wi-Fi can open them.
The address is printed, with a QR code for it when the ``qrcode`` package is
around. Ctrl+C stops the server and deletes the staged copies.

Why this exists: a file in ``backend/content/academy/`` is a LIVE article the
moment it is there (the hub lists it, the sitemap carries it, and the cover and
date tests start demanding fields). A draft therefore lives in ``docs/drafts/``,
where nothing renders it. This runs the real Academy renderer over it anyway, so
what you look at is the page the site would serve, not an approximation.

Two details of a draft, not of the site:

* the file may start with an HTML comment holding its status and checklist, and
  that block is stripped before parsing;
* a draft whose slug ends in ``-ru`` is marked ``<html lang="ru">``, because the
  renderer writes the site's own ``en``.

Only the preview pages themselves are served. The links in the page chrome
(``/app``, ``/academy``, the footer) point at the real site's paths and have
nothing to answer them here.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import html as html_mod
import http.server
import re
import shutil
import socket
import socketserver
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.academy.parser import _parse_file  # noqa: E402
from app.services.academy.renderer import render_article  # noqa: E402

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"
STAGE = STATIC / "__preview"  # git-ignored; removed when the server stops
PORT = 8777


def render(draft: Path) -> tuple[str, str, str]:
    """Return ``(slug, title, html)`` for one draft file."""
    text = draft.read_text(encoding="utf-8")
    text = re.sub(r"^\s*<!--.*?-->\s*", "", text, count=1, flags=re.S)

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / draft.name
        staged.write_text(text, encoding="utf-8")
        article = _parse_file(staged)
    if article is None:
        raise SystemExit(f"{draft} did not parse as an article")

    page = render_article(article, "https://getflapp.com")
    if article.meta.slug.endswith("-ru"):
        page = page.replace('<html lang="en">', '<html lang="ru">', 1)
    return article.meta.slug, article.meta.title, page


def preview(draft: Path) -> Path:
    """Write ``<draft>.preview.html``, with assets as absolute file URLs."""
    _, _, page = render(draft)
    base = STATIC.as_uri()
    page = page.replace('href="/tokens.css"', f'href="{base}/tokens.css"')
    page = page.replace('src="/media/', f'src="{base}/media/')
    page = page.replace('srcset="/media/', f'srcset="{base}/media/')

    out = draft.with_suffix(".preview.html")
    out.write_text(page, encoding="utf-8")
    return out


def _index(pages: list[tuple[str, str]]) -> str:
    """A plain list of the staged drafts, in the brand's own tokens."""
    items = "\n".join(
        f'<li><a href="{slug}.html">{html_mod.escape(title)}</a></li>' for slug, title in pages
    )
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        '<title>Flapp drafts</title><link rel="stylesheet" href="/tokens.css">\n'
        "<style>body{font-family:var(--font-sans,system-ui);background:var(--c-bg);"
        "color:var(--c-ink);margin:0;padding:32px 20px;max-width:40rem}"
        "h1{font-size:1.25rem;margin:0 0 4px}p{color:var(--c-ink-faint);margin:0 0 24px}"
        "ul{list-style:none;padding:0;margin:0}li{margin:0 0 12px}"
        "a{display:block;padding:14px 16px;border:1px solid var(--c-line);border-radius:12px;"
        "color:var(--c-ink);text-decoration:none;font-size:1.05rem}</style></head><body>\n"
        "<h1>Drafts</h1>\n<p>Not published. Links inside the page chrome do not work here</p>\n"
        f"<ul>\n{items}\n</ul>\n</body></html>\n"
    )


def _lan_ip() -> str:
    """This machine's address on the local network, as a phone would dial it."""
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as s:
        try:
            s.connect(("8.8.8.8", 80))  # no packet is sent; this only picks the route
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def _qr(url: str, port: int) -> None:
    """Offer the address as a QR code, so the phone does not have to type it.

    Printed in the terminal when the console can take the block characters
    (a Windows one on a Cyrillic code page cannot), otherwise saved as a
    picture and served, to be opened on this machine and pointed a camera at."""
    try:
        import qrcode  # optional, not in requirements.txt
    except ImportError:
        return
    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    try:
        "█".encode(sys.stdout.encoding or "ascii")
    except (UnicodeEncodeError, LookupError):
        qr.make_image().save(STAGE / "qr.png")
        print(f"  QR for it: http://localhost:{port}/__preview/qr.png\n")
        return
    qr.print_ascii(invert=True)


def serve(drafts: list[Path], port: int) -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    pages: list[tuple[str, str]] = []
    try:
        for draft in drafts:
            slug, title, page = render(draft)
            (STAGE / f"{slug}.html").write_text(page, encoding="utf-8")
            pages.append((slug, title))
        (STAGE / "index.html").write_text(_index(pages), encoding="utf-8")

        url = f"http://{_lan_ip()}:{port}/__preview/"
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(STATIC))
        socketserver.TCPServer.allow_reuse_address = True
        with socketserver.TCPServer(("0.0.0.0", port), handler) as httpd:
            print(f"\n  {url}\n  {len(pages)} draft(s). Ctrl+C to stop\n")
            _qr(url, port)
            httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        shutil.rmtree(STAGE, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Academy drafts for reading.")
    ap.add_argument("drafts", nargs="+", type=Path)
    ap.add_argument("--serve", action="store_true", help="serve on the LAN, for a phone")
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()

    drafts = [p.resolve() for p in args.drafts]
    if args.serve:
        serve(drafts, args.port)
        return
    for draft in drafts:
        print(preview(draft))


if __name__ == "__main__":
    main()
