"""Academy routes: server-rendered hub + article pages, sitemap, robots.

The whole section is HTML rendered on the server (not a JSON API consumed by
JS) so the article text ships in the initial response and is indexable — the
reason the section exists is organic search.

Routes
    GET /academy            -> hub (article grid)
    GET /academy/{slug}     -> a single article page
    GET /sitemap.xml        -> XML sitemap (home + academy + every article)
    GET /robots.txt         -> allow-all + sitemap pointer

Canonical/OG URLs use ``ACADEMY_BASE_URL`` when set (e.g.
``https://flapp.up.railway.app``); otherwise they are derived from the request
(honouring the ``X-Forwarded-*`` headers Railway sets).
"""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse

from app.services.academy import get_all_articles, get_article
from app.services.academy.renderer import (
    render_article,
    render_hub,
    render_robots,
    render_sitemap,
)

router = APIRouter(tags=["Academy"])

# Cache-Control for these static-ish HTML pages, shared by Academy, changelog
# and the sample reports.
#
# The browser TTL was an hour, and that is too long for a page that carries its
# CSS inline: a layout fix deployed to /examples was invisible for an hour to
# anyone who had already opened the page, which reads as "nothing was fixed".
# There is no build hash to bust, because the markup and the stylesheet are the
# same document. Five minutes in the browser, a day at the edge (where a deploy
# does not have to wait for a TTL because the origin is asked again), and
# stale-while-revalidate so the shortened TTL costs a background request rather
# than a slow page.
PAGE_CACHE = "public, max-age=300, s-maxage=86400, stale-while-revalidate=604800"
_CACHE = PAGE_CACHE


def _base_url(request: Request) -> str:
    """Absolute origin (scheme://host) for canonical/OG/sitemap links."""
    env = os.environ.get("ACADEMY_BASE_URL")
    if env:
        return env.rstrip("/")
    # Behind Railway's proxy, request.url.scheme can read as http; trust XFP.
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    host = request.headers.get("x-forwarded-host") or request.headers.get(
        "host", request.url.netloc
    )
    return f"{proto}://{host}".rstrip("/")


@router.get("/academy", response_class=HTMLResponse, include_in_schema=False)
def academy_hub(request: Request) -> HTMLResponse:
    html_doc = render_hub(get_all_articles(), _base_url(request))
    return HTMLResponse(html_doc, headers={"Cache-Control": _CACHE})


# Removed articles whose URL is indexed or linked: sent on instead of a 404.
# (target path, status): 301 once the replacing article is live, 302 while
# the stand-in is temporary.
# short-cranks (2026-07-14, a review with overstated numbers) was removed on
# 2026-12-12. Its replacement, the measured crank test (crank-length-test),
# is not live yet: the hub until then, then 301 to it.
REDIRECTS = {"short-cranks": ("/academy", 302)}


@router.get("/academy/{slug}", response_class=HTMLResponse, include_in_schema=False)
def academy_article(slug: str, request: Request) -> HTMLResponse:
    if slug in REDIRECTS:
        target, status = REDIRECTS[slug]
        return RedirectResponse(target, status_code=status)
    article = get_article(slug)
    if article is None:
        raise HTTPException(404, "article not found")
    html_doc = render_article(article, _base_url(request))
    return HTMLResponse(html_doc, headers={"Cache-Control": _CACHE})


@router.get("/sitemap.xml", include_in_schema=False)
def sitemap(request: Request) -> PlainTextResponse:
    xml = render_sitemap(get_all_articles(), _base_url(request))
    return PlainTextResponse(
        xml, media_type="application/xml", headers={"Cache-Control": _CACHE}
    )


@router.get("/robots.txt", include_in_schema=False)
def robots(request: Request) -> PlainTextResponse:
    return PlainTextResponse(
        render_robots(_base_url(request)),
        media_type="text/plain",
        headers={"Cache-Control": _CACHE},
    )
