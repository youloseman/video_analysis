"""Product news to registered athletes: who gets it, and the one email each.

Rare and deliberate -- an issue goes out by hand (scripts/newsletter.py),
never on a schedule. Three rules hold it together:

* **Every copy carries its own one-click unsubscribe** for this list only
  (``/unsubscribe?list=news``); leaving the news never silences the mail
  about the athlete's own analyses and purchases.
* **It identifies the sender with a postal address.** Canada's anti-spam
  law (CASL) requires it in every commercial message; an issue whose
  template still has the placeholder is refused, not sent.
* **Test and staff accounts are not athletes.** The addresses the deploy
  probes and funnel checks sign up with, and admin accounts, are left out.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.models.user import TIER_ADMIN

CONTENT_DIR = Path(__file__).resolve().parents[2] / "content" / "newsletters"
ADDRESS_PLACEHOLDER = "[MAILING ADDRESS]"
UNSUB_PLACEHOLDER = "{{UNSUBSCRIBE_URL}}"

# Accounts the service itself created: deploy probes, funnel checks, selftests,
# the App Store review login, and anything on a reserved test domain.
_TEST_EMAIL = re.compile(
    r"(@example\.(com|org|net)$|\.test$|^deploytest|^funnel\d|^t\d{6,}@|^audit-probe|"
    r"^flapp-selftest|^appreview@getflapp\.com$)",
    re.I,
)


# ---- the day's mail budget --------------------------------------------------
# Resend sends 100 letters in any 24 hours, every kind together: an issue, the
# lifecycle letters and the mail people wait for (receipts, "your report is
# ready", password resets, gift codes). A big issue therefore goes out in daily
# batches that fit the room left, and the lifecycle cap counts the issue's
# sends too, so neither pushes a receipt over the edge (Artur, 2026-12-18).
DAILY_MAIL = 100
RESERVE = 15          # kept free for the mail people wait for
DAY_S = 24 * 3600


def sent_in_last_day(now_s: float | None = None, folder: Path | None = None) -> int:
    """Issue copies sent in the last 24 hours, every issue's send log together."""
    now_s = time.time() if now_s is None else now_s
    folder = Path(settings.uploads_dir) if folder is None else folder
    n = 0
    for log in folder.glob("newsletter-*.json"):
        try:
            stamps = json.loads(log.read_text()).values()
        except (OSError, ValueError, AttributeError):
            continue
        n += sum(1 for t in stamps if isinstance(t, (int, float)) and t > now_s - DAY_S)
    return n


def day_room(lifecycle_sent: int, issue_sent: int) -> int:
    """How many issue copies may still go out today."""
    return max(0, DAILY_MAIL - RESERVE - lifecycle_sent - issue_sent)


def is_test_address(email: str | None) -> bool:
    return not email or bool(_TEST_EMAIL.search(email.strip()))


def gets_offers(user: Any) -> bool:
    """Whether news, tips and offers go to this account (Artur, 2026-12-03).

    Every account gets them unless it said no. Saying no is any of: the
    one-click unsubscribe or the Account switch (``news_opt_out``), or having
    been shown the "send me news and offers" box at sign-up and leaving it
    empty. That box existed from 2026-10-24 (the accounts that carry
    ``privacy_accepted_at``) until the sign-up form replaced it with a line
    saying the mail comes; an account from before the box was never asked,
    and one made after it was told.
    """
    if getattr(user, "news_opt_out", False):
        return False
    return bool(getattr(user, "marketing_opt_in", False)) or getattr(user, "privacy_accepted_at", None) is None


def is_recipient(user: Any) -> bool:
    """``gets_offers``, minus the accounts that are not athletes."""
    return (
        gets_offers(user)
        and getattr(user, "tier", None) != TIER_ADMIN
        and not is_test_address(getattr(user, "email", None))
    )


# The legal lines under every issue written as Markdown: why they get it, who
# sends it with the postal address CASL asks for, and the way off the list.
FOOTER = (
    "You're getting this because you have a Flapp account. "
    "Flapp is operated by Clariva, " + ADDRESS_PLACEHOLDER + ".\n"
    "Don't want product news? [Unsubscribe in one click](" + UNSUB_PLACEHOLDER + "). "
    "Mail about your own analyses keeps coming."
)


def _frontmatter(raw: str) -> tuple[dict[str, str], str]:
    raw = raw.replace("\r\n", "\n")
    if not raw.startswith("---\n"):
        return {}, raw
    head, _, body = raw[4:].partition("\n---\n")
    meta = {}
    for line in head.splitlines():
        key, sep, val = line.partition(":")
        if sep:
            meta[key.strip().lower()] = val.strip()
    return meta, body


def load_issue(slug: str) -> dict[str, str]:
    """``content/newsletters/<slug>.md`` -- one file, rendered into both parts
    by ``email_layout`` -- or, for the issues written before it, ``<slug>.html``
    with ``.txt`` and ``.subject`` beside it.

    The Markdown issue's frontmatter: ``subject`` (required), ``kicker`` (the
    small line under the mark) and ``preheader`` (the inbox preview line)."""
    base = CONTENT_DIR / slug
    md = base.with_suffix(".md")
    if md.is_file():
        from app.services import email_layout

        meta, body = _frontmatter(md.read_text(encoding="utf-8"))
        subject = meta.get("subject") or ""
        if not subject:
            raise ValueError(f"{md.name} has no subject: in its frontmatter")
        text, html = email_layout.render(
            body, kicker=meta.get("kicker") or "Product news",
            preheader=meta.get("preheader"), footer=FOOTER,
        )
        return {"slug": slug, "subject": subject, "html": html, "text": text}
    html = (base.with_suffix(".html")).read_text(encoding="utf-8")
    text = (base.with_suffix(".txt")).read_text(encoding="utf-8")
    subject = (base.with_suffix(".subject")).read_text(encoding="utf-8").strip()
    return {"slug": slug, "subject": subject, "html": html, "text": text}


def render(issue: dict[str, str], unsubscribe_url: str, address: str) -> tuple[str, str, str]:
    """(subject, text, html) for one recipient. Raises ``ValueError`` when the
    issue cannot legally go out (no postal address, or no unsubscribe slot)."""
    address = (address or "").strip()
    if not address or ADDRESS_PLACEHOLDER in address:
        raise ValueError("No postal address for the sender: set NEWSLETTER_ADDRESS.")
    for part in ("html", "text"):
        if UNSUB_PLACEHOLDER not in issue[part]:
            raise ValueError(f"The issue's {part} has no {UNSUB_PLACEHOLDER} slot.")
    def fill(s: str, url: str, addr: str) -> str:
        return s.replace(UNSUB_PLACEHOLDER, url).replace(ADDRESS_PLACEHOLDER, addr)
    import html as _html

    return (
        issue["subject"],
        fill(issue["text"], unsubscribe_url, address),
        fill(issue["html"], _html.escape(unsubscribe_url), _html.escape(address)),
    )


__all__ = ["ADDRESS_PLACEHOLDER", "CONTENT_DIR", "FOOTER", "UNSUB_PLACEHOLDER",
           "gets_offers", "is_recipient", "is_test_address", "load_issue", "render"]
