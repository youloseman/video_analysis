#!/usr/bin/env python
"""Reply to an athlete from support@getflapp.com, on the Flapp letterhead.

Support mail arrives in Artur's personal Gmail (support@ is receive-only,
routed by Cloudflare). Answering from Gmail would send from his personal
address, so replies go out through Resend instead -- the app's own sending
domain -- as "Artur at Flapp <support@getflapp.com>", with a bcc to support@
so the copy lands in the same inbox the question came from.

Every letter goes out on the letterhead (Artur, 2026-12-07): the text is
email_layout markup (paragraphs, "1. ..." lists, **bold**, [links](...)),
rendered by services/email_layout.py with the house signature, so it must
start with "Hi <Name>," and stop before "Best regards".

    # for a Gmail draft: <letter>.gmail.html with the letterhead images as
    # cid:att0.. and the image files to attach inline, in that order
    python scripts/support_reply.py letter.txt --to x --subject y --gmail

    # look at it first: writes <letter>.preview.html next to the letter
    python scripts/support_reply.py letter.txt --to someone@example.com \
        --subject "Re: their subject" --dry-run

    # send (the key is the app's EMAIL_API_KEY: railway variables --kv)
    RESEND_KEY=... python scripts/support_reply.py letter.txt --to someone@example.com \
        --subject "Re: their subject"

Resend sits behind Cloudflare, which answers Python's default User-Agent with
a 1010 bot challenge that reads like a bad key -- hence the explicit agent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services import email_layout  # noqa: E402

SENDER = "Artur at Flapp <support@getflapp.com>"
SUPPORT = "support@getflapp.com"
STATIC = ROOT / "app" / "static"
# The letterhead's images, in the order the Gmail draft attaches them inline
# (Gmail drops any <img> in a draft that is not an inline attachment).
IMAGES = [
    (email_layout.STRIPE_IMG, STATIC / "media" / "email" / "rule.png"),
    (email_layout.MARK_IMG, STATIC / "icons" / "icon-192.png"),
    (email_layout.RULE_V_IMG, STATIC / "media" / "email" / "rule-v.png"),
]


def render(text: str) -> tuple[str, str]:
    """(plain, html) on the Flapp letterhead: every letter goes out on it
    (Artur, 2026-12-07). The house signature closes it, so the text ends
    before "Best regards"."""
    return email_layout.render(text, kicker="Flapp support")


def for_gmail(body_html: str) -> tuple[str, list[Path]]:
    """The same HTML with each letterhead image as cid:attN, and the files to
    attach inline, in that order."""
    files: list[Path] = []
    for url, path in IMAGES:
        if url in body_html:
            body_html = body_html.replace(url, f"cid:att{len(files)}")
            files.append(path)
    return body_html, files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("letter", type=Path)
    ap.add_argument("--to", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gmail", action="store_true",
                    help="write <letter>.gmail.html (cid images) for a Gmail draft and list the images")
    args = ap.parse_args()

    text = args.letter.read_text(encoding="utf-8").strip()
    if not text.startswith("Hi "):
        sys.exit("The letter must start with 'Hi <Name>,'.")
    if "Best regards" in text:
        sys.exit("Leave out the sign-off: the letterhead's signature closes the letter.")
    plain, body_html = render(text)

    if args.gmail:
        out = args.letter.with_suffix(".gmail.html")
        html_cid, files = for_gmail(body_html)
        out.write_text(html_cid, encoding="utf-8")
        print(f"gmail html: {out}")
        for i, f in enumerate(files):
            print(f"att{i}: {f}")
        return 0

    if args.dry_run:
        preview = args.letter.with_suffix(".preview.html")
        preview.write_text(body_html, encoding="utf-8")
        print(f"preview: {preview}")
        return 0

    key = os.environ.get("RESEND_KEY")
    if not key:
        sys.exit("Set RESEND_KEY to the app's EMAIL_API_KEY (railway variables --kv).")
    payload = {
        "from": SENDER, "to": [args.to], "reply_to": SUPPORT, "bcc": [SUPPORT],
        "subject": args.subject, "html": body_html, "text": plain,
    }
    req = urllib.request.Request(
        "https://api.resend.com/emails", data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": "flapp-support/1.0"},
    )
    with urllib.request.urlopen(req) as r:
        print(r.status, r.read().decode()[:200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
