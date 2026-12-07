"""Every support reply goes out on the Flapp letterhead (Artur, 2026-12-07).

scripts/support_reply.py renders the letter with services/email_layout.py, and
its Gmail form carries every letterhead image as an inline cid: Gmail drops an
external <img> from a draft.
"""

from __future__ import annotations

import re

from app.services import email_layout
from scripts import support_reply

LETTER = "Hi Sam,\n\nYour clip is in.\n\n1. Trim it to 8 seconds.\n2. Or use Wi-Fi."


def test_the_reply_is_on_the_letterhead():
    plain, html = support_reply.render(LETTER)
    assert email_layout.STRIPE_IMG in html and email_layout.RULE_V_IMG in html
    assert "Best regards," in html and "Best regards," in plain
    assert "Flapp support" in html


def test_the_gmail_form_has_no_external_image():
    _plain, html = support_reply.render(LETTER)
    cid_html, files = support_reply.for_gmail(html)
    srcs = re.findall(r'<img[^>]+src="([^"]+)"', cid_html)
    assert srcs and all(s.startswith("cid:att") for s in srcs)
    assert len(files) == len(set(srcs)) == 3
    assert all(f.is_file() for f in files)
