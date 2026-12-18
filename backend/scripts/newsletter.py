#!/usr/bin/env python3
"""Send one product-news issue to every registered athlete who has not opted out.

    # how it looks: writes the HTML part to a file to open in a browser
    python scripts/newsletter.py 2026-12-example --preview out.html
    # who would get it (nothing is sent)
    python scripts/newsletter.py 2026-10-kona-crank --list
    # one copy to one address, to look at it in a real mail client
    python scripts/newsletter.py 2026-10-kona-crank --to you@example.com
    # everyone; safe to re-run -- the log skips anyone already sent
    python scripts/newsletter.py 2026-10-kona-crank --send
    # one day's batch: at most 80, and never more than today's room
    python scripts/newsletter.py 2026-12-xmas-gift --send --limit 80

Resend sends 100 letters a day, every kind together, so ``--send`` never
sends more than the day's room: 100, minus 15 kept for receipts and "your
report is ready", minus the lifecycle letters and issue copies of the last
24 hours. A big list goes out over several days, one run a day; the log
resumes where the last run stopped. People who got a lifecycle letter in the
last three days go last, so nobody gets two letters in one go.
    # only the addresses in a file, when the issue is for some of them
    python scripts/newsletter.py 2026-10-android-test --list --only testers.txt

``--only`` narrows the list to the addresses in a file (one per line, or
comma-separated; blank lines and ``#`` comments ignored) -- for an issue that
is only of interest to some people, such as "help test the Android app" going
to the athletes who actually use Android. It can only ever REMOVE recipients:
an address in the file that has not given marketing consent is still not
written to, so the flag cannot be used to reach someone the consent rule
excludes.

Runs where the database and the mail key are (the production container).
The sender's postal address (required in every commercial email under CASL)
is settings.mail_address: NEWSLETTER_ADDRESS when set, else the published
city, as in the lifecycle letters. Needs PUBLIC_BASE_URL. The send log lives next
to the uploads, one file per issue, so a crash halfway resumes cleanly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import func, select  # noqa: E402

from app.core.config import settings  # noqa: E402
from app.core.db import SessionLocal  # noqa: E402
from app.models.lifecycle import STATE_SENT, LifecycleMail  # noqa: E402
from app.models.user import User  # noqa: E402
from app.services import newsletter as NL  # noqa: E402
from app.services.notify import send_email  # noqa: E402

PAUSE_S = 0.6  # ~2 a second: well inside Resend's default rate limit


def _unsub_url(user_id: int) -> str:
    from app.main import unsubscribe_token

    base = (settings.public_base_url or "https://getflapp.com").rstrip("/")
    return f"{base}/unsubscribe?u={user_id}&t={unsubscribe_token(user_id, 'news')}&list=news"


def read_only_list(path: str) -> set[str]:
    """The addresses in a ``--only`` file, lower-cased."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    out = set()
    for line in raw.splitlines():
        line = line.split("#", 1)[0]
        for part in line.replace(",", " ").split():
            if "@" in part:
                out.add(part.strip().lower())
    return out


async def _recipients(only: set[str] | None = None) -> list[User]:
    async with SessionLocal() as db:
        users = (await db.execute(select(User).order_by(User.id))).scalars().all()
    # is_recipient first, always: --only narrows the list, it never widens it.
    people = [u for u in users if NL.is_recipient(u)]
    if only is not None:
        people = [u for u in people if (u.email or "").lower() in only]
    return people


async def _lifecycle(now_s: float) -> tuple[int, set[int]]:
    """Lifecycle letters sent in the last day, and who got one in the last three."""
    now_ms = int(now_s * 1000)
    async with SessionLocal() as db:
        day = int(await db.scalar(select(func.count()).select_from(LifecycleMail).where(
            LifecycleMail.state == STATE_SENT,
            LifecycleMail.sent_at_ms > now_ms - NL.DAY_S * 1000,
        )) or 0)
        recent = set((await db.execute(select(LifecycleMail.user_id).where(
            LifecycleMail.state == STATE_SENT,
            LifecycleMail.sent_at_ms > now_ms - 3 * NL.DAY_S * 1000,
        ))).scalars().all())
    return day, recent


def batch(todo: list, recent: set[int], room: int, limit: int | None) -> list:
    """Today's share of the list: those without a fresh lifecycle letter first."""
    n = room if limit is None else min(room, max(0, limit))
    ordered = [u for u in todo if u.id not in recent] + [u for u in todo if u.id in recent]
    return ordered[:n]


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("issue")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preview", metavar="FILE",
                   help="write the HTML part to FILE (and the text beside it); needs no database")
    g.add_argument("--list", action="store_true", help="print who would get it")
    g.add_argument("--to", help="send one copy to this address only")
    g.add_argument("--send", action="store_true", help="send to every recipient")
    ap.add_argument(
        "--only",
        metavar="FILE",
        help="restrict to the addresses in FILE (one per line); never widens the list",
    )
    ap.add_argument(
        "--limit",
        type=int,
        metavar="N",
        help="with --send: at most N this run (the day's room caps it anyway)",
    )
    a = ap.parse_args()

    issue = NL.load_issue(a.issue)
    # The same address the lifecycle letters print: NEWSLETTER_ADDRESS when it
    # is set, else the city we publish (settings.mail_address). The send
    # refused outright without the variable, which Railway does not carry.
    address = settings.mail_address
    if a.preview:
        subject, text, html = NL.render(issue, "https://getflapp.com/unsubscribe?preview=1",
                                        address or "Vancouver, BC, Canada")
        out = Path(a.preview)
        out.write_text(html, encoding="utf-8")
        out.with_suffix(".txt").write_text(f"Subject: {subject}\n\n{text}", encoding="utf-8")
        print("wrote", out, "and", out.with_suffix(".txt"))
        return 0
    only = read_only_list(a.only) if a.only else None
    people = await _recipients(only)

    if a.list:
        for u in people:
            print(u.id, u.email, u.tier)
        print(f"{len(people)} recipients")
        if only is not None:
            missed = sorted(only - {(u.email or "").lower() for u in people})
            print(
                f"({len(only)} addresses in {a.only}; {len(missed)} of them not on the list "
                f"-- no account, or no marketing consent)"
            )
            for em in missed:
                print("   skipped:", em)
        return 0

    if a.to:
        subject, text, html = NL.render(issue, _unsub_url(0), address)
        ok = send_email(a.to, "[TEST] " + subject, text, html)
        print("sent" if ok else "NOT sent", a.to)
        return 0 if ok else 1

    log_path = Path(settings.uploads_dir) / f"newsletter-{issue['slug']}.json"
    sent: dict[str, float] = (
        json.loads(log_path.read_text()) if log_path.is_file() else {}
    )
    todo = [u for u in people if str(u.id) not in sent]
    print(f"{len(people)} recipients, {len(sent)} already sent, {len(todo)} to go")
    NL.render(issue, "x", address)  # refuses up front if the issue cannot go out
    now = time.time()
    life_day, recent = await _lifecycle(now)
    issue_day = NL.sent_in_last_day(now)
    room = NL.day_room(life_day, issue_day)
    today = batch(todo, recent, room, a.limit)
    print(f"last 24 h: {life_day} lifecycle, {issue_day} newsletter; "
          f"room today {room}, sending {len(today)}, {len(todo) - len(today)} left for later")
    failed = 0
    for u in today:
        subject, text, html = NL.render(issue, _unsub_url(u.id), address)
        if send_email(u.email, subject, text, html):
            sent[str(u.id)] = time.time()
            log_path.write_text(json.dumps(sent))
        else:
            failed += 1
        time.sleep(PAUSE_S)
    print(f"done: {len(sent)} sent in total, {failed} failed this run")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
