"""Product news: who gets it, and that every copy can be left in one click.

What would hurt if it broke: news going to an athlete who opted out, a news
unsubscribe also switching off the analysis-ready mail (or the reverse), a
deploy probe receiving the issue, or an issue going out without the postal
address the law asks for.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import newsletter as NL


def _u(email, tier="starter", out=False, marketing=True):
    return SimpleNamespace(
        email=email, tier=tier, news_opt_out=out, marketing_opt_in=marketing
    )


@pytest.mark.parametrize(
    "email",
    [
        "funnel1785385959@getflapp.com",
        "deploytest+1785364754@getflapp.com",
        "t1785385024@getflapp.com",
        "audit-probe-1785404925@example.com",
        "flapp-selftest-ui2@example.com",
        "appreview@getflapp.com",
        "someone@example.com",
    ],
)
def test_the_services_own_accounts_get_nothing(email):
    assert not NL.is_recipient(_u(email))


def test_athletes_get_it_unless_they_left_or_run_the_place():
    assert NL.is_recipient(_u("normap.ca@gmail.com"))
    assert NL.is_recipient(_u("jwrdds@comcast.net", tier="full"))
    assert not NL.is_recipient(_u("normap.ca@gmail.com", out=True))
    assert not NL.is_recipient(_u("top.raider90@gmail.com", tier="admin"))


def test_news_goes_to_everyone_who_did_not_say_no():
    """Artur, 2026-12-03: every account gets the news unless it said no. An
    account from before the sign-up box (no ``privacy_accepted_at``) was never
    asked and is on the list; one that was shown the box and left it empty is
    not."""
    from datetime import datetime, timezone

    never_asked = _u("normap.ca@gmail.com", marketing=False)
    assert NL.is_recipient(never_asked)
    declined = _u("normap.ca@gmail.com", marketing=False)
    declined.privacy_accepted_at = datetime(2026, 11, 1, tzinfo=timezone.utc)
    assert not NL.is_recipient(declined)
    declined.marketing_opt_in = True
    assert NL.is_recipient(declined)


@pytest.mark.parametrize("slug", ["2026-10-kona-crank", "2026-10-android-test"])
def test_every_issue_in_the_repo_carries_its_unsubscribe_and_address(slug):
    """Both parts of every issue, or the law is broken by the copy, not the code."""
    issue = NL.load_issue(slug)
    for part in ("html", "text"):
        assert "{{UNSUBSCRIBE_URL}}" in issue[part], f"{slug}.{part}"
        assert "[MAILING ADDRESS]" in issue[part], f"{slug}.{part}"
    assert issue["subject"]


def test_the_issue_in_the_repo_renders_and_refuses_without_an_address():
    issue = NL.load_issue("2026-10-kona-crank")
    assert "88°" in issue["html"] and "88°" in issue["text"] and issue["subject"]
    with pytest.raises(ValueError, match="postal address"):
        NL.render(issue, "https://x/unsub", "")
    with pytest.raises(ValueError, match="postal address"):
        NL.render(issue, "https://x/unsub", NL.ADDRESS_PLACEHOLDER)
    subject, text, html = NL.render(
        issue, "https://x/unsubscribe?u=1&t=a&list=news", "1 Main St, Nanaimo BC"
    )
    assert "https://x/unsubscribe?u=1&amp;t=a&amp;list=news" in html
    assert "https://x/unsubscribe?u=1&t=a&list=news" in text
    assert "1 Main St, Nanaimo BC" in html and NL.ADDRESS_PLACEHOLDER not in html + text
    assert NL.UNSUB_PLACEHOLDER not in html + text


async def test_a_news_unsubscribe_leaves_the_analysis_mail_alone(db, make_user):
    main = pytest.importorskip("app.main")
    user = await make_user()
    assert user.news_opt_out is False and user.notify_on_ready is True
    # the analysis-ready token cannot be used on the news list, or the reverse
    await main.unsubscribe(user.id, main.unsubscribe_token(user.id), "news", db)
    await db.refresh(user)
    assert user.news_opt_out is False
    await main.unsubscribe(user.id, main.unsubscribe_token(user.id, "news"), "news", db)
    await db.refresh(user)
    assert user.news_opt_out is True and user.notify_on_ready is True
    await main.unsubscribe(user.id, main.unsubscribe_token(user.id, "news"), None, db)
    await db.refresh(user)
    assert user.notify_on_ready is True


# --- --only: narrowing an issue to some of the list -------------------------
# An issue can be for a subset ("help test the Android app" is of no use to an
# iPhone athlete). The flag that does it must only ever remove recipients: a
# file of addresses is an easy way to accidentally mail someone who never gave
# consent, and that is exactly what the consent rule exists to prevent.


def _only_list(tmp_path, body):
    p = tmp_path / "only.txt"
    p.write_text(body, encoding="utf-8")
    return str(p)


def _recipients_after_only(users, only):
    """What scripts/newsletter.py keeps: is_recipient first, then the file."""
    people = [u for u in users if NL.is_recipient(u)]
    if only is not None:
        people = [u for u in people if (u.email or "").lower() in only]
    return people


def test_only_file_is_parsed_leniently(tmp_path):
    from scripts.newsletter import read_only_list

    got = read_only_list(
        _only_list(
            tmp_path,
            "\n".join(
                [
                    "# the android testers",
                    "One@Gmail.com",  # mixed case, as a person types it
                    "two@gmail.com, three@gmail.com",
                    "",
                    "four@gmail.com   # already said yes",
                ]
            ),
        )
    )
    assert got == {
        "one@gmail.com",
        "two@gmail.com",
        "three@gmail.com",
        "four@gmail.com",
    }


def test_only_cannot_reach_someone_without_consent(tmp_path):
    from scripts.newsletter import read_only_list

    from datetime import datetime, timezone

    declined = _u("no@gmail.com", marketing=False)
    declined.privacy_accepted_at = datetime(2026, 11, 1, tzinfo=timezone.utc)   # saw the box, left it empty
    users = [_u("yes@gmail.com", marketing=True), declined]
    only = read_only_list(_only_list(tmp_path, "yes@gmail.com\nno@gmail.com\n"))
    assert [u.email for u in _recipients_after_only(users, only)] == ["yes@gmail.com"]


def test_only_removes_the_consenting_people_it_does_not_name(tmp_path):
    from scripts.newsletter import read_only_list

    users = [_u("android@gmail.com"), _u("iphone@gmail.com")]
    only = read_only_list(_only_list(tmp_path, "android@gmail.com\n"))
    assert [u.email for u in _recipients_after_only(users, only)] == [
        "android@gmail.com"
    ]


def test_without_only_the_list_is_unchanged():
    users = [_u("a@gmail.com"), _u("b@gmail.com"), _u("c@gmail.com", out=True)]
    assert [u.email for u in _recipients_after_only(users, None)] == [
        "a@gmail.com",
        "b@gmail.com",
    ]


# --------------------------------------------------------------------------
# A big issue goes out in daily batches inside Resend's 100 a day
# --------------------------------------------------------------------------
def test_the_day_count_reads_every_issue_log_and_only_the_last_24_hours(tmp_path):
    import json

    now = 2_000_000_000.0
    (tmp_path / "newsletter-a.json").write_text(json.dumps({"1": now - 60, "2": now - 2 * NL.DAY_S}))
    (tmp_path / "newsletter-b.json").write_text(json.dumps({"3": now - 3600, "4": now - 7200}))
    (tmp_path / "newsletter-broken.json").write_text("{not json")
    (tmp_path / "other.json").write_text(json.dumps({"5": now}))
    assert NL.sent_in_last_day(now, tmp_path) == 3


def test_the_room_keeps_space_for_receipts_and_never_goes_negative():
    assert NL.day_room(0, 0) == NL.DAILY_MAIL - NL.RESERVE == 85
    assert NL.day_room(20, 30) == 35
    assert NL.day_room(60, 40) == 0


def test_a_batch_is_capped_and_puts_fresh_lifecycle_readers_last():
    from types import SimpleNamespace as S

    from scripts.newsletter import batch

    todo = [S(id=i) for i in range(1, 7)]
    assert [u.id for u in batch(todo, {1, 2}, room=85, limit=80)] == [3, 4, 5, 6, 1, 2]
    assert [u.id for u in batch(todo, {1, 2}, room=3, limit=80)] == [3, 4, 5]
    assert [u.id for u in batch(todo, set(), room=85, limit=2)] == [1, 2]
    assert batch(todo, set(), room=0, limit=80) == []
