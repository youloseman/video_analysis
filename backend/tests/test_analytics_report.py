"""The analytics email's renderer: one block list, three outputs that agree.

No PostHog here -- the queries are read against live data by hand; what can
silently go wrong offline is the rendering (an unescaped page path, a delta
painted the wrong colour, a bar scaled off a None).
"""
from scripts import analytics_report as r


def _blocks(*fns):
    r.BLOCKS.clear()
    for f in fns:
        f()


def test_html_escapes_and_colours_deltas():
    _blocks(lambda: r.head("Pages"),
            lambda: r.table(["page", "visitors", "change"],
                            [["/a?x=<b>", 10, "+25%"], ["/b", None, "-40%"]], bar=1))
    out = r.render_html("t", "s")
    assert "&lt;b&gt;" in out and "<b>" not in out
    assert r.UP in out and r.DOWN in out
    assert out.count("height:8px") == 2          # a None still gets a (minimal) bar


def test_html_stays_under_gmail_clip():
    # Gmail cuts a message at ~102 KB. 300 rows is more than the real report
    # carries (~42 KB on 2026-10-25), so this leaves headroom, not slack.
    _blocks(*[lambda: r.table(["page", "visitors", "before", "change"],
                              [["/academy/some-long-article-path", 1234, 999, "+24%"]] * 12)
              for _ in range(25)])
    assert len(r.render_html("t", "s")) < 90_000


def test_text_and_markdown_carry_the_same_cells():
    _blocks(lambda: r.table(["plan", "n"], [["unlock", 1234]]),
            lambda: r.bullets(["one"]))
    assert "1,234" in r.render_text() and "1,234" in r.render_md()
    assert "* one" in r.render_text() and "- one" in r.render_md()


def test_delta_and_money():
    assert r.delta(15, 10) == "+50%"
    assert r.delta(0, 0) == "-" and r.delta(3, 0) == "new"
    assert r.money([("unlock", 2), ("full_yearly", 1), ("mystery", 5)]) == (107, 8)


def test_a_letter_is_credited_with_its_own_clicks_and_the_next_action_only():
    """10. Letters: a click counts for the letter whose campaign it carries and
    only within 7 days after it; a clip or a purchase goes to the LAST letter
    before it, inside the window, and never to two letters."""
    sent = [
        ("u1", "welcome_report", "2026-12-01T10:00:00Z"),
        ("u1", "reshoot_7d", "2026-12-08T10:00:00Z"),
        ("u2", "welcome_report", "2026-12-01T11:00:00Z"),
        ("u3", "welcome_report", "2026-12-01T12:00:00Z"),
    ]
    clicks = [
        ("u1", "welcome_report", "2026-12-01T10:05:00Z"),   # credited
        ("u2", "welcome_report", "2026-12-20T10:00:00Z"),   # too late: any-device only
        ("anon", "welcome_report", "2026-12-01T10:06:00Z"),  # not linked to a person who got it
        ("u1", "noclip_3d", "2026-12-02T10:00:00Z"),        # a campaign nobody here got
    ]
    actions = [
        ("u1", "analysis_started", "", "2026-12-08T12:00:00Z"),          # after reshoot_7d
        ("u1", "purchase_completed", "enthusiast_monthly", "2026-12-09T09:00:00Z"),
        ("u3", "purchase_completed", "unlock", "2026-11-30T09:00:00Z"),  # before the letter
        ("u2", "purchase_completed", "unlock", "2026-12-30T09:00:00Z"),  # past 14 days
    ]
    rows = {r[0]: r[1:] for r in r.credit_letters(sent, clicks, actions)}
    assert rows["welcome_report"] == [3, 1, 3, 0, 0, "$0"]
    assert rows["reshoot_7d"] == [1, 0, 0, 1, 1, "$9"]
    assert "noclip_3d" not in rows


def test_the_week_counts_letters_by_topic_against_the_week_before(monkeypatch):
    """Artur 2026-12-05: a weekly count of the letters, by topic."""
    sent = [
        ["this", "u1", "entry_payer", "2026-12-07T10:00:00Z"],
        ["this", "u2", "entry_payer", "2026-12-07T10:01:00Z"],
        ["this", "u3", "welcome_no_clip", "2026-12-08T10:00:00Z"],
        ["prev", "u4", "welcome_no_clip", "2026-11-30T10:00:00Z"],
    ]
    clicks = [["u1", "entry_payer", "2026-12-07T12:00:00Z"], ["u3", "entry_payer", "2026-12-08T12:00:00Z"]]

    def fake_q(hogql):
        if "lifecycle_mail_sent" in hogql and "GROUP BY 1" in hogql:
            return [["2026-12-07", 2], ["2026-12-08", 1]]
        if "lifecycle_mail_sent" in hogql:
            return sent
        return clicks

    monkeypatch.setattr(r, "q", fake_q)
    got = r.letters_week("wk")
    rows = {row[0]: row[1:] for row in got["rows"]}
    assert rows["entry_payer"] == ["Base: paying now", 2, 0, "new", 1]
    assert rows["welcome_no_clip"] == ["Welcome: no clip yet", 1, 1, "+0%", 0]
    assert rows["total"][1:] == [3, 1, "+200%", 1]
    assert got["total"] == 3 and got["total0"] == 1 and got["clicked"] == 1   # u3 clicked a letter it never got
    assert got["days"] == [["Mon 07 Dec", 2], ["Tue 08 Dec", 1]]
    assert r.by_area(got["rows"]) == [["New account", 1, 1, "+0%", 0], ["Existing base", 2, 0, "new", 1]]


def test_every_lifecycle_template_has_a_topic():
    from app.services import lifecycle

    assert set(lifecycle.TEMPLATES) <= set(r.LETTER_TOPIC)
    assert set(lifecycle.TEMPLATES) <= set(r.LETTER_AREA)
