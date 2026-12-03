"""Ask Flapp: general questions and the list of threads (2026-12-03).

Artur: "заходишь в раздел и выбираешь какой отчет ... или general questions".
The general thread is the same assistant with no report open: the same plan
gate, the same monthly allowance, its own thread key, and a context built from
what the account already holds.
"""

from __future__ import annotations

from app.api import chat as chat_api
from app.services import report_chat


def test_the_general_thread_has_its_own_key_and_is_not_a_report_or_progress():
    assert report_chat.GENERAL_KEY == "_general"
    assert chat_api._where(report_chat.GENERAL_KEY) == "general"
    assert chat_api._where(report_chat.progress_key("bike", None)) == "progress"
    assert chat_api._where("h1794679200000") == "report"


def test_the_general_rules_widen_the_scope_and_keep_the_numbers_honest():
    rules = report_chat.GENERAL_RULES
    assert "No single report is open" in rules
    assert "never invent" in rules and "open that report and ask there" in rules
    assert "—" not in rules  # no em dash in anything the model may echo


def test_the_general_context_says_when_there_is_no_report():
    md = report_chat.general_block({}, [])
    assert "No full video report on this account yet." in md
    assert "None entered." in md


def test_the_general_context_carries_each_sport_as_a_table():
    series = report_chat.progress_series([
        ("2026-11-01", {"sport_type": "bike", "technique_score": 80, "letter_grade": "B"}),
        ("2026-11-20", {"sport_type": "bike", "technique_score": 88, "letter_grade": "B"}),
    ])
    md = report_chat.general_block({"bike": series}, ["TT bike, bike, cranks 165 mm"])
    assert "## Bike" in md and "## Run" not in md
    assert "2026-11-01" in md and "2026-11-20" in md and "88 (B)" in md
    assert "- TT bike, bike, cranks 165 mm" in md


def test_suggestions_follow_what_the_account_has():
    none = report_chat.general_suggestions({})
    assert none[0] == report_chat.GENERAL_SUGGEST["start"]
    bike = report_chat.general_suggestions({"bike": {"clips": [1]}})
    assert bike[0] == report_chat.GENERAL_SUGGEST["bike"]
    assert report_chat.GENERAL_SUGGEST["run"] not in bike
    assert len(report_chat.general_suggestions({"bike": {"clips": [1]}, "run": {"clips": [1]}})) <= report_chat.MAX_SUGGESTIONS


def test_the_routes_exist_and_are_gated_like_the_report_chat():
    paths = {r.path for r in chat_api.router.routes}
    assert {"/me/chat/general", "/me/chat/threads"} <= paths
    import inspect

    src = inspect.getsource(chat_api.ask_general_chat)
    assert "_chat_open(user)" in src and "_check_questions_left" in src and "_answer(" in src


# --------------------------------------------------------------------------
# On a database: the gate, the context, the allowance, the thread list
# --------------------------------------------------------------------------
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from app.models.analysis import Analysis  # noqa: E402
from app.models.chat import ROLE_ASSISTANT, ROLE_USER  # noqa: E402
from app.models.user import TIER_ENTHUSIAST, TIER_STARTER  # noqa: E402

BIKE = {"status": "completed", "sport_type": "bike", "cycling_position": "triathlon",
        "technique_score": 84, "letter_grade": "B", "detected_issues": [],
        "sport_specific_metrics": {"trunk_angle_avg": 16.2, "knee_at_bdc": 146.0}}


@pytest.fixture(autouse=True)
def launched(monkeypatch):
    monkeypatch.setattr(report_chat, "rollout", lambda: "all")


@pytest.fixture
def fake_model(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(report_chat, "ask", lambda prompt: (seen.append(prompt), {"text": "Film from the side.", "model": "fake-1"})[1])
    return seen


async def _report(db, user, client_id, at, *, kind="video", athlete_id=None):
    db.add(Analysis(user_id=user.id, client_id=client_id, created_at_ms=at, result=dict(BIKE),
                    data={"id": client_id, "at": at}, sport="bike", kind=kind, score=84, athlete_id=athlete_id))
    await db.commit()


async def test_a_free_account_is_sent_to_the_plans(db, make_user, fake_model):
    u = await make_user(tier=TIER_STARTER)
    for call in (chat_api.get_general_chat(u, db), chat_api.ask_general_chat(chat_api.QuestionIn(question="How do I film?"), u, db)):
        with pytest.raises(HTTPException) as e:
            await call
        assert e.value.status_code == 402
    assert fake_model == []


async def test_a_paid_reader_asks_with_no_report_at_all(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    out = await chat_api.ask_general_chat(chat_api.QuestionIn(question="How do I film a clip?"), u, db)
    assert out["answer"]["text"] == "Film from the side." and out["used"] == 1 and out["limit"] == 50
    assert "model" not in out["answer"]
    prompt = fake_model[0]
    assert "THIS IS A GENERAL CHAT" in prompt and "No full video report on this account yet." in prompt
    got = await chat_api.get_general_chat(u, db)
    assert [m["role"] for m in got["messages"]] == [ROLE_USER, ROLE_ASSISTANT]
    assert got["suggestions"][0] == report_chat.GENERAL_SUGGEST["start"]


async def test_the_context_is_the_readers_own_video_reports(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await _report(db, u, "h1", 1_700_000_000_000)
    await _report(db, u, "h2", 1_700_600_000_000)
    await _report(db, u, "p1", 1_700_700_000_000, kind="photo")
    await _report(db, u, "c1", 1_700_800_000_000, athlete_id=7)   # filmed for a client
    await chat_api.ask_general_chat(chat_api.QuestionIn(question="What should I change first?"), u, db)
    prompt = fake_model[0]
    assert "## Bike" in prompt and "Progress across 2 clips" in prompt
    got = await chat_api.get_general_chat(u, db)
    assert got["suggestions"][0] == report_chat.GENERAL_SUGGEST["bike"]


async def test_general_questions_spend_the_same_allowance(db, make_user, fake_model, monkeypatch):
    monkeypatch.setitem(report_chat.CHAT_LIMITS, TIER_ENTHUSIAST, 1)
    u = await make_user(tier=TIER_ENTHUSIAST)
    await chat_api.ask_general_chat(chat_api.QuestionIn(question="How do I film a clip?"), u, db)
    with pytest.raises(HTTPException) as e:
        await chat_api.ask_general_chat(chat_api.QuestionIn(question="And for running?"), u, db)
    assert e.value.status_code == 429


async def test_the_thread_list_marks_what_was_asked(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await _report(db, u, "h1", 1_700_000_000_000)
    empty = await chat_api.chat_threads(u, db)
    assert empty["threads"] == [] and empty["state"] == "open"
    await chat_api.ask_chat("h1", chat_api.QuestionIn(question="Why lower the saddle?"), u, db, None)
    await chat_api.ask_general_chat(chat_api.QuestionIn(question="How do I film a clip?"), u, db)
    await chat_api.ask_general_chat(chat_api.QuestionIn(question="And for running?"), u, db)
    got = await chat_api.chat_threads(u, db)
    by = {t["id"]: t["questions"] for t in got["threads"]}
    assert by == {"h1": 1, "_general": 2}
    assert got["used"] == 3
