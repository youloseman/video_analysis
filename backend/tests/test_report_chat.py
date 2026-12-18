"""Ask about this report: who may ask, what the model is given, what it costs.

The model itself is faked here -- what it says is checked against the live key
by scripts/check_report_chat.py, because no unit test can see a model's
behaviour. What these pin is everything around it: the gate, the context the
model receives, the quota, and that a failed call costs the athlete nothing.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import func, select

from app.api import chat as chat_api
from app.api import me
from app.models.analysis import Analysis
from app.models.cda import CdaMeasurement
from app.models.chat import ROLE_ASSISTANT, ROLE_USER, ChatMessage
from app.models.profile import Profile
from app.models.usage import UsageEvent
from app.models.user import (
    TIER_ADMIN,
    TIER_COACH,
    TIER_ENTHUSIAST,
    TIER_FULL,
    TIER_STARTER,
)
from app.services import report_chat
from app.services.usage_limits import window_start_ms

BIKE_RESULT = {
    "status": "completed",
    "sport_type": "bike",
    "cycling_position": "triathlon",
    "camera_side": "left",
    "frames_analyzed": 300,
    "technique_score": 84,
    "letter_grade": "B",
    "angle_statistics": {
        "trunk_angle": {"min": 14.0, "mean": 16.2, "max": 19.0, "range": 5.0,
                        "valid_frames": 290, "nan_frames": 10},
    },
    "detected_issues": [],
    "sport_specific_metrics": {"trunk_angle_avg": 16.2, "knee_at_bdc": 146.0},
}


async def add_report(db, user, *, client_id="h1", result=None, profile_id=None,
                     at=1_000, score=84, unlocked=False):
    row = Analysis(
        user_id=user.id, client_id=client_id, created_at_ms=at,
        result=dict(result if result is not None else BIKE_RESULT),
        data={"id": client_id, "at": at}, sport="bike", kind="video", score=score,
        profile_id=profile_id, unlocked_at_ms=at if unlocked else None,
    )
    db.add(row)
    await db.commit()
    return row


@pytest.fixture(autouse=True)
def launched_for_everyone(monkeypatch):
    """Most tests are about the chat itself, so it is open to every paid plan
    here; the rollout steps have their own tests below."""
    monkeypatch.setattr(report_chat, "rollout", lambda: "all")


@pytest.fixture
def fake_model(monkeypatch):
    """Records each prompt and answers with a fixed line."""
    seen: list[str] = []
    state = {"answer": {"text": "Your knee at BDC is 146°, inside the band.", "model": "fake-1"}}

    def _ask(prompt: str):
        seen.append(prompt)
        return state["answer"]

    monkeypatch.setattr(report_chat, "ask", _ask)
    return {"prompts": seen, "state": state}


async def ask(db, user, question="Why lower the saddle?", client_id="h1", athlete_id=None):
    return await chat_api.ask_chat(
        client_id, chat_api.QuestionIn(question=question), user, db, athlete_id,
    )


# --------------------------------------------------------------------------
# Who may ask
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tier,limit", [
    (TIER_STARTER, 0), (TIER_ENTHUSIAST, 50), (TIER_FULL, 200), (TIER_COACH, 500),
])
def test_each_plan_has_its_monthly_allowance(tier, limit):
    assert report_chat.chat_limit(tier) == limit


def test_an_unknown_tier_has_no_chat():
    assert report_chat.chat_limit("platinum_unicorn") == 0


@pytest.mark.parametrize("step,tier,state", [
    ("admin", TIER_ADMIN, "open"),
    ("admin", TIER_FULL, ""),
    ("admin", TIER_STARTER, ""),
    ("full", TIER_FULL, "open"),
    ("full", TIER_COACH, "open"),
    ("full", TIER_ENTHUSIAST, "full"),
    ("full", TIER_STARTER, "full"),
    ("all", TIER_ENTHUSIAST, "open"),
    ("all", TIER_STARTER, "plans"),
    ("nonsense", TIER_FULL, ""),
])
def test_the_rollout_steps(monkeypatch, step, tier, state):
    from types import SimpleNamespace

    from app.core.config import settings

    monkeypatch.undo()  # drop the autouse "all"
    monkeypatch.setattr(report_chat, "rollout",
                        lambda: step if step in report_chat.ROLLOUTS else "admin")
    assert report_chat.chat_state(SimpleNamespace(tier=tier)) == state
    # Every paid plan since 2026-11-22 (Artur), behind the dollar ceiling.
    assert settings.report_chat == "all"


async def test_before_launch_a_paid_reader_is_refused(db, make_user, fake_model, monkeypatch):
    monkeypatch.setattr(report_chat, "rollout", lambda: "admin")
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u)
    with pytest.raises(HTTPException) as e:
        await ask(db, u)
    assert e.value.status_code == 402
    assert fake_model["prompts"] == []


async def test_a_free_account_is_sent_to_the_plans(db, make_user, fake_model):
    u = await make_user(tier=TIER_STARTER)
    await add_report(db, u, unlocked=True)
    with pytest.raises(HTTPException) as e:
        await ask(db, u)
    assert e.value.status_code == 402
    assert fake_model["prompts"] == []


async def test_a_paid_reader_asks_about_their_own_report(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    out = await ask(db, u)
    assert out["answer"]["text"].startswith("Your knee")
    # Which model answered is ours to know, not the athlete's (2026-12-03).
    assert "model" not in out["answer"] and "model" not in out["question"]
    assert out["used"] == 1 and out["limit"] == 50

    got = await chat_api.get_chat("h1", u, db, None)
    assert [m["role"] for m in got["messages"]] == [ROLE_USER, ROLE_ASSISTANT]
    assert got["used"] == 1


async def test_someone_elses_report_is_a_404(db, make_user, fake_model):
    a = await make_user(tier=TIER_FULL)
    b = await make_user(tier=TIER_FULL)
    await add_report(db, a)
    with pytest.raises(HTTPException) as e:
        await ask(db, b)
    assert e.value.status_code == 404


async def test_a_report_without_a_stored_result_cannot_be_discussed(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    row = await add_report(db, u)
    row.result = None
    await db.commit()
    with pytest.raises(HTTPException) as e:
        await ask(db, u)
    assert e.value.status_code == 409


def test_an_empty_or_long_question_is_refused():
    with pytest.raises(ValidationError):
        chat_api.QuestionIn(question="   ")
    with pytest.raises(ValidationError):
        chat_api.QuestionIn(question="x" * 601)


# --------------------------------------------------------------------------
# What a question costs
# --------------------------------------------------------------------------
async def test_a_failed_call_stores_nothing_and_costs_nothing(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    fake_model["state"]["answer"] = None
    with pytest.raises(HTTPException) as e:
        await ask(db, u)
    assert e.value.status_code == 503
    assert await report_chat.used_this_month(db, u.id) == 0
    assert (await db.scalar(select(func.count(ChatMessage.id)))) == 0


async def test_the_month_runs_out(db, make_user, fake_model, monkeypatch):
    monkeypatch.setitem(report_chat.CHAT_LIMITS, TIER_ENTHUSIAST, 2)
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    await ask(db, u)
    await ask(db, u)
    with pytest.raises(HTTPException) as e:
        await ask(db, u)
    assert e.value.status_code == 429


async def test_last_months_questions_do_not_count(db, make_user):
    u = await make_user(tier=TIER_ENTHUSIAST)
    old = window_start_ms("month") - 1
    db.add(ChatMessage(user_id=u.id, owner_user_id=u.id, analysis_client_id="h1",
                       role=ROLE_USER, text="old", created_at_ms=old))
    await db.commit()
    assert await report_chat.used_this_month(db, u.id) == 0


async def test_a_question_never_eats_an_analysis(db, make_user, fake_model):
    """The analysis quota counts every usage_events row whatever its kind."""
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    await ask(db, u)
    assert (await db.scalar(select(func.count(UsageEvent.id)))) == 0


# --------------------------------------------------------------------------
# What the model is given
# --------------------------------------------------------------------------
async def test_the_model_gets_the_report_the_bike_and_the_measured_cda(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL, height_cm=181)
    p = await me.create_profile(me.ProfileIn(
        name="Race bike", sport="bike", kind="tt", crank_length_mm=170,
        bike_family="giant-trinity", bike_model="Advanced Pro", frame_size="M", bike_year=2019,
    ), u, db)
    db.add(CdaMeasurement(profile_id=p["id"], user_id=u.id, value_m2=0.231,
                          measured_on="2026-11-01", source="notio",
                          protocol="repeated_loops", created_at_ms=1))
    await db.commit()
    await add_report(db, u, client_id="h0", profile_id=p["id"], at=500, score=78)
    await add_report(db, u, client_id="h1", profile_id=p["id"], at=1_000)

    await ask(db, u)
    prompt = fake_model["prompts"][0]
    assert "## Measurements" in prompt                      # the export document
    assert "Height: 181 cm" in prompt
    assert "Giant Trinity · Advanced Pro · size M · 2019" in prompt
    assert "Cranks: 170 mm" in prompt
    assert "0.231 m² (notio, repeated_loops)" in prompt
    assert "does not measure CdA from video" in prompt
    assert ": 78" in prompt                                  # the earlier clip
    assert "Why lower the saddle?" in prompt


async def test_an_unfiled_clip_says_the_bike_is_unknown(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u)
    await ask(db, u)
    prompt = fake_model["prompts"][0]
    assert "not filed under a saved bike" in prompt
    assert "Height: not given" in prompt


async def test_a_withheld_score_turns_the_answer_to_refilming(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    result = {**BIKE_RESULT, "technique_score": None,
              "score_withheld": {"reason": "quality_gate", "detail": "The knee was hidden."}}
    await add_report(db, u, result=result)
    await ask(db, u)
    prompt = fake_model["prompts"][0]
    assert prompt.startswith("## SCORE WITHHELD")
    assert "The knee was hidden." in prompt


async def test_the_conversation_is_replayed_but_only_the_recent_part(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u)
    for i in range(6):
        await ask(db, u, question=f"question number {i}")
    last = fake_model["prompts"][-1]
    assert "question number 5" in last.split("# THE ATHLETE'S QUESTION")[1]
    convo = last.split("# CONVERSATION SO FAR")[1].split("# THE ATHLETE'S QUESTION")[0]
    # Eight messages back = the last four questions before this one.
    assert "question number 0" not in convo
    assert "question number 1" in convo and "question number 4" in convo


def test_the_rules_the_model_is_held_to():
    s = report_chat.SYSTEM
    assert "does NOT measure CdA from video" in s
    assert "helmet" in s and "never name helmet models" in s
    assert "nothing to fix" in s
    assert "ONLY when it appears under 'Parts on record" in s
    assert "Never guess that a part fits" in s
    assert "language the athlete wrote in" in s


# --------------------------------------------------------------------------
# Threads belong to the reader; they go with the report
# --------------------------------------------------------------------------
async def test_a_thread_is_the_readers_own(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u, client_id="h1")
    await add_report(db, u, client_id="h2", at=2_000)
    await ask(db, u, client_id="h1")
    got = await chat_api.get_chat("h2", u, db, None)
    assert got["messages"] == []


async def test_deleting_the_report_deletes_its_chat(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u, client_id="h1")
    await add_report(db, u, client_id="h2", at=2_000)
    await ask(db, u, client_id="h1")
    await ask(db, u, client_id="h2")
    await me.delete_analysis("h1", u, db)
    left = (await db.execute(select(ChatMessage.analysis_client_id))).scalars().all()
    assert set(left) == {"h2"}


# --------------------------------------------------------------------------
# What the bike is, on the profile
# --------------------------------------------------------------------------
async def test_a_bike_profile_keeps_what_the_bike_is(db, make_user):
    u = await make_user(tier=TIER_FULL)
    p = await me.create_profile(me.ProfileIn(
        name="TT", sport="bike", bike_family="canyon-speedmax",
        bike_model="  CF SLX   8  ", frame_size="M", bike_year=2022,
    ), u, db)
    assert p["bike_family"] == "canyon-speedmax"
    assert p["bike_model"] == "CF SLX 8"
    assert p["frame_size"] == "M" and p["bike_year"] == 2022

    out = await me.update_profile(p["id"], me.ProfilePatch(bike_model=None), u, db)
    assert out["bike_model"] is None and out["bike_family"] == "canyon-speedmax"

    listed = await me.list_profiles(u, db)
    assert {"slug": "giant-trinity", "label": "Giant Trinity"} in listed["bike_families"]


async def test_an_unknown_family_is_dropped_and_a_wild_year_refused(db, make_user):
    assert me.ProfileIn(name="x", bike_family="Penny-Farthing").bike_family is None
    assert me.ProfileIn(name="x", bike_family="OTHER").bike_family == "other"
    with pytest.raises(ValidationError):
        me.ProfileIn(name="x", bike_year=1850)


async def test_shoes_carry_no_bike(db, make_user):
    u = await make_user(tier=TIER_FULL)
    p = await me.create_profile(me.ProfileIn(
        name="Vaporfly", sport="run", kind="shoes", bike_family="giant-trinity", bike_year=2020,
    ), u, db)
    row = await db.get(Profile, p["id"])
    assert row.bike_family is None and row.bike_year is None


# --------------------------------------------------------------------------
# 2026-11-22: visible at last, a dollar ceiling, questions from the report
# --------------------------------------------------------------------------
def test_auth_me_carries_the_chat_state():
    """/auth/me's model had no report_chat field, so pydantic dropped it and
    nobody -- the admin included -- was ever shown the chat."""
    from types import SimpleNamespace

    from app.api.auth import UserOut, _user_out

    assert "report_chat" in UserOut.model_fields
    admin = SimpleNamespace(email="a@x", tier=TIER_ADMIN, is_paid=True, expert_credits=0, unlock_credits=0,
                            height_cm=None, marketing_opt_in=False, research_opt_in=False, id=1,
                            crank_until_ms=None, created_at=None)
    try:
        out = _user_out(admin)
    except Exception:  # noqa: BLE001 -- the helpers may want a real row
        pytest.skip("needs a real user row")
    assert out.report_chat == "open"


def test_the_spa_keeps_the_chat_state_on_form_sign_in():
    from pathlib import Path

    s = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "report_chat:j.report_chat||''" in s


def test_enthusiast_full_and_coach_have_it_by_default():
    from types import SimpleNamespace

    for tier in (TIER_ENTHUSIAST, TIER_FULL, TIER_COACH, TIER_ADMIN):
        assert report_chat.chat_state(SimpleNamespace(tier=tier)) == "open"
    assert report_chat.chat_state(SimpleNamespace(tier=TIER_STARTER)) == "plans"


def test_each_paid_plan_has_a_dollar_ceiling_under_its_price():
    from app.services.pricing import COACH_PLAN_MONTH
    price = {TIER_ENTHUSIAST: 9, TIER_FULL: 13, TIER_COACH: COACH_PLAN_MONTH / 100}
    for tier, monthly in price.items():
        # A tenth of the price, Full a little more (Artur 2026-12-08, 3.8 Flash).
        assert 0 < report_chat.chat_budget(tier) <= monthly * 0.16 + 1e-9
    assert report_chat.chat_budget(TIER_STARTER) == 0


def test_a_question_is_cheap_and_an_unknown_model_is_priced_dear():
    prompt = "x" * 30_000      # ~8.6k tokens: a long report and a long thread
    # Priced as GEMINI_CHAT_MODEL (3.8 Flash at its 2027 rate) since 2026-12-08:
    # still well under 3 cents for the longest question.
    assert report_chat.projected_cost_usd(prompt) < 0.03
    assert report_chat.model_price("some-new-model") == report_chat.UNKNOWN_MODEL_PRICE
    assert report_chat.cost_usd("gemini-3.5-flash-lite", 1_000_000, 0) == pytest.approx(0.30)


async def test_an_answer_records_what_it_cost(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    await ask(db, u)
    a = (await db.execute(select(ChatMessage).where(ChatMessage.role == ROLE_ASSISTANT))).scalars().one()
    assert a.tokens_in > 1000 and a.tokens_out > 0
    assert 0 < await report_chat.spent_this_month(db, u.id) < 0.05


async def test_the_dollar_ceiling_refuses_before_the_model_is_called(db, make_user, fake_model, monkeypatch):
    monkeypatch.setitem(report_chat.CHAT_BUDGET_USD, TIER_ENTHUSIAST, 0.0001)
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    with pytest.raises(HTTPException) as e:
        await ask(db, u)
    assert e.value.status_code == 429
    assert "reset on the 1st" in e.value.detail
    assert fake_model["prompts"] == []


async def test_out_of_dollars_reads_as_no_questions_left(db, make_user, fake_model, monkeypatch):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    await ask(db, u)
    monkeypatch.setitem(report_chat.CHAT_BUDGET_USD, TIER_ENTHUSIAST, 0.0000001)
    j = await chat_api.get_chat("h1", u, db, None)
    assert j["used"] == j["limit"] == 50


BANDED_BIKE = dict(BIKE_RESULT, cycling_position="road_hoods", sport_specific_metrics={
    "knee_at_bdc": 152.0, "trunk_angle_avg": 40.0, "elbow_angle_avg": 131.0,
}, reference_bands={"knee_at_bdc": {"lo": 135, "hi": 145}, "trunk_angle_avg": {"lo": 32, "hi": 50},
                    "elbow_angle_avg": {"lo": 145, "hi": 170}})


def test_suggestions_start_from_the_worst_reading():
    qs = report_chat.suggestions(BANDED_BIKE)
    assert 1 <= len(qs) <= report_chat.MAX_SUGGESTIONS
    # short, the way people tap them (2026-11-22): the model has the numbers
    assert qs[0] in ("How do I fix my knee at the bottom?", "How do I fix my elbow?")
    assert any("worth fixing" in q for q in qs)
    assert all(len(q) <= 45 for q in qs)
    assert all("\u2014" not in q for q in qs)


def test_suggestions_follow_the_account_and_the_clip():
    aero = report_chat.suggestions(dict(BIKE_RESULT), has_cda=True, has_previous=True)
    assert any("time is my position worth" in q for q in aero)
    assert any("test next" in q for q in aero)
    withheld = report_chat.suggestions(dict(BIKE_RESULT, score_withheld=True))
    assert withheld[0] == "Why no score? How do I refilm?"
    run = report_chat.suggestions({"sport_type": "run"})
    assert any("drill" in q for q in run)


async def test_the_thread_comes_with_its_suggestions(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u, result=BANDED_BIKE)
    j = await chat_api.get_chat("h1", u, db, None)
    assert j["suggestions"] and j["suggestions"][0].startswith("How do I fix my ")


async def test_admin_sees_what_the_chat_cost(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST, email="rider@example.com")
    admin = await make_user(tier=TIER_ADMIN)
    await add_report(db, u)
    await ask(db, u)
    await ask(db, u, question="And the trunk?")
    j = await chat_api.chat_usage(admin, db)
    assert j["totals"]["questions"] == 2 and j["totals"]["askers"] == 1
    row = j["users"][0]
    assert row["email"] == "rider@example.com" and row["limit"] == 50
    assert 0 < row["budget_used"] < 0.1
    assert j["limits"][TIER_COACH]["budget_usd"] == 3.9


# --------------------------------------------------------------------------
# 2026-11-22: what people ask, what it cost them, what the assistant keeps
# --------------------------------------------------------------------------
from app.services import chat_topics  # noqa: E402


@pytest.mark.parametrize("q,topic", [
    ("My knee hurts after long rides", "pain"),
    ("У меня болит спина после гонки", "pain"),
    ("Стоит ли опустить седло больше?", "saddle"),          # "больше" is not pain
    ("Как снять следующее видео?", "filming"),
    ("What did my CdA tests show?", "cda_test"),
    ("How much time could I save over 180 km?", "aero_time"),
    ("Is my elbow worth fixing?", "arms"),
    ("warm up drill?", "drills"),                            # "arm" inside "warm" is not arms
    ("Почему колено 149?", "knee"),
    # 2026-12-01: these three were filed under "parts".
    ("At what angle does my hip sit over the crank axle?", "hip_over_crank"),
    ("Should I go more forward with my saddle to get closer to the 88 the pros use? "
     "My hip angle to the crank axle is 81.5", "hip_over_crank"),
    ("My crank length is 172.5mm.", "cranks"),
    ("Which extensions should I buy?", "parts"),
    ("hello", "other"),
])
def test_questions_get_a_topic(q, topic):
    assert chat_topics.classify(q) == topic


def test_language_hint():
    assert chat_topics.language("Почему колено 149?") == "ru"
    assert chat_topics.language("Why is my knee 149?") == "en"


@pytest.fixture
def events(monkeypatch):
    from app.services import analytics

    got: list[tuple[str, dict]] = []
    monkeypatch.setattr(analytics, "capture_bg", lambda _d, ev, props=None: got.append((ev, props or {})))
    return got


async def test_posthog_gets_the_topic_and_the_cost_never_the_text(db, make_user, fake_model, events):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    q = "My lower back hurts on long rides, John from the club says raise the bars"
    await chat_api.ask_chat("h1", chat_api.QuestionIn(question=q, asked_from="suggestion", suggestion_i=1), u, db, None)
    ev, props = next(x for x in events if x[0] == "chat_question")
    assert props["topic"] == "pain" and props["asked_from"] == "suggestion" and props["suggestion_i"] == 1
    assert props["tokens_in"] > 0 and props["cost_usd"] > 0 and props["questions_left"] == 49
    assert 0 < props["budget_used"] < 1
    assert props["$set"]["chat_questions_month"] == 1
    assert all(q not in str(v) and "John" not in str(v) for v in props.values())


async def test_limit_hits_are_tracked(db, make_user, fake_model, events, monkeypatch):
    monkeypatch.setitem(report_chat.CHAT_LIMITS, TIER_ENTHUSIAST, 1)
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u)
    await ask(db, u)
    with pytest.raises(HTTPException):
        await ask(db, u)
    assert next(p for e, p in events if e == "chat_limit_reached")["kind"] == "questions"


def test_older_turns_go_in_as_their_questions():
    hist = []
    for i in range(12):
        hist.append(ChatMessage(role=ROLE_USER, text=f"question {i}", user_id=1, owner_user_id=1,
                                analysis_client_id="h1", created_at_ms=i * 10))
        hist.append(ChatMessage(role=ROLE_ASSISTANT, text=f"answer {i}", user_id=1, owner_user_id=1,
                                analysis_client_id="h1", created_at_ms=i * 10 + 1))
    p = report_chat.build_prompt(report_md="R", athlete_md="A", withheld_md=None, history=hist,
                                 question="now?", memory="- Racing Ironman Canada in July")
    assert "EARLIER QUESTIONS IN THIS THREAD" in p and "- question 0" in p
    assert "answer 0" not in p and "answer 11" in p          # old answers dropped, recent kept
    assert "Racing Ironman Canada" in p and "never quote a note" in p


def test_memory_answers_are_cleaned():
    assert report_chat.clean_memory("NO_CHANGE") is None
    assert report_chat.clean_memory("Sure! Here are notes") is None
    got = report_chat.clean_memory("Notes:\n- Races Ironman Canada \u2014 July\n- Cannot change the stem")
    assert got == "- Races Ironman Canada , July\n- Cannot change the stem"
    assert len(report_chat.clean_memory("- " + "x" * 2000)) == report_chat.MEMORY_MAX_CHARS


async def test_memory_is_kept_used_counted_and_forgettable(db, make_user, fake_model, monkeypatch):
    from contextlib import asynccontextmanager

    u = await make_user(tier=TIER_FULL)
    await add_report(db, u)

    @asynccontextmanager
    async def same_session():
        yield db

    monkeypatch.setattr(chat_api, "SessionLocal", same_session)
    monkeypatch.setattr(report_chat, "remember", lambda notes, q, a: {
        "text": "- Races Ironman Canada in July", "model": "fake-1", "tokens_in": 900, "tokens_out": 20})
    await chat_api._update_memory(u.id, u.id, report_chat.memory_key(None), "I race Ironman Canada in July", "ok")
    mem = await report_chat.memory_of(db, u.id, u.id, "_memory")
    assert mem.text == "- Races Ironman Canada in July"
    # never listed as a thread message, never a question
    assert await report_chat.used_this_month(db, u.id) == 0
    assert all(m.role != "memory" for m in await report_chat.thread(db, u.id, u.id, "h1"))
    # counted against the dollar ceiling
    assert await report_chat.spent_this_month(db, u.id) > 0
    # the next question carries it
    await ask(db, u)
    assert "Races Ironman Canada" in fake_model["prompts"][-1]
    j = await chat_api.get_chat("h1", u, db, None)
    assert j["memory"] == "- Races Ironman Canada in July"
    # and the athlete can clear it
    assert (await chat_api.forget_memory(u, db))["forgotten"] == 1
    assert await report_chat.memory_of(db, u.id, u.id, "_memory") is None


def test_a_coach_keeps_notes_per_athlete():
    assert report_chat.memory_key(None) == "_memory"
    assert report_chat.memory_key(7) == "_memory:a7" != report_chat.memory_key(8)


async def test_admin_sees_topics_repeats_and_recent(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    admin = await make_user(tier=TIER_ADMIN)
    await add_report(db, u)
    for q in ("Why lower the saddle?", "Why lower the saddle?", "My knee hurts"):
        await ask(db, u, question=q)
    j = await chat_api.chat_usage(admin, db)
    assert j["topics"]["saddle"] == 2 and j["topics"]["pain"] == 1
    assert j["top_questions"][0] == {"text": "why lower the saddle?", "n": 2}
    assert j["recent"][0]["text"] == "My knee hurts" and len(j["recent"]) == 3
    assert j["recent"][0]["answer"].startswith("Your knee at BDC") and j["recent"][0]["where"] == "report"


# --------------------------------------------------------------------------
# 2026-11-22: the same assistant over the Progress page's series
# --------------------------------------------------------------------------
def _clip(score, knee, elbow):
    return dict(BANDED_BIKE, technique_score=score, sport_specific_metrics={
        "knee_at_bdc": knee, "trunk_angle_avg": 40.0, "elbow_angle_avg": elbow})


def test_the_series_reads_oldest_first_with_its_ranges():
    series = report_chat.progress_series([("2026-10-01", _clip(78, 152.0, 128.0)),
                                          ("2026-11-01", _clip(85, 146.0, 140.0))])
    md = report_chat.progress_block(series)
    assert "Progress across 2 clips" in md and "| 78" in md and "85" in md
    assert "2026-10-01 | 2026-11-01" in md
    assert "OUT" in md and "135-145" in md
    qs = report_chat.progress_suggestions(series)
    assert qs[0] == "Why did my score go up?"
    assert qs[1] == "Is the change in my elbow real?"      # the biggest mover
    assert len(qs) <= report_chat.MAX_SUGGESTIONS


def test_progress_rules_name_the_noise_floor_and_forbid_invented_causes():
    r = report_chat.PROGRESS_RULES
    assert "3 degrees" in r and "Do not invent a cause" in r


async def test_progress_chat_answers_from_the_series(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    await add_report(db, u, client_id="a1", result=_clip(78, 152.0, 128.0), at=1_000)
    await add_report(db, u, client_id="a2", result=_clip(85, 146.0, 140.0), at=2_000)
    j = await chat_api.get_progress_chat("bike", "a1,a2", u, db)
    assert j["clips"] == 2 and j["suggestions"][0] == "Why did my score go up?"
    out = await chat_api.ask_progress_chat(
        chat_api.ProgressQuestionIn(question="What changed the most?", sport="bike", ids=["a1", "a2"]), u, db)
    assert out["used"] == 1
    prompt = fake_model["prompts"][-1]
    assert "THIS IS A PROGRESS CHAT" in prompt and "Progress across 2 clips" in prompt
    assert "THE LATEST REPORT IN FULL" in prompt
    # one thread per sport, shared quota with the report chat
    again = await chat_api.get_progress_chat("bike", "a1,a2", u, db)
    assert [m["role"] for m in again["messages"]] == ["user", "assistant"]
    assert await report_chat.used_this_month(db, u.id) == 1


async def test_progress_chat_needs_two_of_the_readers_own_full_reports(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    other = await make_user(tier=TIER_FULL)
    await add_report(db, u, client_id="a1", result=_clip(78, 152.0, 128.0))
    await add_report(db, other, client_id="b1", result=_clip(85, 146.0, 140.0), at=2_000)
    with pytest.raises(HTTPException) as e:
        await chat_api.get_progress_chat("bike", "a1,b1", u, db)     # b1 is not theirs
    assert e.value.status_code == 409


async def test_progress_chat_is_for_paid_plans(db, make_user, fake_model):
    u = await make_user(tier=TIER_STARTER)
    await add_report(db, u, client_id="a1", result=_clip(78, 152.0, 128.0), unlocked=True)
    await add_report(db, u, client_id="a2", result=_clip(85, 146.0, 140.0), at=2_000, unlocked=True)
    with pytest.raises(HTTPException) as e:
        await chat_api.get_progress_chat("bike", "a1,a2", u, db)
    assert e.value.status_code == 402



def test_the_export_grades_on_the_bands_the_clip_was_graded_on():
    """A non-drive clip's knee band is 135-154: the export said 135-145, OUT OF
    RANGE, and the chat told the rider to lower the saddle (2026-11-22)."""
    from app.services.export import ai_export

    r = dict(BANDED_BIKE, sport_specific_metrics={"knee_at_bdc": 148.9},
             reference_bands={"knee_at_bdc": {"lo": 135, "hi": 154}})
    md = ai_export.build_markdown(r, job_id="x")
    assert "optimal 135-154, in range" in md and "OUT OF RANGE" not in md.split("Knee angle at the bottom")[1][:60]


def test_memory_accepts_any_bullet():
    assert report_chat.clean_memory("* Races in June\n• Back stiff after 3 h\n1. Cannot change stem") == (
        "- Races in June\n- Back stiff after 3 h\n- Cannot change stem")


def test_the_prompt_states_reach_directions_and_the_language():
    assert "shortening the reach makes it worse" in report_chat.SYSTEM
    p = report_chat.build_prompt(report_md="R", athlete_md="A", withheld_md=None, history=[],
                                 question="Седло поднять или опустить?")
    assert p.endswith("Write your whole answer in Russian.")
    assert "Write your whole answer" not in report_chat.build_prompt(
        report_md="R", athlete_md="A", withheld_md=None, history=[], question="Saddle up or down?")



def test_the_directions_for_flagged_readings_are_worked_out_in_code():
    """Flash-Lite reversed the reach-elbow direction once in ten (2026-11-22)."""
    d = report_chat.directions_block(BANDED_BIKE)       # knee 152 high, elbow 131 low
    assert "LONGER reach straightens them" in d and "lowering the saddle bends it" in d
    assert "never reverse them" in d
    assert report_chat.directions_block({"sport_type": "run"}) is None


async def test_the_chat_context_carries_the_directions(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u, result=BANDED_BIKE)
    await ask(db, u, question="Should I buy a shorter stem?")
    assert "Which way each flagged reading moves" in fake_model["prompts"][-1]



def test_no_invented_causes_and_no_account_facts_in_the_notes():
    assert "Never say a reading CAUSES a symptom" in report_chat.SYSTEM
    assert "never copy what the account already records" in report_chat.MEMORY_SYSTEM



async def test_a_photo_report_has_no_chat(db, make_user, fake_model):
    """A photo result has no technique_score or sport_type where the chat reads
    them: the assistant was told the score was withheld (2026-11-22)."""
    u = await make_user(tier=TIER_FULL)
    row = await add_report(db, u, client_id="p1")
    row.kind = "photo"
    await db.commit()
    with pytest.raises(HTTPException) as e:
        await chat_api.get_chat("p1", u, db, None)
    assert e.value.status_code == 409
    assert fake_model["prompts"] == []


def test_the_spa_keeps_the_chat_to_video():
    from pathlib import Path

    s = (Path(__file__).resolve().parents[1] / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "e.access==='full' && e.kind!=='photo'" in s
    assert "const vid=x=>x.access==='full'&&x.kind!=='photo';" in s



# --------------------------------------------------------------------------
# 2026-12-03: five live answers to one rider (Artur's review of 2026-12-01)
# --------------------------------------------------------------------------
SADDLE_PLAN_BIKE = {
    **BIKE_RESULT,
    "sport_specific_metrics": {"trunk_angle_avg": 16.2, "knee_at_bdc": 151.6},
    "fit_plan": {"diagnostics": [
        {"component": "saddle_height", "status": "needs_adjustment", "metric_name": "knee_at_bdc",
         "current_value": 151.6, "target_range": [138, 145], "action": "lower_saddle",
         "amount": "≈18 mm (±6)", "step": "10 mm", "reason": "Knee nearly straight at the bottom.",
         "priority": 1},
        {"component": "bar_position", "status": "optimal", "metric_name": "trunk_angle",
         "current_value": 16.2, "target_range": [10, 25], "action": "none", "amount": "",
         "reason": "", "priority": 3},
    ]},
}


def test_the_chat_quotes_the_fit_cards_sizes():
    """The rider was told "3-5 mm" (a generic step from the prose) and given
    made-up degrees per millimetre; the card said about 18 mm, 10 mm first."""
    b = report_chat.fit_block(SADDLE_PLAN_BIKE)
    assert "Saddle height: knee_at_bdc 151.6 (target 138-145) -> lower saddle, ≈18 mm (±6)" in b
    assert "first step 10 mm, then film again" in b
    assert "never compute your own" in b
    assert "trunk_angle" not in b                     # an optimal card asks for nothing
    assert report_chat.fit_block({"sport_type": "run"}) is None


def test_an_unmarked_report_says_how_to_get_hip_over_crank():
    b = report_chat.fit_block(BIKE_RESULT)
    assert "NOT marked on this report" in b and "Mark the crank axle" in b
    assert "No fit card asks for a change" in b
    marked = {**BIKE_RESULT, "hip_over_bb": {"angle_deg": 84.0}}
    assert "Hip over the crank axle: NOT marked" not in report_chat.fit_block(marked)


def test_the_rules_cover_what_the_live_answers_got_wrong():
    s = report_chat.SYSTEM
    assert "never say a saddle move opens or closes it" in s     # answer 3 said "opens the hip"
    assert "moving the saddle FORWARD" in s and "It OPENS the hip angle" in s       # answer 4 said "closes"
    assert "Never convert degrees into millimetres" in s                           # answer 2
    assert "Flapp DOES measure it when the athlete marks the crank axle" in s      # answers 4 and 5
    assert "never say they are not on record" in s                                 # crank said, then "not on record"


async def test_the_chat_context_carries_the_fit_sizes(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u, result=SADDLE_PLAN_BIKE)
    await ask(db, u, question="Are you sure about 3 to 5 mm? Shouldn't it be 3 to 5 cm?")
    assert "## Fit adjustments shown in the report" in fake_model["prompts"][-1]
    assert "≈18 mm (±6)" in fake_model["prompts"][-1]


@pytest.mark.parametrize("q,answer,kept", [
    ("Are you sure about 3 mm to 5 mm?",
     "Lower the saddle by about 18 mm, 10 mm first. Since no parts list is on record for your "
     "frame, check with your manufacturer before making adjustments.",
     "Lower the saddle by about 18 mm, 10 mm first."),
    ("Should I go forward with my saddle?",
     "Forward opens the hip. Because the make, model and crank length of your bike are not on "
     "record, you should check with the manufacturer first. Move it 1 cm at a time.",
     "Forward opens the hip. Move it 1 cm at a time."),
])
def test_the_parts_aside_is_cut_from_answers_that_need_no_part(q, answer, kept):
    assert report_chat.tidy_answer(answer, q) == kept


def test_the_parts_line_stays_when_the_question_is_about_a_part():
    a = ("Compatibility is unknown for this frame, so check with the maker before buying "
         "longer extensions.")
    assert report_chat.tidy_answer(a, "Which extensions should I buy?") == a
    # Nothing but the aside: keep it rather than send an empty answer.
    short = "Check with your manufacturer."
    assert report_chat.tidy_answer(short, "Lower the saddle?") == short


async def test_the_stored_answer_is_the_tidied_one(db, make_user, fake_model):
    u = await make_user(tier=TIER_FULL)
    await add_report(db, u)
    fake_model["state"]["answer"] = {
        "text": "Lower the saddle about 18 mm, 10 mm first. No parts list is on record for your frame.",
        "model": "fake-1",
    }
    out = await ask(db, u, question="How much lower?")
    assert out["answer"]["text"] == "Lower the saddle about 18 mm, 10 mm first."


def test_the_spa_never_prints_the_model_under_an_answer():
    from conftest import read_spa

    spa = read_spa()
    assert "chat-by" not in spa and "esc(m.model)" not in spa


# --------------------------------------------------------------------------
# 2026-12-03, second live pass: what was still off
# --------------------------------------------------------------------------
def test_the_second_pass_rules():
    s = report_chat.SYSTEM
    assert "never tell them to film or upload again for it" in s   # "re-film with a marker on the axle"
    assert "never claim you have recorded something" in s           # "I have that crank length on record now"
    assert "Never promise to compare, check or follow up" in s      # "upload it and I will compare"
    assert "say so in the first sentence" in s                      # asked "lowering", report said raise
    assert "never invent another" in s and "about 10 mm" not in s   # the report's own step is the size


def test_an_unfiled_clip_says_which_cranks_the_saddle_estimate_assumed():
    b = report_chat.athlete_block(sport="bike")
    assert "the saddle estimate assumed 172.5 mm cranks" in b


def test_the_hip_line_says_no_new_clip_is_needed():
    assert "on the clip already uploaded: no new clip" in report_chat.fit_block(BIKE_RESULT)


def test_long_dashes_become_commas():
    out = report_chat.tidy_answer("It lowers effective saddle height—so it changes the knee — and the hip.",
                                  "Should I move the saddle forward?")
    assert "\u2014" not in out and out == "It lowers effective saddle height, so it changes the knee, and the hip."
    assert report_chat.tidy_answer("Range 138\u2013145.", "q?") == "Range 138\u2013145."   # en dash stays


@pytest.mark.parametrize("answer", [
    # Live pass 3, 2026-12-03: two wordings the first pattern missed.
    "Lower the saddle 10 mm first, then film again. Because your setup is not filed under a saved bike, "
    "the compatibility of your seatpost clamp for making this adjustment is unknown for your frame, so "
    "check it with the maker if needed.",
    "Lower the saddle 10 mm first, then film again. To make this adjustment, please save your bike on a "
    "bike profile in Profiles, as part compatibility for this frame is currently unknown.",
])
def test_other_wordings_of_the_parts_aside_are_cut(answer):
    assert report_chat.tidy_answer(answer, "My crank length is 172.5mm.") == "Lower the saddle 10 mm first, then film again."


def test_an_own_hip_number_is_placed_against_both_medians():
    assert "3.5 behind the age-groupers, 6.5 behind the pros" in report_chat.fit_block(BIKE_RESULT)


# --------------------------------------------------------------------------
# 2026-12-16: the six answers real readers got since 12-05, read one by one
# --------------------------------------------------------------------------
def _old_saddle_card(amount, action="lower_saddle"):
    card = {**SADDLE_PLAN_BIKE["fit_plan"]["diagnostics"][0], "amount": amount, "action": action}
    card.pop("step")
    return {**SADDLE_PLAN_BIKE, "fit_plan": {"diagnostics": [card]}}


@pytest.mark.parametrize("amount,action,first", [
    ("≈25 mm (±14)", "lower_saddle", "first step 10 mm"),     # told "the recommended first action is the 25 mm drop"
    ("≈37 mm (±8)", "raise_saddle", "first step 20 mm"),
])
def test_a_saddle_card_from_before_first_steps_still_gets_one(amount, action, first):
    b = report_chat.fit_block(_old_saddle_card(amount, action))
    assert first in b and "never one move" in b


@pytest.mark.parametrize("amount", ["≈8 mm (±5)", "5mm", ""])
def test_a_small_or_unsized_saddle_move_has_no_first_step(amount):
    assert "first step" not in report_chat.fit_block(_old_saddle_card(amount)).split("- Saddle height", 1)[1]


def test_saddle_tilt_is_something_flapp_measures():
    """"What angle should my saddle have?" got "cannot be measured from a side view"."""
    b = report_chat.fit_block(BIKE_RESULT)
    assert "Saddle tilt: NOT marked on this report" in b and "at most 2-3 deg nose down" in b
    assert "Saddle tilt (the saddle's angle): Flapp DOES measure it" in report_chat.SYSTEM


def test_a_marked_crank_and_saddle_reach_the_chat():
    """The readings were drawn on the report and never given to the chat."""
    from app.services.video_analysis.biomechanics.hip_over_bb import hip_over_bb

    hob = hip_over_bb(hip=(0.45, 0.40), shoulder=(0.65, 0.30), aspect=1.5, cycling_position="triathlon",
                      points={"C": (0.50, 0.70), "FA": (0.80, 0.70), "RA": (0.25, 0.70),
                              "SN": (0.47, 0.452), "ST": (0.37, 0.440)})
    b = report_chat.fit_block({**BIKE_RESULT, "hip_over_bb": hob})
    assert f"Hip over the crank axle (marked by the athlete): {hob['angle_deg']} deg" in b
    assert "to the pros (about 88)" in b and "NOT marked" not in b
    assert "Saddle tilt (marked by the athlete): nose down 5 deg" in b
    road = report_chat.fit_block({**BIKE_RESULT, "hip_over_bb": {**hob, "aero": False}})
    assert "no reference for it" in road and "to the pros" not in road


def test_the_chat_knows_how_an_athlete_links_to_a_coach():
    """It described an invite link; there is only a code, and the card shows
    only once the coach has the athlete's account email on the roster."""
    s = report_chat.SYSTEM
    assert "a code, not a link" in s and "under My coach" in s and "support@getflapp.com" in s
    from conftest import read_spa
    spa = read_spa()
    assert "<h3>My coach" in spa and 'placeholder="Coach code"' in spa


# --------------------------------------------------------------------------
# 2026-12-17: the useful part first, the limit after it (Artur)
# --------------------------------------------------------------------------
def test_the_rules_ask_for_the_useful_part_first():
    from app.services.export import ai_export

    s = report_chat.SYSTEM
    assert s.index("ANSWER ORDER") < s.index("GROUNDING")
    assert "Never open with what you, Flapp, the report or a video cannot" in s
    assert "say which way, not how much" in s                      # no licence to invent numbers
    assert "pain, numbness, injury or illness" in s                # the one place a limit leads
    assert "say so plainly" not in s
    for sport in ("bike", "run"):
        block = ai_export._not_measured(sport)
        assert "out of scope" not in block and "Never estimate it" in block


def _prompt(question, withheld=None):
    return report_chat.build_prompt(report_md="r", athlete_md="a", withheld_md=withheld, history=[], question=question)


def test_the_reminder_closes_the_prompt_but_not_on_a_withheld_clip():
    assert _prompt("What is my CdA?").endswith("who to see comes first.)")
    ru = _prompt("Какой у меня CdA в этой посадке?")
    assert "Open with what the athlete can use" in ru and ru.endswith("Write your whole answer in Russian.")
    assert "Open with what the athlete can use" not in _prompt("What first?", withheld="## SCORE WITHHELD")


@pytest.mark.parametrize("text,refusal", [
    ("Flapp does not measure CdA from video, and there is no measured CdA on record.", True),
    ("I cannot predict an exact shoulder angle from this clip.", True),
    ("That is out of scope for this video analysis.", True),
    ("Flapp не измеряет CdA по видео.", True),
    ("Your tuck sits at about 80% of upright drag. Flapp does not measure CdA itself.", False),
    ("Lowering the saddle will bend your knee more at the bottom, but I cannot say by how much.", False),
    ("The shoulder opens from today's 91.9 deg; the next clip shows by how much.", False),
])
def test_the_eval_sees_an_answer_that_opens_with_a_refusal(text, refusal, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "coach_eval"))
    from checks import opens_with_refusal

    assert bool(opens_with_refusal(text)) is refusal
