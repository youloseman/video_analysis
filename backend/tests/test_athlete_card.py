"""The athlete card: the general chat knows its reader (2026-12-03).

Artur: "general сделаем тоже персонализированным, будем вести файл JSON с
основными показателями пользователя: его текущие цифры на беге, велопосадки,
его оборудование, вес, рост".

One JSON per account. What Flapp measured is assembled from the stored rows at
the moment of the question (never a second copy that could outlive a deleted
report); what only the athlete knows (weight, event, what to keep in mind) is
the kept half, ``users.athlete_about``.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from fastapi import HTTPException

from app.api import chat as chat_api
from app.models.analysis import Analysis
from app.models.profile import Profile
from app.models.user import TIER_ENTHUSIAST, TIER_STARTER
from app.services import athlete_card, report_chat

TODAY = date(2026, 12, 3)
BACKEND = Path(__file__).resolve().parents[1]


def _bike(knee: float, trunk: float, score: int, *, position: str = "triathlon", withheld: bool = False) -> dict:
    r = {"status": "completed", "sport_type": "bike", "cycling_position": position,
         "technique_score": score, "letter_grade": "B", "detected_issues": [],
         "sport_specific_metrics": {"trunk_angle_avg": trunk, "knee_at_bdc": knee},
         "reference_bands": {"knee_at_bdc": {"lo": 140, "hi": 150}, "trunk_angle_avg": {"lo": 10, "hi": 20}}}
    if withheld:
        r["score_withheld"] = {"reason": "framing"}
    return r


# --------------------------------------------------------------------------
# The kept half
# --------------------------------------------------------------------------
def test_only_known_fields_and_plausible_values_are_kept():
    got = athlete_card.clean_about({
        "weight_kg": 72.46, "event": "  Ironman 70.3\n Victoria ", "event_date": "2027-05-24T00:00:00",
        "keep_in_mind": "left knee\thurts after 2 h", "ftp": 300, "role": "system",
    })
    assert got == {"weight_kg": 72.5, "event": "Ironman 70.3 Victoria", "event_date": "2027-05-24",
                   "keep_in_mind": "left knee hurts after 2 h"}
    assert athlete_card.clean_about({"weight_kg": 720, "event_date": "soon", "event": ""}) == {}
    assert athlete_card.clean_about({"weight_kg": True}) == {}
    assert len(athlete_card.clean_about({"keep_in_mind": "x" * 999})["keep_in_mind"]) == athlete_card.KEEP_CHARS


def test_a_broken_stored_row_reads_as_nothing_told():
    assert athlete_card.load_about(None) == {}
    assert athlete_card.load_about("{not json") == {}
    assert athlete_card.load_about('["a list"]') == {}
    assert athlete_card.dump_about({}) is None
    assert athlete_card.load_about(athlete_card.dump_about({"weight_kg": 70})) == {"weight_kg": 70.0}


def test_the_days_to_the_event_are_counted_here_not_by_the_model():
    assert athlete_card.event_of({"event": "Kona", "event_date": "2026-12-20"}, TODAY) == {
        "name": "Kona", "date": "2026-12-20", "days_away": 17}
    gone = athlete_card.event_of({"event": "Kona", "event_date": "2026-10-10"}, TODAY)
    assert gone["passed"] is True and "days_away" not in gone
    assert athlete_card.event_of({"event": "Kona"}, TODAY) == {"name": "Kona", "date": None}
    assert athlete_card.event_of({}, TODAY) is None


# --------------------------------------------------------------------------
# One setup
# --------------------------------------------------------------------------
def _entry(clips, **kw):
    return athlete_card.setup_entry(name="Speedmax", kind="tt", bike="Canyon Speedmax", cranks_mm=165.0,
                                    clips=clips, today=TODAY, **kw)


def test_a_setup_carries_its_latest_clip_and_what_is_out_of_range():
    e = _entry([("2026-11-20", _bike(154.4, 16.2, 84))])
    assert e["setup"] == "Speedmax" and e["type"] == "tt" and e["cranks_mm"] == 165.0 and e["clips"] == 1
    latest = e["latest"]
    assert latest["date"] == "2026-11-20" and latest["days_ago"] == 13 and latest["score"] == 84
    assert latest["position"] == "triathlon"
    knee = next(r for r in latest["readings"] if r["name"].startswith("Knee at the bottom"))
    assert knee == {"name": knee["name"], "value": 154, "unit": "°", "range": "140-150", "status": "OUT"}
    assert e["out_of_range"] == [knee["name"]]
    assert "before" not in e and "moved" not in e


def test_moved_is_only_what_changed_by_more_than_the_method_repeats():
    e = _entry([("2026-11-20", _bike(154, 16, 84)), ("2026-11-01", _bike(146, 15, 80))])
    moved = {m["name"]: (m["from"], m["to"]) for m in e["moved"]}
    assert moved == {next(n for n in moved if n.startswith("Knee")): (146, 154), "Score": (80, 84)}
    assert all(m["since"] == "2026-11-01" for m in e["moved"])
    # a degree apart and two points apart: inside the noise, so nothing moved
    still = _entry([("2026-11-20", _bike(147, 16, 82)), ("2026-11-01", _bike(146, 15, 80))])
    assert still["moved"] == []


def test_earlier_clips_are_the_same_position_only():
    e = _entry([("2026-11-20", _bike(146, 16, 84)),
                ("2026-11-10", _bike(147, 30, 70, position="road_hoods")),
                ("2026-11-01", _bike(145, 15, 80)),
                ("2026-10-20", _bike(144, 15, 79)),
                ("2026-10-01", _bike(143, 15, 78))])
    assert [b["date"] for b in e["before"]] == ["2026-11-01", "2026-10-20"]
    assert e["clips"] == 5


def test_a_clip_with_a_withheld_score_gives_no_numbers():
    e = _entry([("2026-12-01", _bike(160, 40, 30, withheld=True)), ("2026-11-20", _bike(146, 16, 84))])
    assert e["newest_clip_not_graded"] == "2026-12-01" and e["latest"]["date"] == "2026-11-20"
    only = _entry([("2026-12-01", _bike(160, 40, 30, withheld=True))])
    assert only["latest"] is None and "out_of_range" not in only
    assert "160" not in json.dumps(only)


def test_a_setup_nothing_was_filmed_on_is_still_a_bike_it_knows():
    e = _entry([])
    assert e["clips"] == 0 and e["latest"] is None and e["bike"] == "Canyon Speedmax"


def test_a_setup_past_the_cut_is_named_without_its_numbers():
    e = _entry([("2026-11-20", _bike(154, 16, 84))], numbers=False)
    assert e["clips"] == 1 and e["latest"] is None and "open one of its reports" in e["numbers"]
    assert "154" not in json.dumps(e) and "out_of_range" not in e


# --------------------------------------------------------------------------
# The card and what the model is told about it
# --------------------------------------------------------------------------
def _card(**kw):
    base = dict(today=TODAY, height_cm=180, mobility={"straight_leg_raise_deg": 75, "screened_on": None},
                about={"weight_kg": 72.5, "event": "Ironman 70.3 Victoria", "event_date": "2026-12-20",
                       "keep_in_mind": "left knee hurts"},
                bike=[_entry([("2026-11-20", _bike(154, 16, 84)), ("2026-11-01", _bike(146, 15, 80))])], run=[])
    base.update(kw)
    return athlete_card.build(**base)


def test_the_card_is_json_with_a_reading_per_line():
    card = _card()
    assert card["athlete"] == {"height_cm": 180, "weight_kg": 72.5, "mobility": {"straight_leg_raise_deg": 75}}
    assert card["event"]["days_away"] == 17 and card["keep_in_mind"] == "left knee hurts"
    text = athlete_card.as_json(card)
    assert json.loads(text) == card
    line = next(ln for ln in text.splitlines() if "Torso from horizontal" in ln and "range" in ln)
    assert line.strip().startswith("{") and line.strip().rstrip(",").endswith("}")
    block = athlete_card.prompt_block(card)
    assert block.startswith("# THE ATHLETE'S CARD") and "```json" in block


def test_the_rules_make_it_personal_and_keep_it_honest():
    rules = athlete_card.RULES
    for must in ("You know this athlete", "Never recite the card back", "use only the card",
                 "never work them out again", "never assume a value", "never comment on it",
                 "Flapp does not measure CdA from video", "never invent a size of change"):
        assert must in rules, must
    assert f"days_ago over {athlete_card.STALE_DAYS}" in rules
    assert f"event.days_away under {athlete_card.EVENT_CLOSE_DAYS}" in rules
    assert "—" not in rules


def test_the_questions_on_offer_come_from_the_card():
    got = athlete_card.suggestions(_card())
    assert got[0] == report_chat.GENERAL_SUGGEST["flagged"]
    assert "What should I sort out before Ironman 70.3 Victoria?" in got
    assert len(got) <= report_chat.MAX_SUGGESTIONS
    past = athlete_card.suggestions(_card(about={"event": "Kona", "event_date": "2026-10-10"}))
    assert not any("Kona" in q for q in past)


def test_a_report_chat_gets_the_kept_half_as_lines():
    lines = athlete_card.about_lines({"weight_kg": 72.5, "event": "Kona", "event_date": "2026-12-20",
                                      "keep_in_mind": "left knee hurts"}, TODAY)
    assert lines[0].startswith("- Weight: 72.5 kg") and "never comment on it" in lines[0]
    assert lines[1] == "- Training for: Kona on 2026-12-20 (17 days away)"
    assert lines[2].endswith("left knee hurts")
    assert athlete_card.about_lines({}, TODAY) == []
    md = report_chat.athlete_block(sport="bike", height_cm=180, about=lines)
    assert "- Weight: 72.5 kg" in md and md.index("Mobility screens") < md.index("- Weight")


def test_the_new_column_is_added_the_way_postgres_accepts():
    """TEXT, no DEFAULT (flapp-migrations-untested: SQLite forgives what Postgres refuses)."""
    src = (BACKEND / "app" / "core" / "db.py").read_text(encoding="utf-8")
    assert '"ALTER TABLE users ADD COLUMN athlete_about TEXT")' in src


# --------------------------------------------------------------------------
# On a database
# --------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def launched(monkeypatch):
    monkeypatch.setattr(report_chat, "rollout", lambda: "all")
    monkeypatch.setattr(chat_api, "_today", lambda: TODAY)


@pytest.fixture
def fake_model(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(report_chat, "ask", lambda prompt: (seen.append(prompt), {"text": "Noted.", "model": "fake-1"})[1])
    return seen


async def _setup(db, user, name, *, sport="bike", kind="tt", cranks=165.0, athlete_id=None):
    p = Profile(user_id=user.id, name=name, sport=sport, kind=kind, created_at_ms=1, crank_length_mm=cranks,
                athlete_id=athlete_id)
    db.add(p)
    await db.commit()
    return p


async def _report(db, user, client_id, day, result, *, profile=None, kind="video", athlete_id=None):
    at = _ms(day)
    db.add(Analysis(user_id=user.id, client_id=client_id, created_at_ms=at, result=result,
                    data={"id": client_id, "at": at}, sport=result["sport_type"], kind=kind,
                    score=result.get("technique_score"), athlete_id=athlete_id,
                    profile_id=profile.id if profile else None))
    await db.commit()


def _ms(day: str) -> int:
    from datetime import datetime, timezone

    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000) + 12 * 3600 * 1000


async def test_the_card_is_part_of_the_paid_chat(db, make_user):
    u = await make_user(tier=TIER_STARTER)
    for call in (chat_api.get_card(u, db), chat_api.put_card(chat_api.AboutIn(weight_kg=70), u, db)):
        with pytest.raises(HTTPException) as e:
            await call
        assert e.value.status_code == 402


async def test_about_you_is_saved_whole_and_an_empty_field_is_withdrawn(db, make_user):
    u = await make_user(tier=TIER_ENTHUSIAST)
    got = await chat_api.put_card(chat_api.AboutIn(height_cm=180, weight_kg=72.5, event="Ironman 70.3 Victoria",
                                                   event_date=date(2026, 12, 20), keep_in_mind="left knee hurts"), u, db)
    assert got["about"] == {"weight_kg": 72.5, "event": "Ironman 70.3 Victoria", "event_date": "2026-12-20",
                            "keep_in_mind": "left knee hurts"}
    assert got["height_cm"] == 180 and u.height_cm == 180
    assert got["card"]["athlete"]["weight_kg"] == 72.5 and got["card"]["event"]["days_away"] == 17
    assert json.loads(u.athlete_about)["weight_kg"] == 72.5
    again = await chat_api.put_card(chat_api.AboutIn(height_cm=180), u, db)
    assert again["about"] == {} and u.athlete_about is None and again["card"]["event"] is None


def test_the_form_refuses_a_weight_that_is_a_unit_mix_up():
    from pydantic import ValidationError

    for bad in (7, 720):
        with pytest.raises(ValidationError):
            chat_api.AboutIn(weight_kg=bad)


async def test_the_card_groups_the_readers_own_reports_by_setup(db, make_user):
    u = await make_user(tier=TIER_ENTHUSIAST)
    tt = await _setup(db, u, "Speedmax")
    await _setup(db, u, "Winter bike", kind="road", cranks=172.5)
    await _setup(db, u, "A client's bike", athlete_id=7)
    await _report(db, u, "h1", "2026-11-01", _bike(146, 15, 80), profile=tt)
    await _report(db, u, "h2", "2026-11-20", _bike(154, 16, 84), profile=tt)
    await _report(db, u, "h3", "2026-11-25", _bike(141, 22, 77, position="road_hoods"))        # filed nowhere
    await _report(db, u, "p1", "2026-11-28", _bike(150, 16, 90), profile=tt, kind="photo")
    await _report(db, u, "c1", "2026-11-29", _bike(150, 16, 90), athlete_id=7)                 # filmed for a client
    card = (await chat_api.get_card(u, db))["card"]
    assert [s["setup"] for s in card["bike"]] == [None, "Speedmax", "Winter bike"] and card["run"] == []
    speedmax = card["bike"][1]
    assert speedmax["clips"] == 2 and speedmax["latest"]["date"] == "2026-11-20" and speedmax["cranks_mm"] == 165.0
    assert [b["date"] for b in speedmax["before"]] == ["2026-11-01"]
    assert card["bike"][2] == {"setup": "Winter bike", "type": "road", "bike": None, "cranks_mm": 172.5,
                               "clips": 0, "latest": None}
    assert "A client's bike" not in json.dumps(card)


async def test_a_general_question_is_asked_with_the_card(db, make_user, fake_model):
    u = await make_user(tier=TIER_ENTHUSIAST)
    tt = await _setup(db, u, "Speedmax")
    await _report(db, u, "h1", "2026-11-20", _bike(154, 16, 84), profile=tt)
    await chat_api.put_card(chat_api.AboutIn(height_cm=180, weight_kg=72.5, event="Ironman 70.3 Victoria",
                                             event_date=date(2026, 12, 20)), u, db)
    await chat_api.ask_general_chat(chat_api.QuestionIn(question="What tyre pressure should I run?"), u, db)
    prompt = fake_model[0]
    assert "You know this athlete" in prompt and "THE ATHLETE'S CARD" in prompt
    assert '"weight_kg": 72.5' in prompt and '"height_cm": 180' in prompt and '"days_away": 17' in prompt
    assert '"setup": "Speedmax"' in prompt and '"cranks_mm": 165.0' in prompt
    assert "(from their account, not from the clip)" not in prompt      # no second athlete block
    got = await chat_api.get_general_chat(u, db)
    assert got["suggestions"][0] == report_chat.GENERAL_SUGGEST["flagged"]
    assert "What should I sort out before Ironman 70.3 Victoria?" in got["suggestions"]


async def test_a_report_chat_knows_about_you_but_a_coach_reading_does_not(db, make_user):
    u = await make_user(tier=TIER_ENTHUSIAST)
    coach = await make_user(tier=TIER_ENTHUSIAST)
    await _report(db, u, "h1", "2026-11-20", _bike(154, 16, 84))
    await chat_api.put_card(chat_api.AboutIn(weight_kg=72.5, keep_in_mind="left knee hurts"), u, db)
    row = (await db.execute(chat_api.select(Analysis).where(Analysis.client_id == "h1"))).scalars().one()
    own = await chat_api._context(db, u, row, u)
    assert "- Weight: 72.5 kg" in own["athlete_md"] and "left knee hurts" in own["athlete_md"]
    theirs = await chat_api._context(db, u, row, coach)
    assert "Weight" not in theirs["athlete_md"] and "left knee" not in theirs["athlete_md"]
