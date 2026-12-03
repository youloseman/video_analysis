"""The athlete card: what the general chat knows about its reader (2026-12-03).

Artur: "general сделаем тоже персонализированным, будем вести файл JSON с
основными показателями пользователя: его текущие цифры на беге, велопосадки,
его оборудование, вес, рост".

One JSON per account, in two halves that are kept differently on purpose:

* **What Flapp measured or the account records** (height, mobility screens,
  bikes and shoes, the latest full video reports per setup, logged CdA) is
  never stored a second time. It is assembled from the rows that hold it at
  the moment of the question, so a deleted report, a retired bike or a clip
  that fell out of retention is gone from the card the same second.
* **What only the athlete knows** (weight, the event they train for and its
  date, what to keep in mind) is the part that is kept: a small JSON object in
  ``users.athlete_about``, written by the athlete in the "About you" panel.

Not a file on disk: the service's disk does not survive a deploy and there is
one per container, not one per athlete.

Everything a model is bad at is worked out here and handed over as a fact:
which readings are out of range, which moved by more than the method measures
twice, how old the latest clip is, how many days are left to the event.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from app.services import report_chat

SETUPS_PER_SPORT = 3      # the setups with the newest clips; the rest are named only
SETUPS_NAMED = 8          # past the cut: what the setup is, no numbers
EARLIER_CLIPS = 2         # before the latest one, same setup and same position
STALE_DAYS = 90
EVENT_CLOSE_DAYS = 21

WEIGHT_KG = (30.0, 200.0)
EVENT_CHARS = 80
KEEP_CHARS = 240
ABOUT_KEYS = ("weight_kg", "event", "event_date", "keep_in_mind")


# --------------------------------------------------------------------------
# The kept half
# --------------------------------------------------------------------------
def _line(text: Any, limit: int) -> str | None:
    """One line of the athlete's own words, or None for nothing."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    return t[:limit] or None


def clean_about(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Only the known keys, only plausible values. Anything else is dropped,
    so a hand-edited row can never put a stray field in front of the model."""
    raw = raw if isinstance(raw, dict) else {}
    out: dict[str, Any] = {}
    w = raw.get("weight_kg")
    if isinstance(w, (int, float)) and not isinstance(w, bool) and WEIGHT_KG[0] <= float(w) <= WEIGHT_KG[1]:
        out["weight_kg"] = round(float(w), 1)
    event = _line(raw.get("event"), EVENT_CHARS)
    if event:
        out["event"] = event
    d = raw.get("event_date")
    if isinstance(d, date):
        out["event_date"] = d.isoformat()
    elif isinstance(d, str):
        try:
            out["event_date"] = date.fromisoformat(d[:10]).isoformat()
        except ValueError:
            pass
    keep = _line(raw.get("keep_in_mind"), KEEP_CHARS)
    if keep:
        out["keep_in_mind"] = keep
    return out


def load_about(stored: str | None) -> dict[str, Any]:
    """``users.athlete_about`` as a dict; a broken row reads as empty."""
    if not stored:
        return {}
    try:
        return clean_about(json.loads(stored))
    except (TypeError, ValueError):
        return {}


def dump_about(about: dict[str, Any]) -> str | None:
    clean = clean_about(about)
    return json.dumps(clean, ensure_ascii=False, sort_keys=True) if clean else None


def event_of(about: dict[str, Any], today: date) -> dict[str, Any] | None:
    """The event with the days counted here: a model subtracting dates is a
    model inventing a number."""
    name, day = about.get("event"), about.get("event_date")
    if not name and not day:
        return None
    out: dict[str, Any] = {"name": name, "date": day}
    if day:
        left = (date.fromisoformat(day) - today).days
        if left >= 0:
            out["days_away"] = left
        else:
            out["passed"] = True
    return out


# --------------------------------------------------------------------------
# The measured half
# --------------------------------------------------------------------------
def _num(v: float) -> float | int:
    """As the report prints it: whole degrees and scores, two places for ratios."""
    return int(round(v)) if abs(v) >= 10 else round(v, 2)


def _withheld(result: dict[str, Any]) -> bool:
    w = result.get("score_withheld")
    return isinstance(w, dict) and bool(w)


def _readings(result: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for r in report_chat._rows_for(result):
        v = r.get("value")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        band = r.get("band")
        out.append({
            "name": str(r.get("label") or r.get("field") or "?"),
            "value": _num(float(v)),
            "unit": (r.get("unit") or "").strip(),
            "range": f"{band[0]:g}-{band[1]:g}" if band else None,
            "status": report_chat._MARK.get(r.get("status"), "not graded"),
        })
    return out


def _clip(day: str, result: dict[str, Any], today: date) -> dict[str, Any]:
    out: dict[str, Any] = {"date": day}
    try:
        out["days_ago"] = max(0, (today - date.fromisoformat(day)).days)
    except ValueError:
        pass
    if result.get("cycling_position"):
        out["position"] = result["cycling_position"]
    out["score"] = result.get("technique_score")
    out["grade"] = result.get("letter_grade")
    out["readings"] = _readings(result)
    return out


def setup_entry(
    *,
    name: str | None,
    kind: str | None = None,
    bike: str | None = None,
    cranks_mm: float | None = None,
    retired: bool = False,
    clips: list[tuple[str, dict[str, Any]]] | None = None,
    cda: dict[str, Any] | None = None,
    sport: str = "bike",
    numbers: bool = True,
    today: date,
) -> dict[str, Any]:
    """One bike or one pair of shoes: what it is, its latest graded clip, up
    to two earlier ones in the same position, and what changed between them.

    ``clips`` is newest first, ``(ISO day, stored result)``. A clip whose score
    was withheld carries no numbers anywhere in Flapp, so it carries none here:
    it is only named when it is the newest one.

    ``numbers=False`` is a setup past the card's cut (SETUPS_PER_SPORT): what
    it is and how many clips it has, so "your road bike" is still a bike the
    assistant knows, and its numbers stay in its own reports.
    """
    clips = clips or []
    out: dict[str, Any] = {"setup": name}
    if kind and kind != "other":
        out["type"] = kind
    if sport == "bike":
        out["bike"] = bike
        out["cranks_mm"] = cranks_mm
    if retired:
        out["retired"] = True
    out["clips"] = len(clips)
    if not numbers:
        out["latest"] = None
        if clips:
            out["numbers"] = "not in this card: open one of its reports to ask about them"
        return out
    graded = [(d, r) for d, r in clips if not _withheld(r)]
    if clips and _withheld(clips[0][1]):
        out["newest_clip_not_graded"] = clips[0][0]
    if not graded:
        out["latest"] = None
    else:
        day, res = graded[0]
        latest = _clip(day, res, today)
        out["latest"] = latest
        position = res.get("cycling_position")
        same = [(d, r) for d, r in graded[1:] if r.get("cycling_position") == position][:EARLIER_CLIPS]
        before = []
        for d, r in same:
            before.append({"date": d, "score": r.get("technique_score"),
                           "values": {x["name"]: x["value"] for x in _readings(r)}})
        if before:
            out["before"] = before
        out["out_of_range"] = [x["name"] for x in latest["readings"] if x["status"] == "OUT"]
        out["near_edge"] = [x["name"] for x in latest["readings"] if x["status"] == "near edge"]
        if before:
            first = before[-1]
            moved = []
            for x in latest["readings"]:
                was = first["values"].get(x["name"])
                if was is None or x["unit"] != "°":
                    continue        # the method's repeatability is known for angles only
                if abs(x["value"] - was) >= report_chat.NOISE_DEG:
                    moved.append({"name": x["name"], "from": was, "to": x["value"], "since": first["date"]})
            a, b = first.get("score"), latest.get("score")
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(b - a) >= report_chat.NOISE_SCORE:
                moved.append({"name": "Score", "from": a, "to": b, "since": first["date"]})
            out["moved"] = moved
    if cda:
        out["measured_cda"] = cda
    return out


def build(
    *,
    today: date,
    height_cm: int | None,
    mobility: dict[str, Any] | None,
    about: dict[str, Any] | None,
    bike: list[dict[str, Any]],
    run: list[dict[str, Any]],
) -> dict[str, Any]:
    about = clean_about(about)
    athlete: dict[str, Any] = {"height_cm": height_cm, "weight_kg": about.get("weight_kg")}
    mob = {k: v for k, v in (mobility or {}).items() if v is not None}
    if mob:
        athlete["mobility"] = mob
    return {
        "today": today.isoformat(),
        "athlete": athlete,
        "event": event_of(about, today),
        "keep_in_mind": about.get("keep_in_mind"),
        "bike": bike,
        "run": run,
    }


# --------------------------------------------------------------------------
# For the model
# --------------------------------------------------------------------------
_LEAF = re.compile(r"\{\n\s+([^{}\[\]]*?)\n\s+\}")


def as_json(card: dict[str, Any]) -> str:
    """Indented, with every innermost object on one line: a reading per line
    reads as a table and costs a third of the tokens of one key per line."""
    text = json.dumps(card, ensure_ascii=False, indent=1)
    return _LEAF.sub(lambda m: "{" + re.sub(r"\n\s+", " ", m.group(1)) + "}", text)


def prompt_block(card: dict[str, Any]) -> str:
    return (
        "# THE ATHLETE'S CARD\n\n"
        "JSON built by Flapp from their account and their full video reports. "
        "null means the athlete has not given it; a setup with \"latest\": null has "
        "no graded clip in this card; an empty list means no setup and no full "
        "video report of that sport yet.\n\n"
        "```json\n" + as_json(card) + "\n```"
    )


RULES = (
    "# THIS IS A GENERAL CHAT\n\n"
    "No single report is open. The athlete may ask about running form, bike "
    "fit and position, aerodynamics, drills, how to film a clip, or how Flapp "
    "measures and grades. Rules on top of the usual ones, and where they differ "
    "these win:\n"
    "- The scope is wider than one report: answer general technique, fit and "
    "filming questions from sound coaching practice, in plain steps. A question "
    "outside sport technique, fit, training for it or Flapp gets one line saying "
    "what you answer here.\n"
    "- You know this athlete. THE ATHLETE'S CARD below holds who they are, the "
    "event they train for, what they asked you to keep in mind, and for each "
    "setup (a bike, a pair of shoes; \"setup\": null is clips not filed under "
    "one) the latest graded clip with up to two earlier ones in the same "
    "position. Use what changes the answer without being asked for it: their "
    "bike and cranks, their height, their event, their limits. Never recite the "
    "card back.\n"
    "- For the athlete's OWN numbers use only the card. Say which setup and "
    "which clip (its date) a number comes from. With no latest clip for a sport, "
    "say there is no full video report of it yet and that a 10-second side-view "
    "clip would give the numbers.\n"
    "- out_of_range, near_edge and moved are worked out by Flapp: quote them, "
    f"never work them out again. A reading that is not in moved changed by less "
    f"than the method measures twice ({report_chat.NOISE_DEG:g} degrees, "
    f"{report_chat.NOISE_SCORE:g} score points): say it did not change.\n"
    "- null is something the athlete has not given. When the answer depends on "
    "it, say what it would change and ask for it; never assume a value.\n"
    f"- days_ago over {STALE_DAYS}: say the numbers are from that date and that a "
    "new clip would confirm them.\n"
    f"- event.days_away under {EVENT_CLOSE_DAYS}: big position changes wait until after "
    "the event; before it only small ones, tried on a ride first. An event "
    "marked passed is over: do not plan for it.\n"
    "- weight_kg is the athlete's own figure. Use it where an answer needs it "
    "(watts per kilo, tyre pressure, load); never comment on it and never "
    "suggest changing it.\n"
    "- measured_cda is a test the athlete brought from outside Flapp: Flapp "
    "does not measure CdA from video.\n"
    "- The card is a summary. For the detail of one clip (its fit plan, sizes "
    "of change, coach notes) say to open that report and ask there: never invent "
    "a size of change here.\n"
)


# --------------------------------------------------------------------------
# The questions on offer
# --------------------------------------------------------------------------
def _has_numbers(setups: list[dict[str, Any]]) -> bool:
    return any(s.get("latest") for s in setups)


def suggestions(card: dict[str, Any]) -> list[str]:
    """From what the card holds: a flagged reading, an event still ahead."""
    s = report_chat.GENERAL_SUGGEST
    out: list[str] = []
    bike, run = card.get("bike") or [], card.get("run") or []
    if _has_numbers(bike):
        flagged = any(x.get("out_of_range") for x in bike)
        out.append(s["flagged"] if flagged else s["bike"])
    if _has_numbers(run):
        out.append(s["run"])
    if not out:
        out.append(s["start"])
    event = card.get("event") or {}
    if event.get("name") and not event.get("passed"):
        out.append(f"What should I sort out before {event['name']}?")
    out += [s["film"], s["method"]]
    return out[:report_chat.MAX_SUGGESTIONS]


def about_lines(about: dict[str, Any] | None, today: date) -> list[str]:
    """The kept half as lines for a report chat's athlete block."""
    about = clean_about(about)
    lines = []
    if about.get("weight_kg"):
        lines.append(f"- Weight: {about['weight_kg']:g} kg (their own figure: use it where an answer "
                     "needs it, never comment on it)")
    ev = event_of(about, today)
    if ev and not ev.get("passed"):
        when = f" on {ev['date']} ({ev['days_away']} days away)" if ev.get("date") else ""
        lines.append(f"- Training for: {ev.get('name') or 'an event'}{when}")
    if about.get("keep_in_mind"):
        lines.append(f"- Asked you to keep in mind (their words): {about['keep_in_mind']}")
    return lines
