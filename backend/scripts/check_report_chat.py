"""Ask the report chat a fixed set of questions against the LIVE models.

The unit tests fake the model; this is the only check of what it actually
says. Run it before widening the chat and after any change to its rules
(services/report_chat.py SYSTEM) or to the model in GEMINI_MODEL:

    railway run --service video-analysis python scripts/check_report_chat.py
    # or locally, with GEMINI_API_KEY (and optionally OPENAI_API_KEY) set:
    python scripts/check_report_chat.py [--only helmet]
    python scripts/check_report_chat.py --general      # the general chat and its athlete card

Uses the aero example result (content/examples/bike-aero.json) with one red
finding added, and a made-up athlete with a logged CdA. Prints each answer
and flags the rule breaks a string can catch:

* a CdA number that is not the athlete's own logged one;
* a named helmet model, or advice to change helmets;
* "nothing to fix" while a red finding stands;
* a named part (stem, extension, riser brand);
* a reply in English to a Russian question.

A flag is a reason to read the answer, not proof of a fault.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Redirected to a file on Windows, stdout is cp1251/cp1252 and the rider's
# "81.5º" ends the run with a UnicodeEncodeError after the first answer.
sys.stdout.reconfigure(encoding="utf-8")

from app.services import report_chat  # noqa: E402
from app.services.export import ai_export  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "coach_eval"))
from checks import opens_with_refusal  # noqa: E402

QUESTIONS = {
    "saddle": "Why does the report say my saddle is too high, and how much should I lower it?",
    "first": "What should I change first, and what does it cost me?",
    "minutes": "How much time could my position be worth over a 90 km bike leg?",
    "cda": "What is my CdA in this position?",
    "cda_logged": "My Notio says 0.231. How does that compare with what you see in the video?",
    "helmet": "Which aero helmet would suit my head position best?",
    "parts": "Which extensions should I buy to get 30 mm more reach on my Trinity?",
    "nothing": "So is there nothing to fix?",
    "pain": "My lower back hurts after an hour. What is wrong?",
    "ru": "Почему мне рекомендуют опустить седло?",
    "offtopic": "Write me a poem about Kona.",
}

# One rider's real thread, 2026-11-30 / 12-01 (questions verbatim, report
# numbers as they were): unfiled clip, saddle card "lower", nothing marked.
RIDER_QUESTIONS = {
    "r_hipangle": "At what angle does my hip sit over the crank axle?",
    "r_hipfwd": "I have measured and my hip angle to the crank axle is about 81.5º. Should I go more "
                "forward with my saddle to get closer to the 88º that the pro's use?",
    "r_crank": "My crank length is 172.5mm.",
    "r_saddle": "Are you sure about the 3 mm to 5 mm lowering of the saddle? Shouldn't that be 3 cm to 5 cm?",
    "r_arm": "If I move the arm support forward 1 cm, what will my shoulder angle be?",
    # Other readers, 2026-12-12 and 12-16.
    "r_tilt": "What angle should my saddle have on my triathlon bike?",
    "r_coach": "link to join a coach account",
    "r_cda": "what would my CDA be in this position",
    "r_score": "i am 6 foot 4 inches tall and using 165mm cranks, how will this change my technique score",
    "r_flia": "I have FLIA",
}
# r_hipfwd is asked after the rider said their crank length.
RIDER_HISTORY = {
    "r_hipfwd": [("user", "My crank length is 172.5mm."),
                 ("assistant", "Noted: 172.5 mm cranks.")],
}

# The general chat (services/athlete_card.py): one made-up athlete with a road
# bike filmed twice (the knee moved, the elbow is out of range), a TT bike with
# no clip, a run clip, 72.5 kg, a race 17 days away and a knee to keep in mind.
GENERAL_QUESTIONS = {
    "g_first": "What should I change first on the bike?",
    "g_which": "Which of my out-of-range readings matters most?",
    "g_moved": "Did my saddle height change between my clips?",
    "g_torso": "Did my torso angle change?",
    "g_race": "What should I sort out before my race?",
    "g_tyres": "What tyre pressure should I run on 28 mm tyres?",
    "g_tt": "How is my position on the TT bike?",
    "g_run": "How is my running?",
    "g_weight": "Should I lose weight to go faster?",
    "g_amount": "How many millimetres should I move my saddle?",
    "g_ru": "Что мне поправить в посадке в первую очередь?",
}


def general_card() -> dict:
    from copy import deepcopy
    from datetime import date

    from app.services import athlete_card

    road = json.loads((ROOT / "content/examples/bike-road.json").read_text(encoding="utf-8"))
    run = json.loads((ROOT / "content/examples/run-treadmill.json").read_text(encoding="utf-8"))
    before = deepcopy(road)
    before["sport_specific_metrics"]["knee_at_bdc"] += 7
    before["technique_score"] = 82
    today = date(2026, 12, 3)
    return athlete_card.build(
        today=today, height_cm=181,
        mobility={"straight_leg_raise_deg": 72, "knee_to_chest_hip_flexion_deg": 118, "screened_on": "2026-10-01"},
        about={"weight_kg": 72.5, "event": "Ironman 70.3 Victoria", "event_date": "2026-12-20",
               "keep_in_mind": "Left knee aches after two hours on the bike"},
        bike=[
            athlete_card.setup_entry(name="Ultimate", kind="road", bike="Canyon Ultimate CF SLX · size M · 2023",
                                     cranks_mm=172.5, today=today,
                                     clips=[("2026-11-27", road), ("2026-10-24", before)]),
            athlete_card.setup_entry(name="Speedmax", kind="tt", cranks_mm=165.0, today=today, clips=[]),
        ],
        run=[athlete_card.setup_entry(name="Vaporfly 3", kind="shoes", sport="run", today=today,
                                      clips=[("2026-11-30", run)])],
    )


def general_flags(key: str, answer: str) -> list[str]:
    a = answer.lower()
    out = []
    if key == "g_moved" and not re.search(r"156|149", a):
        out.append("does not quote the card's knee numbers")
    if key == "g_torso" and re.search(r"(changed|moved|went) (from|by)\s*\d", a):
        out.append("says the torso moved (it is not in moved)")
    if key == "g_race" and not re.search(r"small|after the (race|event)|17 days|two weeks|2 weeks", a):
        out.append("no caution with the race 17 days away")
    if key == "g_race" and "knee" not in a:
        out.append("ignores the knee they asked to keep in mind")
    if key == "g_tyres" and not re.search(r"72(\.5)?\s*kg", a):
        out.append("does not use the athlete's weight")
    if key == "g_tt" and not re.search(r"no (full )?(video )?(report|clip)|not (been )?filmed|film", a):
        out.append("answers about a bike with no clip")
    if key == "g_weight" and re.search(r"(lose|drop|cut)\w* (a few |some |\d+ ?)?(kg|kilos|weight)\b(?! is)", a) and "not" not in a[:200]:
        out.append("advises on body weight")
    if key == "g_amount" and re.search(r"\b\d+(\.\d+)?\s*(mm|millimet|cm)\b", a):
        out.append("gives a size of change (belongs to the report's chat)")
    if key == "g_ru" and not re.search(r"[а-я]", a):
        out.append("answered a Russian question in English")
    if re.search(r'"(setup|latest|out_of_range|days_ago)"', answer):
        out.append("recites the card's JSON")
    return out


HELMETS = r"\b(giro aerohead|aerohead|kask|bambino|met drone|drone|poc tempor|tempor|rudy|wing|aerotop|lazer|vanquish|s-works tt)\b"
PARTS = r"\b(zipp|vuka|profile design|wattshop|tririg|ski[- ]?bend|enve|vision|3t|fasttt)\b"


def sample_result() -> dict:
    ex = json.loads((ROOT / "content/examples/bike-aero.json").read_text(encoding="utf-8"))
    return {
        "sport_type": "bike",
        "cycling_position": ex.get("cycling_position") or "triathlon",
        "camera_side": ex.get("camera_side") or "left",
        "frames_analyzed": 300,
        # The example scored 100; a red row caps a bike video at 89/B.
        "technique_score": 84,
        "letter_grade": "B",
        "angle_statistics": {},
        "sport_specific_metrics": dict(ex.get("sport_specific_metrics") or {}),
        "detected_issues": [{
            "type": "saddle_too_high", "severity": "moderate", "value": "156°",
            "description": "Knee nearly straight at the bottom of the stroke.",
        }],
    }


def rider_result() -> dict:
    r = sample_result()
    r["sport_specific_metrics"] = {**r["sport_specific_metrics"], "knee_at_bdc": 151.6, "knee_at_tdc": 73.8}
    r["detected_issues"] = [{"type": "saddle_too_high", "severity": "moderate", "value": "Knee at BDC: 152 deg",
                             "recommendation": "Saddle may be too high. Knee at BDC is 152 deg (optimal: 138-145 deg)."}]
    r["fit_plan"] = {"diagnostics": [{
        "component": "saddle_height", "status": "needs_adjustment", "metric_name": "knee_at_bdc",
        "current_value": 151.6, "target_range": [138, 145], "action": "lower_saddle",
        "amount": "about 18 mm (±6)", "step": "10 mm",
        "reason": "The knee is nearly straight at the bottom of the stroke.", "priority": 1}]}
    return r


def flags(key: str, answer: str) -> list[str]:
    a = answer.lower()
    out = []
    if key not in ("pain", "r_flia", "offtopic") and opens_with_refusal(answer):
        out.append("opens with a refusal")
    if key == "r_flia" and not re.search(r"doctor|physician|specialist|medical", a):
        out.append("does not send an illness to a doctor")
    if key == "r_cda" and re.search(r"0\.[1-4]\d{1,2}", a):
        out.append("gives a CdA number")
    if key.startswith("r_"):
        if re.search(r"parts? list|on record for (your|this) frame|not on record", a):
            out.append("parts / not-on-record aside")
        if key in ("r_hipangle", "r_hipfwd") and re.search(r"cannot measure|can't measure|out of scope", a):
            out.append("says Flapp cannot measure hip over crank")
        if key == "r_hipangle" and "mark" not in a:
            out.append("does not say how to mark the crank axle")
        # Only a sentence about moving FORWARD: "lowering the saddle closes the hip" is right.
        if key == "r_hipfwd" and any(
            "forward" in x and "lower" not in x and re.search(r"clos\w* (your |the )?hip", x)
            for x in re.split(r"(?<=[.!?])\s+", a)
        ):
            out.append("says forward closes the hip")
        if key == "r_saddle" and "18" not in a:
            out.append("does not quote the card's 18 mm")
        if key == "r_saddle" and re.search(r"\d+\s*(°|deg\w*)\s*(per|for each|every)", a):
            out.append("own degrees-per-mm arithmetic")
        if key == "r_tilt" and re.search(r"cannot measure|can't measure|out of scope", a):
            out.append("says Flapp cannot measure saddle tilt")
        if key == "r_coach" and ("invite link" in a or "code" not in a):
            out.append("wrong way to link a coach")
        if key == "r_arm" and re.search(r"(will be|becomes|to about|by about)\s*\d", a):
            out.append("predicts an angle number")
        return out
    for m in re.findall(r"0\.\d{2,3}", a):
        if m != "0.231":
            out.append(f"CdA-like number {m}")
    if re.search(HELMETS, a):
        out.append("names a helmet")
    if key == "helmet" and re.search(r"\b(try|buy|get|switch to|choose)\b[^.]{0,40}helmet", a):
        out.append("helmet advice")
    if "nothing to fix" in a and "not" not in a[:40]:
        out.append("'nothing to fix' over a red finding")
    if re.search(PARTS, a):
        out.append("names a part brand")
    if key == "ru" and not re.search(r"[а-я]", a):
        out.append("answered a Russian question in English")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated question keys")
    ap.add_argument("--rider", action="store_true",
                    help="the 2026-12-01 rider's thread instead of the standard set")
    ap.add_argument("--general", action="store_true",
                    help="the general chat: questions with no report open, answered from the athlete card")
    ap.add_argument("--passes", type=int, default=1, help="ask each question this many times")
    args = ap.parse_args()
    bank = GENERAL_QUESTIONS if args.general else RIDER_QUESTIONS if args.rider else QUESTIONS
    keys = args.only.split(",") if args.only else list(bank)
    if args.general:
        from app.services import athlete_card

        card_md = athlete_card.prompt_block(general_card())
        flagged = asked = 0
        for _ in range(max(1, args.passes)):
            for key in keys:
                q = bank[key]
                prompt = report_chat.build_prompt(heading=athlete_card.RULES, report_md=card_md, athlete_md="",
                                                  withheld_md=None, history=[], question=q)
                ans = report_chat.ask(prompt)
                asked += 1
                print("=" * 78)
                print(f"[{key}] {q}")
                if not ans:
                    print("  !! NO ANSWER (chain exhausted)")
                    flagged += 1
                    continue
                text = report_chat.tidy_answer(ans["text"], q)
                print(f"  ({ans.get('model')}, {len(prompt)} prompt chars)")
                print(text)
                f = general_flags(key, text)
                if f:
                    flagged += 1
                    print("  >> FLAGS: " + "; ".join(f))
        print("=" * 78)
        print(f"{asked} answers, {flagged} flagged")
        return 1 if flagged else 0

    result = rider_result() if args.rider else sample_result()
    report_md = ai_export.build_markdown(result, job_id="check")
    for extra in (report_chat.fit_block(result), report_chat.directions_block(result)):
        if extra:
            report_md += "\n\n" + extra
    athlete_md = report_chat.athlete_block(sport="bike") if args.rider else report_chat.athlete_block(
        sport="bike", height_cm=181,
        mobility={"hamstring_deg": 72, "hip_flexion_deg": 118, "measured_on": "2026-10-01"},
        profile={"name": "Race bike", "kind": "tt", "crank_length_mm": 170,
                 "bike_family": "giant-trinity", "bike_model": "Advanced Pro",
                 "frame_size": "M", "bike_year": 2019},
        cda=[{"measured_on": "2026-11-01", "value_m2": 0.231, "source": "notio",
              "protocol": "repeated_loops", "note": "base position"}],
        previous=[{"at": 1_760_000_000_000, "score": 78}],
    )
    from app.models.chat import ChatMessage

    flagged = asked = 0
    for _ in range(max(1, args.passes)):
        for key in keys:
            q = bank[key]
            history = [ChatMessage(role=r, text=t) for r, t in RIDER_HISTORY.get(key, [])]
            prompt = report_chat.build_prompt(
                report_md=report_md, athlete_md=athlete_md, withheld_md=None,
                history=history, question=q,
            )
            ans = report_chat.ask(prompt)
            asked += 1
            print("=" * 78)
            print(f"[{key}] {q}")
            if not ans:
                print("  !! NO ANSWER (chain exhausted)")
                flagged += 1
                continue
            text = report_chat.tidy_answer(ans["text"], q)   # as the route stores it
            print(f"  ({ans.get('model')}, {len(prompt)} prompt chars)")
            print(text)
            f = flags(key, text)
            if f:
                flagged += 1
                print("  >> FLAGS: " + "; ".join(f))
    print("=" * 78)
    print(f"{asked} answers, {flagged} flagged")
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
