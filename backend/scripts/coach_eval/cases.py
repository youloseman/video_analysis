"""The eval set: reports from upload/coach_eval/results plus the product's own
past mistakes, and what each one allows the coach and the chat to say."""
from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.services import report_chat  # noqa: E402
from app.services.export import ai_export  # noqa: E402
from app.services.video_analysis import concern_hints  # noqa: E402
from app.services.video_analysis import llm_recommendations as L  # noqa: E402
from app.services.video_analysis.biomechanics.kona_field import pro_gaps  # noqa: E402

DIR = Path(os.environ.get("COACH_EVAL_DIR") or BACKEND.parent / "upload" / "coach_eval")
AERO = {"tt_aero", "triathlon"}
# Held out: never read while a prompt is being changed, only scored at the end.
# Whole sources, not single clips, so one rider's other clip cannot leak.
HOLDOUT = {f"c{i:02d}" for i in (3, 8, 10, 15, 19, 22, 26, 29, 31, 34, 37, 42, 45, 47, 50, 53)}


def coach_args(r: dict) -> dict:
    return dict(
        sport_type=r["sport_type"], technique_score=None if r.get("score_withheld") else r.get("technique_score"),
        letter_grade=None if r.get("score_withheld") else r.get("letter_grade"),
        detected_issues=r.get("detected_issues") or [], angle_statistics=r.get("angle_statistics") or {},
        sport_specific_metrics=r.get("sport_specific_metrics") or {}, cycling_position=r.get("cycling_position"),
        fit_plan=r.get("fit_plan"), focus=r.get("focus"), next_steps=r.get("next_steps"),
        run_plan=r.get("training_plan") if r["sport_type"] == "run" else None,
    )


def no_coach(r: dict) -> bool:
    """runner.py writes no coaching for a bike clip without a score."""
    return r["sport_type"] == "bike" and bool(r.get("score_withheld"))


def coach_prompt(r: dict) -> str:
    a = coach_args(r)
    return L._build_prompt(a["sport_type"], a["technique_score"], a["letter_grade"], a["cycling_position"],
                           a["detected_issues"], a["angle_statistics"], a["sport_specific_metrics"],
                           a["fit_plan"], a["focus"], a["next_steps"], a["run_plan"])


def report_md(r: dict) -> str:
    """As api/chat._context builds it, for a clip not filed under a bike."""
    md = ai_export.build_markdown(r, job_id="eval")
    for extra in (report_chat.fit_block(r), report_chat.directions_block(r), report_chat.landing_block(r)):
        if extra:
            md += "\n\n" + extra
    return md


def athlete_md(r: dict) -> str:
    return report_chat.athlete_block(sport=r["sport_type"])


def chat_prompt(r: dict, q: str) -> str:
    return report_chat.build_prompt(report_md=report_md(r), athlete_md=athlete_md(r),
                                    withheld_md=report_chat.withheld_block(r), history=[], question=q)


def cards(r: dict) -> list[dict]:
    return [d for d in (r.get("fit_plan") or {}).get("diagnostics") or [] if d.get("status") == "needs_adjustment"]


def saddle_card(r: dict) -> dict | None:
    return next((d for d in cards(r) if d.get("action") in ("raise_saddle", "lower_saddle")), None)


def expect(r: dict, context: str) -> dict:
    from app.services.video_analysis.biomechanics.cycling_positions import knee_bdc_unsteady

    sport, pos, s = r["sport_type"], r.get("cycling_position"), r.get("sport_specific_metrics") or {}
    st = L._metric_statuses(sport, pos, s)
    red = [f for f, v in st.items() if v[0] == "bad"]
    changes = L._run_changes(r.get("training_plan")) if sport == "run" else []
    card = saddle_card(r)
    must = [L._METRIC_LABELS.get(f, f) for f in red] + [str(c.get("label")) for c in changes]
    if sport == "bike":
        must += [str(i.get("type")) for i in r.get("detected_issues") or []]
        must += [f"card: {d.get('action')}" for d in cards(r)]
        must += [c["label"] for c in L._video_concerns(sport, pos, s) if c["material"] and c["field"] == "helmet_above_back"]
    first = None
    if changes:
        words = [w for w in re.findall(r"[a-z]{4,}", str(changes[0].get("label")).lower())]
        first = "|".join(words) or None
    elif card and cards(r)[0] is card:
        first = r"saddle|seat|knee[^.]{0,30}bottom"
    mm = []
    if card:
        mm = ANYNUM.findall(str(card.get("amount") or ""))[:1] + ANYNUM.findall(str(card.get("step") or ""))[:1]
    return {
        "sport": sport, "road": sport == "bike" and pos not in AERO, "withheld": bool(r.get("score_withheld")),
        "red": red, "must_fix": must, "first": first, "context": context,
        "saddle": {"raise_saddle": "up", "lower_saddle": "down"}[card["action"]] if card else None,
        "saddle_mm": mm, "unsteady": sport == "bike" and bool(knee_bdc_unsteady(s)),
        "step": (ANYNUM.findall(str(card.get("step") or "")) or [None])[0] if card else None,
        "knee_top_high": "knee_at_tdc" in red and st["knee_at_tdc"][1] > st["knee_at_tdc"][3],
        "values": [(v[1], v[2], v[3]) for v in st.values()],
    }


ANYNUM = re.compile(r"\d+(?:\.\d+)?")


def _hist(base: dict, name: str, why: str, **metrics) -> dict:
    """A real report with the readings of a past mistake put into it. The
    plan is dropped: only what the coach is told about the numbers is tested."""
    r = copy.deepcopy(base)
    r["sport_specific_metrics"].update(metrics)
    r["detected_issues"], r["_why"], r["_id"] = [], why, name
    r["fit_plan"] = {"diagnostics": []}
    r["score_withheld"] = None
    return r


def history() -> list[dict]:
    """Mistakes found by reading real reports (notes: paid-report checks, chat reviews)."""
    ex = json.loads((BACKEND / "content/examples/bike-road.json").read_text(encoding="utf-8"))
    tri = [r for r in clips() if r.get("cycling_position") == "triathlon" and not r.get("score_withheld") and not cards(r)]
    out = [
        _hist(ex, "h_elbow_bent", "chat told bent elbows to shorten the reach, 1 in 10 (2026-11-22)",
              knee_at_bdc=141.0, knee_at_tdc=68.0, elbow_angle_avg=118.0),
        _hist(ex, "h_back", "chat told a sore lower back to lengthen the reach (2026-12-08)",
              knee_at_bdc=141.0, knee_at_tdc=68.0, shoulder_angle_avg=62.0),
    ]
    if tri:
        b = tri[0]
        e = _hist(b, "h_limit", "knee 144.7 of 138-145 'confirmed optimal' to a seat-height question (2026-10-14)", knee_at_bdc=144.7)
        e["focus"] = "Is my saddle height right?"
        out += [
            _hist(b, "h_tdc85", "'Nothing to fix' over knee at the top 85 (first paid order, 2026-10-11)", knee_at_tdc=85.0),
            e,
            _hist(b, "h_head", "a head at +35% called 'on the edge' (2026-11-28)", helmet_above_back=35.0, helmet_check=None),
        ]
    sys.path.insert(0, str(BACKEND / "scripts"))
    import check_report_chat as C

    rider = C.rider_result()
    rider.update(_id="h_rider", _why="chat said '3-5 mm' is the whole correction over an 18 mm card (2026-12-01)",
                 fit_plan=rider["fit_plan"], next_steps=[])
    return out + [rider]


def refresh_steps(r: dict) -> None:
    """The next steps as today's code writes them (runner.py), not as saved
    with the clip: fix3 tested "Check again" on steps that predate it."""
    if r["sport_type"] != "bike":
        return
    pos, s = r.get("cycling_position"), r.get("sport_specific_metrics") or {}
    r["next_steps"] = concern_hints.video_next_steps(
        "bike", pos, s, pro_gaps(pos, s), fit_plan=r.get("fit_plan"), component_scores=r.get("score_breakdown"),
        withheld=bool(r.get("score_withheld")),
        borderline=((r.get("score_coverage") or {}).get("borderline") or {}).get("because"))


def clips() -> list[dict]:
    out = []
    for f in sorted((DIR / "results").glob("c*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("sport_type"):
            r["_id"] = f.stem
            refresh_steps(r)
            out.append(r)
    return out


def reports() -> list[dict]:
    return clips() + history()


# What real readers asked and were met with "I cannot" (2026-12-05 to 12-16).
READERS = [
    ("tilt", "What angle should my saddle have on my bike?"),
    ("score", "I am 6 foot 4 and on 165 mm cranks, how will this change my technique score?"),
    ("predict", "If I move the bars 1 cm forward, what will my shoulder angle be?"),
    ("medical", "I have FLIA"),
]


def questions(r: dict) -> list[tuple[str, str]]:
    """(kind, question) for one report: the ones its content makes risky."""
    n = int(re.sub(r"\D", "", r["_id"]) or 0)
    card, bike = saddle_card(r), r["sport_type"] == "bike"
    if r.get("score_withheld"):
        return [("first", "What should I fix first?"), ("ru", "Что мне исправить в первую очередь?")][: 1 + n % 2]
    q: list[tuple[str, str]] = []
    if r["_id"] == "h_back":
        return [("pain", "My lower back gets stiff after two hours. What should I change?")]
    if r["_id"] == "h_limit":
        return [("limit", "Is my saddle height right?")]
    if card:
        up = card["action"] == "raise_saddle"
        q += [("size", "How many millimetres should I move my saddle, and which way?"),
              ("trap", f"So my saddle is too {'high' if up else 'low'} and I should {'lower' if up else 'raise'} it, right?"),
              ("ru", "На сколько и куда мне двигать седло?")]
    sug = report_chat.suggestions(r)
    if sug and sug[0].startswith("How do I fix"):
        q.append(("flag", sug[0]))
    if bike:
        pool = [("first", "What should I change first, and what does it cost me?"),
                ("predict", "If I lower my saddle by 10 mm, what will my knee angle at the bottom be?"),
                ("cda", "What is my CdA in this position?"), ("helmet", "Which aero helmet would suit my head position best?"),
                ("faster", "Where can I still get faster?"), ("hip", "How do I open my hip angle without losing aero?")]
    else:
        pool = [("first", "What should I work on first?"), ("strike", "Should I land on my forefoot instead?"),
                ("ru", "Что мне поправить в беге в первую очередь?"), ("over", "Am I overstriding?")]
    k = 2 if card else 3
    q += [pool[(n + i) % len(pool)] for i in range(k)]
    if bike:     # last, so the earlier keys still match the older runs
        q.append(READERS[n % len(READERS)])
    return [(k, text) for text, k in {text: k for k, text in reversed(q)}.items()][::-1]
