"""Every reading outside its band, with what to check -- under every coach report.

The first paid Coach Notes order (2026-10-11) arrived on a report whose AI
coach had written that the knee at the top of the stroke (85, band 60-72) and
the pelvic ratio (4.9, band 2-4) sat outside their bands -- and then headed the
section "Nothing to fix". An athlete looking for room to improve was told there
was none, beside a table showing two red rows.

The model may choose what leads. It does not get to choose what the athlete
sees: this list is built from the same per-metric statuses as the results
table, after the model has written, so no prompt wording can talk it away.

A hint says what usually causes the reading and what to check or try first. It
is not a diagnosis -- 2D pose numbers are good to a few degrees -- and where the
honest answer is "this is often deliberate", it says so.
"""
from __future__ import annotations

import re
from typing import Any

from app.services.video_analysis.biomechanics.kona_field import past_the_field

# (field, side) -> what to check. Field names are the summary fields served by
# reference_bands(); photo keys are mapped onto them in photo_field().
_HINTS: dict[tuple[str, str], str] = {
    # --- bike -------------------------------------------------------------
    ("knee_at_bdc", "high"): (
        "The saddle may be a touch high. Lower it 3-5 mm, ride 30 minutes and "
        "re-film. Hips rocking on the saddle or toes pointing down hard at the "
        "bottom are the tell-tales."
    ),
    ("knee_at_bdc", "low"): (
        "The saddle may be low, which loads the front of the knee. Raise it "
        "3-5 mm at a time and re-film after each change."
    ),
    ("knee_at_tdc", "high"): (
        "The knee does not close much at the top. The usual causes are short "
        "cranks (often a deliberate choice on a TT bike) or a saddle on the high "
        "side. If the knee at the bottom also sits at the top of its band, try "
        "the saddle 3-5 mm lower first. On cranks of 165 mm or shorter this "
        "reading is expected and not a fault."
    ),
    ("knee_at_tdc", "low"): (
        "The knee closes tightly at the top of the stroke. Check the saddle is "
        "not low first; if saddle height is right, shorter cranks are the usual "
        "fix."
    ),
    ("hip_at_tdc", "low"): (
        "The hip closes hard at the top of the stroke, which costs power and "
        "can pinch. Shorter cranks open it without moving the bars (check the "
        "saddle height after the swap); raising the front a little does too. "
        "On a TT bike moving the saddle forward is the usual first step; on a "
        "road bike it puts more weight on your hands. One change at a time."
    ),
    ("trunk_angle_avg", "low"): (
        "A very low torso is fast but hard to hold. Test it: can you breathe "
        "and hold race power in it for as long as your race lasts? If not, "
        "raise the front 5-10 mm."
    ),
    ("trunk_angle_avg", "high"): (
        "A tall torso costs speed. If you are comfortable, lower the front "
        "5-10 mm at a time and re-check that the hip angle stays in its band."
    ),
    ("shoulder_angle_avg", "low"): (
        "Elbows sit behind the shoulders. That is often a deliberate choice; if "
        "your neck or shoulders tire, move the arm support forward 1-2 cm."
    ),
    ("shoulder_angle_avg", "high"): (
        "The arms reach well forward, which loads the neck and shoulders. "
        "Bring the arm support or bars back 1-2 cm."
    ),
    ("elbow_angle_avg", "low"): (
        "Elbows are tightly bent, which usually means the reach is short. Check "
        "the reach before anything else."
    ),
    ("elbow_angle_avg", "high"): (
        "The elbow is more open than almost every Kona pro rode it (median 84°). "
        "It usually opens when the forearms sit flat: tilting the extensions up "
        "closes it. Check the shoulder angle stays in its band after."
    ),
    ("forearm_tilt_avg", "high"): (
        "The forearms tilt steeply up. Check it is legal under your race's "
        "rules, and that the shoulders stay relaxed rather than shrugged."
    ),
    ("forearm_tilt_avg", "low"): (
        "The forearms are close to flat. A few degrees of upward tilt often "
        "lets the head and shoulders drop. Optional, and worth testing."
    ),
    ("pelvic_ratio", "high"): (
        "The torso is low compared with how far the hip closes, so you get low "
        "mostly by rolling the pelvis forward or rounding the back. If the "
        "saddle nose is uncomfortable, a split-nose saddle or the nose 1-2 deg "
        "down usually helps."
    ),
    ("pelvic_ratio", "low"): (
        "The hip closes a lot for how low the torso is, which usually means the "
        "pelvis sits upright. Rolling it forward (saddle nose 1-2 deg down, or a "
        "split-nose saddle) opens the hip."
    ),
    ("helmet_above_back", "high"): (
        "The head sits higher above the back than 28 of the 31 Kona pros. "
        "Lowering the head a little cuts drag; lowering only the eyes to the "
        "ground adds it. Keep looking up the road."
    ),
    ("helmet_above_back", "low"): (
        "The head sits lower than any pro we measured. It only pays if you can "
        "still see the road without lifting the head every few seconds."
    ),
    # --- run --------------------------------------------------------------
    ("cadence_spm", "low"): (
        "Try about 5% more steps per minute with a metronome, in short blocks. "
        "It usually shortens an overstride too."
    ),
    ("cadence_spm", "high"): (
        "A high cadence is rarely a problem. It is only worth a look if your "
        "stride feels choppy at easy pace."
    ),
    ("trunk_lean_avg", "low"): (
        "You run very upright. A slight forward lean from the ankles, not the "
        "waist, helps."
    ),
    ("trunk_lean_avg", "high"): (
        "You lean well forward, usually from the waist. Run tall and lean from "
        "the ankles."
    ),
    ("vertical_oscillation_cm", "high"): (
        "You bounce: energy goes up instead of forward. Think 'run quiet', with "
        "slightly quicker steps."
    ),
    ("vertical_oscillation_cm", "low"): (
        "A very flat stride is usually fine; at easy pace it can mean "
        "shuffling."
    ),
    ("overstride_ratio", "high"): (
        "The foot lands well ahead of the body, which brakes each step. A "
        "slightly higher cadence and landing under the hips fix it."
    ),
    # A running photo at touchdown: the shin leaning back is the reach.
    ("shin_angle", "low"): (
        "The foot lands out in front of the knee, which brakes each step. A "
        "slightly quicker cadence brings it back under you."
    ),
    ("ground_contact_ms", "high"): (
        "Long ground contact. Short plyometrics (pogo hops, skipping) shorten "
        "it over a few weeks."
    ),
}

_DEFAULT_HINT = (
    "Re-film to confirm before changing anything. If it repeats, it is worth a "
    "closer look."
)

# Units printed after a value; pelvic ratio and overstride are ratios.
_UNITS = {
    "pelvic_ratio": "",
    "overstride_ratio": "",
    "cadence_spm": " spm",
    "vertical_oscillation_cm": " cm",
    "ground_contact_ms": " ms",
    "flight_time_ms": " ms",
    "helmet_above_back": "%",
}


# "Arm support" and "elbows behind the shoulders" describe aero pads. On the
# hoods the same closed angle is a question of reach.
_ROAD_HINTS: dict[tuple[str, str], str] = {
    ("shoulder_angle_avg", "low"): (
        "The arms sit close to the torso, which usually means a short reach or "
        "a low front end. If your neck or shoulders tire, try a stem about 10 mm "
        "longer."
    ),
    ("shoulder_angle_avg", "high"): (
        "The arms reach well forward, which loads the neck and shoulders. Try a "
        "stem about 10 mm shorter."
    ),
    ("elbow_angle_avg", "high"): (
        "Arms are close to straight: the reach may be long, or you are locking "
        "out. Soften the elbows; if you cannot, shorten the reach."
    ),
}


# A bike reading at the edge of its band, or just past it within tolerance: what
# to watch for, and the change only if it shows. The hints above are written for
# a reading to fix, so "Raise it 3-5 mm" stood under "change nothing on the
# bike" on the same page (Artur, 2026-12-16). Not listed: the hint already
# waits for a sign ("if your neck or shoulders tire").
_WATCH: dict[tuple[str, str], str] = {
    ("knee_at_bdc", "low"): (
        "A saddle on the low side loads the front of the knee: if it aches "
        "there, or the next clip reads outside the band, raise the saddle {saddle} and film again."
    ),
    ("knee_at_bdc", "high"): (
        "Watch for hips rocking on the saddle or toes pointing down hard at "
        "the bottom: if you see either, or the next clip reads outside the band, lower the saddle "
        "{saddle} and film again."
    ),
    ("knee_at_tdc", "high"): (
        "Usually short cranks, often a deliberate choice: on 165 mm or shorter it is expected. On "
        "longer cranks see what the next clip reads before touching the bike."
    ),
    ("knee_at_tdc", "low"): (
        "Watch for pressure at the front of the knee at the top of the "
        "stroke: if it shows, check the saddle is not low first. Shorter cranks open it too."
    ),
    ("hip_at_tdc", "low"): (
        "Watch for a pinch at the front of the hip, or power that fades when "
        "you stay low: if either shows, move the saddle 3-5 mm forward first. Shorter cranks open "
        "the hip too."
    ),
    ("trunk_angle_avg", "high"): (
        "Comfortable, and a little slower. If you want the speed, lower the front 5 mm at a time "
        "and check that the hip angle stays in its band."
    ),
    ("shoulder_angle_avg", "high"): (
        "Watch for a tired neck or shoulders: if they tire first, bring the arm support back 1 cm."
    ),
    ("elbow_angle_avg", "low"): (
        "Watch for a cramped upper body or knees close to the elbows: if you feel it, the reach is "
        "short, and one step longer opens the elbow."
    ),
    ("elbow_angle_avg", "high"): (
        "Watch for sliding forward or reaching for the extensions: if you do, tilt the extensions up "
        "a little, which closes the elbow."
    ),
}
_ROAD_WATCH: dict[tuple[str, str], str] = {
    ("hip_at_tdc", "low"): (
        "Watch for a pinch at the front of the hip, or power that fades in "
        "the drops: if either shows, add one 5 mm spacer under the stem. Shorter cranks open the "
        "hip too."
    ),
    ("shoulder_angle_avg", "high"): (
        "Watch for a tired neck or shoulders: if they tire first, try a stem about 10 mm shorter."
    ),
    ("elbow_angle_avg", "low"): (
        "Watch for a cramped upper body: if you feel it, try a stem about 10 mm longer."
    ),
    ("elbow_angle_avg", "high"): _ROAD_HINTS[("elbow_angle_avg", "high")],
}


def borderline_saddle_mm(summary: dict[str, Any] | None) -> int | None:
    """The saddle step for a knee at the bottom just past its band, or None."""
    mm = ((summary or {}).get("saddle_estimate") or {}).get("to_band_mm")
    if not isinstance(mm, (int, float)) or abs(mm) < 2:
        return None
    return max(5, int(round(abs(mm) / 5.0)) * 5)


def for_watching(concerns: list[dict[str, Any]], road: bool = False,
                 saddle_mm: int | None = None) -> list[dict[str, Any]]:
    """Readings that are no fault say what to watch for, not what to change."""
    texts = {**_WATCH, **(_ROAD_WATCH if road else {})}
    saddle = f"about {saddle_mm} mm" if saddle_mm else "3-5 mm"
    return [c if c["material"] or (c["field"], c["side"]) not in texts
            else {**c, "hint": texts[(c["field"], c["side"])].format(saddle=saddle)}
            for c in concerns]


def hint_for(field: str, side: str) -> str:
    return _HINTS.get((field, side), _DEFAULT_HINT)


def for_road(concerns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The checklist as a rider without pads or extensions should read it."""
    return [{**c, "hint": _ROAD_HINTS.get((c["field"], c["side"]), c["hint"])}
            for c in concerns]


def for_saddle_card(concerns: list[dict[str, Any]], card: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The checklist beside a saddle card: the card's move, in the card's size.

    The hints are written without the plan, so "Lower it 3-5 mm" sat under a
    card asking for 37 mm, 20 of them first, in 9 of 10 reports with a saddle
    card (2026-12-15)."""
    if not card:
        return concerns
    up = card.get("action") == "raise_saddle"
    move = re.sub(r"(\d)mm", r"\1 mm", str(card.get("step") or card.get("amount") or "one small step"))
    hints = {
        ("knee_at_bdc", "low" if up else "high"): (
            f"{'Raise' if up else 'Lower'} the saddle {move}{' first' if card.get('step') else ''}, ride on it, "
            "then film again: the next clip shows how far the knee moved and what is left."),
        ("knee_at_tdc", "high"): (
            "The knee does not close much at the top, and a higher saddle opens it a little more. Set the knee at "
            "the bottom first, then re-check this one. On cranks of 165 mm or shorter it is expected and not a "
            "fault." if up else
            "The knee does not close much at the top. The lower saddle brings this down too: re-check it on the "
            "next clip before changing anything else."),
        ("knee_at_tdc", "low"): (
            "The knee closes tightly at the top of the stroke. The higher saddle opens it too: re-check it on the "
            "next clip." if up else
            "The knee closes tightly at the top of the stroke, and a lower saddle closes it a little more. Shorter "
            "cranks open it."),
    }
    return [{**c, "hint": hints.get((c["field"], c["side"]), c["hint"])} for c in concerns]


_FIX_SECTION = re.compile(r"(?P<head>\*\*\s*Fix first\s*\*\*:?)(?P<body>[\s\S]*?)(?=\n\s*\*\*[^*\n]+\*\*|\Z)", re.I)


def with_first_step(report: str, card: dict[str, Any] | None) -> str:
    """The card's first step, wherever the coach wrote only the whole move.

    "Lower your saddle by approximately 37 mm" is eight rides of change in one
    sentence; the card makes 20 mm of it first (saddle_estimate.first_step_mm).
    The prompt asks for the step; this is what holds when the model forgets."""
    step = re.search(r"\d+", str((card or {}).get("step") or ""))
    total = re.search(r"\d+", str((card or {}).get("amount") or ""))
    if not step or not total or step.group() == total.group():
        return report
    whole = re.compile(rf"(?<![\d.]){total.group()}\s?mm\b")
    part = re.compile(rf"(?<![\d.]){step.group()}\s?mm\b")

    def fix(m: re.Match[str]) -> str:
        body = m.group("body")
        if part.search(body) or not whole.search(body):
            return m.group(0)
        lines = body.split("\n")
        i = next(k for k, line in enumerate(lines) if whole.search(line))
        lines[i] = lines[i].rstrip().rstrip(".") + f". Make the first {step.group()} mm, ride on it, then film again before the rest."
        return m.group("head") + "\n".join(lines)

    report = _FIX_SECTION.sub(fix, report, count=1)
    m = _NEXT_SESSION_SECTION.search(report)
    if m and whole.search(m.group("body")) and not part.search(m.group("body")):
        body = re.sub(rf"(?:(?:about|around|roughly|approximately|≈)\s*)?{whole.pattern}", f"the first {step.group()} mm", m.group("body"))
        report = report[:m.start("body")] + body + report[m.end("body"):]
    return report


def unit_for(field: str) -> str:
    return _UNITS.get(field, "°")


def photo_field(sport: str, key: str, entry: dict[str, Any]) -> str:
    """The summary field a photo row stands for, so it gets the same hint."""
    if sport != "bike":
        return key
    if key == "knee":
        return "knee_at_tdc" if entry.get("phase") == "tdc" else "knee_at_bdc"
    if key == "hip":
        return "hip_at_tdc"
    return {
        "trunk": "trunk_angle_avg", "elbow": "elbow_angle_avg",
        "shoulder": "shoulder_angle_avg", "forearm_tilt": "forearm_tilt_avg",
    }.get(key, key)


def concern(field: str, label: str, value: float, lo: float | None,
            hi: float | None, material: bool) -> dict[str, Any]:
    side = "high" if hi is not None and value > hi else "low"
    return {"field": field, "label": label, "value": value, "lo": lo, "hi": hi,
            "side": side, "material": material, "hint": hint_for(field, side)}


def _num(v: float, unit: str = "") -> str:
    """Degrees whole, as the coach writes them (15.5 above 15 was one forearm
    read as two, Gona 2026-11-10); a ratio or a length keeps its tenth."""
    if unit == "°":
        return f"{v:.0f}"
    return f"{v:.1f}".rstrip("0").rstrip(".")


def _line(c: dict[str, Any]) -> str:
    unit = unit_for(c["field"])
    value = _num(c["value"], unit)
    if c["lo"] is None and c["hi"] is not None:
        band = f"up to {_num(c['hi'], unit)}{unit}"
    elif c["lo"] < 0:
        # A signed band: "-10-20°" read as a typo. Both ends and the value
        # carry their sign.
        band = f"{c['lo']:+g}{unit} to {c['hi']:+g}{unit}"
        value = (f"{c['value']:+.0f}" if unit == "°"
                 else f"{c['value']:+.1f}".rstrip("0").rstrip("."))
    else:
        band = f"{_num(c['lo'], unit)}-{_num(c['hi'], unit)}{unit}"
    where = ("outside the band" if c["material"] else
             f"inside the band, {'near' if c.get('near') else 'at'} its "
             f"{'upper' if c['side'] == 'high' else 'lower'} limit"
             if c.get("edge") else "on the edge of the band")
    return (f"- **{c['label']}**: {value}{unit} vs {band}, {where}. "
            f"{c['hint']}")


def _gap_line(g: dict[str, Any]) -> str:
    unit = unit_for(g["field"])
    where = "below" if g["side"] == "low" else "above"
    # Past the field on its admired side (flatter, lower): nothing to move
    # toward, so the line must not point back at the pros.
    aim = ("Not a fault, and nothing to chase further: the question is whether you can hold it."
           if past_the_field(g) else
           "Not a fault; the field is where the next gain usually is.")
    return (f"- **{g['label']}**: {_num(g['value'], unit)}{unit}, inside its band but {where} "
            f"every one of the {g['n']} Kona pros ({_num(g['lo'], unit)}-{_num(g['hi'], unit)}{unit}, "
            f"median {_num(g['median'], unit)}{unit}). {aim} {hint_for(g['field'], g['side'])}")


def worth_a_look(concerns: list[dict[str, Any]], gaps: list[dict[str, Any]] = ()) -> str:
    """The checklist section: clearly-out readings first, edges, then the
    readings inside their band but outside the Kona field. '' when clean."""
    ordered = sorted(concerns, key=lambda c: not c["material"])
    seen = {c["field"] for c in concerns}
    lines = [_line(c) for c in ordered] + [_gap_line(g) for g in gaps if g["field"] not in seen]
    if not lines:
        return ""
    return "**Worth a look**\n" + "\n".join(lines)


# Framing verdicts the clip's tracking report files (tracking_stability.framing).
_SMALL_FRAMING = ("small", "tiny")


_VERB = {"raise_saddle": "Raise", "lower_saddle": "Lower"}


_BORDERLINE_ROW = {
    "knee_bdc": "The knee at the bottom of the stroke", "knee_tdc": "The knee at the top of the stroke",
    "hip_tdc": "The hip at the top of the stroke", "trunk_angle": "The trunk angle",
    "elbow_angle": "The elbow angle", "shoulder_angle": "The shoulder angle",
    "forearm_tilt": "The forearm tilt", "helmet_above_back": "The helmet height",
}


# When a position that needs no change is looked at again (Artur, 2026-12-16).
_AFTER_A_CHANGE = ("right after a change of shoes, cleats, saddle, pedals, cranks, stem or bars, or if something "
                   "starts to hurt")
_JUST_OUTSIDE = "Just outside its range: film once more"
BIKE_CHECK_AGAIN = f"every 4-6 weeks, and {_AFTER_A_CHANGE}."


def _bike_borderline_step(rows: list[str], summary: dict[str, Any]) -> dict[str, str]:
    """A clean plan under a score held at 95 or 92 (technique_scorer
    .cycling_borderline_components): the row just outside its range, and the
    move if a second clip reads it there too. Not a change from this clip
    alone: Artur's crank test put two clips of one setup up to 7 deg apart on
    the knee at the bottom, 0.8 at the median."""
    first = rows[0]
    name = _BORDERLINE_ROW.get(first, first.replace("_", " ").capitalize())
    also = f" ({len(rows) - 1} more just outside too)" if len(rows) > 1 else ""
    move = "that is the first thing to change"
    step = borderline_saddle_mm(summary) if first == "knee_bdc" else None
    if step:
        up = summary["saddle_estimate"]["to_band_mm"] > 0
        move = f"{'raise' if up else 'lower'} the saddle about {step} mm, ride on it and film once more"
    return {"key": "refilm", "title": _JUST_OUTSIDE,
            "text": f"{name} reads just outside its range{also}, by about as much as two clips of "
                    f"the same setup can differ. Film again the same way: if it reads outside "
                    f"again, {move}.",
            "short": f"film once more on your next ride, the same way: {name[0].lower()}{name[1:]} reads just "
                     f"outside its range, and one clip cannot settle that. Then {BIKE_CHECK_AGAIN}"}


def _bike_refilm(fit_plan: dict[str, Any] | None,
                 component_scores: dict[str, Any] | None = None,
                 borderline: list[str] | None = None,
                 summary: dict[str, Any] | None = None) -> dict[str, str] | None:
    """The bike's last step, from the fit plan beside it (Artur, 2026-12-01).

    It was "Change one thing, then film again" on every clip, under a plan
    that said nothing needed changing. With a change to make it names the
    first move and what the next clip will show; with none, when to look
    again. None when there is no plan to read (the generic step stands).
    """
    if fit_plan is None:
        return None
    diags = sorted((d for d in fit_plan.get("diagnostics") or []
                    if d.get("status") == "needs_adjustment"),
                   key=lambda d: d.get("priority") or 99)
    # The fit plan covers saddle and bars, not every graded angle: an elbow out
    # of its band sat under "Nothing to change on the bike now" while the
    # verdict above said "Stem +10 mm" (the road sample, Artur 2026-12-02). A
    # graded component below full marks is a change to make.
    # A row just outside its range is below full marks too, and is not one:
    # "Change one thing" stood under a coach saying change nothing (2026-12-16).
    off = any(isinstance(v, (int, float)) and v < 99.5
              for k, v in (component_scores or {}).items() if k not in (borderline or ()))
    if not diags and off:
        return None
    if not diags and borderline:
        return _bike_borderline_step(list(borderline), summary or {})
    if not diags:
        return {"key": "refilm", "title": "Film again in 4-6 weeks",
                "text": "Nothing to change on the bike now. Film again in 4-6 weeks to check the "
                        f"position still suits you as your form changes, and {_AFTER_A_CHANGE}.",
                "short": BIKE_CHECK_AGAIN}
    first = diags[0]
    verb = _VERB.get(str(first.get("action")))
    if first.get("component") == "saddle_height" and verb:
        move = first.get("step") or first.get("amount") or "5 mm"
        lead = f"{verb} the saddle {move}{' to start' if first.get('step') else ''}"
        return {"key": "refilm", "title": "Change one thing, then film again",
                "text": f"{lead}, ride on it, then film again from the same side with the same "
                        "framing: History puts the two clips side by side, so you see how far the "
                        "knee moved and what is left."}
    return {"key": "refilm", "title": "Change one thing, then film again",
            "text": "Make the first change on the list, ride on it, then film again from the same "
                    "side with the same framing: History puts the two clips side by side, so you "
                    "see what moved and what is left."}


def _run_refilm(component_scores: dict[str, Any] | None,
                run_changes: list[dict[str, Any]] | None = None) -> dict[str, str] | None:
    """A run with every graded reading in its band is not told to change a cue
    (the run sample, 99/A, read "Change one thing" under "Every graded reading
    is in range", Artur 2026-12-02). Stride stability is how alike the strides
    are, not a cue to change, so it does not count. None: the generic step.

    A ranked plan (run_changes) decides instead of the scores when there is
    one: a 100 can still land 0.39 leg lengths in front with the heel, because
    overstride is shown and not graded (IMG_4258, 2026-12-09)."""
    if run_changes is not None:
        if not run_changes:
            return {"key": "refilm", "title": "Film again in 4-6 weeks",
                    "text": "Nothing to change at this pace. Film again in 4-6 weeks, from the "
                            "same side with the same framing, at race pace or at the end of a long "
                            "run, or sooner after new shoes or if something starts to hurt: "
                            "History puts the two clips side by side."}
        first = run_changes[0]
        weeks = (first.get("check") or {}).get("after_weeks") or first.get("weeks") or 3
        return {"key": "refilm", "title": f"Work on the list, film again in {weeks} weeks",
                "text": (f"Start with {str(first.get('label') or 'the first change').lower()}, "
                         "the top of the list, and keep the rest going alongside. "
                         if len(run_changes) > 1 else
                         f"Work on {str(first.get('label') or 'the change').lower()} with the drill. ")
                        + "Then film again from the same side with the same framing, at the same "
                          "pace: History puts the two clips side by side, so you see what moved."}
    if not component_scores:
        return None
    cues = {k: v for k, v in component_scores.items()
            if k != "phase_stability" and isinstance(v, (int, float))}
    if not cues or any(v < 99.5 for v in cues.values()):
        return None
    return {"key": "refilm", "title": "Film again in 4-6 weeks",
            "text": "Nothing to change in this stride now. Film again in 4-6 weeks, from the "
                    "same side with the same framing, or sooner after new shoes, a block of "
                    "speed work or if something starts to hurt: History puts the two clips "
                    "side by side."}


def _band_of(field: str, cycling_position: str | None) -> tuple[float, float] | None:
    """The graded band a Kona-field reading sits in, or None when it has none."""
    if field == "helmet_above_back":
        from app.services.video_analysis.biomechanics.head_silhouette import KONA_PRO_FREE_UP_TO

        return (-100.0, float(KONA_PRO_FREE_UP_TO))
    from app.services.video_analysis.biomechanics.cycling_positions import get_cycling_reference

    band = get_cycling_reference(cycling_position).get(field.removesuffix("_avg"))
    return (float(band[0]), float(band[1])) if band else None


def _inside_band(gap: dict[str, Any], cycling_position: str | None) -> bool:
    band = _band_of(gap["field"], cycling_position)
    return band is None or band[0] <= gap["value"] <= band[1]


BIKE_WITHHELD_REFILM = {
    "key": "refilm", "title": "Film again",
    "text": "This clip was not scored, so there is nothing on it to change the bike by. Film "
            "5-10 seconds of steady pedalling in your riding position, side-on, and upload "
            "that: the report then says what to change and by how much."}
# The torso and arms were read and their cards stand (legs_unread.py): only the
# saddle waits for a better clip.
BIKE_LEGS_REFILM = {
    "key": "refilm", "title": "Film again for the saddle",
    "text": "The saddle height needs the near leg in full view through every pedal stroke. Film "
            "5-10 seconds of steady pedalling, side-on, in steady light, with the phone still "
            "and you filling most of the picture."}


def video_next_steps(
    sport: str, cycling_position: str | None, summary: dict[str, Any],
    gaps: list[dict[str, Any]] = (), fit_plan: dict[str, Any] | None = None,
    component_scores: dict[str, Any] | None = None,
    run_changes: list[dict[str, Any]] | None = None,
    withheld: bool = False,
    borderline: list[str] | None = None,
    withheld_reason: str | None = None,
) -> list[dict[str, str]]:
    """Where to go from this clip, whatever the score (the photo has its own).

    A clean clip used to end the report at "Nothing to fix". What the capture
    limited, what sits outside the pro field, and what to film next, in the
    order a fitter would take them.
    """
    steps: list[dict[str, str]] = []
    framing = ((summary.get("tracking_stability") or {}).get("framing") or {}).get("verdict")
    # No helmet step: from the side the helmet's type cannot be told, and
    # "film in your race helmet" reached riders already wearing one (a Coach
    # Notes client and a 1-star review, 2026-10-14).
    if framing in _SMALL_FRAMING:
        steps.append({"key": "framing", "title": "Hold the phone sideways" if sport == "run" else "Fill the frame",
                      "text": "You are small in the picture, and at that size the two legs are a few "
                              "pixels apart. Running past the camera, a phone held sideways has you "
                              "about 1.8 times taller on the same stretch of track. Otherwise stand "
                              "closer, as long as a whole stride stays in shot."
                      if sport == "run" else
                              "You are small in the picture, and at that size the two legs are a few "
                              "pixels apart. Film closer, or zoom in so you span most of the height: "
                              "it does more for accuracy than any other change."})
    if withheld and sport == "bike":
        # A clip the gate refused to score has no fit to compare with the pros
        # and no change to start with (IMG_7140, 2026-12-10: "Inside the bands,
        # but outside the whole pro field: trunk angle 41").
        from app.services.video_analysis.biomechanics.legs_unread import REASON

        steps.append(dict(BIKE_LEGS_REFILM if withheld_reason == REASON else BIKE_WITHHELD_REFILM))
        return steps
    # A reading short of the field AND outside its band is a fault, not "where
    # the next gain is": the band and the fit plan speak for it. Past the field
    # (flatter or lower than every pro) stays, whatever the band says.
    gaps = [g for g in gaps if past_the_field(g) or _inside_band(g, cycling_position)]
    if gaps:
        def _part(g: dict[str, Any]) -> str:
            unit = unit_for(g["field"])
            return (f"{g['label'].lower()} {_num(g['value'])}{unit} against {_num(g['lo'])}-"
                    f"{_num(g['hi'])}{unit} for all {g['n']} of them")
        # Two kinds of gap, two different things to say: short of the field
        # (the next gain is toward it) and past it on the low side (a flatter
        # torso or a lower head than any pro: moving "toward the field" would
        # mean sitting up).
        short = [g for g in gaps if not past_the_field(g)]
        past = [g for g in gaps if past_the_field(g)]
        listed = short or past
        lead = ("Inside the bands, but outside the whole pro field: "
                if all(_inside_band(g, cycling_position) for g in listed)
                else "Outside the whole pro field: ")
        text = lead + "; ".join(map(_part, listed)) + "."
        if short:
            text += (" Not a fault, and not a target (the pros built up to these over years), "
                     "but it is where your next gain most likely is: move toward it in small "
                     "steps and keep what you can hold.")
            if past:
                text += " You are also lower than every pro: " + "; ".join(map(_part, past)) + "."
        if past:
            text += (" Lower than the whole field is not a fault and not a gain to chase "
                     "further: check that you can breathe, make race power and see the road "
                     "there for as long as your race lasts.")
        steps.append({"key": "pros", "title": "Where the Kona pros sit", "text": text})
    own = (_bike_refilm(fit_plan, component_scores, borderline, summary) if sport == "bike"
           else _run_refilm(component_scores, run_changes))
    steps.append(own or {"key": "refilm", "title": "Change one thing, then film again",
                         "text": ("One adjustment at a time, 30 minutes on it, then the same side and the "
                                  "same framing: History puts the two clips side by side."
                                  if sport == "bike" else
                                  "One cue at a time, a week on it, then the same framing: History puts "
                                  "the two clips side by side.")})
    return steps


NOTHING_TO_FIX = re.compile(r"\*\*\s*Nothing to fix\s*\*\*", re.I)
_NEXT_SESSION = re.compile(r"\n\s*\*\*\s*Next session", re.I)
_NOTHING_SECTION = re.compile(
    r"\*\*\s*Nothing to fix\s*\*\*[\s\S]*?(?=\n\s*\*\*[^*\n]+\*\*|\Z)", re.I,
)


def replace_nothing_to_fix(report: str, concerns: list[dict[str, Any]]) -> str:
    """Last resort when the model insists: the section becomes the real list."""
    material = [c for c in concerns if c["material"]][:3]
    fix = "**Fix first**\n" + "\n".join(_line(c) for c in material)
    return _NOTHING_SECTION.sub(lambda _m: fix, report, count=1)


def replace_nothing_to_fix_with(report: str, lines: list[str]) -> str:
    """The same last resort, from lines already written (a runner's ranked
    changes): the section becomes them, in their order."""
    fix = "**Fix first**\n" + "\n".join(f"- {line}" for line in lines)
    return _NOTHING_SECTION.sub(lambda _m: fix, report, count=1)


# An instruction to move something on the bike ("raise your saddle by 3 mm"),
# not a mention of it ("your current saddle height", "a lower saddle would").
_BIKE_MOVE = re.compile(
    r"(?<!\ba )(?<!\bthe )(?<!\byour )\b(?:raise|lower|drop|move|slide|tilt|shorten|lengthen|install|fit|swap)\b"
    r"[^.;:\n]{0,40}\b(?:saddle|seat|bars?|handlebars?|pads?|extensions?|stem|reach|stack|spacers?|cranks?)\b", re.I)
_NO_MOVE = re.compile(r"\b(?:no|not|never|nothing|without|before|would|if|signs?|signals?)\b|n't\b", re.I)


def drop_moves_over_nothing(report: str) -> str:
    """Under **Nothing to fix** no sentence moves the bike.

    "Change nothing on the bike", then "raise your saddle by 3 mm": one report
    in three of the same clean clip, with the prompt forbidding it (third live
    run, 2026-12-15)."""
    m = _NOTHING_SECTION.search(report)
    if not m:
        return report
    out, cut = [], False
    for line in m.group(0).split("\n"):
        parts = re.split(r"(?<=[.!?])\s+", line)
        kept = [p for p in parts if not any(not _NO_MOVE.search(p[:x.start()]) for x in _BIKE_MOVE.finditer(p))]
        if len(kept) == len(parts):
            out.append(line)
            continue
        cut = True
        if kept:
            out.append(" ".join(kept))
    if not cut:
        return report
    body = "\n".join(out).rstrip()
    if not re.search(r"\bfilm\b", body, re.I):
        body += "\n- Film once more the same way before changing anything."
    return report[:m.start()] + body + report[m.end():]


# What would happen if a position that needs nothing were moved ("at the upper
# limit, meaning further lowering could push you past"), or what it would save.
_WHAT_IF = re.compile(
    r"\b(?:any )?further\b[^.;\n]{0,30}\b(?:lower|rais|rotat|drop|flatten|clos|open|mov|forward)\w*"
    r"|\b(?:lower|rais|rotat|drop|flatten|mov)ing\b[^.;\n]{0,40}\bfurther\b"
    r"|\bpush (?:you|it|this|them) (?:out|past|over|beyond)\b"
    r"|\bdrag reduction\b|% (?:less )?drag\b|\bmin(?:utes)? over\b", re.I)
_CLAUSE = re.compile(r",\s+(?:meaning|so|noting|which|but|and)\b", re.I)


def drop_what_ifs(report: str) -> str:
    """Under **Nothing to fix** nobody guesses where a move would lead.

    Asked what to hold on to "and why", the model explained it backwards in 3
    answers of 39: a knee at the top of its band that "further lowering" of the
    saddle would push out, a trunk at the top of its band not to be lowered
    (fourth live run, 2026-12-16). The checklist below says which way to go."""
    m = _NOTHING_SECTION.search(report)
    if not m:
        return report
    out = []
    for line in m.group(0).split("\n"):
        kept = []
        for p in re.split(r"(?<=[.!?])\s+", line):
            hit = _WHAT_IF.search(p)
            if hit:
                cuts = [c.start() for c in _CLAUSE.finditer(p) if c.start() < hit.start()]
                if not cuts:
                    continue
                p = p[:cuts[0]].rstrip() + "."
            kept.append(p)
        if kept or not line.strip():
            out.append(" ".join(kept))
    return report[:m.start()] + "\n".join(out) + report[m.end():]


# A knee too open at the top, explained backwards. Saying "long cranks never
# cause it" in the prompt made it worse (3 answers of 20, from 1 of 12: live
# runs hip1 and hip2, 2026-12-17), so the words are put right here.
_LONG_CRANKS = r"(?:long(?:er)? crank(?: arm)?s?|crank(?: arm| length)?s? (?:of )?longer than \d+ ?mm)"
_BLAMES_LONG = re.compile(
    r"(?P<a>(?<!not )(?<!never )(?<!rarely )\b(?:caused by|com(?:es?|ing) from|stem(?:s|ming)? from|due to|because of|result of)"
    r"(?: (?:riding|running|using|having))?(?: on| with)? )" + _LONG_CRANKS
    + r"|\b" + _LONG_CRANKS + r"(?P<b> (?:is|are) (?:the|a|one) (?:\w+ )?(?:cause|reason)\b)", re.I)
_CH = r"(?:[^.,;:\n]|\.(?=\d))"
_GAIN_AS_COST = re.compile(
    rf",? (?:though|although|but|while|and) {_CH}*\bcosts?\b{_CH}*\bknee\b{_CH}*\btop\b{_CH}*"
    rf"|(?<=at the top), which is the cost\b{_CH}*|(?<=at the top of the stroke), which is the cost\b{_CH}*"
    rf"|, (?:pushing|moving|taking) it further (?:from|out of|outside)\b{_CH}*", re.I)


def right_open_knee_top(report: str, concerns: list[dict[str, Any]], card: dict[str, Any] | None) -> str:
    """The knee at the top is above its band: short cranks are the cause, never
    long ones, and a lower saddle that closes it brings no cost with that."""
    if not any(c["field"] == "knee_at_tdc" and c["value"] > c["hi"] for c in concerns):
        return report
    report = _BLAMES_LONG.sub(lambda m: f"{m['a']}short cranks" if m["a"] else f"short cranks{m['b']}", report)
    if card and card.get("action") == "lower_saddle":
        # A size is never cut with the clause it sits in.
        report = _GAIN_AS_COST.sub(lambda m: m[0] if re.search(r"\d ?mm\b", m[0]) else "", report)
    return report


_FILM = re.compile(r"\b(?:re-?)?film(?:ing)?\b", re.I)


def next_check(next_steps: list[dict[str, Any]] | None) -> str:
    """When to look again, as the report's own last step says it. A pair and a
    report saved before 2026-12-16 carry no short form: the step's title, then
    the general rule."""
    steps = next_steps or []
    last = next((s for s in steps if s.get("key") == "refilm"), {})
    check = str(last.get("short") or (
        "film once more on your next ride, the same way: one reading sits just outside its range, and one clip "
        f"cannot settle that. Then {BIKE_CHECK_AGAIN}" if last.get("title") == _JUST_OUTSIDE else BIKE_CHECK_AGAIN))
    if any(s.get("key") == "framing" for s in steps):
        check += " Stand closer or zoom in for it: you are small in this clip."
    return check


def with_nothing_section(report: str) -> str:
    """The **Nothing to fix** heading for a clean bike whose draft stopped at
    What's working: one in 39 did, and "Check again" had nowhere to stand
    (fifth live run, 2026-12-16)."""
    if NOTHING_TO_FIX.search(report) or re.search(r"\*\*\s*Fix first", report, re.I):
        return report
    section = "**Nothing to fix**\n- Change nothing on the bike for now."
    m = _NEXT_SESSION.search(report)
    if not m:
        return report.rstrip() + "\n\n" + section
    return report[:m.start()].rstrip() + "\n\n" + section + "\n\n" + report[m.start():].lstrip("\n")


def with_next_check(report: str, check: str) -> str:
    """**Nothing to fix** ends with when to look again, and after what.

    The model wrote its own ("monitor your position under fatigue", "after
    your next key block"), another one every time and never after a change of
    shoes or saddle. Its sentences about filming go, this one stays."""
    m = _NOTHING_SECTION.search(report)
    if not m or not check:
        return report
    head = re.match(r"\*\*[^*]+\*\*:?[ \t]*", m.group(0)).group(0)
    out = []
    for line in m.group(0)[len(head):].strip().split("\n"):
        kept = [p for p in re.split(r"(?<=[.!?])\s+", line) if not _FILM.search(p)]
        if kept:
            out.append(" ".join(kept))
    body = "\n".join(out).strip()
    # A paragraph needs a blank line before the bullet, a list does not.
    gap = "" if not body else "\n" if body.split("\n")[-1].lstrip().startswith(("- ", "* ")) else "\n\n"
    return (report[:m.start()] + head.rstrip().rstrip(":") + "\n" + body + gap
            + f"- **Check again**: {check}" + report[m.end():])


_NEXT_SESSION_SECTION = re.compile(
    r"\n\s*\*\*\s*Next session\s*\*\*:?\s*(?P<body>[\s\S]*?)(?=\n\s*\*\*[^*\n]+\*\*|\Z)", re.I,
)
# "Focus on maintaining your established shoulder relaxation": a cue to keep
# what is already fine, in both of Gona's before/after reports (2026-11-28).
_IDLE_CUE = re.compile(r"^[-*\s]*(focus on\s+)?(maintain|maintaining|keep|keeping|hold|holding|continue|continuing)\b", re.I)


def drop_idle_next_session(report: str) -> str:
    """Next session goes when all it says is to keep doing what is fine."""
    m = _NEXT_SESSION_SECTION.search(report)
    if not m or not _IDLE_CUE.match(m.group("body").strip()):
        return report
    return (report[:m.start()] + report[m.end():]).rstrip() + "\n"


PHOTO_LIMITS_TITLE = "What one photo cannot tell"


def with_photo_limits(report: str, limits: list[str]) -> str:
    """The photo's limits as their own section, before Next session like the
    checklist. Written by code, not by the model: a report that reads
    "nothing to fix" over a single frame must still say what a single frame
    leaves out (photo_analyzer.PHOTO_LIMITS)."""
    if not limits or PHOTO_LIMITS_TITLE in report:
        return report
    section = f"**{PHOTO_LIMITS_TITLE}**\n" + "\n".join(f"- {line}" for line in limits)
    m = _NEXT_SESSION.search(report)
    if not m:
        return report.rstrip() + "\n\n" + section
    return report[:m.start()].rstrip() + "\n\n" + section + "\n\n" + report[m.start():].lstrip("\n")


# A degree the model wrote with a decimal, in any of the three shapes it uses
# (measured over 29 reports: 106 "23.9°", 3 "0.9 degrees", 0 "23.9 deg").
# Ranges ("138-145") carry no decimal, and anything that is not degrees -- mm,
# a percent, a ratio -- is left alone because the unit has to follow.
_DECIMAL_DEG = re.compile(r"(?<![\d.])(\d{1,3})\.(\d+)(°|\s*degrees?\b|\s*deg\b)")


def whole_degrees(text: str, readings: frozenset[float] = frozenset(),
                  keep: frozenset[float] = frozenset()) -> str:
    """This clip's own readings, written as the report's table writes them.

    The prompt has asked for whole degrees since it was written ("141°, never
    141.1°; the report's tables carry the decimals"), and the model writes them
    anyway: 86 decimals across 29 reports measured on 2026-12-24. "Your trunk
    angle at 23.9°" in the prose over "24°" in the table is one reading written
    two ways, which is what the rest of the report was cleaned of that day.

    Only numbers that ARE one of this clip's readings are touched. A degree
    that is not a reading is a difference ("a 0.5 degree change", "3 degrees
    above the band"), and rounding those is how 0.5 becomes 0.

    ``keep``: the readings whose decimal is the finding -- one outside its band
    whose rounded value falls back inside it, which the table itself prints
    with a decimal (report_pdf._shown_value). Rounding those hides exactly what
    they are there to show.
    """
    if not readings:
        return text or ""

    def one(m: re.Match) -> str:
        value, written = float(f"{m.group(1)}.{m.group(2)}"), m.group(3)
        # A decimal of nothing ("the 15.0-35.0 band") loses nothing by going.
        if value != round(value) and not any(abs(value - r) < 0.05 for r in readings):
            return m.group(0)
        if any(abs(value - k) < 0.05 for k in keep):
            return f"{value:.1f}{written}"
        whole = round(value)
        # "1 degrees" is not a sentence: the word carries its own plural.
        if "degree" in written:
            return f"{whole} degree" + ("" if whole == 1 else "s")
        return f"{whole}{written}"
    # The low end of a band carries no degree sign of its own ("the 15.0-35.0°
    # band"), so it needs the same nothing-decimal rule or the range comes out
    # half converted.
    out = re.sub(r"(?<![\d.])(\d{1,3})\.0(?=\s*[-–]\s*\d+(?:\.\d+)?\s*(?:°|deg))", r"\1", text or "")
    return _DECIMAL_DEG.sub(one, out)


def with_worth_a_look(report: str, concerns: list[dict[str, Any]],
                      gaps: list[dict[str, Any]] = ()) -> str:
    """The checklist goes before Next session, so the single cue still ends it.

    A row already printed word for word under Fix first (replace_nothing_to_fix,
    when the model insisted) is not listed twice: Gona's before-fit head read
    the same line in both sections (2026-11-28)."""
    fields = {c["field"] for c in concerns}
    concerns = [c for c in concerns if _line(c) not in report]
    section = worth_a_look(concerns, [g for g in gaps if g["field"] not in fields])
    if not section:
        return report
    m = _NEXT_SESSION.search(report)
    if not m:
        return report.rstrip() + "\n\n" + section
    return report[:m.start()].rstrip() + "\n\n" + section + "\n\n" + report[m.start():].lstrip("\n")
