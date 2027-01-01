"""The analysis report as a branded A4 document -- the Full plan's PDF.

Artur (2026-10-26): "PDF report" on the Full card was the browser printing
the app's page. Full now gets a designed document in the Expert Review's
style (services/review_pdf.py): a cover with the score and the frame, the
coach's read, the plan in order, and every number against its range -- the
bike's against the Kona pro field too.

``render_report_html`` is pure: a stored result + a few facts in, one
self-contained HTML page out (images as data URIs). The browser turns it into
a PDF (Print > Save as PDF), so the server needs no Chromium and a phone can
save it the same way.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.services.video_analysis.biomechanics.cycling_positions import AERO_POSITIONS

from app.services.review_pdf import (
    _CSS,
    _STATUS_WORD,
    _e,
    _ring,
    _status,
    metric_rows,
)
from app.services.video_analysis.biomechanics.action_plan_builder import (
    FIT_STEP_NOTE,
    apply_hip_over_bb,
)
from app.services.video_analysis.biomechanics.band_evidence import band_evidence
from app.services.video_analysis.biomechanics.cycling_positions import NON_DRIVE_KNEE_NOTE, is_graded
from app.services.video_analysis.biomechanics.knee_foot import ankle_of, applied_of, comparison_shift
from app.services.video_analysis.biomechanics.running_action_plan_builder import (
    _FAULT_DIRECTION,
)
from app.services.video_analysis.biomechanics.technique_scorer import (
    CYCLING_DERIVED_COMPONENTS,
    CYCLING_WEIGHTS,
    HIP_TDC_WEIGHT,
    RUNNING_WEIGHTS,
    WORST_COMPONENT_PULL,
)
from app.services.video_analysis.capture_report import film_notes_of

_SPORT = {"bike": "Cycling", "run": "Running"}

# What the score is built from: the scorer's components, named as the app
# names them (SCORE_PARTS / PHOTO_PARTS in index.html).
_PART_NAMES = {
    "knee_bdc": "Knee at bottom", "trunk_angle": "Trunk", "knee_tdc": "Knee at top", "hip_tdc": "Hip at top",
    "elbow_angle": "Elbow", "shoulder_angle": "Shoulder", "helmet_above_back": "Head above back",
    "pelvic_ratio": "Pelvic ratio", "forearm_tilt": "Forearm", "saddle_fit": "Saddle height",
    "cadence": "Cadence", "trunk_lean": "Trunk lean", "overstride": "Overstride",
    "knee_contact": "Knee at contact", "phase_stability": "Stride stability",
    "elbow_swing": "Arm swing", "vertical_osc": "Vertical oscillation",
    "knee_swing": "Knee in swing", "waveform_similarity": "Stride shape",
    "knee": "Knee", "trunk": "Trunk", "shoulder": "Shoulder", "elbow": "Elbow",
    "hip": "Hip", "ankle": "Ankle",
}


# A scored component -> the row of the table that shows the same reading.
_COMPONENT_ROW = {
    "knee_bdc": "knee_at_bdc", "knee_tdc": "knee_at_tdc", "hip_tdc": "hip_at_tdc",
    "trunk_angle": "trunk_angle_avg", "shoulder_angle": "shoulder_angle_avg",
    "elbow_angle": "elbow_angle_avg", "forearm_tilt": "forearm_tilt_avg",
    "helmet_above_back": "helmet_above_back",
}


def _weights_of(sport: Any, parts: dict[str, Any]) -> dict[str, float]:
    """The weights this clip was scored on. The closed hip joins the rubric only
    when it is closed (technique_scorer.HIP_TDC_WEIGHT), so it is not in
    CYCLING_WEIGHTS: without this its row was missing from the cover's table
    and its weight from the column, which then described a different score."""
    if sport != "bike":
        return dict(RUNNING_WEIGHTS)
    weights = dict(CYCLING_WEIGHTS)
    if isinstance(parts.get("hip_tdc"), (int, float)):
        weights["hip_tdc"] = HIP_TDC_WEIGHT
    return weights


def breakdown_items(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Each scored component with its score and weight, heaviest first.

    A clip carries ``score_breakdown`` (component -> score) and the weights
    live in the scorer; a photo carries both on ``score.per_angle``.
    """
    items: list[dict[str, Any]] = []
    parts = result.get("score_breakdown")
    if isinstance(parts, dict) and parts:
        sport = result.get("sport_type") or result.get("sport")
        weights = _weights_of(sport, parts)
        for k, w in weights.items():
            v = parts.get(k)
            if isinstance(v, (int, float)):
                items.append({"name": _PART_NAMES.get(k, k), "score": float(v), "weight": w})
    else:
        per = (result.get("score") or {}).get("per_angle") if isinstance(result.get("score"), dict) else None
        for k, d in (per or {}).items():
            if isinstance(d, dict) and isinstance(d.get("score"), (int, float)):
                items.append({"name": _PART_NAMES.get(k, k.replace("_", " ").capitalize()),
                              "score": float(d["score"]), "weight": float(d.get("weight") or 0)})
    return sorted(items, key=lambda i: -i["weight"])


def _score_notes(result: dict[str, Any], score: Any, rows: list[dict[str, Any]] | None = None) -> list[str]:
    """Why the table above does not simply average to the score: what the clip
    could not measure, the ceilings the score ran into, and the pull toward the
    worst part (a bike's score is as good as its weakest point:
    technique_scorer.WORST_COMPONENT_PULL). Said only when the sum checks out,
    so the sentence can't be wrong about a score that was reached some other way.

    Every ceiling that bit is named, in the order the scorer applies them, so
    the chain from the column above to the number in the ring can be followed
    (Artur, 2026-12-24: six 100s and one 94 over a 90, with a note underneath
    claiming every row was in range while two read Borderline overleaf)."""
    parts = result.get("score_breakdown")
    if not (isinstance(parts, dict) and parts and isinstance(score, (int, float))):
        return []
    sport = result.get("sport_type") or result.get("sport")
    weights = _weights_of(sport, parts)
    by_field = {r.get("field"): r for r in (rows or [])}
    scored = {k: float(parts[k]) for k in weights if isinstance(parts.get(k), (int, float))}
    notes = []
    # Forearm tilt off the aero bars is measured but not part of the score
    # (technique_scorer drops it there): that is not "not measured".
    road = sport == "bike" and result.get("cycling_position") not in AERO_POSITIONS
    # Likewise a reading with no band on this position (the drops elbow and
    # shoulder: cycling_positions.UNGRADED_METRICS).
    position = result.get("cycling_position")
    ungraded = [k for k in weights if sport == "bike" and not is_graded(position, k) and k not in scored]
    missing = [_PART_NAMES.get(k, k) for k in weights
               if k not in scored and not (road and k == "forearm_tilt") and k not in ungraded]
    if missing:
        notes.append(f"Not measured on this clip, so not counted: {', '.join(missing)}.")
    if road and "forearm_tilt" in weights and "forearm_tilt" not in scored:
        notes.append("Forearm tilt is an aero-bar measure, so it does not count on this position.")
    if ungraded:
        names = " and ".join(_PART_NAMES.get(k, k).lower() for k in ungraded)
        one = len(ungraded) == 1
        notes.append(f"No study has measured the {names} {'angle' if one else 'angles'} in the drops, "
                     f"so {'it does' if one else 'they do'} not count on this position.")
    ceiling = (result.get("score_coverage") or {}).get("ceiling") or {}
    if ceiling.get("max") is not None and score >= ceiling["max"]:
        notes.append(ceiling_note(ceiling))
    candidates = {k: v for k, v in scored.items() if k not in CYCLING_DERIVED_COMPONENTS}
    if sport == "bike" and candidates:
        mean = sum(v * weights[k] for k, v in scored.items()) / sum(weights[k] for k in scored)
        worst = min(candidates, key=lambda k: candidates[k])
        pulled = mean - WORST_COMPONENT_PULL * (mean - candidates[worst])
        capped = (result.get("score_coverage") or {}).get("capped_by") or []
        near = (result.get("score_coverage") or {}).get("borderline") or {}
        if capped:
            notes.append(capped_note(capped, mean))
        else:
            # Both ceilings can bite on one clip: two rows just outside hold it
            # at 92, and the golden position takes it to 90 from there. Naming
            # only the last one leaves the 92 unexplained.
            if near.get("max") is not None:
                notes.append(borderline_note(near, score, scored, by_field))
            golden = golden_note(result, score, bool(near))
            if golden:
                notes.append(golden)
            if not near and not golden and mean - score >= 1.5 and abs(pulled - score) <= 1.5:
                notes.append(f"These average {mean:.0f}. The weakest, {_PART_NAMES.get(worst, worst)} at "
                             f"{candidates[worst]:.0f}, pulls the score down to {score:.0f}.")
    if sport == "bike":
        # The hip is measured against a range like any other row, but it joins
        # the rubric only when it is CLOSED past that range (HIP_TDC_WEIGHT):
        # without this line the cover counted one more measurement than the
        # table above it had rows (Artur, 2026-12-24).
        hip = by_field.get("hip_at_tdc") or {}
        if "hip_tdc" not in scored and hip.get("value") is not None and hip.get("band"):
            notes.append("Hip at the top counts in the score only when it is closed past its "
                         "range, so it is not in the table above.")
    if sport == "bike":
        foot = foot_reference_note((result.get("sport_specific_metrics") or {}).get("foot_reference"))
        if foot:
            notes.append(foot)
    if sport == "run":
        capped = (result.get("score_coverage") or {}).get("capped_by") or []
        if capped:
            notes.append(capped_note(capped))
    return notes


def foot_reference_note(fr: Any) -> str | None:
    """The knee at the bottom read at the athlete's usual foot angle
    (knee_foot.apply_foot_reference): what was measured, and why it moved."""
    if not isinstance(fr, dict):
        return None
    try:
        measured, now, usual = float(fr["knee_measured"]), float(fr["ankle_now"]), float(fr["ankle_usual"])
        shift = float(fr["shift"])
    except (KeyError, TypeError, ValueError):
        return None
    d = now - usual
    return (f"Knee at the bottom is read at the foot angle you usually ride with: the camera measured "
            f"{measured:.1f}°, with your toe {abs(d):.0f}° {'lower' if d > 0 else 'higher'} than in your "
            f"earlier clips, which by itself {'bends' if d > 0 else 'straightens'} the knee about {abs(shift):.1f}°")


def golden_note(result: dict[str, Any], score: Any, near: bool = False) -> str | None:
    """Why an A in range stops short of 100: the golden position
    (golden_position.py, Artur 2026-12-14).

    ``near``: this clip also has a row just outside its band, so the sentence
    may not claim every row is in range -- it said exactly that over a knee and
    a torso the next page called Borderline (Artur, 2026-12-24)."""
    g = (result.get("score_coverage") or {}).get("golden") or {}
    if g.get("golden") or not g.get("held_from") or score != g.get("max"):
        return None
    # Two, not three, and "golden" once: this note sits on the cover with
    # three others, and the page was paying for the repetition (Artur,
    # 2026-12-24).
    bits = []
    for n, gap in enumerate((g.get("gaps") or [])[:2]):
        u = gap.get("unit") or "°"
        word = ("golden " if n == 0 else "") + ("up to" if gap["side"] == "high" else "from")
        bits.append(f"{gap['label']} {gap['value']:.1f}{u}, {word} {gap['target']:.0f}{u}")
    where = f" {'; '.join(bits)}." if bits else ""
    clean = "" if near else "every row is in range, and "
    return (f"The score stops at {score}: {clean}a 100 asks for the golden position, "
            f"{golden_source(result)}.{where}")


def golden_source(result: dict[str, Any]) -> str:
    """Where the corridor comes from: the pro field on aero bikes, the racing
    end of the rider's own ranges on road, which has no pro field."""
    if result.get("cycling_position") in AERO_POSITIONS:
        return "set from the Kona pros"
    return "the racing end of your ranges"


def ceiling_note(ceiling: dict[str, Any]) -> str:
    """Why a clean reading stops short of 100
    (technique_scorer.apply_coverage_ceiling)."""
    names = [_PART_NAMES.get(k, k) for k in ceiling.get("because") or []]
    which = (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]) if names else "part of it"
    verb = "was" if len(names) <= 1 else "were"
    # Under 90 the ceiling is the run's (RUN_PARTIAL_COVERAGE_MAX): what it
    # keeps for a complete reading is the A, not the 100.
    top = "a 100" if ceiling["max"] >= 90 else "an A"
    return (f"The score stops at {ceiling['max']}: {which} {verb} not graded on this clip, "
            f"and {top} is every measure graded and in range.")


def borderline_note(near: dict[str, Any], score: Any = None, parts: dict[str, float] | None = None,
                    by_field: dict[str, Any] | None = None) -> str:
    """Why a clean-looking bike clip stops at 95 or 92
    (technique_scorer.cycling_borderline_components).

    With the rows to hand it also says why a row the table calls Borderline can
    still score 100 in the column above: a gap inside the instrument's own
    spread (SCORE_ANGLE_TOLERANCE) costs nothing there, and the cap is what it
    costs instead (Artur, 2026-12-24 -- a torso 0.1 deg out scored 100 beside a
    knee 2.8 deg out scoring 94, with no way to tell why). Only those rows get
    their distance printed: the table states a row's gap from the number AS
    PRINTED (147.8 reads "+3"), so repeating 2.8 for a row that already has a
    delta beside it would be the same gap twice in two numbers."""
    keys = list(near.get("because") or [])
    names, clean = [], []
    for k in keys:
        name = _PART_NAMES.get(k, k)
        names.append(name)
        if (parts or {}).get(k) != 100:
            continue
        row = (by_field or {}).get(_COMPONENT_ROW.get(k, k)) or {}
        value, band = row.get("value"), row.get("band")
        if isinstance(value, (int, float)) and band:
            out = abs(value - band[1] if value > band[1] else band[0] - value)
            # One decimal on a degree: _num gives 0.12 for a gap the table
            # itself calls +0.1 (Artur's clip re-run, 2026-12-24).
            gap = f"{out:.1f}" if (row.get("unit") or "") == "°" else _num(out)
            clean.append(f"{name} {gap}{row.get('unit') or ''} out")
        else:
            clean.append(name)
    which = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    verb, its = ("is", "its range") if len(names) == 1 else ("are", "their ranges")
    if isinstance(score, (int, float)) and abs(score - near["max"]) >= 0.5:
        note = f"{which} {verb} just outside {its}, which holds the score at {near['max']}."
    else:
        note = (f"The score stops at {near['max']}: {which} {verb} just outside {its}, "
                f"and a 100 is every measure in range.")
    if clean:
        who = clean[0] if len(clean) == 1 else ", ".join(clean[:-1]) + " and " + clean[-1]
        one = len(clean) == 1
        note += (f" {who}, inside the instrument's spread, so {'it' if one else 'they'} "
                 f"still score{'s' if one else ''} 100 above.")
    return note


def capped_note(capped: list[str], mean: float | None = None) -> str:
    """Why a score that averages into the A range reads 89/B
    (technique_scorer.cycling_red_components)."""
    names = [_PART_NAMES.get(k, k) for k in capped]
    which = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    verb = "is" if len(names) == 1 else "are"
    lead = f"These average {mean:.0f}, but " if mean is not None else ""
    return f"{lead}{which} {verb} outside {'its' if len(names) == 1 else 'their'} range, so the grade stops at B: an A has nothing red."


def whole_percents(weights: list[float]) -> list[int]:
    """Shares in whole percent that add to exactly 100: each rounded down, the
    points left over to the largest remainders. Rounding each on its own made
    the cover's column add to 101 (Gona, 2026-11-10)."""
    total = sum(weights)
    if total <= 0:
        return [0 for _ in weights]
    raw = [w / total * 100 for w in weights]
    out = [int(r) for r in raw]
    for k in sorted(range(len(raw)), key=lambda j: -(raw[j] - out[j]))[:100 - sum(out)]:
        out[k] += 1
    return out


def _bd_html(items: list[dict[str, Any]], notes: list[str] | None = None) -> str:
    """The cover's breakdown: one bar per component, coloured by its score.

    The weight shown is the share of what this clip counted, so the column adds
    to 100 and the sum can be done by hand: the scorer's own weights add to less,
    and it divides by the ones it used."""
    if not items:
        return ""
    shares = whole_percents([i["weight"] for i in items])
    rows = "".join(
        f"<div class='bd-row'><span class='bd-n'>{_e(i['name'])}</span>"
        f"<span class='bd-b'><i style='width:{max(2, min(100, round(i['score'])))}%;background:"
        f"{'#3DBE74' if i['score'] >= 80 else '#E5A23A' if i['score'] >= 60 else '#F1553F'}'></i></span>"
        f"<span class='bd-v'>{round(i['score'])}</span><span class='bd-w'>{s}%</span></div>"
        for i, s in zip(items, shares))
    note = "".join(f"<p class='bd-note'>{_e(n)}</p>" for n in notes or [])
    return (f"<div class='bd'><div class='bd-h'><span>Score built from</span>"
            f"<span>score · weight</span></div>{rows}{note}</div>")


# The range bar as the app draws it (gradientRangeBar in index.html): a hairline
# track, the green band, a marker at the value with the value above it, and the
# axis under it -- optimal +/- one warning margin +/- one more, widened to fit
# a value that falls outside.
_MARGIN_FLOOR = {"pelvic_ratio": 0.2, "pelvic_tilt": 0.2}


def aero_html(result: dict[str, Any], steps: list[dict[str, Any]] | None = None) -> str:
    """What the position is worth, on paper: the share of upright drag now, and
    what the one change would save in watts and in minutes on a course.

    These are the figures the app's aero panel shows and the AI export hands
    the coach, and the PDF had none of them -- it priced the position in
    degrees and never in time (Artur, 2026-12-24). They carry the panel's own
    caveat: an estimate from the position, not a measured CdA.
    """
    s = result.get("sport_specific_metrics") or {}
    ae = s.get("aero_estimate") if isinstance(s.get("aero_estimate"), dict) else {}
    arch = s.get("position_archetype") if isinstance(s.get("position_archetype"), dict) else {}
    if (not isinstance(ae.get("drag_vs_upright_pct"), (int, float))
            and not arch.get("label") and not steps):
        return ""

    def card(big: str, under: str, cls: str = "") -> str:
        return f"<div class='card{cls}'><b>{_e(big)}</b>{_e(under)}</div>"

    def span(pair: Any, dec: int = 1) -> str | None:
        """A range the two ends of which are often the same number."""
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
            return None
        lo, hi = (round(float(x), dec) for x in pair)
        return f"{lo:g}" if abs(hi - lo) < 10 ** -dec else f"{lo:g}-{hi:g}"

    cards = []
    if isinstance(ae.get("drag_vs_upright_pct"), (int, float)):
        cards.append(card(f"{ae['drag_vs_upright_pct']:.0f}% of upright drag",
                          f"{ae.get('zone_label') or 'Your position'} · estimate, not measured"))
    nxt = ae.get("next_zone") if isinstance(ae.get("next_zone"), dict) else None
    if nxt and isinstance(nxt.get("drag_reduction_pct"), (int, float)):
        watts = nxt.get("approx_watts_saved")
        at = f", about {watts:.0f} W at {ae.get('reference_speed_kmh', 40):.0f} km/h" if isinstance(watts, (int, float)) else ""
        cards.append(card(f"−{nxt['drag_reduction_pct']:g}% drag",
                          f"torso toward {nxt.get('target_trunk_angle', 0):.0f}°{at}", " ok"))
    course = ae.get("course") if isinstance(ae.get("course"), dict) else None
    mins = span(course.get("minutes_range")) if course else None
    if mins:
        cards.append(card(f"{mins} min",
                          f"over {course.get('distance_km', 0):.0f} km at "
                          f"{course.get('speed_kmh', 0):.0f} km/h, from the change above", " ok"))
    body = f"<div class='glance'>{''.join(cards)}</div>" if cards else ""
    # The archetype: how the rider sits, in a word they can picture.
    if arch.get("label"):
        body += (f"<p class='cap' style='font-size:9.2pt;color:#3A4558'><b>{_e(arch['label'])}</b> "
                 f"{_e(arch.get('description') or '')}</p>")
    # The gaps to the golden position, grouped by the ONE change that closes
    # each group (fit_tradeoffs.faster_steps). Five separate "worth a look"
    # lines, two of which were the same adjustment described twice, is a list
    # of observations; this is a plan (Artur, 2026-12-24).
    for i, step in enumerate(steps or [], 1):
        # The same arithmetic the cover's golden note prints, so one document
        # does not call the same torso 25.1 and 25.
        moved = "; ".join(
            f"{g.get('label')} {g['value']:.1f}{g.get('unit') or '°'} → "
            f"{g['target']:.0f}{g.get('unit') or '°'}"
            for g in step["moves"] if isinstance(g.get("value"), (int, float))
        )
        # The lever's note is written for the coach prompt; the rider gets its
        # first sentence, which is the trade. The rule after it ("never when
        # the hip is already closed") is one faster_steps has already applied.
        note = step.get("why") or (step.get("note") or step.get("aero_cost") or "").split(". ")[0].rstrip(".")
        head_txt = step.get("action") or step["label"][0].upper() + step["label"][1:]
        body += (f"<div class='fstep'><span class='fstep-n'>{i}</span><div>"
                 f"<b>{_e(head_txt)}</b>"
                 f"<span class='fstep-m'>{_e(moved)}</span>"
                 + (f"<span class='fstep-w'>{_e(note)}</span>" if note else "")
                 + "</div></div>")
    if steps:
        source = golden_source(result)
        body += (f"<p class='cap'>The golden position, {source}, inside ranges you already "
                 "meet: nothing here is a fault, and none of it is worth a position you cannot "
                 "hold for the whole race. One change at a time, then film it again.</p>")
    if cards:
        body += ("<p class='cap'>An estimate from your position for constant power on a flat course, "
                 "not a measured CdA: real drag also depends on clothing, helmet, speed and wind. "
                 "Flatter only pays if you can still make power, breathe and see the road there.</p>")
    return body


def _row_value(row: dict[str, Any]) -> str:
    """A number as the report prints it, the same on the tile and on a finding.

    Degrees are whole -- except where rounding would hide the finding: a torso
    at 25.1 against 20-25 printed "25" beside the word "Borderline", which by
    the numbers on the page is simply wrong (Artur's own report, 2026-12-24).
    A row that is outside its band keeps the decimal that puts it there."""
    unit = row.get("unit") or ""
    if unit != "°":
        return _num(row["value"]) + unit
    # _num flattens anything over 20 to whole degrees, which is the rounding
    # that hid the finding in the first place.
    v = _shown_value(row)
    return f"{v:.1f}°" if abs(v - round(v)) >= 0.05 else f"{v:.0f}°"


def _shown_value(row: dict[str, Any]) -> float:
    """The number the page prints for a row, as a float: the value, the delta
    beside it and the cover's note all have to be the same arithmetic."""
    v, unit = row["value"], row.get("unit") or ""
    if unit != "°":
        return v
    band = row.get("band")
    if band and row.get("status") in ("warn", "bad") and band[0] <= round(v) <= band[1]:
        return round(v, 1)
    return float(round(v))


def _grbar(row: dict[str, Any], chip: bool = True) -> str:
    v, band, unit, pro = row["value"], row.get("band"), row.get("unit") or "", row.get("pro")
    if row.get("text"):
        return f"<div class='gr-text'><b>{_e(row['text'])}</b> {_e(row.get('note'))}</div>"
    if v is None:
        return "<div class='gr-none'>Not measured on this clip</div>"
    if not band:
        why = row.get("noband") or "no reference range for this one"
        return f"<div class='gr-none'>{_e(_num(v))}{_e(unit)} · {_e(why)}</div>"
    lo, hi = band
    m = max((hi - lo) * 0.10, _MARGIN_FLOOR.get(row.get("field") or "", 3.0 if unit == "°" else (hi - lo) * 0.25 or 0.1))
    ax_min, ax_max = lo - 2 * m, hi + 2 * m
    pad = max((hi - lo) * 0.15, m)
    ax_min = min(ax_min, v - pad)
    ax_max = max(ax_max, v + pad)
    span = (ax_max - ax_min) or 1.0

    def pos(x: float) -> float:
        return max(0.0, min(100.0, (x - ax_min) / span * 100))

    # The colour is the row's verdict, not a second opinion on it: a verdict and
    # a colour worked out apart gave "In range" in red.
    z = row.get("status") if row.get("status") in ("good", "warn", "bad") else "good"
    mk = max(3.0, min(97.0, pos(v)))
    vtxt = _row_value(row)
    if pro and pro.get("lo") is not None:
        return _duo(row, z, vtxt if chip else "")
    prol = (f"<div class='gr-pro'><span class='gr-pm'></span>Kona pros {_ax(pro['median'], unit)}{unit} "
            f"<small>· middle half {_ax(pro['q1'], unit)}–{_ax(pro['q3'], unit)}{unit}</small></div>") if pro else ""
    chips = (f"<div class='gr-chips'><span class='gr-chip {z}' style='left:{max(9, min(91, mk)):.1f}%'>{vtxt}</span></div>"
             if chip else "")
    return (f"<div class='grbar'>{chips}"
            f"<div class='gr-track'><span class='gr-band' style='left:{pos(lo):.1f}%;width:{max(1.0, pos(hi) - pos(lo)):.1f}%'></span>"
            f"<span class='gr-mk {z}' style='left:{mk:.1f}%'></span></div>"
            f"<div class='gr-scale'><span>{_ax(ax_min, unit)}</span><span class='gr-opt'>{_num(lo)}–{_num(hi)}{unit}</span>"
            f"<span>{_ax(ax_max, unit)}</span></div>{prol}</div>")


# The app's quartile ruler (index.html PRO_STOPS): the same five stops at the same
# five places in every row, so the table's head names the numbers once.
_PRO_STOPS = (("lo", "Lowest", 8), ("q1", "25th", 29), ("median", "Median", 50), ("q3", "75th", 71), ("hi", "Highest", 92))


def _pro_pos(v: float, pro: dict[str, Any]) -> float:
    """Where a value stands on the ruler: linear between two stops."""
    q = [float(pro[k]) for k, _, _ in _PRO_STOPS]
    x = [s[2] for s in _PRO_STOPS]
    if v < q[0]:
        return 3.0
    if v > q[-1]:
        return 97.0
    for i in range(4):
        if v <= q[i + 1]:
            step = q[i + 1] - q[i]
            return x[i] + ((v - q[i]) / step if step else 0.0) * (x[i + 1] - x[i])
    return float(x[-1])


def _stops(texts: list[str]) -> str:
    return "<div class='duo-s'>" + "".join(
        f"<span{' class=duo-med' if k == 'median' else ''} style='left:{x}%'>{t}</span>"
        for (k, _, x), t in zip(_PRO_STOPS, texts)) + "</div>"


def _duo(row: dict[str, Any], z: str, value: str = "") -> str:
    """Two named lines on one axis, as in the app: our range, which the status is
    graded on, and the Kona pros, shown for comparison (Artur 2026-12-31)."""
    v, (lo, hi), pro, unit = float(row["value"]), row["band"], row["pro"], row.get("unit") or ""
    # The helmet has a top and no bottom.
    open_low = row.get("field") == "helmet_above_back"
    a = 3.0 if open_low else _pro_pos(lo, pro)
    b, at = _pro_pos(hi, pro), _pro_pos(v, pro)
    span = f"up to {_num(hi)}{unit}" if open_low else f"{_num(lo)}–{_num(hi)}{unit}"
    mark = f"<span class='gr-mk {z}' style='left:{at:.1f}%'></span>"
    n = f"n = {pro['n']}" if pro.get("n") else ""
    return (f"<div class='grbar duo'>{f'<b class=duo-v>{value}</b>' if value else ''}"
            f"<span class='duo-n'>All riders</span><span class='duo-c gr-opt'>{span}</span>"
            f"<div class='gr-track'><span class='gr-band' style='left:{a:.1f}%;width:{max(1.0, b - a):.1f}%'></span>{mark}</div>"
            f"<span class='duo-n'>Kona pros</span><span class='duo-c'>{n}</span><div class='duo-p'><span class='gr-all'></span>"
            f"<span class='gr-mid'></span><span class='gr-pt'></span>{mark}"
            + _stops([f"{math.floor(float(pro[k]) + 0.5)}{unit}" for k, _, _ in _PRO_STOPS])   # half up, as the app
            + "</div></div>")


def _ax(x: float, unit: str) -> str:
    """An axis end: whole degrees ("10.91" under a trunk bar, 2026-11-11)."""
    return f"{x:.0f}" if unit == "°" else _num(x)


# The numbers as the app's "Measured against published ranges" table
# (index.html, metricsBlock): grouped by what they need, then Measurement |
# Yours | vs reference | Status, the status saying how far past the edge.
# Artur asked for the PDF to be that table, not a second design (2026-11-11).
# Borderline rows get their own group: under "Needs attention" two of them sat
# beside 99/A Excellent, which no reader squares (Gona after-fit, 2026-11-28).
_GROUPS = (("attention", "Needs attention"), ("edge", "On the edge"), ("ok", "In range"),
           ("other", "Not graded"))


def _group_of(row: dict[str, Any]) -> str:
    st = row.get("status")
    return "attention" if st == "bad" else "edge" if st == "warn" else "ok" if st == "good" else "other"


def _status_cell(row: dict[str, Any]) -> str:
    st, v, band, unit = row.get("status") or "info", row.get("value"), row.get("band"), row.get("unit") or ""
    if row.get("word"):
        word = row["word"]
    elif st == "bad" and band and isinstance(v, (int, float)):
        word = "Too high" if v > band[1] else "Too low"
    else:
        word = {"good": "In range", "warn": "Borderline", "info": "Not graded",
                "na": "Not measured"}.get(st, "")
    delta = ""
    if st in ("bad", "warn") and band and isinstance(v, (int, float)):
        # From the number as printed, so 79 against 60-72 reads +7, not +6.5.
        shown = _shown_value(row)
        d = shown - band[1] if shown > band[1] else shown - band[0] if shown < band[0] else 0
        if d:
            delta = f"<div class='mt-d'>{'+' if d > 0 else '−'}{_num(abs(d))}{unit}</div>"
    return f"<td class='mt-st {st}'><b>{_e(word)}</b>{delta}</td>"


_SPRITE = Path(__file__).resolve().parents[1] / "static" / "media" / "pictograms.svg"
# The row's pictogram (scripts/pictograms): the house rider or runner with the
# logo's dot on the joint the row measures, the same figures the app shows.
_PM_FIELD = {
    "knee_at_bdc": "knee_bdc", "knee_at_tdc": "knee_tdc", "hip_at_tdc": "hip_tdc", "trunk_angle_avg": "trunk",
    "shoulder_angle_avg": "shoulder", "elbow_angle_avg": "elbow", "forearm_tilt_avg": "forearm",
    "helmet_above_back": "helmet", "cadence": "cadence", "overstride": "overstride", "vertical_osc": "vosc",
    "trunk_lean": "lean", "knee_contact": "knee_run", "knee_swing": "knee_run", "foot_strike": "footstrike",
}
# A run row without a figure of its own gets the plain runner, a bike row the rider.
_RUN_FIELDS = {"cadence", "overstride", "vertical_osc", "trunk_lean", "knee_contact", "knee_swing",
               "elbow_angle", "foot_strike", "ground_contact", "flight_time"}


# The iPhone app, at the very end of the report: a small code to scan for the
# next check (Artur 2026-12-06, after a competitor's full-width one on page 1).
# The address is fixed, so the code is a file, not a dependency.
APP_STORE_URL = "https://apps.apple.com/app/id6811158284"
_APP_QR = Path(__file__).resolve().parents[1] / "static" / "media" / "qr-app-store.svg"


def app_qr_block() -> str:
    if not _APP_QR.is_file():
        return ""
    return (f"<div class='app-qr'><a href='{APP_STORE_URL}'>{_APP_QR.read_text(encoding='utf-8')}</a>"
            "<div><b>Flapp for iPhone</b><span>Scan to install, and film the next check "
            "after you change something</span></div></div>")


@lru_cache(maxsize=1)
def pictogram_sprite() -> str:
    """The symbols, once per document (scripts/pictograms/build.py)."""
    return _SPRITE.read_text(encoding="utf-8") if _SPRITE.is_file() else ""


def angle_icon(field: str, status: str = "info") -> str:
    """The row's pictogram, its dot in the row's status colour (.pm-good/...)."""
    if not field:
        return ""
    key = _PM_FIELD.get(field)
    href = f"pm-{key}" if key else ("pic-run" if field in _RUN_FIELDS else "pic-bike")
    st = status if status in ("good", "warn", "bad") else "info"
    return f"<svg class='pm mt-fig pm-{st}' aria-hidden='true'><use href='#{href}'/></svg>"


def _mt_row(row: dict[str, Any]) -> str:
    st = row.get("status") or "info"
    v = row.get("value")
    yours = (_row_value(row) if isinstance(v, (int, float)) else
             _e(row.get("text") or "—"))
    how = f"<div class='mt-how'>{_e(row['how'])}</div>" if row.get("how") else ""
    fig = angle_icon(row.get("field") or "", st)
    bar = _grbar(row, chip=False) if not row.get("text") else f"<div class='gr-text'>{_e(row.get('note'))}</div>"
    return (f"<tr class='mt-r'><td class='mt-m'><div class='mt-mh'>{fig}<div><b>{_e(row['label'])}</b>{how}</div></div></td>"
            f"<td class='mt-y {st}'>{yours}</td><td class='mt-b'>{bar}</td>{_status_cell(row)}</tr>")


def metrics_table(rows: list[dict[str, Any]]) -> str:
    """Every row of the report in the app's grouped range table."""
    body = []
    for key, title in _GROUPS:
        grp = [r for r in rows if _group_of(r) == key]
        if not grp:
            continue
        body.append(f"<tr class='mt-g'><td colspan='4'><b>{title}</b> · {len(grp)}</td></tr>")
        body += [_mt_row(r) for r in grp]
    if not body:
        return ""
    return ("<table class='mt'><thead><tr><th>Measurement</th><th class='mt-yh'>Yours</th>"
            + ("<th>Ranges<div class='duo-h'>" + _stops([name for _, name, _ in _PRO_STOPS]) + "</div></th>"
               if any((r.get("pro") or {}).get("lo") is not None and r.get("band") for r in rows) else "<th>Our range</th>")
            + "<th>Status</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>")


# The report's name for a run reading -> the band's field (band_evidence.py).
_RUN_EV_FIELD = {"cadence": "cadence_spm", "vertical_osc": "vertical_oscillation_cm", "trunk_lean": "trunk_lean_avg",
                 "knee_contact": "knee_max", "knee_swing": "knee_min", "elbow_angle": "elbow_mean"}
# Bands whose top may be wider than the entry's: the knee's far-side margin and
# the hip, whose top is open (comfort).
_EV_OPEN_TOP = {"knee_at_bdc", "hip_at_tdc"}


def ranges_sources(rows: list[dict[str, Any]], sport: str, position: str | None) -> str:
    """Why each range on the page is what it is, with the studies linked: the
    app's [?] on a band, printed (John Bye asked why our ranges are "optimal").
    A row graded on a band the entry was not written for gets no entry."""
    items = []
    for r in rows:
        band = r.get("band")
        field = _RUN_EV_FIELD.get(str(r.get("field"))) if sport == "run" else r.get("field")
        if not band or not field:
            continue
        ev = band_evidence(sport, position, field)
        if not ev:
            continue
        also = any(b[0] == band[0] and b[1] == band[1] for b in ev.get("also", []))
        # The helmet has a top and no bottom: its entry has no lo, its row draws from 0.
        open_low = ev["lo"] is None
        if not also and ((ev["lo"] != band[0] and not open_low) or (
                ev["hi"] != band[1] and not (field in _EV_OPEN_TOP and band[1] > ev["hi"]))):
            continue
        lo, hi = band if also else (ev["lo"], ev["hi"])
        unit = (r.get("unit") or "").strip()
        refs = ", ".join(f"<a href='{_e(x['url'])}'>{_e(x['cite'])}</a>" for x in ev["refs"])
        span = f"up to {_num(hi)}" if lo is None else f"{_num(lo)} to {_num(hi)}" if lo < 0 else f"{_num(lo)}–{_num(hi)}"
        items.append(f"<li><b>{_e(r['label'])} {span}{_e(unit)}</b>"
                     f"<span class='src-b'>{_e(ev['basis_label'])}</span> {_e(ev['why'])}"
                     + (f" <span class='src-r'>{refs}</span>" if refs else "") + "</li>")
    if not items:
        return ""
    if any(str(r.get("field")).startswith("knee_at_") and (r.get("pro") or {}).get("lo") is not None for r in rows):
        items.append("<li><b>Kona pros, knee and hip</b> A small sample, one race photo each with the crank near that "
                     "point. Most were shot from the chain side, which reads the knee a few degrees low.</li>")
    return ("<div class='srcs'><div class='eyebrow'>Where the ranges come from</div>"
            "<ul>" + "".join(items) + "</ul></div>")


def _tile(row: dict[str, Any]) -> str:
    st = row.get("status") or "info"
    word = row.get("word") or _STATUS_WORD.get(st, "")
    return (f"<div class='tile'><div class='tile-h'><span class='tile-l'>{_e(row['label'])}</span>"
            f"<span class='chip {st}'>{_e(word)}</span></div>{_grbar(row)}"
            + (f"<div class='tile-how'>{angle_icon(row.get('field') or '', st)}<span>{_e(row['how'])}</span></div>"
               if row.get("how") else "")
            + "</div>")


def _inline(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", s)


def markdown(text: str) -> str:
    """The Markdown the coach writes: headings, bullet and numbered lists,
    paragraphs, **bold** and *italic*. Everything is escaped first."""
    out: list[str] = []
    para: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if para:
            out.append("<p>" + _inline(" ".join(para)) + "</p>")
            para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{_inline(i)}</li>" for i in items) + "</ul>")
            items.clear()

    for raw in str(text or "").splitlines():
        line = _e(raw.strip())
        if not line:
            flush()
            continue
        head = re.match(r"#{1,6}\s+(.*)", line)
        bullet = re.match(r"(?:[-*•]|\d+[.)])\s+(.*)", line)
        if head:
            flush()
            out.append(f"<h3>{_inline(head.group(1))}</h3>")
        elif bullet:
            if para:
                flush()
            items.append(bullet.group(1))
        else:
            if items:
                flush()
            para.append(line)
    flush()
    return "".join(out)


def _clean(text: Any) -> str:
    """Plan and finding text as the analyzers write it, in the report's words:
    the degree sign and the rounding of the tiles, no crank jargon."""
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*deg\b", lambda m: f"{float(m.group(1)):.0f}°", str(text or ""))
    s = re.sub(r"\bBDC\b", "the bottom of the stroke", s)
    s = re.sub(r"\bTDC\b", "the top of the stroke", s)
    return s.replace("about ≈", "about ")


def _status_of(severity: Any) -> str:
    return {"critical": "bad", "high": "bad", "warning": "warn", "moderate": "warn"}.get(
        str(severity or "").lower(), "warn")


def _range(item: dict[str, Any]) -> tuple[float, float] | None:
    r = item.get("range")
    if isinstance(r, (list, tuple)) and len(r) == 2:
        try:
            return float(r[0]), float(r[1])
        except (TypeError, ValueError):
            return None
    m = re.match(r"\s*(-?[\d.]+)\s*[-–]\s*(-?[\d.]+)", str(item.get("optimal_range") or ""))
    return (float(m.group(1)), float(m.group(2))) if m else None


# A run's numbers, under the names the cover's breakdown uses, with their units.
_RUN_ROW = {
    "cadence": ("Cadence", " spm"),
    "overstride": ("Overstride", ""),
    "vertical_osc": ("Vertical oscillation", " cm"),
    "trunk_lean": ("Trunk lean", "°"),
    "knee_contact": ("Knee at contact", "°"),
    "knee_swing": ("Knee in swing", "°"),
    "elbow_angle": ("Arm swing · elbow", "°"),
}


def _run_verdict(v: float, band: tuple[float, float] | None, metric: Any,
                 severity: Any, listed_good: bool) -> tuple[str, str | None]:
    """(status, word) for one row of a run, so the chip, the colour and the
    "already good" list can't disagree.

    The plan is lenient on purpose: a small miss is not a finding, and past the
    band on its harmless side is not a fault (_FAULT_DIRECTION). It isn't "in
    range" either, and a mark outside the green under those words reads as an error."""
    if band is None:
        return ("good" if listed_good else _status_of(severity)), None
    lo, hi = band
    if not listed_good:
        return ("bad" if _status_of(severity) == "bad" or _status(v, lo, hi) == "bad" else "warn"), None
    if lo <= v <= hi:
        return "good", None
    fault = _FAULT_DIRECTION.get(str(metric))
    if (fault == "high" and v < lo) or (fault == "low" and v > hi):
        return "good", "Better than range"
    return "warn", None


def plan_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """The run's measurements, from the plan's own strong points and issues:
    each one already carries its value and the range it was judged against."""
    plan = result.get("training_plan") or {}
    rows: list[dict[str, Any]] = []
    for item, listed_good in [(i, True) for i in plan.get("strong_points") or []] + \
                             [(i, False) for i in plan.get("issues") or []]:
        v = item.get("value")
        metric = item.get("metric")
        # Categorical: the plan carries a placeholder 0.0 and a 0-0 "range".
        if not isinstance(v, (int, float)) or metric == "foot_strike":
            continue
        band = _range(item)
        named = _RUN_ROW.get(str(metric))
        label = named[0] if named else (
            item.get("label") or str(item.get("description") or metric or "").split(":")[0])
        lo, hi = band if band else (float(v) - 1, float(v) + 1)
        span = max(hi - lo, 1e-6)
        scale = (min(lo - span, float(v) - span * 0.2), max(hi + span, float(v) + span * 0.2))
        status, word = _run_verdict(float(v), band, metric, item.get("severity"), listed_good)
        rows.append({"label": label, "value": float(v), "unit": named[1] if named else "", "band": band,
                     "pro": None, "status": status, "word": word, "scale": scale, "field": metric})
    metrics = result.get("sport_specific_metrics") or {}
    strike = metrics.get("foot_strike")
    if rows and strike:
        made = "Estimated from 2D video. " if metrics.get("foot_strike_estimated") else ""
        rows.append({"label": "Foot strike", "value": None, "text": str(strike).capitalize() + ".",
                     "note": made + "Not graded: the landing pattern alone isn't a fault.",
                     "band": None, "pro": None, "status": "info", "word": "Not graded", "field": "foot_strike"})
    return rows


def _num(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 20 else f"{v:.2f}".rstrip("0").rstrip(".")


_COMPONENT = {"saddle_height": "Saddle height", "saddle_setback": "Saddle fore-aft", "saddle_fore_aft": "Saddle fore-aft",
              "bar_position": "Bar position", "bar_reach": "Bar reach", "cleats": "Cleats"}
_ACTION_TITLE = {"move_saddle_forward_far": "Move the saddle forward",
                 "reassess_after_fore_aft": "Set it after the fore-aft change",
                 "reassess_after_saddle_height": "Set it after the saddle height"}
# Same words as the app's FIT_EFFORT (index.html).
_EFFORT = {"home": "at home, 5 min", "depends": "home or bike shop", "shop": "bike shop"}


def _fit_priorities(fit: dict[str, Any]) -> list[dict[str, Any]]:
    """The fit plan's adjustments as plan cards, in the order to make them."""
    out = []
    for d in sorted(fit.get("diagnostics") or [], key=lambda d: d.get("priority") or 99):
        if d.get("status") != "needs_adjustment":
            continue
        action = _ACTION_TITLE.get(str(d.get("action")), str(d.get("action") or "").replace("_", " ").capitalize())
        amount = f" {d['amount']}" if d.get("amount") else ""
        size = re.search(r"(\d+)\s*mm", amount)
        # A plan built since 2026-12-01 carries its own first move ("step"): up
        # to 10 mm in one go, past it half first. A saved one has no such key
        # and keeps the old 5 mm steps.
        old = "step" not in d
        if d.get("step"):
            amount += f", {d['step']} first"
        elif old and size and int(size.group(1)) > 5:
            amount += ", in 5 mm steps"
        comp = _COMPONENT.get(d.get("component"), str(d.get("component") or "").replace("_", " ").capitalize())
        drill = (action + amount).strip()
        effort = d.get("effort") or {}
        if drill and effort.get("level") in _EFFORT:
            drill += f" · {_EFFORT[effort['level']]}"
        why, do = _why_and_do(d, bool(old and size and int(size.group(1)) > 5))
        out.append({"label": comp, "drill": drill or None, "why": why, "instruction": do, "action": d.get("action"),
                    "article": d.get("article"),
                    "metric": d.get("metric_name")})
    return out


def _why_and_do(d: dict[str, Any], steps: bool) -> tuple[str, str | None]:
    """The fit plan's one sentence, split where it turns from the measurement to the
    change, in the builder's own position-aware words."""
    why, sep, do = str(d.get("reason") or "").rpartition(" -- ")
    if not sep:
        return do, None
    do = do[0].upper() + do[1:] if do else do
    if steps:
        do += " Work in 5 mm steps."
    note = (d.get("effort") or {}).get("note")
    return why + ".", f"{do} {note}" if note else do


# A saved run still carries the old drill: a march for knee lift under a cue about
# folding the leg. Same fix as the builder's.
_OLD_DRILL = {"High Knee March": {
    "drill": "Heel Flicks",
    "instruction": "Jog 3x20 m with short, quick steps, letting each heel flick up toward your glute.",
}}
# A finding about a number the plan already covers is the same advice twice.
_ISSUE_METRIC = {"insufficient_knee_drive": "knee_swing", "low_cadence": "cadence",
                 "excessive_forward_lean": "trunk_lean", "saddle_too_high": "knee_at_bdc",
                 "saddle_too_low": "knee_at_bdc", "trunk_too_aggressive": "trunk_angle",
                 "trunk_too_upright": "trunk_angle"}
# The app's measurement floor (TREND_METRICS.noise): what the pose model moves by on
# one clip run twice. Run metrics have no measured floor, so they count as changed
# only when their verdict does.
_ANGLE_NOISE = 3.0
_RANK = {"good": 0, "warn": 1, "bad": 2}
READ_EYEBROW = "The coach's read"


def _miss(row: dict[str, Any], v: float) -> float:
    lo, hi = row["band"]
    return max(lo - v, v - hi, 0.0)


def changes_since(rows: list[dict[str, Any]], before: list[dict[str, Any]],
                  knee_shift: float = 0.0) -> list[dict[str, Any]]:
    """The numbers that moved between two like-for-like clips, by more than two clips
    of an unchanged position already differ by.

    ``knee_shift`` (knee_foot.knee_foot_shift) is the part of the knee-at-the-bottom
    change the foot made by itself: whether that knee moved is read without it,
    and the two readings are still printed as each clip measured them."""
    then = {r.get("field"): r for r in before if r.get("value") is not None}
    moved = []
    for row in rows:
        old = then.get(row.get("field"))
        if row.get("value") is None or old is None or not row.get("band"):
            continue
        v, was = float(row["value"]), float(old["value"])
        base = was - knee_shift if row.get("field") == "knee_at_bdc" else was
        better = _RANK.get(row.get("status"), 0) - _RANK.get(old.get("status"), 0)
        if row.get("unit") == "°":
            if abs(v - base) < _ANGLE_NOISE:
                continue
        elif not better:
            continue
        gap = _miss(row, v) - _miss(row, base)
        if better:
            word, tone = ("Further out", "bad") if better > 0 else ("Back in range" if row.get("status") == "good" else "Closer", "good")
        elif gap:
            word, tone = ("Further out", "bad") if gap > 0 else ("Closer", "good")
        else:
            word, tone = "Still in range", "info"
        moved.append({"label": str(row["label"]).split(" · ")[0], "then": _row_value({**row, "value": was}),
                      "now": _row_value(row), "word": word, "tone": tone})
    return moved


# The coach's crank words, from text written before the prompt said not to.
_COACH_WORDS = [
    (re.compile(r"\s*\((?:BDC|TDC)\)"), ""),
    (re.compile(r"\bBDC knee angle\b"), "knee angle at the bottom of the stroke"),
    (re.compile(r"\bTDC knee angle\b"), "knee angle at the top of the stroke"),
    (re.compile(r"\b(?:at )?BDC\b"), "at the bottom of the stroke"),
    (re.compile(r"\b(?:at )?TDC\b"), "at the top of the stroke"),
    (re.compile(r"\bbottom of stroke\b"), "bottom of the stroke"),
    (re.compile(r"\btop of stroke\b"), "top of the stroke"),
]
# "Worth a look" lines name a metric the way the prompt does; the plan by field.
_LOOK_FIELD = [("knee angle at bottom", "knee_at_bdc"), ("knee angle at the bottom", "knee_at_bdc"),
               ("knee angle at top", "knee_at_tdc"), ("knee angle at the top", "knee_at_tdc"),
               ("hip angle at top", "hip_at_tdc"), ("hip angle at the top", "hip_at_tdc"),
               ("trunk angle", "trunk_angle"), ("elbow angle", "elbow_angle"),
               ("shoulder angle", "shoulder_angle"), ("cadence", "cadence"), ("trunk lean", "trunk_lean")]


def _coach_text(text: str, planned: set[str]) -> str:
    """The coach's text as the report prints it: crank jargon spelled out, and the
    checklist without the lines the plan below already says, so a fix isn't read
    four times in two sizes ("3-5 mm" there, "5 mm" here)."""
    from app.services.video_analysis.llm_recommendations import split_glued_bullets

    text = split_glued_bullets(text)
    for pat, rep in _COACH_WORDS:
        text = pat.sub(rep, text)
    out, in_look, kept = [], False, 0
    for line in text.splitlines():
        if re.match(r"\s*\**Worth a look\**\s*$", line):
            in_look, kept = True, 0
            out.append(line)
            continue
        if in_look and re.match(r"\s*\**(Next session|Overall|Fix first)", line):
            in_look = False
        if in_look and line.lstrip().startswith("- "):
            head = line.split("**")[1].lower() if line.count("**") >= 2 else ""
            field = next((f for k, f in _LOOK_FIELD if head.startswith(k)), None)
            if field and field in planned:
                continue
            kept += 1
        out.append(line)
    if not kept:
        out = [ln for ln in out if not re.match(r"\s*\**Worth a look\**\s*$", ln)]
    text = "\n".join(out)
    # "Nothing to fix" over a checklist that names a saddle change read as a
    # contradiction; with things to look at it is "Nothing urgent".
    if kept:
        text = re.sub(r"\*\*\s*Nothing to fix\s*\*\*", "**Nothing urgent**", text, count=1, flags=re.I)
    return text


# Red readings whose fix is one thing the rider does, not a bike change with
# several possible causes: for these the flagged block says what to try
# instead of "no single change follows" (the head, Gona 2026-11-28).
_ONE_CHANGE_FIELDS = {"helmet_above_back"}


# The article behind a card, by the path the fit plan carries.
_ARTICLES = {"/academy/kona-2026-hip-over-crank": "Kona Pros Don't Sit Higher. They Sit Further Forward."}


def _and_more(names: list[str], keep: int = 2) -> str:
    """"A, B and 4 more": a short list that says it is short."""
    if len(names) <= keep + 1:
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return ", ".join(names[:keep]) + f" and {len(names) - keep} more"


def athlete_name(meta: dict[str, Any]) -> str:
    """The athlete's name, or "" when all the account holds is an email.

    An email is an account, not a person. In the header of a personal report
    it reads like a log line, and in the page footer it is the reader's own
    address printed on every page (Artur, 2026-12-24). _doc_title has kept it
    out of the saved file name on the same grounds since it was written; this
    is that rule everywhere else the name is printed. A coach's report carries
    the athlete's real name and is unaffected.
    """
    who = str(meta.get("athlete") or "").strip()
    return "" if "@" in who else who


def foot_line(meta: dict[str, Any], sport: str) -> str:
    """Whose report, on every page after the cover: athlete, sport, when filmed."""
    who = athlete_name(meta)
    return " · ".join(x for x in (who, _SPORT.get(sport, sport.title()),
                                  f"Filmed {meta['filmed']}" if meta.get("filmed") else "") if x)


def doc_title(result: dict[str, Any], meta: dict[str, Any]) -> str:
    sport = result.get("sport_type") or result.get("sport") or ""
    return _doc_title(meta, _SPORT.get(sport, sport.title()))


def _doc_title(meta: dict[str, Any], sport_name: str) -> str:
    """A browser names the saved file after this, so it says whose report it is. An
    account's email is left out: it isn't a name, and it would land in a file name."""
    parts = [athlete_name(meta), sport_name, str(meta.get("filmed") or "")]
    return ", ".join(p for p in parts if p) or "Flapp report"


# The notes that make the whole clip doubtful, as against one number on it: a shaky
# camera costs vertical oscillation, the chainring side costs the knee.
_LOW_TRUST_CODES = {"framing", "duration", "position", "knee_unsteady"}
_RESHOOT = {
    "knee_unsteady": "keep the near leg in full view with the light behind the camera and the camera still",
    "duration": "keep the whole body in the frame for the whole clip",
    "position": "run the clip with the position actually ridden",
}


# Under the lead picture. On a bike the hip drawn on it (93 deg at the bottom of
# the stroke) and the table's "Hip at the top" (54) were read as one angle
# measured twice (Gona, 2026-11-10).
_LEAD_CAPTION = {
    "bike": ("One frame, near the bottom of the pedal stroke: the angles drawn are this moment's. "
             "The report reads its numbers across every pedal stroke, and the hip in the "
             "table is at the top of the stroke."),
    "": "One moment from the clip. The report reads its numbers across the whole clip, so they can differ from these.",
    # a photo is its one frame: there is no clip behind it to differ from
    "photo": "One photo: the angles drawn on it are the ones this report reads.",
}


def _is_photo(result: dict[str, Any]) -> bool:
    """A photo result: verdicts on ``angles_with_context``, no per-clip statistics."""
    return bool(result.get("angles_with_context")) and not result.get("angle_statistics")


def hob_gap_text(hob: dict[str, Any]) -> str:
    """The gap to the Kona pros in centimetres, with what the centimetres are
    scaled from. A bare "5.4 cm" off a 2D clip with nothing marked read as a
    number from nowhere (Gona, 2026-11-10): it is the angle gap times the crank-
    to-hip distance, measured off the crank arm when the pedal axle is marked
    and a typical 83 cm when not -- and then it is approximate and says so."""
    gap, deg = hob.get("gap_pro_cm"), hob.get("gap_pro_deg")
    if not isinstance(gap, (int, float)) or not isinstance(deg, (int, float)):
        return ""
    side = "ahead of" if deg > 0 else "behind"
    reach = hob.get("crank_to_hip_cm")
    if hob.get("scale_source") in ("crank_given", "crank_default") and isinstance(reach, (int, float)):
        return (f"{abs(gap):.1f} cm {side} the Kona pros' middle: {abs(deg):.1f}° at your "
                f"{reach:.0f} cm from crank axle to hip, scaled off the crank arm.")
    return (f"About {abs(gap):.0f} cm {side} the Kona pros' middle: {abs(deg):.1f}° at a typical "
            "83 cm from crank axle to hip. Mark the pedal axle for your own scale.")


def crop_keyframe(data_uri: Any, band: Any) -> Any:
    """The lead picture cut to the rows the analysis kept for it
    (video_visualizer._keyframe_crop); anything unexpected returns it as it was."""
    if not (isinstance(data_uri, str) and data_uri.startswith("data:image/")
            and isinstance(band, (list, tuple)) and len(band) == 2):
        return data_uri
    try:
        import base64
        import io

        from PIL import Image

        y0, y1 = float(band[0]), float(band[1])
        if not 0.0 <= y0 < y1 <= 1.0 or y1 - y0 < 0.2:
            return data_uri
        img = Image.open(io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1])))
        w, h = img.size
        cut = img.convert("RGB").crop((0, int(round(y0 * h)), w, int(round(y1 * h))))
        buf = io.BytesIO()
        cut.save(buf, "JPEG", quality=86)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001 -- the uncut picture is always a fallback
        return data_uri


def _low_trust(film: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [n for n in film if n.get("level") == "bad" and n.get("code") in _LOW_TRUST_CODES]


def _reshoot(low: list[dict[str, Any]], sport: str = "") -> str:
    """What the next clip needs, from what was wrong with this one."""
    asks = []
    for n in low:
        if n["code"] == "framing":
            asks.append("film closer, so the body fills most of the frame"
                        if str(n.get("short")).startswith("small")
                        else "send the original file from the camera roll")
        elif n["code"] == "duration" and "trackable" not in str(n.get("text")):
            # A clip that is simply short: "keep the whole body in the frame"
            # was the advice for a 2.9 s clip the rider never left (Gona,
            # 2026-11-28). The frame advice stays for footage the body left.
            moves = {"bike": "pedal strokes", "run": "strides"}.get(sport, "pedal strokes or strides")
            asks.append(f"film 10-15 seconds, at least eight {moves}")
        else:
            asks.append(_RESHOOT[n["code"]])
    return "; ".join(asks)


def _fit_note(note: Any, changes: int) -> str:
    """The fit plan's sequence note. A saved report still carries the old "5mm
    only" beside "Lower saddle about 23 mm", and an order of one is no order."""
    s = str(note or "").replace("Each adjustment: 5mm only, ride 30 minutes before reassessing.", FIT_STEP_NOTE)
    return re.sub(r"Adjust in order: [^.]*\.\s*", "", s) if changes < 2 else s


# A finding about a number that also has a tile prints the tile's name and value:
# the analyzer's "Min knee" is the single lowest frame, the tile the stride's.
_ISSUE_ROW = {"insufficient_knee_drive": "knee_swing", "low_cadence": "cadence",
              "excessive_forward_lean": "trunk_lean"}


_EXTRA_CSS = """
.app-qr{display:flex;align-items:center;gap:12px;margin:18px 0 0;padding:10px 0 0;border-top:1px solid #DCE2EA;break-inside:avoid}
.app-qr svg{width:22mm;height:22mm;display:block}
.app-qr b{display:block;font-size:9.6pt;color:#14294B}
.app-qr span{font-size:8.6pt;color:#5C6675}
/* A browser prints its date, title and the page's address in any page margin, and
   the box for it is ticked by default: every page of a coach's document carried its
   /r/ link. No margin, no room for them. A repeating table head and foot make the
   space instead; the cover bleeds to the edge and sits outside. */
@page{size:A4;margin:0}
@page:first{margin:0}
.flow{width:100%;border-collapse:collapse;break-before:page}
.flow td{padding:0}
.flow thead td{height:14mm}
.flow tfoot td{height:16mm;vertical-align:middle}
.run-foot{display:flex;justify-content:space-between;gap:12px;font-size:7.6pt;color:#6E7787;border-top:1px solid #DCE2EA;padding-top:5px}
.flow section:first-child{break-before:auto}
/* Only the page-flow table itself: ".flow tr" also caught the range table inside
   it, and on a phone every cell of that one fell into a narrow column of its own
   (Artur 2026-12-03, a coach's draft opened on an iPhone). */
@media screen{
  .flow,.flow>tbody,.flow>tbody>tr,.flow>tbody>tr>td{display:block}
  .flow>thead,.flow>tfoot{display:none}
}
.screen{position:sticky;top:0;z-index:5;display:flex;gap:12px;align-items:center;justify-content:space-between;
  background:#14294B;color:#fff;margin:0 -15mm 0;padding:10px 15mm;font:600 10pt 'Manrope',sans-serif}
.screen button,.screen .dl{font:700 10pt 'Manrope',sans-serif;background:#F1553F;color:#fff;border:0;border-radius:6px;padding:10px 16px;cursor:pointer;text-decoration:none;white-space:nowrap}
@media print{.screen{display:none}}
/* A phone clip is tall. In a wide box it was 63% dark bars, so the frame takes the
   height it needs and the cards sit beside it. */
.lead{display:flex;gap:14px;align-items:flex-start;margin:14px 0 0}
.lead img{display:block;width:auto;max-width:100mm;max-height:150mm;border-radius:8px}
/* iPhone prints on US Letter with its own margins and ignores size:A4: the cover
   was two pages there. Sized for the smaller page. */
@media print{.lead img{max-height:108mm;max-width:80mm}}
.lead-side{flex:1;min-width:0}
.lead-side .glance{grid-template-columns:minmax(0,1fr);margin:0}
.lead-side .cap{margin:10px 0 0}
.glance{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin:14px 0 0}
.glance .card{border-top:3px solid #2F6DE0}
.glance .card.fix{border-top-color:#F1553F}
.glance .card.ok{border-top-color:#2E9E5B}
.glance b{display:block;font:italic 800 11pt 'Archivo',sans-serif;color:#14294B;margin:2px 0 3px}
/* A heading stays with what it heads: break-after alone doesn't hold inside the
   table the pages flow in. */
.keep{break-inside:avoid}
.since{border:1px solid #DCE2EA;border-radius:8px;padding:10px 14px;margin:0 0 14px;break-inside:avoid}
.since-score{font:italic 800 13pt 'Archivo',sans-serif;color:#14294B;margin:2px 0 6px}
.since-row{display:grid;grid-template-columns:minmax(0,1fr) auto auto;gap:10px;align-items:center;padding:3px 0;border-top:1px solid #EEF1F5;font-size:9pt}
.since-v{font:500 8.6pt 'IBM Plex Mono',monospace;color:#14294B}
.since p:last-child{font-size:8pt;color:#6E7787;margin:6px 0 0}
.finding{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;border:1px solid #DCE2EA;border-radius:8px;padding:10px 14px;margin:0 0 8px;break-inside:avoid}
.finding h3{margin:0}
.finding p{grid-column:1/-1;margin:0}
.finding .chip{justify-self:start}
.coachtext{border-left:3px solid #2F6DE0;padding:2px 0 2px 14px;margin:0 0 14px}
.coachbrand{display:flex;align-items:center;gap:12px;margin:0 0 6px}
.coachbrand img{height:44px;width:auto;max-width:150px;background:#fff;border-radius:4px;padding:3px}
.coachbrand b{display:block;font:600 14pt 'IBM Plex Sans',sans-serif;color:#fff}
.coachbrand small{display:block;font-size:8pt;color:#C5D3EA}
.coachnote{background:#F3F5F8;border-left:3px solid #14294B;border-radius:4px;padding:10px 14px;margin:0 0 14px;break-inside:avoid}
.coachnote p{margin:4px 0 0}
.coachtext h3{margin:12px 0 4px}
.coachtext h3:first-child{margin-top:0}
.ok-list li{margin:0 0 3px}
.hob{display:grid;grid-template-columns:auto 1fr;gap:16px;align-items:center;background:#F3F5F8;border-radius:8px;padding:12px 16px;margin:4px 0 12px;break-inside:avoid}
.prio a{color:#2459C2;font-weight:600;text-decoration:none}
.prio .url{display:block;font:7.6pt 'IBM Plex Mono',monospace;color:#6E7787}
.hob .big{font:italic 900 26pt/1 'Archivo',sans-serif;color:#14294B}
.cover-grid3{display:grid;grid-template-columns:auto minmax(0,1fr) minmax(0,1.15fr);gap:18px;align-items:center;margin:16px 0 4px}
.brand{font-size:17pt;gap:0}
.bd-h span{white-space:nowrap}
.bd{border-left:1px solid #2A4170;padding-left:16px}
.bd-h{display:flex;justify-content:space-between;gap:10px;font:500 7pt 'IBM Plex Mono',monospace;letter-spacing:.1em;text-transform:uppercase;color:#8EA6CF;margin:0 0 5px}
.bd-note{font-size:7.4pt;line-height:1.35;color:#C5D3EA;margin:6px 0 0}
.bd-row{display:grid;grid-template-columns:minmax(0,1fr) 14mm 7mm 8mm;gap:6px;align-items:center;font-size:8.4pt;line-height:1.3;padding:1.5px 0;color:#fff}
.bd-n{overflow-wrap:anywhere}
.bd-b{height:5px;background:#2A4170;border-radius:3px;overflow:hidden}
.bd-b i{display:block;height:100%;border-radius:3px}
.bd-v{font:600 8.4pt 'IBM Plex Mono',monospace;text-align:right}
.bd-w{font:8pt 'IBM Plex Mono',monospace;color:#8EA6CF;text-align:right}
.tiles{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:4px 0 12px}
.tile{border:1px solid #DCE2EA;border-radius:8px;padding:10px 12px 8px;break-inside:avoid}
/* Safari cuts a grid item across pages whatever break-inside says; an inline
   block it can't. */
@media print{.tiles{display:block;font-size:0}.tile{display:inline-block;vertical-align:top;width:calc(50% - 5px);margin:0 0 10px;font-size:9.6pt}.tile:nth-child(odd){margin-right:10px}}
.tile-h{display:flex;justify-content:space-between;align-items:flex-start;gap:8px}
.tile-l{font-weight:700;color:#14294B;font-size:9.6pt}
.grbar{margin-top:6px}
.gr-chips{position:relative;height:15px}
.gr-chip{position:absolute;transform:translateX(-50%);white-space:nowrap;font:600 9.4pt 'IBM Plex Mono',monospace}
.gr-chip.good{color:#1F7A45}.gr-chip.warn{color:#9A5E0B}.gr-chip.bad{color:#B8371F}
.gr-track{position:relative;height:10px;margin-top:2px}
.gr-track:before{content:"";position:absolute;left:0;right:0;top:4px;height:2px;background:#B9C2CF}
.gr-band{position:absolute;top:1px;height:8px;background:#DDEFE3;border:1px solid #2E9E5B;border-radius:2px;box-sizing:border-box}
.gr-mk{position:absolute;top:-3px;width:2px;height:16px;background:#14181F;transform:translateX(-1px)}
.duo{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 7px;align-items:start}
.duo .gr-track,.duo-p{grid-column:1/-1}
.duo .gr-track{margin-bottom:5px}
.duo-v{grid-column:1/-1;font:600 9.4pt 'IBM Plex Mono',monospace;color:#14181F}
.duo-n{font-size:7.6pt;line-height:12px;color:#3A4558;white-space:nowrap}
.duo-c{text-align:right;font:7.6pt/12px 'IBM Plex Mono',monospace;color:#5C6675;white-space:nowrap}
.duo-c.gr-opt{color:#1F7A45;font-weight:600}
.duo .gr-track{margin-top:1px}
.duo-p{position:relative;height:23px}
.duo-p .gr-mk{top:-1px;height:13px}
.duo-s{position:relative;height:11px;font:7.2pt/11px 'IBM Plex Mono',monospace;color:#5C6675}
.duo-p .duo-s{position:absolute;left:0;right:0;top:13px}
.duo-s span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.duo-s .duo-med{font-weight:700;color:#14181F}
.duo-h{margin-top:4px;text-transform:none;letter-spacing:0}
.duo-h .duo-s{font-family:'IBM Plex Sans',sans-serif}
.gr-all{position:absolute;left:8%;width:84%;top:5px;height:0;border-top:1.5px dashed #6E7787}
.gr-all:before,.gr-all:after{content:"";position:absolute;top:-4px;width:1.5px;height:7px;background:#6E7787}
.gr-all:before{left:0} .gr-all:after{right:0}
.gr-mid{position:absolute;left:29%;width:42%;top:2px;height:8px;background:#B9C2CF;border-radius:2px}
.gr-pt{position:absolute;left:50%;top:1px;width:2px;height:10px;background:#14294B;transform:translateX(-1px)}
.gr-scale{display:flex;justify-content:space-between;font:7.6pt 'IBM Plex Mono',monospace;color:#6E7787;margin-top:3px}
.gr-scale .gr-opt{color:#1F7A45;font-weight:600}
.gr-pro{font:7.8pt 'IBM Plex Mono',monospace;color:#5C6675;margin-top:4px}
.gr-pro small{color:#8A93A1}
.gr-pm{display:inline-block;width:2px;height:9px;background:#14294B;opacity:.55;margin-right:5px;vertical-align:-1px}
.gr-none{font-size:8.4pt;color:#8A93A1;margin-top:8px}
.tile-how{font-size:7.8pt;line-height:1.35;color:#6B7584;margin-top:6px;display:flex;gap:8px;align-items:center}
.gr-text{font-size:8.6pt;color:#5C6675;margin-top:8px}
/* The app's range table (metrics_table). */
/* Tight on purpose: eleven rows of a bike table against one A4 page.
   Two rows alone overleaf (Artur, 2026-12-24) is a page nobody reads. */
.mt{width:100%;border-collapse:collapse;border:1px solid #DCE2EA;border-radius:8px;margin:4px 0 12px;font-size:9pt}
.mt th{font:500 7pt 'IBM Plex Mono',monospace;letter-spacing:.1em;text-transform:uppercase;color:#6E7787;text-align:left;
  padding:8px 10px;background:#F6F7F9;border-bottom:1px solid #DCE2EA}
.mt th.mt-yh{text-align:right}
.mt-g td{background:#EFF1F4;font-size:8pt;color:#5C6675;padding:4px 10px;border-top:1px solid #DCE2EA}
.mt-g b{color:#14294B}
.mt-r td{padding:5px 10px;border-top:1px solid #E6EAF0;vertical-align:middle}
.mt-r{break-inside:avoid;page-break-inside:avoid}
.mt-m{width:34%}
.mt-mh{display:flex;gap:8px;align-items:center}
.mt-fig{flex:none;width:46px;height:46px}
.numbers-start{break-before:page}
.pm-sprite{position:absolute;width:0;height:0;overflow:hidden}
.pm{--c-head:#14294B;--c-bg:#fff;--c-coral:#F1553F;--pm-dot:#F1553F}
.pm-good{--pm-dot:#1F7A45}.pm-warn{--pm-dot:#9A5E0B}.pm-bad{--pm-dot:#B8371F}.pm-info{--pm-dot:#8A929E}
.tile-how .pm{flex:none;width:29px;height:29px}
.mt-mh b{color:#14294B;font-size:9.4pt}
.mt-how{font-size:7.4pt;line-height:1.3;color:#6B7584;margin-top:1px}
/* The faster-scenario steps: one numbered change per group of readings. */
.fstep{display:grid;grid-template-columns:16px minmax(0,1fr);gap:10px;align-items:start;margin:10px 0 0;break-inside:avoid}
.fstep-n{font:600 10pt 'IBM Plex Mono',monospace;color:#2F6DE0;line-height:1.3}
.fstep b{display:block;font:600 10pt 'IBM Plex Sans',sans-serif;color:#14294B}
.fstep-m{display:block;font:500 8.6pt 'IBM Plex Mono',monospace;color:#3A4558;margin-top:1px}
.fstep-w{display:block;font-size:8pt;color:#6E7787;margin-top:1px}
.srcs{margin-top:12px;break-inside:auto}
.srcs ul{list-style:none;margin:6px 0 0;padding:0}
.srcs li{font-size:7.8pt;line-height:1.45;color:#3A4558;margin:0 0 5px;break-inside:avoid}
.srcs .src-b{font-size:6.6pt;letter-spacing:.06em;text-transform:uppercase;color:#6B7584;border:.6pt solid #C9CED6;border-radius:8pt;padding:0 5pt;margin:0 6pt}
.srcs a{color:#2457C5;text-decoration:none}
.mt-y{width:11%;text-align:right;font:700 12pt 'IBM Plex Mono',monospace;color:#14181F;white-space:nowrap}
.mt-y.good{color:#1F7A45}.mt-y.warn{color:#9A5E0B}.mt-y.bad{color:#B8371F}
.mt-b{width:39%}
.mt-b .grbar{margin-top:0}
.mt-st{width:16%;font-size:8.6pt;color:#5C6675}
.mt-st b{display:inline-block;padding:1px 7px;border-radius:4px;background:#EFF1F4;font-weight:600}
.mt-st.good b{color:#14532A;background:#E6F4EC}.mt-st.warn b{color:#6B4E06;background:#F7EAC8}.mt-st.bad b{color:#7E1611;background:#F6D9D6}
.mt-d{font:8pt 'IBM Plex Mono',monospace;color:#5C6675;margin-top:1px}
.mt .gr-mk.good{background:#1F7A45}.mt .gr-mk.warn{background:#C97B10}.mt .gr-mk.bad{background:#B8371F}
.gr-text b{color:#14294B;font-weight:700}
.facts dd{overflow-wrap:anywhere;min-width:0}
.foot{margin:18px 0 0;padding-top:10px;border-top:1px solid #DCE2EA;font-size:8pt;color:#6E7787;display:flex;justify-content:space-between}
@media print{.foot{display:none}}
.filmnote{background:#FFF3DC;border-left:3px solid #E5A23A;border-radius:4px;padding:10px 14px;margin:0 0 14px;break-inside:avoid}
.filmnote ul{margin:4px 0 0}
.filmnote li{margin:0 0 3px}
/* The document is A4 in millimetres, and a coach's link opens on a phone. Screen
   only: Save as PDF prints the A4 page from any device. */
@media screen and (max-width:720px){
  body{padding:0 16px;font-size:14px}
  .screen{margin:0 -16px;padding:10px 16px;font-size:13px}
  .screen button,.screen .dl{flex:none;font-size:13px}
  .cover-band{margin:0 -16px;padding:24px 16px 20px}
  .cover-band h1{font-size:30px}
  .cover-grid3{grid-template-columns:auto minmax(0,1fr);gap:14px}
  .ring{width:96px;height:96px}
  .facts{font-size:13px;gap:3px 10px}
  .facts dd{overflow-wrap:anywhere;min-width:0}
  .bd{grid-column:1/-1;border-left:0;padding-left:0;border-top:1px solid #2A4170;padding-top:12px}
  .bd-row{grid-template-columns:minmax(0,1fr) 72px 26px 32px;font-size:13px}
  .lead{flex-direction:column}
  .lead img{width:100%;max-width:100%;max-height:none}
  .glance,.tiles,.two{grid-template-columns:minmax(0,1fr)}
  .prio dl{grid-template-columns:minmax(0,1fr)}
  .prio dt{padding-top:6px}
  .legend,.foot{flex-wrap:wrap;gap:6px 14px}
  h2{font-size:24px}
  h3{font-size:16px}
  /* the range table, one reading a block: name, then the value and its status,
     then the bar */
  .mt thead{display:none}
  .mt,.mt tbody{display:block}
  .mt-g,.mt-g td{display:block}
  .mt-r{display:grid;grid-template-columns:minmax(0,1fr) auto;grid-template-areas:"m m" "st y" "b b";gap:6px 12px;padding:12px;border-top:1px solid #E6EAF0}
  .mt-r td{display:block;width:auto;padding:0;border:0}
  .mt-m{grid-area:m}.mt-y{grid-area:y;align-self:center;font-size:16px}.mt-st{grid-area:st;align-self:center;font-size:13px}.mt-b{grid-area:b}
  .mt-mh b{font-size:15px}
  .mt-how{font-size:12px}
  .mt-fig{width:44px;height:44px}
}
"""


def _rows_of(result: dict[str, Any], sport: str) -> list[dict[str, Any]]:
    return metric_rows(result) if sport == "bike" else plan_rows(result)


def card_key(p: dict[str, Any]) -> str:
    """A plan card's name for the coach's edits: what it measures and what it asks."""
    return f"{p.get('metric') or p.get('label') or ''}|{p.get('action') or p.get('drill') or ''}"


def _apply_card_edits(prios: list[dict[str, Any]], cards: Any) -> list[dict[str, Any]]:
    """The plan as the coach left it: their order, their words, without the cards
    they hid. A card they never saw (the plan changed after they edited it) keeps
    Flapp's words and goes last."""
    if not isinstance(cards, list):
        return prios
    by_key = {p["key"]: p for p in prios}
    out = []
    for c in cards:
        p = by_key.pop(str((c or {}).get("key")), None) if isinstance(c, dict) else None
        if p is None or c.get("hidden"):
            continue
        p = dict(p)
        for field, slot in (("title", "drill"), ("why", "why"), ("do", "instruction")):
            if isinstance(c.get(field), str):
                p[slot] = c[field].strip() or None
        out.append(p)
    return out + list(by_key.values())


def render_report_html(result: dict[str, Any], meta: dict[str, Any],
                       out: dict[str, Any] | None = None) -> str:
    """The whole document. ``meta``: athlete, setup, filmed, prepared,
    position_label, keyframe and kinogram data URIs, and ``previous``:
    {filmed, result} of the last like-for-like clip, when there is one.

    A coach's report carries ``edits`` (result.coach_edits: their words over
    Flapp's), ``draft`` (not sent yet) and ``reviewed`` ("name · date"). ``out``,
    when given, gets the plan cards and the coach text as Flapp wrote them, for
    the coach's review screen."""
    from app.services.video_analysis.biomechanics.action_plan_builder import current_road_trunk
    from app.services.video_analysis.biomechanics.axle_level import current_level
    from app.services.video_analysis.biomechanics.legs_unread import plan_for

    result = current_level(current_road_trunk(result))
    sport = result.get("sport_type") or result.get("sport") or ""
    plan = result.get("training_plan") or {}
    # Filtered here as well as in the builder: a saved run still has it leading.
    prios = [{**p, **_OLD_DRILL.get(str(p.get("drill")), {})} for p in plan.get("top_3_priorities") or []
             if p.get("metric") != "foot_strike"]
    strong = plan.get("strong_points") or []
    # Read against the crank here too: a crank marked before this rule existed
    # left a plan saying 5 mm.
    hob = (result.get("sport_specific_metrics") or {}).get("hip_over_bb") or result.get("hip_over_bb")
    # No score, no fit plan: a saved withheld result still carries one (the
    # runner stopped writing it 2026-12-10, IMG_7140).
    # A clip that only lost its legs keeps the torso and arm cards.
    fit = plan_for(result.get("score_withheld"), apply_hip_over_bb(
        result.get("fit_plan") or {}, hob, result.get("cycling_position"))) or {}
    if sport == "bike" and not prios:
        # A bike's plan is its fit plan: what to adjust, in order, by how much.
        prios = _fit_priorities(fit)
        strong = strong or [{"description": g.get("label") or g.get("metric")}
                            for g in fit.get("good_metrics") or []]
    issues = result.get("detected_issues") or []
    coach = ((result.get("ai_recommendations") or {}).get("report")
             or (result.get("ai_recommendations") or {}).get("summary") or "")
    if sport == "bike" and result.get("score_withheld"):
        coach = ""      # no score, no fit advice (runner, 2026-12-15)
    rows = _rows_of(result, sport)
    sc = result.get("score") if isinstance(result.get("score"), dict) else {}
    score = result.get("technique_score") if result.get("technique_score") is not None else sc.get("overall_score")
    grade = result.get("letter_grade") or sc.get("grade")
    side = result.get("camera_side")
    position = meta.get("position_label") or str(result.get("cycling_position") or "").replace("_", " ")

    facts = [
        ("Athlete", athlete_name(meta)),
        ("Sport", " · ".join(x for x in (_SPORT.get(sport, sport.title()), position if sport == "bike" else "") if x)),
        ("Setup", meta.get("setup")),
        ("Filmed", meta.get("filmed")),
        ("Camera", ("both sides" if side == "both" else f"{side} side"
                    + (" · chainring side" if sport == "bike" and side == "right" else "")) if side else None),
        ("Prepared", str(meta.get("prepared") or "").removeprefix("Prepared ")),
    ]
    def head(eyebrow: str, title: str) -> str:
        return f"<div class='head'><div class='eyebrow'>{_e(eyebrow)}</div><h2>{_e(title)}</h2><div class='speed'></div></div>"

    # Read from the capture report here, so a report saved before these notes
    # existed carries them as well. ``capture_bars`` is the coach's own grid.
    film = film_notes_of(result, meta.get("capture_bars")) or []
    film_codes = {n.get("code") for n in film}
    low = _low_trust(film)
    # Advice worked out against the wrong ranges is worse than none: "raise the bars"
    # to a rider on aero bars. The numbers stay, under a note that says what they are.
    withheld = result.get("score_withheld") if isinstance(result.get("score_withheld"), dict) else {}
    wrong_ranges = "position" in film_codes or withheld.get("reason") == "position_mismatch"
    if wrong_ranges:
        prios, strong, issues = [], [], []
    for p in prios:
        p["key"] = card_key(p)
    base_prios = list(prios)
    edits = meta.get("edits") if isinstance(meta.get("edits"), dict) else {}
    prios = _apply_card_edits(prios, edits.get("cards"))
    if meta.get("reviewed"):
        facts.append(("Reviewed", meta["reviewed"]))
    if low:
        facts.append(("Reliability", "Low · " + ", ".join(str(n["short"]) for n in low)))
    facts_html = "".join(f"<dt>{_e(k)}</dt><dd>{_e(v)}</dd>" for k, v in facts if v)

    # Everything that counts or lists the numbers reads the same rows, so the
    # cover, the "leave these alone" line and the tiles can't disagree.
    by_field = {r.get("field"): r for r in rows}
    graded = [r for r in rows if r.get("value") is not None and r.get("band")]
    has_pro = any(r.get("pro") for r in rows)
    if rows:
        ok_names = [str(r["label"]).split(" · ")[0] for r in graded if r.get("status") == "good"]
    else:
        ok_names = [n for n in (str(s.get("description") or "").split(":")[0].split(" (")[0] for s in strong) if n]

    def prio_label(p: dict[str, Any]) -> str:
        named = _RUN_ROW.get(str(p.get("metric")))
        return named[0] if named else str(p.get("label") or "")

    if wrong_ranges:
        ok_names = []
    # Against the last clip of the same setup, side and position (me._previous_clip).
    # A doubtful clip gets none: what moved is the one thing it can't say.
    previous = meta.get("previous") if not low else None
    moved = changes_since(
        rows, _rows_of(previous["result"], sport),
        knee_shift=comparison_shift(ankle_of(previous["result"]), ankle_of(result),
                                    applied_of(previous["result"]), applied_of(result)) if sport == "bike" else 0.0,
    ) if previous else []
    then_score = (previous or {}).get("result", {}).get("technique_score")
    show_scores = bool(moved) and isinstance(then_score, (int, float)) and isinstance(score, (int, float))
    since_card = (f"<div class='card'><div class='eyebrow'>Since {_e(previous['filmed'])}</div>"
                  f"<b>{f'{then_score:.0f} → {score:.0f}' if show_scores else 'No real change'}</b>"
                  + (f"{len(moved)} measurement{'s' if len(moved) != 1 else ''} moved" if moved
                     else "Nothing moved beyond the method's own error") + "</div>") if previous else ""
    first = prios[0] if prios else None
    glance = "".join([
        f"<div class='card fix'><div class='eyebrow'>Film again first</div><b>{_e(str(low[0]['short']).capitalize())}</b>"
        "Confirm on a better clip before changing anything</div>" if low else
        f"<div class='card fix'><div class='eyebrow'>{'Worth a look' if grade == 'A' else 'Fix first'}</div><b>{_e(prio_label(first))}</b>{_e(_clean(first.get('cue') or first.get('drill') or first.get('why')))}</div>"
        if first else "",
        since_card,
        # The card used to lead with ok_names[0] and count the rest, which read
        # as a list cut off mid-sentence: why the knee at the top and not the
        # five others (Artur, 2026-12-24). The count leads; the names follow.
        f"<div class='card ok'><div class='eyebrow'>Already working</div>"
        f"<b>{len(ok_names)} measurement{'s' if len(ok_names) != 1 else ''}</b>"
        f"{_e(_and_more(ok_names))} where {'they' if len(ok_names) != 1 else 'it'} should be</div>" if ok_names else "",
        f"<div class='card'><div class='eyebrow'>Measured</div><b>{len(graded)} number{'s' if len(graded) != 1 else ''}</b>"
        f"each against its range{', with the Kona pro field' if has_pro else ''}</div>" if graded else "",
    ])

    # A coach's report carries the coach's mark where Flapp sat; Flapp moves to
    # a line under it, as the instrument rather than the author.
    coach_brand = meta.get("coach") or {}
    logo = coach_brand.get("logo") or ""
    brand = (
        "<div class='coachbrand'>"
        + (f"<img src='{_e(logo)}' alt=''>" if str(logo).startswith("data:image/") else "")
        + f"<div><b>{_e(coach_brand.get('name'))}</b>"
        + (f"<small>{_e(coach_brand.get('tagline'))}</small>" if coach_brand.get("tagline") else "")
        + "<small>Measured with Flapp · getflapp.com</small></div></div>"
    ) if (coach_brand.get("name") or logo) else '<div class="brand">Flapp<span class="dot">.</span></div>'
    note = str(meta.get("coach_note") or "").strip()
    note_by = meta.get("coach_note_by") or coach_brand.get("name") or "Your coach"
    note_html = (
        f"<div class='coachnote'><div class='eyebrow'>{_e(note_by)}’s notes</div>"
        + "".join(f"<p>{_e(p)}</p>" for p in note.split("\n") if p.strip())
        + "</div>"
    ) if note else ""
    film_html = (
        "<div class='filmnote'><div class='eyebrow'>How this clip was filmed</div><ul>"
        + "".join(f"<li>{_e(n['text'])}</li>" for n in film)
        + "</ul></div>"
    ) if film else ""

    cover = f"""
<section>
  <div class="screen"><span>{"Draft · only you see it until you approve and send it" if meta.get("draft") else "Your Flapp report · use Print, then “Save as PDF”"}</span>{f'<a class="dl" href="{_e(meta["pdf_url"])}">Download PDF</a>' if meta.get("pdf_url") else '<button onclick="window.print()">Save as PDF</button>'}</div>
  <div class="cover-band">
    {brand}
    <h1>Technique Report</h1>
    <div class="sub">{"What this clip suggests, and what to film next." if low else "What to fix, in what order, and the numbers behind it."}</div>
    <div class="cover-grid3">{_ring(score, grade)}<dl class="facts">{facts_html}</dl>{_bd_html(breakdown_items(result), _score_notes(result, score, rows))}</div>
  </div>
  {f'<div class="lead"><img src="{crop_keyframe(meta["keyframe"], (result.get("sport_specific_metrics") or {}).get("keyframe_crop"))}" alt="A frame from the clip, with its angles drawn on it"><div class="lead-side"><div class="glance">{glance}</div><p class="cap">{_e(_LEAD_CAPTION["photo"] if _is_photo(result) else _LEAD_CAPTION.get(sport, _LEAD_CAPTION[""]))}</p></div></div>' if meta.get('keyframe') else (f'<div class="glance">{glance}</div>' if glance else '')}
</section>"""

    def finding(i: dict[str, Any]) -> str:
        row = by_field.get(_ISSUE_ROW.get(str(i.get("type"))))
        if row and row.get("value") is not None:
            title, value, status = str(row["label"]).split(" · ")[0], _row_value(row), row.get("status")
        else:
            title = str(i.get("type") or "").replace("_", " ").capitalize()
            value, status = _clean(i.get("value")), _status_of(i.get("severity"))
        return (f"<div class='finding'><h3>{_e(title)}</h3><span class='chip {status}'>{_e(value)}</span>"
                f"<p>{_e(_clean(i.get('recommendation')))}</p></div>")

    # A number outside its range that neither the plan nor a finding mentions was
    # just a red tile on the last page, however much it cost the score.
    planned = {str(p.get("metric") or "").removesuffix("_avg") for p in base_prios}
    named = " ".join(str(i.get("type") or "") for i in issues)
    who = "your coach" if coach_brand.get("name") else "a coach or fitter" if sport == "bike" else "a coach"

    from app.services.video_analysis import concern_hints

    def own_hint(r: dict[str, Any]) -> str | None:
        """What to try for this reading, when there is something specific: the
        helmet at +35 % printed "no single change follows" under a checklist
        that said to lower the head (Gona before-fit, 2026-11-28)."""
        if r.get("field") not in _ONE_CHANGE_FIELDS:
            return None
        lo, hi = r["band"]
        side = "high" if isinstance(r.get("value"), (int, float)) and r["value"] > hi else "low"
        h = concern_hints.hint_for(str(r.get("field")), side)
        return None if h == concern_hints.hint_for("", "") else h

    loose_all = [r for r in graded if r.get("status") == "bad"
                 and str(r.get("field")).removesuffix("_avg") not in planned
                 and str(r.get("field")).split("_")[0] not in named]
    hinted = [r for r in loose_all if own_hint(r)]
    loose = [r for r in loose_all if not own_hint(r)]
    # One reason per section, not per row: two flags in a row read the same
    # sentence twice (2026-11-22).
    why_loose = f"No single change follows from {'this number' if len(loose) == 1 else 'these numbers'} alone, " \
                f"so {'it isn' if len(loose) == 1 else 'they aren'}'t in the plan. Worth going through with {who}."

    def unplanned(r: dict[str, Any]) -> str:
        lo, hi = r["band"]
        tail = f" {why_loose}" if len(loose) == 1 else ""
        return (f"<div class='finding'><h3>{_e(str(r['label']).split(' · ')[0])}</h3><span class='chip bad'>{_e(_row_value(r))}</span>"
                f"<p>Outside its range of {_e(_num(lo))}–{_e(_num(hi))}{_e(r.get('unit') or '')}.{tail}</p></div>")

    def hinted_row(r: dict[str, Any]) -> str:
        lo, hi = r["band"]
        return (f"<div class='finding'><h3>{_e(str(r['label']).split(' · ')[0])}</h3><span class='chip bad'>{_e(_row_value(r))}</span>"
                f"<p>Outside its range of {_e(_num(lo))}–{_e(_num(hi))}{_e(r.get('unit') or '')}. {_e(own_hint(r))}</p></div>")

    findings = "" if wrong_ranges else "".join([
        finding(i) for i in issues if _ISSUE_METRIC.get(str(i.get("type"))) not in planned] + [
        # Once is enough: the coach's checklist above already prints the hint.
        hinted_row(r) for r in hinted
        if str(r["label"]).split(" · ")[0].lower() not in str(coach or "").lower()] + [
        unplanned(r) for r in loose] + ([f"<p class='finding-why'>{why_loose}</p>"] if len(loose) > 1 else []))
    since_rows = "".join(
        f"<div class='since-row'><span>{_e(m['label'])}</span><span class='since-v'>{_e(m['then'])} → {_e(m['now'])}</span>"
        f"<span class='chip {m['tone']}'>{_e(m['word'])}</span></div>" for m in moved)
    since_html = (
        f"<div class='since'><div class='eyebrow'>Since {_e(previous['filmed'])} · same side, same position</div>"
        + (f"<div class='since-score'>{then_score:.0f} → {score:.0f}</div>" if show_scores else "")
        + since_rows
        + ("<p>Two clips of an unchanged position differ by up to 3°, so smaller moves aren't listed.</p>" if moved
           else "<p>No measurement moved by more than two clips of an unchanged position differ by.</p>")
        + "</div>"
    ) if previous else ""
    flapp_text = _coach_text(coach, planned) if coach else ""
    shown = edits.get("coachText") if isinstance(edits.get("coachText"), str) else flapp_text
    if out is not None:
        out["coach"] = flapp_text
        out["cards"] = [{"key": p["key"], "label": prio_label(p), "title": _clean(p.get("drill")) or "",
                         "why": _clean(p.get("why")) or "", "do": _clean(p.get("instruction")) or ""}
                        for p in base_prios]
    read_body = "".join([
        note_html, film_html, since_html,
        f'<div class="coachtext">{markdown(shown)}</div>' if shown.strip() else "",
        ("<div class='eyebrow' style='margin-top:6px'>What the measurements flagged</div>" + findings) if findings else "",
    ])
    # With nothing to say the plan doesn't already say, the plan comes first.
    read_title = "What this clip suggests" if low else "What's off, and what to change first"
    read = f"<section>{head(READ_EYEBROW, read_title)}{read_body}</section>" if read_body else ""

    prio_cards = [
        f"<div class='prio'><div class='n'>{n}</div><div><h3>{_e(prio_label(p))}{': ' + _e(_clean(p.get('drill'))) if p.get('drill') else ''}</h3><dl>"
        + "".join(f"<dt>{lbl}</dt><dd>{_e(_clean(p.get(k)))}</dd>" for k, lbl in
                  (("why", "Why"), ("instruction", "Do this"), ("cue", "Think")) if p.get(k))
        + (f"<dt>For</dt><dd>{_e(p.get('weeks'))} weeks</dd>" if p.get('weeks') and not low else "")
        + (f"<dt>Read</dt><dd><a href='https://getflapp.com{_e(p['article'])}'>{_e(_ARTICLES[p['article']])}</a> "
           f"<span class='url'>getflapp.com{_e(p['article'])}</span></dd>" if p.get("article") in _ARTICLES else "")
        + "</dl></div></div>"
        for n, p in enumerate(prios, 1)]
    prio_html = "".join(prio_cards)
    weeks = [p.get("weeks") for p in prios if isinstance(p.get("weeks"), (int, float))]
    when = (f"In {int(min(weeks))} week{'s' if min(weeks) != 1 else ''}" if weeks
            else "After each change" if sport == "bike" and prios else "")
    note = _fit_note(fit.get("fitting_sequence_note"), len(prios)) if sport == "bike" else ""
    # The same note that says how this clip was filmed decides how the next one
    # should be: "same side" under "film the other side" was two orders at once.
    closer = any(n.get("code") == "framing" and str(n.get("short")).startswith("small") for n in film)
    how = (f"same camera height, same side, same speed{', but closer' if closer else ''}. "
           "Flapp puts the two clips side by side and shows what moved.")
    retest = (f"<div class='retest'><div class='eyebrow' style='color:#2459C2'>Film again</div>"
              f"<p>{_e(when)}: {_e(how)}{' ' + _e(note) if note else ''}</p></div>") if when else ""
    if low:
        retest = (f"<div class='retest'><div class='eyebrow' style='color:#2459C2'>Film again first</div>"
                  f"<p>Before changing anything: {_e(_reshoot(low, sport))}. Flapp puts the two clips side by side "
                  "and shows whether this holds.</p></div>")
    # What already works sits on the numbers page as one line: on its own it
    # was a block that spilled onto a page of its own.
    ok_html = ("<div class='working' style='margin:0 0 12px'><h3>Already good: leave these alone</h3>"
               f"<p>{_e(', '.join(ok_names))}.</p></div>") if ok_names else ""
    if not (read or prio_html or low):
        # A photo carries its verdicts on the angles themselves, not in rows: Tom's
        # run photo (hip 129 against 138-165, red) printed "Nothing in this clip is
        # outside its range" (found 2026-12-02).
        reds = [(str(v.get("label") or k).replace("_", " ").capitalize(), v)
                for k, v in (result.get("angles_with_context") or {}).items()
                if isinstance(v, dict) and v.get("status") == "needs_work"
                and isinstance(v.get("value"), (int, float))] if not rows else []
        if reds:
            said = "; ".join(
                f"{name} {_num(v['value'])}°"
                + (f" against {_num(v['optimal_min'])}-{_num(v['optimal_max'])}°"
                   if isinstance(v.get("optimal_min"), (int, float)) and isinstance(v.get("optimal_max"), (int, float)) else "")
                for name, v in reds)
            read = (f"<section>{head(READ_EYEBROW, 'Worth a look')}<p class='lead'>Outside its range in this photo: "
                    f"{_e(said)}. One frame cannot say whether it holds: film a clip to read it across "
                    "every stride.</p></section>")
        else:
            # "Nothing is outside its range" is not true of a clip whose table
            # calls a row Borderline: it is outside, by less than the
            # instrument can tell (Artur, 2026-12-24).
            edge = [r for r in rows if r.get("status") == "warn"]
            what = ("is outside its range by more than this method can measure"
                    if edge else "is outside its range")
            read = (f"<section>{head(READ_EYEBROW, 'Nothing to change')}<p class='lead'>Nothing in this "
                    f"{'photo' if _is_photo(result) else 'clip'} {what}. Keep filming the same way "
                    "and watch the trend.</p></section>")
    plan_sec = f"""
<section>
  <div class="keep">{head('The plan', ('What to try, once a better clip confirms it' if prio_html else 'Film this again first') if low else 'Fix these, in this order')}
  {retest if low else (prio_cards[0] if prio_cards else '')}</div>
  {''.join(prio_cards) if low else ''.join(prio_cards[1:])}
  {'' if low else retest}
</section>""" if (prio_html or low) else ""

    hob_html = ""
    if isinstance(hob, dict) and hob.get("angle_deg") is not None:
        if hob.get("aero") is False:
            # The field was read on aero bars; a road position sits further back
            # by design (biomechanics/hip_over_bb), so no comparison is drawn.
            text = ("Measured from the back, over the crank axle. The Kona 2026 field was read on "
                    "aero bars, so it is not a reference for a road position; use this number to "
                    "compare your own setups.")
        else:
            where = hob_gap_text(hob)
            text = ("Measured from the back, over the crank axle. "
                    + (f"{where} " if where else "") + "Pros 88°, age-groupers 85°.")
        hob_html = (f"<div class='hob'><div class='big'>{_e(hob['angle_deg'])}°</div><div><h3>Hip over the crank</h3>"
                    f"<p style='margin:0'>{_e(text)}</p></div></div>")
        tilt = hob.get("saddle_tilt")
        if isinstance(tilt, dict) and isinstance(tilt.get("deg"), (int, float)):
            deg = float(tilt["deg"])
            what = "level" if round(abs(deg)) < 1 else f"{'nose up' if deg > 0 else 'nose down'} {abs(deg):.0f}°"
            lvl = "levelled on the wheel axles" if tilt.get("ref") == "axles" else "levelled on the picture edge"
            hob_html += (f"<div class='hob'><div class='big'>{_e(f'{deg:+.0f}')}°</div><div><h3>Saddle tilt: {_e(what)}</h3>"
                         f"<p style='margin:0'>{_e(tilt.get('note') or '')} (±{_e(tilt.get('plus_minus_deg'))}°, {lvl})</p></div></div>")
    # The app's legend: the band, then the three marker colours.
    dot = "<i><svg width='8' height='8'><circle cx='4' cy='4' r='4' fill='{}'/></svg></i>"
    legend = ("<div class='legend'><span><i><svg width='26' height='10'><rect x='1' y='3' width='24' height='4' fill='#DDEFE3' stroke='#2E9E5B'/></svg></i>Our range</span>"
              f"<span>{dot.format('#B8371F')}Out of range</span><span>{dot.format('#C97B10')}Borderline</span>"
              f"<span>{dot.format('#1F7A45')}In range</span>"
              + ("<span>Kona pros, for comparison: lowest, 25th, median, 75th, highest</span>" if has_pro else "")
              + "</div>")
    kino = meta.get("kinogram")
    # A fitter knows the knee range by heart: a wider one has to say why, here.
    knee_band = (result.get("reference_bands") or {}).get("knee_at_bdc") or {}
    knee_note = (f"<p class='lead' style='font-size:9.5pt'>{_e(NON_DRIVE_KNEE_NOTE)}</p>"
                 if NON_DRIVE_KNEE_NOTE in str(knee_band.get("source") or "") else "")
    # The client's table leaves out the pelvic ratio: no range, no meaning to an
    # athlete ("3.25, Not graded", Gona 2026-11-28).
    table_rows = [r for r in rows if r.get("field") != "pelvic_ratio"]
    numbers = f"""
<section class="numbers-start">
  <div class="keep">{head('The numbers', 'Every measurement, against its range')}
  <p class="lead">Measured by Flapp from your clip. Ranges come from {'studies and bike-fit guidance' if sport == 'bike' else 'running studies'}{' and the Kona 2026 pro field' if has_pro else ''}: where each one comes from is under the table.</p>
  {ok_html}
  {hob_html}
  {legend if rows else ''}{knee_note}</div>
  {metrics_table(table_rows) if table_rows else ''}
  {ranges_sources(rows, sport, result.get('cycling_position')) if rows else ''}
  {f'<div class="keep"><div class="eyebrow" style="margin-top:12px">{"One stride, five positions" if sport == "run" else "One pedal revolution"}</div><figure class="fig"><img src="{kino}" alt="Kinogram"></figure></div>' if kino else ''}
  {app_qr_block()}
  <div class="foot"><span>Flapp · getflapp.com</span><span>{_e(meta.get('prepared'))}</span></div>
</section>""" if (rows or kino) else ""

    # What the position is worth, between the plan and the numbers: the plan
    # says what to change, this says what changing it buys (Artur, 2026-12-24).
    # Only with an empty plan: a rider who has something to fix is not given
    # a second, faster list to weigh it against.
    faster = []
    if sport == "bike" and not prios and not result.get("score_withheld"):
        from app.services.video_analysis.biomechanics.fit_tradeoffs import faster_steps
        faster = faster_steps(
            ((result.get("score_coverage") or {}).get("golden") or {}).get("gaps") or [],
            result.get("cycling_position"), result.get("sport_specific_metrics") or {},
        )
    aero_body = (aero_html(result, faster)
                 if sport == "bike" and not result.get("score_withheld") else "")
    aero_sec = (f"<section><div class='keep'>{head('Aero', 'What the position is worth' if not faster else 'If you want to go faster')}"
                f"{aero_body}</div></section>") if aero_body else ""

    run_foot = (f"<div class='run-foot'><span>{_e(foot_line(meta, sport))}</span>"
                "<span>Measured with Flapp · getflapp.com</span></div>")
    # Rendered to a file by the PDF service: its own footer carries the page
    # count in the bottom margin, so the document's footer row goes.
    pdf_css = ".flow tfoot{display:none}.foot{display:none}" if meta.get("pdf") else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{_e(_doc_title(meta, _SPORT.get(sport, sport.title())))}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link href="https://fonts.googleapis.com/css2?family=Archivo:ital,wght@0,700;0,800;1,800;1,900&family=Manrope:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@600&display=swap" rel="stylesheet">
<style>{_CSS}{_EXTRA_CSS}{pdf_css}</style></head><body>{pictogram_sprite()}{cover}<table class="flow"><thead><tr><td></td></tr></thead><tbody><tr><td>{read}{plan_sec}{aero_sec}{numbers}</td></tr></tbody><tfoot><tr><td>{run_foot}</td></tr></tfoot></table></body></html>"""
