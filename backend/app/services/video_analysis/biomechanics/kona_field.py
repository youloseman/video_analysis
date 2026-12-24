"""The Kona 2026 pro field: what the world's best actually ride, as numbers.

Thirty-two professional positions from the Ironman World Championship (race
photographs and broadcast stills, every joint point checked by hand -- the
Academy article kona-2026-pro-bike-positions, built by scripts/field_study).
Served next to the reference bands so an aero rider sees their own number
beside the pros' median and middle half: a band says where the literature
puts "good"; the field says where the fastest people on the day sat.

It is a FIELD, not a band. Nothing is graded against it, and a rider outside
it is not thereby wrong: the pros built up to these positions over years.
The one place it sets a threshold is the helmet (head_silhouette.py), and
that is a penalty-free band up to where twenty-eight of the thirty-one
helmets we could read sat.

Aero positions only: the field was measured on TT and triathlon bikes, and
a rider on the hoods has nothing to compare with it.

Re-measured whenever the study grows (backend/scripts/field_study/field.py
rebuild prints these); the article's table and this dict are pinned to each
other by a test.
"""
from __future__ import annotations

from typing import Any

KONA_PRO_N = 32
KONA_PRO_MEN = 21
KONA_PRO_WOMEN = 11
KONA_PRO_ARTICLE = "/academy/kona-2026-pro-bike-positions"
KONA_PRO_SOURCE = (
    f"Flapp field study: {KONA_PRO_N} professional positions at the Ironman "
    f"World Championship 2026 ({KONA_PRO_MEN} men, {KONA_PRO_WOMEN} women), "
    "every joint point checked by hand"
)

# Per summary field: median, middle half (q1-q3) and the full range. Re-read
# 2026-10-28 from the rebuild with Artur's leg-point corrections (hip moved on
# two positions): trunk q1, shoulder q3 and helmet q3 shifted by under 0.4.
# Re-read 2026-12-08 levelled on the wheel axles (Artur marked both hubs on
# every photo; a reader, Corbin, saw the frame's horizontal was 2-2.7 deg off
# on one of them): trunk, forearm and helmet are read against the axle line,
# shoulder and elbow do not depend on it. Medians moved by 0.6 at most; the
# trunk's middle half widened from 18.7-22.2 to 17.0-22.9.
KONA_PRO_FIELD: dict[str, dict[str, float]] = {
    "trunk_angle_avg":    {"median": 20.1, "q1": 17.0, "q3": 22.9, "lo": 10.8, "hi": 28.8},
    "shoulder_angle_avg": {"median": 87.7, "q1": 83.0, "q3": 91.7, "lo": 74.1, "hi": 99.6},
    "elbow_angle_avg":    {"median": 83.7, "q1": 76.4, "q3": 87.7, "lo": 66.4, "hi": 102.3},
    "forearm_tilt_avg":   {"median": 25.4, "q1": 21.9, "q3": 27.8, "lo": 18.8, "hi": 31.6},
    # n=31: one rider caught ducking the head is left out of the helmet only.
    "helmet_above_back":  {"median": 17.8, "q1": 13.6, "q3": 21.0, "lo": 7.2, "hi": 32.5},
}

# The two joints that swing through the whole pedal stroke, read where they mean
# something: the knee at the bottom, the hip at the top. From the second field
# study (Academy kona-2026-hip-over-crank, frames within 25 deg of that crank
# position), whose table a test pins these to. Shown beside the ranges in the
# joint table; kept apart from KONA_PRO_FIELD because no gap, prompt or next
# step is built on them.
KONA_PHASE_FIELD: dict[str, dict[str, float]] = {
    "knee_at_bdc": {"median": 145.0, "q1": 141.0, "q3": 151.0},
    "hip_at_tdc": {"median": 56.5, "q1": 53.0, "q3": 58.0},
}
KONA_PHASE_ARTICLE = "/academy/kona-2026-hip-over-crank"

# Units per field, for whoever prints these (the coach prompt, the export).
KONA_PRO_UNITS = {
    "trunk_angle_avg": "°", "shoulder_angle_avg": "°", "elbow_angle_avg": "°",
    "forearm_tilt_avg": "°", "helmet_above_back": "% of torso",
}

# How many positions stand behind a field's numbers, where it is not all of
# them. Until 2026-11-17 a helmet gap was printed "for all 32 of them" next to
# a head cue counting "28 of the 31".
KONA_PRO_FIELD_N = {"helmet_above_back": 31}

# Readings past the field on the side the field is admired for: a torso
# flatter than every pro, a helmet lower than every pro. "The field is where
# your next gain is, move toward it" tells such a rider to sit up (a
# time-trial rider at 9 deg and a helmet at -3 % read exactly that,
# 2026-11-17). Here the question is whether the position can be held, not how
# to get nearer the pros.
PAST_THE_FIELD = frozenset({("trunk_angle_avg", "low"), ("helmet_above_back", "low")})

AERO_FIELD_POSITIONS = frozenset({"tt_aero", "triathlon"})


def field_n(field: str) -> int:
    """Positions measured for this field."""
    return KONA_PRO_FIELD_N.get(field, KONA_PRO_N)


def past_the_field(gap: dict[str, Any]) -> bool:
    """A gap on the far side of the field: nothing to move toward."""
    return (gap.get("field"), gap.get("side")) in PAST_THE_FIELD


def pro_field(cycling_position: str | None) -> dict[str, Any] | None:
    """The field as served on a result, or None off the aero bars."""
    if cycling_position not in AERO_FIELD_POSITIONS:
        return None
    return {
        "n": KONA_PRO_N, "men": KONA_PRO_MEN, "women": KONA_PRO_WOMEN,
        "source": KONA_PRO_SOURCE, "article": KONA_PRO_ARTICLE,
        "metrics": {k: dict(v) for k, v in KONA_PRO_FIELD.items()},
        "phase": {k: dict(v) for k, v in KONA_PHASE_FIELD.items()},
    }


KONA_PRO_LABELS = {
    "trunk_angle_avg": "Trunk angle", "shoulder_angle_avg": "Shoulder angle",
    "elbow_angle_avg": "Elbow angle", "forearm_tilt_avg": "Forearm tilt",
    "helmet_above_back": "Head above the back",
}


def pro_gaps(cycling_position: str | None, summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Readings outside the WHOLE Kona field, whatever their band says.

    A clip can sit inside every band and still outside where all 32 pros
    rode: Artur's own clip (2026-10-13) scored 100 with the forearms at 17 deg,
    below every pro (19-32). Not a fault -- the field is not a band -- but it
    is where the next gain is, and a report that scores 100 and says nothing
    about it has nothing to offer. Aero positions only; a helmet reading that
    flagged itself is skipped.
    """
    if cycling_position not in AERO_FIELD_POSITIONS:
        return []
    out = []
    for field, f in KONA_PRO_FIELD.items():
        v = summary.get(field)
        if not isinstance(v, (int, float)):
            continue
        if field == "helmet_above_back":
            from app.services.video_analysis.biomechanics.head_silhouette import graded_helmet
            v = graded_helmet(v, summary.get("helmet_check"))
            if v is None:
                continue
        if f["lo"] <= v <= f["hi"]:
            continue
        out.append({"field": field, "label": KONA_PRO_LABELS[field], "value": float(v),
                    "lo": f["lo"], "hi": f["hi"], "median": f["median"],
                    "side": "high" if v > f["hi"] else "low", "n": field_n(field)})
    return out


def pro_field_prompt_block(cycling_position: str | None) -> str:
    """The field for the coach: context for an aero rider, never a rubric."""
    if cycling_position not in AERO_FIELD_POSITIONS:
        return ""
    rows = []
    for field, v in KONA_PRO_FIELD.items():
        name = field.replace("_avg", "").replace("_", " ")
        unit = "%" if field == "helmet_above_back" else "°"
        rows.append(f"{name} {v['median']:.0f}{unit} (middle half {v['q1']:.0f}-{v['q3']:.0f}{unit}"
                    + (f", n={field_n(field)})" if field_n(field) != KONA_PRO_N else ")"))
    return (
        f"Kona 2026 pro field (n={KONA_PRO_N}, {KONA_PRO_MEN} men and "
        f"{KONA_PRO_WOMEN} women, aero positions, median and middle half): "
        + "; ".join(rows) + ". Use it as CONTEXT for an aero rider -- 'the pros sit "
        "at...' -- when it helps them place a number. It is a field, not a band: "
        "the pros built up to these positions over years, so a rider outside it "
        "is not thereby wrong, and a rider inside it is not thereby fine. Many "
        "age-groupers can move toward it in small steps; never say they cannot."
    )
