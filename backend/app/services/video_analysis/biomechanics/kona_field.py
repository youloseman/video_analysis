"""The Kona 2026 pro field: what the world's best actually ride, as numbers.

Eighty professional riders from the Ironman World Championship (race
photographs and broadcast stills, one frame per rider and metric, every joint point checked by hand -- the
Academy article kona-2026-pro-bike-positions, built by scripts/field_study).
Served next to the reference bands so an aero rider sees their own number
beside the pros' median and middle half: a band says where the literature
puts "good"; the field says where the fastest people on the day sat.

It is a FIELD, not a band. Nothing is graded against it, and a rider outside
it is not thereby wrong: the pros built up to these positions over years.
The one place it sets a threshold is the helmet (head_silhouette.py), and
that is a penalty-free band up to where fifty-nine of the seventy-five
helmets we could read sat.

Aero positions only: the field was measured on TT and triathlon bikes, and
a rider on the hoods has nothing to compare with it.

Re-measured whenever the study grows (backend/scripts/field_study/riders.py
prints these); the article's table and this dict are pinned to each
other by a test.
"""
from __future__ import annotations

from typing import Any

KONA_PRO_N = 80
KONA_PRO_MEN = 49
KONA_PRO_WOMEN = 31
KONA_PRO_ARTICLE = "/academy/kona-2026-pro-bike-positions"
KONA_PRO_SOURCE = (
    f"Flapp field study: {KONA_PRO_N} professional riders at the Ironman "
    f"World Championship 2026 ({KONA_PRO_MEN} men, {KONA_PRO_WOMEN} women), "
    "every joint point checked by hand"
)

# Per summary field: median, middle half (q1-q3) and the full range.
# Re-measured 2026-12-30 on 80 riders, every point checked by hand
# (scripts/field_study/riders.py): one frame per rider and metric, the one
# nearest a dead centre of the crank. Trunk, forearm and helmet are read
# against the wheel-axle line. The first field (32 positions) read trunk 20,
# shoulder 88, elbow 84, forearm 25, helmet 18.
KONA_PRO_FIELD: dict[str, dict[str, float]] = {
    "trunk_angle_avg":    {"median": 21.5, "q1": 19.2, "q3": 24.2, "lo": 10.8, "hi": 28.8},
    "shoulder_angle_avg": {"median": 85.6, "q1": 81.4, "q3": 90.5, "lo": 71.8, "hi": 104.2},
    "elbow_angle_avg":    {"median": 83.4, "q1": 78.2, "q3": 87.6, "lo": 65.9, "hi": 108.2},
    "forearm_tilt_avg":   {"median": 24.2, "q1": 20.6, "q3": 27.4, "lo": 9.3, "hi": 42.3},
    # n=75: riders only caught with the head down are left out of the helmet.
    "helmet_above_back":  {"median": 18.7, "q1": 13.5, "q3": 22.2, "lo": 3.6, "hi": 35.1},
}

# The joints that swing through the whole pedal stroke, read where they mean
# something: one frame a rider, the crank within 15 deg of the top or the bottom
# (field_study/riders.py works the crank out from the wheel axles and the foot).
# Fewer riders than the field above, so each carries its own n. Measured
# 2026-12-31 on the 80-rider field; the medians hold at 10, 20 and 25 deg too
# (knee at the top 70-71, at the bottom 142-143). The older, differently sampled
# hip-over-crank article prints its own 145 and 56.5. Kept apart from
# KONA_PRO_FIELD because no gap, prompt or next step is built on them.
KONA_PHASE_FIELD: dict[str, dict[str, float]] = {
    "knee_at_bdc": {"median": 143.1, "q1": 138.0, "q3": 144.8, "lo": 133.5, "hi": 156.9, "n": 23},
    "knee_at_tdc": {"median": 70.3, "q1": 67.8, "q3": 73.5, "lo": 63.8, "hi": 77.2, "n": 20},
    "hip_at_tdc": {"median": 54.6, "q1": 51.6, "q3": 57.3, "lo": 48.0, "hi": 70.6, "n": 20},
}
KONA_PHASE_ARTICLE = "/academy/kona-2026-hip-over-crank"

# Units per field, for whoever prints these (the coach prompt, the export).
KONA_PRO_UNITS = {
    "trunk_angle_avg": "°", "shoulder_angle_avg": "°", "elbow_angle_avg": "°",
    "forearm_tilt_avg": "°", "helmet_above_back": "% of torso",
}

# How many positions stand behind a field's numbers, where it is not all of
# them. Until 2026-11-17 a helmet gap was printed "for all 32 of them" next to
# a head cue counting "28 of the 31" (the first 32 positions).
KONA_PRO_FIELD_N = {
    # One rider was caught drinking: nothing above the waist is counted.
    "trunk_angle_avg": 79, "shoulder_angle_avg": 79, "elbow_angle_avg": 79,
    "forearm_tilt_avg": 79, "helmet_above_back": 75,
}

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
        "n": KONA_PRO_N, "field_n": dict(KONA_PRO_FIELD_N), "men": KONA_PRO_MEN, "women": KONA_PRO_WOMEN,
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

    A clip can sit inside every band and still outside where every pro
    rode: Artur's own clip (2026-10-13) scored 100 with the forearms at 17 deg,
    below every pro then (19-32 on the first 32 positions). Not a fault -- the field is not a band -- but it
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


def _whole(v: float) -> int:
    """Half up, as the article and the app print it (90.5 is 91)."""
    return int(v + 0.5)


def pro_field_prompt_block(cycling_position: str | None) -> str:
    """The field for the coach: context for an aero rider, never a rubric."""
    if cycling_position not in AERO_FIELD_POSITIONS:
        return ""
    rows = []
    for field, v in KONA_PRO_FIELD.items():
        name = field.replace("_avg", "").replace("_", " ")
        unit = "%" if field == "helmet_above_back" else "°"
        rows.append(f"{name} {_whole(v['median'])}{unit} (middle half {_whole(v['q1'])}-{_whole(v['q3'])}{unit}"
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
