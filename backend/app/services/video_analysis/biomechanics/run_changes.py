"""What a runner should work on, every item, in order of importance.

The running action plan used to rank its drills by how far each reading sat
outside its band. That put the least important things first: on prod
(2026-12-09, first run clip per person) about 45% of plans led with knee swing
(heel flicks) or the arms, the two readings a running coach would leave for
last, while a runner landing 0.36 leg lengths ahead of the hip on the heel got
no drill at all, because overstride is shown but not graded.

So the order here is fixed and comes from what matters for running, not from
the size of a deviation (Artur, 2026-12-09: show every change, ranked by
importance; running is whole-technique work, not a bike fit):

1. Landing: low cadence, overstride, heel strike, a near-straight knee at
   contact. One problem with one lever: step rate +5% (Heiderscheit 2011,
   MSSE: +5-10% step rate lowers knee and hip load), at most +10% at a time.
2. Trunk lean (back, or too far forward).
3. Vertical oscillation (bounce).
4. Knee fold in swing. Moves with speed; never leads.
5. Elbow. Always last.

Overstride on its own does not open the landing change: it grows with speed and
a clip carries no speed, and our 0.15 bar flags about three runners in four.
It counts only alongside a heel strike, a sign that does not come from going
faster. Low cadence or a near-straight knee at contact open it alone.

When the score was withheld, only readings that survive the reason are used
(``trusted_for``): a clip whose legs were swapped has no trustworthy knee,
overstride or foot strike, and a drill built on them would be the confident
advice the gate exists to stop.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.services.video_analysis.biomechanics.running_action_plan_builder import (
        RunningDiagnosis,
    )

# The order of importance. A metric not listed here never becomes a change.
IMPORTANCE: tuple[str, ...] = (
    "landing", "trunk_lean", "vertical_osc", "knee_swing", "elbow_angle",
)

# Readings that belong to the landing change instead of standing alone.
LANDING_MEMBERS: frozenset[str] = frozenset({"cadence", "knee_contact", "overstride", "foot_strike"})

# Step rate: +5% is the change, +10% the most at once (Heiderscheit 2011).
STEP_RATE_RAISE = 0.05
STEP_RATE_MAX_RAISE = 0.10
# At or above this the lever is where the foot lands, not more steps: the
# step-rate studies raised runners from their preferred rate in the 170s, and
# pushing a runner already at 180+ higher is not what they tested.
STEP_RATE_CEILING = 180
# Below this a "cadence" is a measurement to doubt, not a runner to coach:
# even a slow jog is ~150. Prod 2026-12-09 had a 118 that would have been told
# to step at 124. Such a reading neither opens the landing change nor sets a
# number.
CADENCE_RUN_FLOOR = 140
# Overstride counts toward landing past the band (0.15) plus the method's own
# resolution (running_action_plan_builder._MEANINGFUL_DEVIATION, 0.03).
OVERSTRIDE_FLAG = 0.18

# Summary fields each change stands for: the coach prompt's materiality list
# is keyed by these, so a reading already inside a change is not repeated.
CHANGE_FIELDS: dict[str, tuple[str, ...]] = {
    "landing": ("cadence_spm", "knee_max", "ground_contact_ms", "overstride_ratio"),
    "trunk_lean": ("trunk_lean_avg",),
    "vertical_osc": ("vertical_oscillation_cm", "vertical_oscillation_m"),
    "knee_swing": ("knee_min",),
    "elbow_angle": ("elbow_mean",),
}

_UNITS = {"trunk_lean": "deg", "vertical_osc": "cm", "knee_swing": "deg", "elbow_angle": "deg"}

# Readings that survive each reason a score is withheld. The quality gate
# trips on leg tracking (swapped or noisy joints): step timing, the trunk line
# and the hip's bounce do not depend on which leg is which. An oblique camera
# bends every angle; only the step count is left.
_TRUSTED_WHEN_WITHHELD: dict[str, frozenset[str]] = {
    "quality_gate": frozenset({"cadence", "trunk_lean", "vertical_osc"}),
    "camera_oblique": frozenset({"cadence"}),
}

LANDING_LABEL = "Landing"


def trusted_for(score_withheld: dict[str, Any] | None) -> frozenset[str] | None:
    """The metrics a plan may use on this clip; None = all of them."""
    if not score_withheld:
        return None
    return _TRUSTED_WHEN_WITHHELD.get(
        str(score_withheld.get("reason") or ""), frozenset({"cadence"}),
    )


def _cadence_usable(summary: dict[str, Any]) -> float | None:
    cad = summary.get("cadence_spm")
    if summary.get("time_base_inferred") or summary.get("time_base_uncertain"):
        return None
    try:
        cad_f = float(cad)
    except (TypeError, ValueError):
        return None
    return cad_f if CADENCE_RUN_FLOOR <= cad_f <= 220.0 else None


def step_rate_target(cadence: float | None) -> int | None:
    """Today's cadence +5%, rounded: also the metronome setting. None when the
    cadence is unknown or already at STEP_RATE_CEILING."""
    if cadence is None or cadence >= STEP_RATE_CEILING:
        return None
    return int(round(cadence * (1 + STEP_RATE_RAISE)))


def _size(d: RunningDiagnosis) -> dict[str, Any] | None:
    """From where to where: the near edge of the band the reading is outside."""
    if d.severity == "optimal":
        return None
    lo, hi = d.optimal_min, d.optimal_max
    to = lo if d.current_value < lo else hi
    return {"metric": d.metric_name, "from": d.current_value, "to": to,
            "unit": _UNITS.get(d.metric_name, "")}


def landing_change(
    diags: dict[str, RunningDiagnosis], summary: dict[str, Any],
    trusted: frozenset[str] | None = None,
) -> RunningDiagnosis | None:
    """The landing change, or None when nothing about the landing is off."""
    from app.services.video_analysis.biomechanics.running_action_plan_builder import (
        RunningDiagnosis,
    )

    def ok(metric: str) -> bool:
        return trusted is None or metric in trusted

    cadence = diags.get("cadence")
    knee = diags.get("knee_contact")
    cad = _cadence_usable(summary) if ok("cadence") else None
    cadence_low = cadence is not None and cadence.severity != "optimal" and cad is not None
    knee_straight = knee is not None and knee.severity != "optimal"
    over = summary.get("overstride_ratio")
    over_high = ok("overstride") and isinstance(over, (int, float)) and over > OVERSTRIDE_FLAG
    heel = ok("foot_strike") and summary.get("foot_strike") == "heel"
    if not (cadence_low or knee_straight or (over_high and heel)):
        return None

    target = step_rate_target(cad)
    evidence: list[str] = []
    if cadence_low and cad is not None:
        evidence.append(f"cadence {cad:.0f} steps a minute")
    if over_high:
        evidence.append(f"the foot lands {over:.2f} leg lengths ahead of the hip")
    if heel:
        evidence.append("heel first")
    if knee_straight:
        evidence.append(f"knee nearly straight at contact ({knee.current_value:.0f} deg)")

    quick_already = cad is not None and target is None
    if quick_already:
        instruction = (
            "Your step rate is already quick, so keep it. In an easy run, do 4-6 x "
            "20 seconds thinking only about where the foot lands: under your knee, "
            "close to your body, not reaching out in front. Easy running in between."
        )
    elif target is not None:
        instruction = (
            f"In an easy run, do 4-6 x 1 minute with a metronome at {target} bpm, "
            "one step per beat, easy running in between. After two weeks, hold it "
            f"for a whole easy run. Go no higher than {int(round(cad * (1 + STEP_RATE_MAX_RAISE)))} "
            "for now."
        )
    else:
        instruction = (
            "In an easy run, do 4-6 x 1 minute a little quicker than your usual step "
            "rate, about 5% more steps a minute (a metronome app makes it easy), "
            "easy running in between. After two weeks, hold it for a whole easy run."
        )
    severities = [d.severity for d in (cadence, knee) if d is not None and d.severity != "optimal"]
    rank = {"critical": 0, "significant": 1, "minor": 2}
    severity = min(severities, key=lambda s: rank.get(s, 3)) if severities else "minor"
    change = RunningDiagnosis(
        metric_name="landing",
        current_value=round(cad, 1) if cad is not None else 0.0,
        optimal_min=0.0, optimal_max=0.0,
        severity=severity,
        drill_key="landing_step_rate",
        # The readings themselves, not an inferred story: a low cadence alone
        # does not show where the foot lands.
        problem_description=(", ".join(evidence)[:1].upper() + ", ".join(evidence)[1:]),
        drill_name="Land under the knee" if quick_already else "Step-rate metronome",
        drill_instruction=instruction,
        coaching_cue=("Land with the foot under your knee, not out in front" if quick_already
                      else "Quick, light steps: land with the foot under your hips"),
        weeks_to_improvement=3,
        academy_slug="running-cadence" if cadence_low else "overstriding",
    )
    change.size = ({"metric": "cadence", "from": round(cad), "to": target, "unit": "spm"}
                   if target is not None else None)
    change.evidence = evidence
    change.members = [m for m, on in (("cadence", cadence_low), ("overstride", over_high),
                                      ("foot_strike", heel), ("knee_contact", knee_straight)) if on]
    return change


_UNIT_TEXT = {"deg": "°", "cm": " cm", "spm": " a minute", "": ""}


def _fmt(v: Any) -> str:
    f = float(v)
    return f"{f:.0f}" if abs(f - round(f)) < 0.05 or abs(f) >= 20 else f"{f:.1f}"


def check(d: RunningDiagnosis) -> dict[str, Any]:
    """How to see the change worked: film again after the drill's weeks, the
    same way, and look for this reading. Same place and pace, because a clip
    carries no speed and most of these readings move with it."""
    weeks = d.weeks_to_improvement or 3
    size = d.size
    if d.metric_name == "landing":
        bits: list[str] = []
        if size:
            bits.append(f"cadence near {size['to']}")
        if "overstride" in d.members or "foot_strike" in d.members:
            bits.append("the foot landing closer under the hip")
        if "knee_contact" in d.members:
            bits.append("a softer knee at contact")
        if not bits:
            bits.append("about 5% more steps a minute")
        expect = " and ".join(bits)
    elif size:
        unit = _UNIT_TEXT.get(str(size.get("unit") or ""), "")
        side = "or less" if float(size["from"]) > float(size["to"]) else "or more"
        label = d.metric_name.replace("_", " ")
        label = {"vertical osc": "bounce", "knee swing": "knee fold in swing",
                 "elbow angle": "elbow"}.get(label, label)
        expect = f"{label} {_fmt(size['to'])}{unit} {side}"
    else:
        expect = "this reading back inside its range"
    return {
        "after_weeks": weeks,
        "expect": f"Film again in {weeks} weeks, same place and pace: {expect}",
    }


def rank(
    diagnostics: list[RunningDiagnosis], summary: dict[str, Any],
    trusted: frozenset[str] | None = None,
) -> list[RunningDiagnosis]:
    """Every change with a drill, in the order of importance."""
    diags = {d.metric_name: d for d in diagnostics}
    by_key: dict[str, RunningDiagnosis] = {}
    landing = landing_change(diags, summary, trusted)
    if landing is not None:
        by_key["landing"] = landing
    for d in diagnostics:
        if d.metric_name in LANDING_MEMBERS or d.metric_name not in IMPORTANCE:
            continue
        if not d.drill_name:
            continue
        d.size = _size(d)
        by_key[d.metric_name] = d
    return [by_key[k] for k in IMPORTANCE if k in by_key]
