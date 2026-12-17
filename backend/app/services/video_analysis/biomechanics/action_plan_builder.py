"""Deterministic Action Plan Builder for cycling video analysis.

Builds a structured action plan from measured angles and position-specific
optimal ranges. The plan is consumed by the LLM copywriter (see
llm_recommendations._generate_cycling_recommendations_v2) which only
translates it into readable prose -- the LLM does NOT decide what to
recommend.

All decision-making lives here: fitting order, kinematic chains,
medical warnings, and position-specific terminology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.services.video_analysis.biomechanics.cycling_positions import (
    knee_bdc_high_margin,
    pose_detector_of,
    AERO_POSITIONS,
    AERO_TRUNK_EXTREME_DEG,
    AERO_TRUNK_LOW_CONCERN,
    CYCLING_POSITIONS,
    ROAD_POSITIONS,
    ROAD_TRUNK_LOW_CONCERN,
    get_cycling_reference,
    get_medical_warnings,
    get_position_label,
)


# ---------------------------------------------------------------------------
# Implausibility bounds + summary-key map (mirrors swim hotfix-5 pattern)
# ---------------------------------------------------------------------------
# Biomechanically implausible cycling values are treated as missing data,
# not measurements. These are *outer envelopes* -- wider than any single
# position's optimal range -- so a road_hoods rider at knee_at_bdc=130 deg
# (suboptimal but legitimate) still reaches the diagnostic, while
# knee_at_bdc=60 (measurement failure) is dropped.
#
# Why each metric is bounded:
#   knee_at_bdc < 90  : knee fully bent at extension = bike massively
#                       undersized OR pedal-stroke detector misfired.
#   knee_at_bdc > 175 : hyperextension; setup fault or measurement.
#   knee_at_tdc < 30  : extreme flexion; physically impossible fitting.
#   knee_at_tdc > 110 : barely bending at top; saddle absurdly high or fail.
#   trunk_angle < 5   : near-horizontal posture (impossible riding).
#   trunk_angle > 80  : near-vertical (also unphysical for cycling).
#   elbow_angle < 60  : extreme flexion; outside any cycling window.
#   elbow_angle > 180 : numerically impossible (joint angle).
#   shoulder_angle    : 50-150 covers all cycling positions including TT/casual.
#   hip_angle         : 25-100 covers TT aero (low) through casual (open).
#   pelvic_ratio      : <1.0 means trunk > hip (formula breaks); >8.0 noise.
#   forearm_tilt      : -30..45 covers UCI-legal aero pad tilts and road.
# head_alignment_avg is already a 0-100 score -- every value is structurally
# valid -- so it has no entry here.
_IMPLAUSIBLE_BOUNDS: dict[str, dict[str, float]] = {
    "knee_at_bdc":     {"min": 90.0,   "max": 175.0},
    "knee_at_tdc":     {"min": 30.0,   "max": 110.0},
    "trunk_angle":     {"min": 5.0,    "max": 80.0},
    "elbow_angle":     {"min": 60.0,   "max": 180.0},
    "shoulder_angle":  {"min": 50.0,   "max": 150.0},
    "hip_angle":       {"min": 25.0,   "max": 100.0},
    "pelvic_ratio":    {"min": 1.0,    "max": 8.0},
    "forearm_tilt":    {"min": -30.0,  "max": 45.0},
}

# Map metric name -> summary key the analyzer writes.
_SUMMARY_KEY_MAP: dict[str, str] = {
    "knee_at_bdc":      "knee_at_bdc",
    "knee_at_tdc":      "knee_at_tdc",
    "trunk_angle":      "trunk_angle_avg",
    "elbow_angle":      "elbow_angle_avg",
    "shoulder_angle":   "shoulder_angle_avg",
    # The closed hip at the top of the stroke -- the bands are about that.
    # The stroke mean (hip_angle_avg) sits 20-30 deg above any closed-hip
    # band on a road rider, so graded against one it never fired.
    "hip_angle":        "hip_at_tdc",
    "pelvic_ratio":     "pelvic_ratio",
    "forearm_tilt":     "forearm_tilt_avg",
    "head_alignment":   "head_alignment_avg",
}


def _get_value(metric: str, summary: dict[str, Any]) -> float | None:
    """Extract a metric from the summary, applying implausibility bounds.

    Returns None when the key is absent, explicitly None, or outside the
    per-metric implausibility bounds. The bounds protect the plan builder
    against phantom measurements -- e.g. a 0.0 knee_at_bdc from the
    analyzer's failure path being read as "knee fully extended (critical)".
    """
    key = _SUMMARY_KEY_MAP.get(metric)
    if key is None:
        return None
    val = summary.get(key)
    if val is None:
        return None
    try:
        val_f = float(val)
    except (TypeError, ValueError):
        return None
    bounds = _IMPLAUSIBLE_BOUNDS.get(metric)
    if bounds is not None:
        lo = bounds.get("min")
        hi = bounds.get("max")
        if lo is not None and val_f < lo:
            return None
        if hi is not None and val_f > hi:
            return None
    return val_f


# ---------------------------------------------------------------------------
# Boundary tolerance for severity classification
# ---------------------------------------------------------------------------
# A value identical to the displayed bound (after rounding) must be
# classified "in range" rather than "needs_adjustment". Without this,
# float-64 representation pushes e.g. 145.0 -> 145.00000000000003,
# which fails ``<= 145`` and triggers a "lower saddle" diagnostic
# even though current_value rounds back to 145.0 in the report.
#
# All cycling metrics today display 1 decimal place, so the
# tolerance is uniformly 0.05. The dict structure mirrors the
# run / swim builders so future integer-displayed metrics can opt
# into 0.5 without re-plumbing.
# How to make a change, whatever its size. It used to read "Each adjustment: 5mm
# only", printed beside "Lower saddle about 23 mm": 5 mm is the step, not the total.
# Then "at most 5 mm per step", which made a 42 mm saddle eight rides and eight
# clips (2026-12-01): the step is now in the card (saddle_estimate.first_step_mm).
FIT_STEP_NOTE = "One change at a time: ride at least 30 minutes on it, then film again the same way before the next."
# A fit with nothing to change still gets looked at again (Artur, 2026-12-01):
# form changes and so does what is comfortable, and a new bike part, shoe or
# cleat, or a pain, is a new fit.
FIT_CLEAN_NOTE = ("No saddle, bar or crank change is indicated by the fit checks. Film again in "
                  "4-6 weeks, or straight away after any change to the bike, shoes or cleats, or "
                  "if something starts to hurt.")


def _saddle_do(verb: str, amt: str | None, step: int | None) -> str:
    """What to do about the saddle height, ending at the next clip."""
    if step:
        return (f"{verb} the saddle {amt} in all: make the first {step} mm, ride on it, then film "
                "again the same way. The second clip shows how far the knee moved and what is left.")
    if amt:
        return (f"{verb} the saddle {amt}, ride on it, then film again the same way to see the knee "
                "come into range.")
    return (f"{verb} the saddle 5 mm, ride on it, then film again the same way: the second clip "
            "shows how far the knee moved.")

_DISPLAY_PRECISION: dict[str, int] = {
    "knee_at_bdc": 1,
    "knee_at_tdc": 1,
    "trunk_angle": 1,
    "elbow_angle": 1,
    "shoulder_angle": 1,
    "hip_angle": 1,
    "pelvic_ratio": 1,
    "forearm_tilt": 1,
    "head_alignment": 1,
}
_DEFAULT_DISPLAY_PRECISION = 1


def _boundary_tolerance(metric: str | None = None) -> float:
    """Half a display-rounding ULP. For 1-decimal metrics this is
    0.05; for integer-displayed metrics it would be 0.5."""
    precision = _DISPLAY_PRECISION.get(
        metric or "", _DEFAULT_DISPLAY_PRECISION,
    )
    return 0.5 * (10 ** -precision)


def _below_min(value: float, opt_min: float, metric: str | None = None) -> bool:
    """True iff value is below opt_min by more than display tolerance."""
    return value < (opt_min - _boundary_tolerance(metric))


def _above_max(value: float, opt_max: float, metric: str | None = None) -> bool:
    """True iff value is above opt_max by more than display tolerance."""
    return value > (opt_max + _boundary_tolerance(metric))


# ---------------------------------------------------------------------------
# Clinical deadband -- the "don't fire a 5mm fix for a sub-noise miss" band
# ---------------------------------------------------------------------------
# The display tolerance above (0.05 deg) only absorbs float-rounding ULPs.
# It is NOT the measurement uncertainty of a 2D pose pipeline: the bike
# reference curves carry per-joint SDs of 6-9 deg, so a knee_at_bdc that
# is 2 deg outside the optimal band is well inside the method's own noise.
# Issuing "lower saddle 5mm" off such a miss is false precision -- the
# exact failure surfaced by a real fit (knee 147 vs 145 ceiling, trunk
# 19.1 vs 20 floor both triggered actions that experienced fitters
# disagreed with).
#
# So the *recommendation* branches (saddle / fore-aft / bar) use this
# wider, clinically-meaningful deadband. Values strictly outside the
# optimal band but within the deadband are reported as on-target
# ("borderline"), not as an action item. Values beyond it still flag.
# Magnitudes are conservative fractions of each joint's reference SD.
_CLINICAL_DEADBAND: dict[str, float] = {
    "knee_at_bdc": 3.0,
    "knee_at_tdc": 3.0,
    "trunk_angle": 2.0,
    "hip_angle": 3.0,
    "elbow_angle": 5.0,
    "shoulder_angle": 5.0,
    "forearm_tilt": 2.0,
    "head_alignment": 3.0,
    "pelvic_ratio": 0.2,
}
_DEFAULT_CLINICAL_DEADBAND = 2.0


def _clinical_deadband(metric: str | None = None) -> float:
    """Measurement-uncertainty deadband for recommendation decisions.

    Always at least the display tolerance so the borderline band can
    never invert (deadband >= display ULP by construction).
    """
    db = _CLINICAL_DEADBAND.get(metric or "", _DEFAULT_CLINICAL_DEADBAND)
    return max(db, _boundary_tolerance(metric))


def _classify(
    value: float, opt_min: float, opt_max: float, metric: str | None = None,
) -> str:
    """Classify a value against an optimal band with a clinical deadband.

    Returns one of: ``"in_range"``, ``"borderline_low"``,
    ``"borderline_high"``, ``"out_low"``, ``"out_high"``.

    - in_range      : within the displayed band (+- display ULP)
    - borderline_*  : outside the band but within the clinical deadband
                      -- report as on-target, no action
    - out_*         : beyond the deadband -- a real, actionable miss
    """
    disp = _boundary_tolerance(metric)
    db = _clinical_deadband(metric)
    if value > opt_max + db:
        return "out_high"
    if value > opt_max + disp:
        return "borderline_high"
    if value < opt_min - db:
        return "out_low"
    if value < opt_min - disp:
        return "borderline_low"
    return "in_range"


def _borderline_note(side: str, opt_min: float, opt_max: float) -> str:
    """Short copy for a metric that is marginally out of band but within
    measurement tolerance -- consumed by the LLM copywriter so it frames
    the value as on-target instead of inventing a fix."""
    where = "above" if side == "high" else "below"
    return (
        f"Marginally {where} the {opt_min:g}-{opt_max:g} optimal band but "
        f"within measurement tolerance: treat as on-target, no change needed."
    )


# ---------------------------------------------------------------------------
# Metric aliases (for LLM label-binding validator) -- Sprint B2
# ---------------------------------------------------------------------------
# Each metric maps to a set of phrases the LLM might use to refer
# to it. Disjointness is enforced at module load by
# _validate_cycling_aliases_disjoint -- without that, the
# label-binding validator cannot reliably attribute a number to
# its metric (the production "Elbow at Catch (EVF)" failure mode
# from swim Hotfix-2 in a different costume).
#
# Position-specific terminology ("pad stack", "stem spacers",
# "hoods") is intentionally NOT in this dict. Those words appear
# in drill text, not as metric references the LLM might invent
# numbers next to. Keeping the alias dict position-agnostic also
# keeps the disjointness check simple.
CYCLING_METRIC_ALIASES: dict[str, set[str]] = {
    "knee_at_bdc": {
        "knee at bdc", "knee at bottom dead center",
        "knee extension at bdc", "saddle height",
    },
    "knee_at_tdc": {
        "knee at tdc", "knee at top dead center",
        "knee flexion at tdc", "crank length",
    },
    "trunk_angle": {
        "trunk angle", "torso angle", "back angle", "bar position",
    },
    "elbow_angle": {
        "elbow angle",
    },
    "shoulder_angle": {
        "shoulder angle", "shoulder reach",
    },
    "hip_angle": {
        "hip angle", "hip flexion", "hip openness",
    },
    "pelvic_ratio": {
        "pelvic ratio", "pelvic rotation",
    },
    "forearm_tilt": {
        "forearm tilt", "forearm angle",
    },
    "head_alignment": {
        "head alignment", "head tuck", "aero tuck",
    },
}


def _validate_cycling_aliases_disjoint() -> None:
    """Ensure every alias phrase is disjoint across metrics.

    Disjointness: for any two DIFFERENT metrics A and B, no alias
    in A is a case-insensitive substring of any alias in B (and
    vice versa). Raises ``ValueError`` at import time if violated.
    """
    items = list(CYCLING_METRIC_ALIASES.items())
    for i, (metric_a, aliases_a) in enumerate(items):
        for j in range(i + 1, len(items)):
            metric_b, aliases_b = items[j]
            for a in aliases_a:
                a_low = a.lower()
                for b in aliases_b:
                    b_low = b.lower()
                    if a_low in b_low or b_low in a_low:
                        raise ValueError(
                            f"CYCLING_METRIC_ALIASES disjointness violated: "
                            f"'{a}' ({metric_a}) overlaps with '{b}' "
                            f"({metric_b}). Aliases for different metrics "
                            f"must not be substrings of each other."
                        )


_validate_cycling_aliases_disjoint()


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Diagnostic:
    """A single fitting diagnostic with action recommendation."""

    component: str  # "saddle_height" | "saddle_fore_aft" | "bar_position" | "crank_length"
    status: str  # "needs_adjustment" | "optimal"
    metric_name: str  # "knee_at_bdc" | "hip_at_tdc" | "trunk_angle" | "knee_at_tdc"
    current_value: float
    target_range: tuple[float, float]
    action: str  # "raise_saddle" | "lower_saddle" | "move_saddle_back" | etc.
    amount: str  # "5mm" | ""
    reason: str  # Human-readable explanation
    priority: int  # 1=saddle height, 2=fore/aft, 3=bar, 4=cranks
    linked_to: str | None = None
    # The first move when the amount is too big for one go ("10 mm"), else
    # None. A saved report has no such key; the PDF tells the two apart by it.
    step: str | None = None


@dataclass
class ActionPlan:
    """Complete deterministic action plan for a cycling video analysis."""

    position: str
    position_label: str
    terminology: dict[str, Any]
    technique_score: int
    letter_grade: str
    diagnostics: list[Diagnostic] = field(default_factory=list)
    good_metrics: list[dict[str, Any]] = field(default_factory=list)
    medical_warnings: list[dict[str, str]] = field(default_factory=list)
    fitting_sequence_note: str = ""
    # Verdict from the off-bike mobility screens, when the rider has done them.
    # Travels with the plan so the report and the coach see the same reason a
    # "lower the bars" turned into "work the range first".
    mobility_fit: dict[str, Any] | None = None


# ---------------------------------------------------------------------------
# Position-specific terminology for LLM copywriter
# ---------------------------------------------------------------------------

_POSITION_TERMINOLOGY: dict[str, dict[str, Any]] = {
    "tt_aero": {
        "bike_type": "TT bike",
        "hand_position": "aerobars (pads and extensions)",
        "bar_height_term": "pad stack",
        "bar_reach_term": "pad reach",
        "bar_angle_term": "extension angle",
        "banned_words": [
            "hoods", "drops", "tops", "stem", "spacers", "headset",
            "bar tape", "road bike",
        ],
    },
    "triathlon": {
        "bike_type": "triathlon bike",
        "hand_position": "aerobars (pads and extensions)",
        "bar_height_term": "pad stack",
        "bar_reach_term": "pad reach",
        "bar_angle_term": "extension angle",
        "banned_words": [
            "hoods", "drops", "tops", "stem", "spacers", "headset",
            "bar tape", "road bike",
        ],
    },
    "road_hoods": {
        "bike_type": "road bike",
        "hand_position": "hoods",
        "bar_height_term": "stem spacers and stem angle",
        "bar_reach_term": "stem length",
        "bar_angle_term": "bar angle",
        "banned_words": [],
    },
    "road_drops": {
        "bike_type": "road bike",
        "hand_position": "drops",
        "bar_height_term": "stem spacers and stem angle",
        "bar_reach_term": "stem length",
        "bar_angle_term": "bar angle",
        "banned_words": [],
    },
    "casual": {
        "bike_type": "casual / commuter bike",
        "hand_position": "handlebars",
        "bar_height_term": "handlebar height",
        "bar_reach_term": "handlebar reach",
        "bar_angle_term": "handlebar angle",
        "banned_words": [],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_terminology(position: str) -> dict[str, Any]:
    """Get position-specific terminology, falling back to road_hoods."""
    return _POSITION_TERMINOLOGY.get(position, _POSITION_TERMINOLOGY["road_hoods"])


def _is_tt_category(position: str) -> bool:
    """Check if position is in the TT/triathlon category."""
    pos_data = CYCLING_POSITIONS.get(position, {})
    return pos_data.get("category") == "tt"


# Shorter than this and a road crank is already the short option: the plan
# raises the bars instead of naming a crank nobody sells for the bike.
_SHORTEST_ROAD_CRANK_MM = 160.0


def _shorter_crank_size(crank_mm: float) -> float:
    """A stock size 5 mm shorter (165, 167.5, 170 ... step 2.5)."""
    return round((crank_mm - 5.0) / 2.5) * 2.5


def _shorter_cranks_for_hip(
    hip: float,
    lo: float,
    hi: float,
    crank_mm: float | None,
    terminology: dict[str, Any],
) -> "Diagnostic":
    """The road answer to a hip closed at the top of the stroke."""
    head = (
        f"Hip angle at the top of the stroke is {hip:.0f} deg "
        f"(optimal {lo:.0f}-{hi:.0f} deg). The hip closes hard at the top "
        f"of the stroke"
    )
    hands = (
        "Sliding the saddle forward would open it too, but on a road bike it "
        "puts more weight on your hands."
    )
    if crank_mm is not None and float(crank_mm) <= _SHORTEST_ROAD_CRANK_MM:
        return Diagnostic(
            component="bar_position",
            status="needs_adjustment",
            metric_name="hip_at_tdc",
            current_value=round(hip, 1),
            target_range=(lo, hi),
            action="raise_bars",
            amount="10mm",
            reason=(
                f"{head}, and your {float(crank_mm):g} mm cranks are already "
                f"short. Raise the {terminology['bar_height_term']} about "
                f"10 mm to open it. {hands}"
            ),
            priority=2,
        )
    if crank_mm is not None:
        to = _shorter_crank_size(float(crank_mm))
        amount = f"{float(crank_mm):g} to {to:g} mm"
        swap = f"Cranks about 5 mm shorter ({float(crank_mm):g} to {to:g} mm)"
    else:
        amount = "about 5mm shorter"
        swap = "Cranks about 5 mm shorter"
    return Diagnostic(
        component="crank_length",
        status="needs_adjustment",
        metric_name="hip_at_tdc",
        current_value=round(hip, 1),
        target_range=(lo, hi),
        action="consider_shorter_cranks",
        amount=amount,
        reason=(
            f"{head}. {swap} open the top without moving the bars; in lab "
            f"tests shorter cranks cost no power. Raise the saddle up to 5 mm "
            f"with them to keep the bottom of the stroke where it is, then film "
            f"again: the knee at the bottom decides the height. Raising the "
            f"{terminology['bar_height_term']} a little also opens it. {hands}"
        ),
        priority=2,
    )


def _toe_down_at_bdc(sm: dict[str, Any]) -> float | None:
    """The ankle at BDC when the toe points down past the flag, else None.

    The analyzer already dropped readings outside its plausibility envelope;
    what reaches the summary is a foot, not tracking noise.
    """
    from app.services.video_analysis.biomechanics.cycling_analyzer import (
        ANKLE_TOE_DOWN_MIN_DEG,
    )
    try:
        val = float(sm.get("ankle_at_bdc"))
    except (TypeError, ValueError):
        return None
    if val != val or val <= ANKLE_TOE_DOWN_MIN_DEG:
        return None
    return val


def _add_good_metric(
    good_metrics: list[dict[str, Any]],
    metric: str,
    value: float,
    opt_range: tuple[float, float],
    label: str,
    borderline: bool = False,
    note: str | None = None,
) -> None:
    """Append a metric to the good_metrics list.

    ``borderline`` marks a value that sits just outside the optimal band
    but within the clinical deadband -- still reported as on-target, with
    an optional ``note`` the LLM copywriter can surface.
    """
    entry: dict[str, Any] = {
        "metric": metric,
        "value": round(value, 1),
        "range": list(opt_range),
        "label": label,
    }
    if borderline:
        entry["borderline"] = True
    # The note travels whether or not the value is borderline: the aero trunk
    # passes ``note`` without ``borderline``, and its caveat was being dropped
    # here -- the fit plan said it in code and to nobody.
    if note:
        entry["note"] = note
    good_metrics.append(entry)


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------


def build_action_plan(
    position: str,
    angle_statistics: dict[str, Any],
    sport_specific_metrics: dict[str, Any],
    technique_score: int,
    letter_grade: str,
    detected_issues: list[dict[str, Any]],
    mobility_fit: dict[str, Any] | None = None,
    crank_length_mm: float | None = None,
) -> ActionPlan:
    """Build a deterministic action plan from cycling analysis results.

    Checks metrics in strict fitting order:
      1. Saddle height (knee @ BDC)
      2. Saddle fore/aft (hip angle -- asymmetric scoring)
      3. Bar position (trunk angle)
      4. Crank length (knee @ TDC)
      5+ Aero metrics (informational)

    ``mobility_fit`` is the verdict from ``mobility.assess_position`` when the
    rider has done the off-bike screens. It cannot change a measurement, and it
    does not touch the bands -- what it changes is whether "get lower" survives
    as advice. See ``_apply_mobility_limit``.
    """
    ref = get_cycling_reference(position)
    terminology = _get_terminology(position)
    sm = sport_specific_metrics or {}
    if crank_length_mm is None:
        # The rider's crank as the saddle estimate recorded it -- the merged
        # (two-clip) plan is rebuilt from the summary alone.
        est = sm.get("saddle_estimate") or {}
        if isinstance(est, dict) and est.get("crank_source") == "given":
            crank_length_mm = est.get("crank_length_mm")

    diagnostics: list[Diagnostic] = []
    good_metrics: list[dict[str, Any]] = []
    medical_warnings: list[dict[str, str]] = []
    active_priorities: list[str] = []

    # ------------------------------------------------------------------
    # Priority 1: Saddle Height (knee @ BDC)
    # ------------------------------------------------------------------
    knee_bdc = _get_value("knee_at_bdc", sm)
    bdc_min, bdc_max = ref["knee_at_bdc"]
    saddle_has_raise = False
    # The millimetres, when the crank circle gave the clip a ruler (see
    # saddle_estimate). "5mm" stays the amount when it did not -- a step to
    # take and re-measure, not a distance to the target.
    from app.services.video_analysis.biomechanics.saddle_estimate import first_step_mm, format_amount
    saddle_est = sm.get("saddle_estimate") if isinstance(sm.get("saddle_estimate"), dict) else None

    # No saddle card on a knee that read far apart from stroke to stroke: the
    # film notes ask for a new clip instead (cycling_positions.knee_bdc_steadiness).
    from app.services.video_analysis.biomechanics.cycling_positions import knee_bdc_unsteady

    if knee_bdc is not None and not knee_bdc_unsteady(sm):
        knee_class = _classify(knee_bdc, bdc_min, bdc_max, "knee_at_bdc")
        # Read high from this side by more than the deadband: no reason to move it.
        if (knee_class == "out_high"
                and knee_bdc <= bdc_max + knee_bdc_high_margin(sm.get("camera_side"), pose_detector_of(sm))):
            knee_class = "borderline_high"
        if knee_class == "out_low":
            amt = format_amount(saddle_est, "raise")
            step = first_step_mm(saddle_est, "raise")
            diagnostics.append(Diagnostic(
                component="saddle_height",
                status="needs_adjustment",
                metric_name="knee_at_bdc",
                current_value=round(knee_bdc, 1),
                target_range=(bdc_min, bdc_max),
                action="raise_saddle",
                amount=amt or "5mm",
                reason=(
                    f"Knee angle at BDC is {knee_bdc:.0f} deg "
                    f"(optimal {bdc_min:.0f}-{bdc_max:.0f} deg), not enough extension -- "
                    + _saddle_do("raise", amt, step)
                ),
                priority=1,
                step=f"{step} mm" if step else None,
            ))
            saddle_has_raise = True
            active_priorities.append("saddle height")
        elif knee_class == "out_high":
            amt = format_amount(saddle_est, "lower")
            step = first_step_mm(saddle_est, "lower")
            diagnostics.append(Diagnostic(
                component="saddle_height",
                status="needs_adjustment",
                metric_name="knee_at_bdc",
                current_value=round(knee_bdc, 1),
                target_range=(bdc_min, bdc_max),
                action="lower_saddle",
                amount=amt or "5mm",
                step=f"{step} mm" if step else None,
                reason=(
                    f"Knee angle at BDC is {knee_bdc:.0f} deg "
                    f"(optimal {bdc_min:.0f}-{bdc_max:.0f} deg), overextended -- "
                    + _saddle_do("lower", amt, step)
                    + (f" The toe also points down at the bottom ({toe:.0f} deg): "
                       "the foot reaching for the pedal, a second sign of the same high saddle."
                       if (toe := _toe_down_at_bdc(sm)) is not None else "")
                ),
                priority=1,
            ))
            active_priorities.append("saddle height")
        elif (toe := _toe_down_at_bdc(sm)) is not None and knee_bdc >= (bdc_min + bdc_max) / 2:
            # The knee reads in range, but in the top half of it, and the toe
            # points down at the bottom: reaching for the pedal with the toe
            # is how a high saddle hides from the knee angle. Two signs
            # agreeing, so a card, with the toe as the number it rests on.
            from app.services.video_analysis.biomechanics.cycling_analyzer import (
                ANKLE_HEEL_DOWN_MAX_DEG,
                ANKLE_TOE_DOWN_MIN_DEG,
            )
            diagnostics.append(Diagnostic(
                component="saddle_height",
                status="needs_adjustment",
                metric_name="ankle_at_bdc",
                current_value=round(toe, 1),
                target_range=(ANKLE_HEEL_DOWN_MAX_DEG, ANKLE_TOE_DOWN_MIN_DEG),
                action="lower_saddle",
                amount="5mm",
                reason=(
                    f"Knee angle at BDC is {knee_bdc:.0f} deg, in range but near the top of "
                    f"{bdc_min:.0f}-{bdc_max:.0f}, and the toe points down at the bottom "
                    f"({toe:.0f} deg, past {ANKLE_TOE_DOWN_MIN_DEG:.0f}). Reaching for the "
                    "pedal with the toe hides a saddle that is too high -- lower it 5 mm, "
                    "ride on it, then film again the same way: the toe should come up with "
                    "the knee still in range."
                ),
                priority=1,
            ))
            active_priorities.append("saddle height")
        else:
            border = knee_class.startswith("borderline")
            _add_good_metric(
                good_metrics, "knee_at_bdc", knee_bdc,
                (bdc_min, bdc_max), "Saddle height (knee at BDC)",
                borderline=border,
                note=(
                    _borderline_note(
                        "high" if knee_class == "borderline_high" else "low",
                        bdc_min, bdc_max,
                    ) if border else None
                ),
            )

    # ------------------------------------------------------------------
    # Priority 2: Saddle Fore/Aft (hip angle -- ASYMMETRIC scoring)
    # ------------------------------------------------------------------
    hip_avg = _get_value("hip_angle", sm)
    hip_min, hip_max = ref["hip_at_tdc"]
    saddle_has_lower = any(d.action == "lower_saddle" for d in diagnostics)

    if hip_avg is not None:
        hip_class = _classify(hip_avg, hip_min, hip_max, "hip_angle")
        if hip_class in ("out_high", "borderline_high"):
            # ASYMMETRIC: above optimal = more comfort, NOT a problem
            _add_good_metric(
                good_metrics, "hip_angle", hip_avg,
                (hip_min, hip_max), "Hip at top of stroke (open, comfortable)",
            )
        elif hip_class == "out_low":
            # Hip too closed -- check kinematic chain
            if saddle_has_raise:
                # The hip may follow the saddle, or not: with the bars left
                # alone it moved about 1 deg over 2-8 cm of saddle on Artur's
                # two tests (2026-11-30, 2026-12-10), the torso tipping lower
                # as the saddle went up. So film again, no promise.
                diagnostics.append(Diagnostic(
                    component="saddle_fore_aft",
                    status="needs_adjustment",
                    metric_name="hip_at_tdc",
                    current_value=round(hip_avg, 1),
                    target_range=(hip_min, hip_max),
                    action="reassess_after_saddle_height",
                    amount="",
                    reason=(
                        f"Hip angle at the top of the stroke is {hip_avg:.0f} deg "
                        f"(optimal {hip_min:.0f}-{hip_max:.0f} deg). "
                        f"Set the saddle height first: raising it may change "
                        f"the hip angle too. Film again, then see if the hip "
                        f"still needs a change."
                    ),
                    priority=2,
                    linked_to="saddle_height",
                ))
            elif _is_tt_category(position):
                # Forward, not back: a steeper effective seat angle rotates
                # the rider over the bottom bracket and opens the torso-thigh
                # angle (the steep-seat-tube doctrine fit_tradeoffs encodes
                # as rotate_pelvis_forward). Moving the saddle BACK stretches
                # the reach, drops the torso toward the thigh and CLOSES the
                # hip -- this branch shipped pointing the wrong way.
                diagnostics.append(Diagnostic(
                    component="saddle_fore_aft",
                    status="needs_adjustment",
                    metric_name="hip_at_tdc",
                    current_value=round(hip_avg, 1),
                    target_range=(hip_min, hip_max),
                    action="move_saddle_forward",
                    amount="5mm",
                    reason=(
                        f"Hip angle at the top of the stroke is {hip_avg:.0f} deg "
                        f"(optimal {hip_min:.0f}-{hip_max:.0f} deg). "
                        f"Hip is too closed: move saddle forward 5mm "
                        f"to open hip angle. If it is still closed after "
                        f"that, shorter cranks open the top of the stroke. "
                        f"After a swap check the saddle height first, then "
                        f"raise the pads as much as the saddle to keep the hip "
                        f"open. Leave them only once the hip is in range "
                        f"and you want a lower trunk."
                    ),
                    priority=2,
                ))
            elif saddle_has_lower:
                # Road, saddle too high: a crank card here asked to raise the
                # saddle under a card that lowers it. And shorter cranks bend
                # the knee at the bottom, so a high saddle may already suit
                # them. Height first, cranks on the next clip.
                diagnostics.append(Diagnostic(
                    component="crank_length",
                    status="needs_adjustment",
                    metric_name="hip_at_tdc",
                    current_value=round(hip_avg, 1),
                    target_range=(hip_min, hip_max),
                    action="reassess_after_saddle_height",
                    amount="",
                    reason=(
                        f"Hip angle at the top of the stroke is {hip_avg:.0f} deg "
                        f"(optimal {hip_min:.0f}-{hip_max:.0f} deg). Set the "
                        f"saddle height first and film again. If the hip is "
                        f"still closed then, look at the cranks next."
                    ),
                    priority=2,
                    linked_to="saddle_height",
                ))
            else:
                # Road and casual: cranks first, not the saddle. On the hoods
                # the hands carry the torso, and sliding the saddle forward
                # puts the body further over the bottom bracket -- more weight
                # on the hands, the commonest road complaint. Shorter cranks
                # open the top of the stroke and leave the contact points
                # where they are; across 145-195 mm they changed neither
                # maximal power nor efficiency (Martin & Spirduso 2001;
                # Barratt, Korff, Martin 2011).
                diagnostics.append(_shorter_cranks_for_hip(
                    hip_avg, hip_min, hip_max, crank_length_mm, terminology,
                ))
            active_priorities.append(
                diagnostics[-1].component.replace("_", " ").replace("fore aft", "fore/aft")
            )
        else:
            # in_range or borderline_low (just-closed, within tolerance)
            border = hip_class == "borderline_low"
            _add_good_metric(
                good_metrics, "hip_angle", hip_avg,
                (hip_min, hip_max), "Hip at top of stroke",
                borderline=border,
                note=_borderline_note("low", hip_min, hip_max) if border else None,
            )

    # Medical warnings for hip angle
    if hip_avg is not None:
        med_warnings = get_medical_warnings(position, {
            "hip_angle_min": hip_avg,
            "hip_angle_max": hip_avg,
            "trunk_angle_avg": sm.get("trunk_angle_avg", 0),
        })
        medical_warnings.extend(med_warnings)

    # No separate "below 55 hurts the run" warning on the triathlon position.
    # Its band (45-62) is already the one adjusted for running off the bike,
    # and the rule, unsourced, fired on the lower ten degrees of it: Artur's
    # five saddle heights (2026-11-30) read hip 52-54, green in the table and
    # warned beside it on every clip. Below the band the iliac warning above
    # still speaks.

    # ------------------------------------------------------------------
    # Priority 3: Bar Position (trunk angle)
    # ------------------------------------------------------------------
    trunk_avg = _get_value("trunk_angle", sm)
    trunk_min, trunk_max = ref["trunk_angle"]
    bar_height = terminology["bar_height_term"]
    bar_reach = terminology["bar_reach_term"]

    if trunk_avg is not None:
        trunk_class = _classify(trunk_avg, trunk_min, trunk_max, "trunk_angle")
        if trunk_class == "out_high":
            # Too upright -- need to lower bars or extend reach
            diagnostics.append(Diagnostic(
                component="bar_position",
                status="needs_adjustment",
                metric_name="trunk_angle",
                current_value=round(trunk_avg, 1),
                target_range=(trunk_min, trunk_max),
                action="lower_bars",
                amount="",
                reason=(
                    f"Trunk angle is {trunk_avg:.0f} deg "
                    f"(optimal {trunk_min:.0f}-{trunk_max:.0f} deg). "
                    f"Position is too upright: lower {bar_height} "
                    f"or increase {bar_reach} to achieve a more "
                    f"forward position."
                ),
                priority=3,
            ))
            active_priorities.append("bar position")
        elif trunk_class == "out_low" and position in AERO_POSITIONS:
            # ASYMMETRIC (aero): flatter than the comfort band is not a fit
            # error -- telling an aero rider to raise the bars because the back
            # is low is backwards -- and it costs no points. But it is not
            # sold as a strength either: pros hold it, most age-groupers
            # cannot, and the note says so (AERO_TRUNK_LOW_CONCERN). Below
            # _AERO_TRUNK_EXTREME_DEG the medical-style caveat is added too.
            _add_good_metric(
                good_metrics, "trunk_angle", trunk_avg,
                (trunk_min, trunk_max), "Trunk angle (aero)",
                note=(
                    f"Trunk angle is {trunk_avg:.0f} deg. "
                    + AERO_TRUNK_LOW_CONCERN.format(lo=trunk_min, hi=trunk_max)
                ),
            )
            if trunk_avg < AERO_TRUNK_EXTREME_DEG and not any(
                w.get("type") == "extreme_trunk" for w in medical_warnings
            ):
                # get_medical_warnings() raises this too, but only runs above
                # when a hip angle was measured -- the trunk caveat must not
                # depend on that.
                medical_warnings.extend(get_medical_warnings(position, {
                    "trunk_angle_avg": trunk_avg,
                }))
        elif trunk_class == "out_low" and position in ROAD_POSITIONS:
            # Road, lower than the band (2026-11-13): a racing position, a
            # third of the penalty and amber -- not "raise the bars". The note
            # names the fix for the rider whose neck or back says otherwise
            # (ROAD_TRUNK_LOW_CONCERN).
            _add_good_metric(
                good_metrics, "trunk_angle", trunk_avg,
                (trunk_min, trunk_max), "Trunk angle",
                borderline=True,
                note=(
                    f"Trunk angle is {trunk_avg:.0f} deg. "
                    + ROAD_TRUNK_LOW_CONCERN.format(lo=trunk_min, hi=trunk_max)
                ),
            )
        elif trunk_class == "out_low":
            # Upright (casual) position: a low trunk really is over-aggressive here.
            diagnostics.append(Diagnostic(
                component="bar_position",
                status="needs_adjustment",
                metric_name="trunk_angle",
                current_value=round(trunk_avg, 1),
                target_range=(trunk_min, trunk_max),
                action="raise_bars",
                amount="",
                reason=(
                    f"Trunk angle is {trunk_avg:.0f} deg "
                    f"(optimal {trunk_min:.0f}-{trunk_max:.0f} deg). "
                    f"Position is too aggressive: raise {bar_height} "
                    f"for a more sustainable position."
                ),
                priority=3,
            ))
            active_priorities.append("bar position")
        else:
            border = trunk_class.startswith("borderline")
            _add_good_metric(
                good_metrics, "trunk_angle", trunk_avg,
                (trunk_min, trunk_max), "Trunk angle",
                borderline=border,
                note=(
                    _borderline_note(
                        "high" if trunk_class == "borderline_high" else "low",
                        trunk_min, trunk_max,
                    ) if border else None
                ),
            )

    # ------------------------------------------------------------------
    # Priority 4: Crank Length (knee @ TDC)
    # ------------------------------------------------------------------
    knee_tdc = _get_value("knee_at_tdc", sm)
    tdc_min, tdc_max = ref["knee_at_tdc"]

    if knee_tdc is not None:
        saddle_is_optimal = not any(
            d.component == "saddle_height" and d.status == "needs_adjustment"
            for d in diagnostics
        )
        cranks_already = any(d.component == "crank_length" for d in diagnostics)
        # A knee at the top out of its band the same way the saddle card
        # points is that saddle, not a second fault: on Artur's ladder
        # (2026-12-01) it ran 65 -> 78 deg from -4 to +4 cm, out of range only
        # on the high saddles. Said on the saddle card, so a red row in the
        # table is not read as one more thing to fix.
        saddle_card = next((d for d in diagnostics if d.component == "saddle_height"
                            and d.status == "needs_adjustment"), None)
        tdc_side = _classify(knee_tdc, tdc_min, tdc_max, "knee_at_tdc")
        if saddle_card is not None and " -- " in saddle_card.reason and (
                (saddle_card.action == "raise_saddle" and tdc_side == "out_low")
                or (saddle_card.action == "lower_saddle" and tdc_side == "out_high")):
            moves = ("opens as the saddle goes up" if saddle_card.action == "raise_saddle"
                     else "closes as the saddle comes down")
            saddle_card.reason = saddle_card.reason.replace(
                " -- ",
                f". The knee at TDC is {knee_tdc:.0f} deg (optimal {tdc_min:.0f}-{tdc_max:.0f} deg) "
                f"for the same reason and {moves} -- ", 1)
        # Any knee past the band's deadband, not only below 55: a road knee
        # at 58 against 65-75 used to fall through both branches and vanish
        # from the plan -- neither a fix nor a good metric.
        if cranks_already and _classify(knee_tdc, tdc_min, tdc_max, "knee_at_tdc") == "out_low":
            pass  # the hip card already says shorter cranks; one card, not two
        elif (_classify(knee_tdc, tdc_min, tdc_max, "knee_at_tdc") == "out_low"
              and saddle_is_optimal):
            diagnostics.append(Diagnostic(
                component="crank_length",
                status="needs_adjustment",
                metric_name="knee_at_tdc",
                current_value=round(knee_tdc, 1),
                target_range=(tdc_min, tdc_max),
                action="consider_shorter_cranks",
                amount="",
                reason=(
                    f"Knee angle at TDC is {knee_tdc:.0f} deg "
                    f"(optimal {tdc_min:.0f}-{tdc_max:.0f} deg). "
                    f"Very tight knee flexion at top of pedal stroke "
                    f"despite correct saddle height. Consider shorter "
                    f"cranks to improve clearance."
                ),
                priority=4,
            ))
        else:
            tdc_class = _classify(knee_tdc, tdc_min, tdc_max, "knee_at_tdc")
            if tdc_class != "out_low" and tdc_class != "out_high":
                border = tdc_class.startswith("borderline")
                _add_good_metric(
                    good_metrics, "knee_at_tdc", knee_tdc,
                    (tdc_min, tdc_max), "Knee flexion at TDC",
                    borderline=border,
                    note=(
                        _borderline_note(
                            "high" if tdc_class == "borderline_high" else "low",
                            tdc_min, tdc_max,
                        ) if border else None
                    ),
                )

    # ------------------------------------------------------------------
    # Aero & secondary metrics (informational). _get_value drops
    # implausible / phantom-zero readings, so each call reaches the
    # informational helper only when the analyzer measured a real value.
    # ------------------------------------------------------------------
    _check_informational_metric(
        good_metrics, "elbow_angle", _get_value("elbow_angle", sm),
        ref["elbow_angle"], "Elbow angle",
    )
    _check_informational_metric(
        good_metrics, "shoulder_angle", _get_value("shoulder_angle", sm),
        ref["shoulder_angle"], "Shoulder angle",
    )
    # Forearm tilt is a fitted quantity on aero bars only; on the hoods or the
    # drops the forearm slopes to the bar by geometry (see technique_scorer),
    # so "in range" there would praise nothing.
    if position in AERO_POSITIONS:
        _check_informational_metric(
            good_metrics, "forearm_tilt", _get_value("forearm_tilt", sm),
            ref["forearm_tilt"], "Forearm tilt",
        )
    # No "Head alignment" strong point: that score praised every aero rider
    # (an ear under a line inside the body). The helmet reading that replaced
    # it is praised only where it is graded -- aero bars -- and within where
    # twenty-eight of the thirty-one Kona pros sat (graded_helmet, 2026-11-14).
    helmet = sm.get("helmet_above_back")
    if position in AERO_POSITIONS and isinstance(helmet, (int, float)):
        from app.services.video_analysis.biomechanics.head_silhouette import KONA_PRO_FREE_UP_TO

        _check_informational_metric(
            good_metrics, "helmet_above_back", float(helmet),
            (-100.0, KONA_PRO_FREE_UP_TO), "Helmet above the back",
        )
    # No pelvic-ratio strong point: its band has no source (sport_configs.reference_bands).

    # ------------------------------------------------------------------
    # Build fitting sequence note
    # ------------------------------------------------------------------
    if active_priorities:
        fitting_note = (
            f"Adjust in order: {' -> '.join(active_priorities)}. "
            f"{FIT_STEP_NOTE}"
        )
    else:
        # Not "all metrics are within optimal ranges": knee at TDC above its
        # band and pelvic ratio outside its band produce no adjustment here,
        # so an empty list is a statement about adjustments, not about bands.
        fitting_note = FIT_CLEAN_NOTE

    # The rider's own range has the last word on "go lower".
    diagnostics = _apply_mobility_limit(diagnostics, mobility_fit, terminology)

    # Sort diagnostics by priority
    diagnostics.sort(key=lambda d: d.priority)

    return ActionPlan(
        position=position,
        position_label=get_position_label(position),
        terminology=terminology,
        technique_score=technique_score,
        letter_grade=letter_grade,
        diagnostics=diagnostics,
        good_metrics=good_metrics,
        medical_warnings=medical_warnings,
        fitting_sequence_note=fitting_note,
        mobility_fit=mobility_fit,
    )


# Advice that asks the rider to get lower or longer at the front. These are the
# recommendations an off-bike range measurement is entitled to overrule --
# everything else in the plan (saddle height, crank length) is about the
# pedalling leg and is not bounded by how far the hip closes.
_LOWERING_ACTIONS = frozenset({"lower_bars"})


def _apply_mobility_limit(
    diagnostics: list[Diagnostic],
    mobility_fit: dict[str, Any] | None,
    terminology: dict[str, Any],
) -> list[Diagnostic]:
    """Stop the plan telling a rider to reach for a position they cannot hold.

    Without this, the two halves of the report contradict each other: the
    mobility card says the range is not there, and the fit plan says lower the
    bars. The bike is the easy thing to change, so that is the instruction the
    rider follows -- and the range they do not have gets made up by the lower
    back, which is exactly the injury the screen exists to prevent.

    The diagnostic is not deleted. Deleting it would hide the finding that the
    position is more upright than the band; it is rewritten to name the real
    limiter, and keeps its slot in the fitting sequence.
    """
    if not mobility_fit or mobility_fit.get("within") is not False:
        return diagnostics

    ceiling = mobility_fit.get("ceiling_label") or "a more upright position"
    reasons = ", and ".join(mobility_fit.get("reasons") or []) or "your measured range"
    bar_height = terminology["bar_height_term"]

    out: list[Diagnostic] = []
    for d in diagnostics:
        if d.action not in _LOWERING_ACTIONS:
            out.append(d)
            continue
        out.append(Diagnostic(
            component=d.component,
            status="mobility_limited",
            metric_name=d.metric_name,
            current_value=d.current_value,
            target_range=d.target_range,
            action="improve_mobility",
            amount="",
            reason=(
                f"{d.reason} Your off-bike screens say otherwise: {reasons}, "
                f"and what that range supports is {ceiling}. Dropping "
                f"{bar_height} from here would buy the angle from your lower "
                "back rather than your hips. Work the range first, then "
                "re-measure: this is a rule of thumb from a floor "
                "measurement, so if you already hold a lower position "
                "comfortably for a full event, trust that instead."
            ),
            priority=d.priority,
            linked_to=d.linked_to,
        ))
    return out


def _check_informational_metric(
    good_metrics: list[dict[str, Any]],
    metric: str,
    value: float | None,
    opt_range: tuple[float, float] | None,
    label: str,
) -> None:
    """Add metric to good_metrics if it's within the optimal range.

    ``value`` is ``None`` when the analyzer never measured it or the
    reading was outside :data:`_IMPLAUSIBLE_BOUNDS` -- in either case we
    must not emit a card.
    """
    # No band on this position (the drops elbow and shoulder): a reading, not
    # a strong point (cycling_positions.UNGRADED_METRICS).
    if value is None or opt_range is None:
        return
    opt_min, opt_max = opt_range
    # Apply the clinical deadband so a value marginally outside the band
    # (but within measurement tolerance) is still surfaced as a Strong
    # Point -- flagged borderline -- rather than silently dropped. Only
    # genuinely out-of-band (beyond the deadband) values are suppressed.
    cls = _classify(value, opt_min, opt_max, metric)
    if cls in ("out_low", "out_high"):
        return
    border = cls.startswith("borderline")
    _add_good_metric(
        good_metrics, metric, value, opt_range, label,
        borderline=border,
        note=(
            _borderline_note(
                "high" if cls == "borderline_high" else "low",
                opt_min, opt_max,
            ) if border else None
        ),
    )


# ---------------------------------------------------------------------------
# How hard each change is to make
# ---------------------------------------------------------------------------
# A remote rider has no mechanic. Mike (bike fitter, 2026-11-01): swapping the
# new aero bars on a disc-brake bike is a shop job, and a plan that lists it
# next to "raise the saddle 5 mm" as if they cost the same reads as if the
# fitter never touched a bike. So each change says who makes it:
#   home    -- an Allen key and five minutes
#   depends -- at home on one kind of bike, a shop job on another
#   shop    -- a new part, or hoses and cables to re-route
_EFFORT_SADDLE_HEIGHT = (
    "home",
    "An Allen key on the seatpost clamp. Mark the post first so you can go back.",
)
_EFFORT_FORE_AFT = (
    "home",
    "An Allen key under the saddle, within the marks on the rails. Further than "
    "the rails allow needs a different seatpost.",
)
_EFFORT_BARS_ROAD = (
    "depends",
    "Spacers under a regular stem: at home. An integrated cockpit with the "
    "hoses inside the bars: a bike shop job.",
)
_EFFORT_BARS_AERO = (
    "depends",
    "Pad risers or stack spacers on the extensions: often at home. An "
    "integrated front end with the hoses run inside: a bike shop job.",
)
_EFFORT_CRANKS = (
    "shop",
    "New cranks, fitted by a shop.",
)


def fix_effort(component: str, action: str, position: str) -> dict[str, str] | None:
    """Who can make this change, or None when there is nothing to change."""
    if action in ("reassess_after_saddle_height", "improve_mobility"):
        return None
    if component == "saddle_height":
        level, note = _EFFORT_SADDLE_HEIGHT
    elif component == "saddle_fore_aft":
        level, note = _EFFORT_FORE_AFT
    elif component == "bar_position":
        level, note = _EFFORT_BARS_AERO if position in AERO_POSITIONS else _EFFORT_BARS_ROAD
    elif component == "crank_length":
        level, note = _EFFORT_CRANKS
    else:
        return None
    return {"level": level, "note": note}


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def action_plan_to_json(plan: ActionPlan) -> dict[str, Any]:
    """Serialize ActionPlan to a JSON-compatible dict for the LLM prompt."""
    return {
        "position": plan.position,
        "position_label": plan.position_label,
        "terminology": plan.terminology,
        "technique_score": plan.technique_score,
        "letter_grade": plan.letter_grade,
        "fitting_sequence_note": plan.fitting_sequence_note,
        "diagnostics": [
            {
                "component": d.component,
                "status": d.status,
                "metric_name": d.metric_name,
                "current_value": d.current_value,
                "target_range": list(d.target_range),
                "action": d.action,
                "amount": d.amount,
                "reason": d.reason,
                "priority": d.priority,
                "linked_to": d.linked_to,
                "step": d.step,
                "effort": (
                    fix_effort(d.component, d.action, plan.position)
                    if d.status == "needs_adjustment" else None
                ),
            }
            for d in plan.diagnostics
        ],
        "good_metrics": plan.good_metrics,
        "medical_warnings": [
            {"type": w.get("type", ""), "message": w.get("message", "")}
            for w in plan.medical_warnings
        ],
        "mobility_fit": plan.mobility_fit,
    }


# ---------------------------------------------------------------------------
# Hip over the crank: when the saddle needs a different seatpost, not 5 mm
# ---------------------------------------------------------------------------

# A hip this far behind the aero field is a seatpost, not a rail adjustment. A road
# frame with clip-ons (2026-11-08, 75 deg, 18 cm behind the Kona pros) was told
# "move the saddle forward 5 mm" for a gap more than thirty times that.
FAR_BEHIND_CM = 10.0
# Moving a saddle forward on a 73-74 deg seat tube shortens the reach to the pedal
# by about the seat tube's cosine: 0.29 cm per cm, call it 3 mm.
_DROP_MM_PER_CM = 3
_FAR_STEP_NOTE = ("One change at a time, ride 30 minutes before reassessing. The seatpost is "
                  "the exception to small steps: set it with a fitter.")


def _hip_far_behind(hob: Any, position: str | None) -> dict[str, float] | None:
    """How far, if the reading is one to act on: an aero position, a crank axle the
    rider placed or the chainring pinned (not the wheels-only or leg guesses), and
    a gap past FAR_BEHIND_CM."""
    from app.services.video_analysis.biomechanics.hip_over_bb import ARTICLE, FIELD, REPEATABILITY_DEG

    if position not in AERO_POSITIONS or not isinstance(hob, dict) or not hob.get("aero"):
        return None
    if hob.get("c_source") in ("auto_wheels", "auto_guess"):
        return None
    gap, angle, per_deg = hob.get("gap_pro_cm"), hob.get("angle_deg"), hob.get("cm_per_deg")
    if not all(isinstance(x, (int, float)) for x in (gap, angle, per_deg)) or gap > -FAR_BEHIND_CM:
        return None
    ag = FIELD["age_group"]
    return {"angle": float(angle), "behind_pro_cm": -float(gap),
            "forward_cm": max(1.0, (ag["q1"] - float(angle)) * float(per_deg)),
            "plus_minus_cm": REPEATABILITY_DEG * float(per_deg),
            "ag_lo": ag["lo"], "ag_hi": ag["hi"], "ag_n": ag["n"], "pro": FIELD["pro"]["median"],
            "article": ARTICLE}


def apply_hip_over_bb(fit_plan: dict[str, Any] | None, hob: Any,
                      position: str | None) -> dict[str, Any] | None:
    """The fit plan with the saddle fore-aft card rewritten for a hip far behind the
    aero field, or as built when it isn't. Pure, and repeatable: the plan as the
    builder made it is kept beside it, so a crank marked again reads from that.

    Only a card that exists is rewritten: the hip closed at the top of the stroke is
    what puts one in the plan, and the field on its own is a field, never a band.
    """
    if not isinstance(fit_plan, dict):
        return fit_plan
    base = fit_plan.get("diagnostics_base") or fit_plan.get("diagnostics") or []
    note_base = fit_plan.get("fitting_sequence_note_base") or fit_plan.get("fitting_sequence_note")
    far = _hip_far_behind(hob, position)
    fore = next((d for d in base if d.get("component") == "saddle_fore_aft"
                 and d.get("action") == "move_saddle_forward"), None)
    out = {**fit_plan, "diagnostics": [dict(d) for d in base], "fitting_sequence_note": note_base}
    out.pop("diagnostics_base", None)
    out.pop("fitting_sequence_note_base", None)
    if not far or fore is None:
        return out
    fwd, pm = round(far["forward_cm"]), max(1, round(far["plus_minus_cm"]))
    tt = position == "tt_aero"
    hip = fore.get("current_value")
    lo, hi = (list(fore.get("target_range") or []) + [None, None])[:2]
    diagnostics = []
    for d in out["diagnostics"]:
        if d is not None and d.get("component") == "saddle_fore_aft" and d.get("action") == "move_saddle_forward":
            d = {**d, "action": "move_saddle_forward_far", "amount": f"about {fwd} cm (±{pm})", "priority": 1,
                 "reason": (
                     (f"Hip angle at the top of the stroke is {hip:.0f} deg (optimal {lo:.0f}-{hi:.0f} deg). "
                      if isinstance(hip, (int, float)) and lo is not None else "")
                     + f"Over the crank the hip sits at {far['angle']:.0f} deg, {far['behind_pro_cm']:.0f} cm "
                     f"behind the middle of the Kona pros ({far['pro']:.0f} deg) and behind every one of "
                     f"the {far['ag_n']:.0f} age-groupers ({far['ag_lo']:.0f}-{far['ag_hi']:.0f} deg). "
                     f"Five millimetres won't reach it: move the saddle forward about {fwd} cm, to where "
                     "most age-groupers sit. The rails give 1-2 cm; past that it takes a forward-offset or "
                     "dual-position seatpost, or a frame with a steeper seat tube. Each centimetre forward "
                     f"lowers the saddle about {_DROP_MM_PER_CM} mm against the pedals, so raise it to match, "
                     "and move the pads forward so the elbows stay under the shoulders. A move this size is "
                     "worth doing with a fitter."
                     + (" In a UCI time trial the saddle tip must stay at least 5 cm behind the crank axle."
                        if tt else "")),
                 "effort": {"level": "shop", "note": None}, "hip_over_bb": True, "article": far["article"]}
        elif d is not None and d.get("component") == "saddle_height" and d.get("status") == "needs_adjustment":
            first = str(d.get("reason") or "").split(" -- ")[0]
            d = {**d, "action": "reassess_after_fore_aft", "amount": "", "priority": 2,
                 "reason": (f"{first} -- set the height after the fore-aft change: a saddle "
                            f"{fwd} cm further forward sits about {fwd * _DROP_MM_PER_CM} mm lower against "
                            "the pedals, so the right height will be a different one. Film again then."),
                 "effort": None, "linked_to": "saddle_fore_aft"}
        diagnostics.append(d)
    diagnostics.sort(key=lambda d: d.get("priority") or 99)
    out["diagnostics"] = diagnostics
    out["diagnostics_base"] = base
    out["fitting_sequence_note_base"] = note_base
    order = [d for d in ("saddle fore/aft", "saddle height") if any(
        x.get("component") == d.replace(" ", "_").replace("/", "_") for x in diagnostics)]
    out["fitting_sequence_note"] = (f"Adjust in order: {' -> '.join(order)}. {_FAR_STEP_NOTE}"
                                    if order else note_base)
    return out


def current_road_trunk(result: dict[str, Any]) -> dict[str, Any]:
    """A stored road report read with today's trunk rule.

    Since 2026-11-13 a road trunk lower than its band is a racing position:
    amber, :data:`ROAD_TRUNK_LOW_CONCERN`, a third of the penalty, never "raise
    the bars". A plan built before that still carries the old raise_bars
    diagnostic, and every surface that reads the stored plan (the report, the
    PDF, the sample pages) kept telling a racer to raise the bars (Artur,
    2026-11-22). This swaps that one diagnostic for the amber note, on a copy;
    the stored row and the score are left as they were.
    """
    if not isinstance(result, dict) or result.get("cycling_position") not in ROAD_POSITIONS:
        return result
    plan = result.get("fit_plan")
    if not isinstance(plan, dict):
        return result
    diags = [d for d in plan.get("diagnostics") or [] if isinstance(d, dict)]
    stale = [d for d in diags if d.get("metric_name") == "trunk_angle" and d.get("action") == "raise_bars"]
    if not stale:
        return result
    d = stale[0]
    value, rng = d.get("current_value"), list(d.get("target_range") or [])
    good = [g for g in plan.get("good_metrics") or [] if not (isinstance(g, dict) and g.get("metric") == "trunk_angle")]
    if isinstance(value, (int, float)) and len(rng) == 2:
        _add_good_metric(good, "trunk_angle", float(value), (rng[0], rng[1]), "Trunk angle", borderline=True,
                         note=f"Trunk angle is {value:.0f} deg. " + ROAD_TRUNK_LOW_CONCERN.format(lo=rng[0], hi=rng[1]))
    new_plan = {**plan, "diagnostics": [x for x in diags if x is not d], "good_metrics": good}
    return {**result, "fit_plan": new_plan}
