"""Technique scoring system (0-100 with letter grades).

Adapted from MEDIAPIPE_PROJECT_ANALYSIS.md section 17.
Scores each metric based on deviation from optimal range,
then computes weighted overall score.
"""

import math
from typing import Any

import numpy as np


# A joint pair is excluded from the Asymmetry Check when either side
# had more than this percentage of raw NaN frames (pre-interpolation).
# Interpolation fills gaps for the filter pass but the downstream mean
# is then compared against a mostly-synthetic series, which massively
# over-reports asymmetry for occluded limbs.
ASYMMETRY_NAN_PCT_LIMIT = 40.0


# Scoring weights per sport (higher = more important)
# Unilateral focus: symmetry/bilateral_crp removed (unreliable from side view).
# Redistributed to near-side metrics and advanced biomechanics.
RUNNING_WEIGHTS = {
    "trunk_lean": 0.17,
    # Knee is scored at two gait phases (like bike BDC/TDC), NOT as a
    # full-cycle mean -- the cycle mean (~110-130 deg for a healthy runner)
    # sits well below the midstance band and used to fail every runner.
    "knee_contact": 0.15,      # knee_max vs knee_at_initial_contact (extension at footstrike)
    "knee_swing": 0.10,        # knee_min vs knee_at_swing (peak flexion in swing)
    "cadence": 0.21,
    "elbow_swing": 0.11,
    "vertical_osc": 0.11,
    # "overstride" (0.13) left the score on 2026-11-02 and is shown, not
    # graded. It never graded anything: score_in_range's 2.0 DEGREE tolerance
    # swallowed its whole 0-0.15 ratio band, so every clip scored 100 on it.
    # And it cannot be graded honestly yet -- the contact event fires 1-2 real
    # frames before touchdown, while at race pace the reading moves ~0.25 leg
    # lengths in 40 ms (IMG_5455: 0.49 at the event, ~0.36 at touchdown).
    # How alike the strides are: the spread of the knee and hip end points
    # across contact-cut strides (phase_portrait.stride_steadiness). Absent,
    # and so not graded, on a clip with fewer than three such strides.
    "phase_stability": 0.15,
    # "waveform_similarity" (0.08) left the score on 2026-11-29 and is shown,
    # not graded. It compared the runner with ONE curve, "recreational runners
    # at moderate pace", inside a band of 4-7 deg: a fast runner folds the knee
    # 25 deg deeper than that, which the knee_swing component above grades at
    # full marks, and lost 4 points here for the same thing. The curve it
    # compared was also cut on knee maxima, two per stride, so it was a smear
    # of half strides (RunningAnalyzer.stride_start_frames), and once cut on
    # contacts the reference's own timing does not survive: its swing knee
    # peaks at 50% of the cycle and it needs a three-quarter-cycle shift to
    # correlate. Back in the score when the reference is matched to pace and
    # checked against its source. The seven weights left were scaled to sum
    # to 1 again, as the bike's were on 2026-11-10; they had summed to 0.87
    # since overstride left.
}

# 2026-11-10: "saddle_fit" (0.05) and "pelvic_ratio" (0.05) left the score.
# The saddle verdict is the knee at the bottom of the stroke against the same
# band, so one measurement weighed 0.27 under two names (a reader of Gona's
# report counted it twice). The ratio is the mean hip angle over the torso
# angle, and its 2-4 band has no published source; the photo already shows it
# without grading it. Both stay in the report as readings. The rest were scaled
# to add to 1.
CYCLING_WEIGHTS = {
    "knee_bdc": 0.25,
    "trunk_angle": 0.20,
    "knee_tdc": 0.17,
    "elbow_angle": 0.11,
    "shoulder_angle": 0.11,
    # Was "head_alignment": 0.10 -- the ear under a line through the joint
    # centres, which every aero rider passed (all twenty-one Kona pros scored
    # 100): a tenth of the score for free. Its replacement is the photo's
    # helmet-above-back reading, at the photo's weight, graded only on aero
    # positions and only when the reading can be trusted (score_cycling).
    # 0.10 since 2026-11-09 (head_silhouette.helmet_points).
    "helmet_above_back": 0.10,
    "forearm_tilt": 0.06,
}
# A closed hip at the top of the stroke (SCORE_HEADROOM_PLAN A1, Artur
# 2026-12-01). The hip had a band, a source and a medical floor, sat in the
# report's table, and never touched the score: a rider closed past the band
# could still read 100. Only the CLOSED side is graded -- an open hip is a
# comfort trade-off (classify_metric_severity), not a fault -- so the component
# exists only when the hip reads below its band by more than the instrument's
# tolerance, and an open or in-band hip leaves every score exactly as it was
# (no 100 averaged in to lift a B rider). Past the warning margin it is red and
# holds the grade at B like any other red row (cycling_red_components).
#
# On since 2026-12-01, after scripts/hip_tdc_stats.py on production's stored
# clips: 3 of 363 scores move (2 riders), one A held at B by a red hip, no
# first clip of any rider changes. Triathlon hips sit at a median 54 deg
# (p10 47) against a floor of 45, so this is a correction for the few, not a
# lever on how many clips read 100.
GRADE_CLOSED_HIP = True
HIP_TDC_WEIGHT = 0.10


def closed_hip_component(summary: dict[str, Any], cycling_position: str | None) -> float | None:
    """The hip at the top of the stroke as a score component, or None when it
    is not graded: switched off, not measured, no band, or not closed."""
    if not GRADE_CLOSED_HIP:
        return None
    hip = summary.get("hip_at_tdc")
    if not isinstance(hip, (int, float)) or hip <= 0:
        return None
    from app.services.video_analysis.biomechanics.cycling_positions import get_cycling_reference

    band = get_cycling_reference(cycling_position).get("hip_at_tdc")
    if not band:
        return None
    lo, hi = band
    if hip >= lo - SCORE_ANGLE_TOLERANCE:
        return None
    return score_in_range(float(hip), lo, hi)


SWIMMING_WEIGHTS = {
    "elbow_catch": 0.18,
    "body_rotation": 0.18,
    "streamline": 0.15,
    "stroke_rate": 0.10,
    "symmetry": 0.09,
    "entry_angle": 0.10,
    "head_position": 0.10,
    "kick_amplitude": 0.10,
}


# Angles this pipeline measures carry an honest +/-2 deg of instrument
# spread (stroke-to-stroke variability on clean fixtures is 1-2 deg before
# any landmark bias). Scoring must not turn that spread into a verdict: the
# same fit filmed twice landed 99 vs 86 because one clip sat 3 deg outside
# a 7-deg band and the penalty slope is ~7 points per degree from the very
# first degree. Within the tolerance the score stays full; the slope beyond
# is unchanged -- real faults still cost what they cost.
SCORE_ANGLE_TOLERANCE = 2.0


def score_in_range(
    value: float,
    optimal_min: float,
    optimal_max: float,
    tolerance: float = SCORE_ANGLE_TOLERANCE,
) -> float:
    """Score a single value 0-100 based on distance from optimal range.

    Returns 100 while within the range or within ``tolerance`` of it (the
    instrument's own spread), decreasing as the distance grows beyond that.
    """
    if optimal_min <= value <= optimal_max:
        return 100.0

    range_size = optimal_max - optimal_min
    if range_size <= 0:
        range_size = 1.0

    if value < optimal_min:
        distance = optimal_min - value
    else:
        distance = value - optimal_max
    distance = max(0.0, distance - tolerance)

    # Penalty: lose ~10 points per unit of range-width deviation
    penalty_factor = 100.0 / (range_size * 2)
    score = max(0.0, 100.0 - distance * penalty_factor)
    return score


# How far the overall is pulled from the weighted mean toward its WORST
# component.
#
# A plain mean has no floor: with nine components and a heaviest weight of 0.22,
# one badly wrong measurement can only cost its own weight. Measured on two real
# outdoor TT clips -- a rider whose knee at BDC read 156.7 deg against a 138-145
# band, i.e. a saddle roughly 12 deg too high, scored 81/100 and a grade of B,
# because everything else about the position was excellent. A bike fit is not an
# average of its contact points; it is as good as its worst one.
#
# 0.35 was chosen against four cases rather than by feel:
#
#     FB-01 (shoulder 70 vs 80-105)          96 -> 92  A   strong, one real fault
#     FB-02 (knee BDC 157, saddle too high)  81 -> 63  C
#     perfect but knee_bdc scored 0          75 -> 48  D
#     clean clip, saddle merely "acceptable" 99 -> 99  A   untouched
#
# Only cycling uses it so far. Running and swimming have the same dilution, but
# turning it on for them without a fixture to measure against would be shipping
# a score change nobody has looked at -- pass ``worst_pull`` there once there is.
WORST_COMPONENT_PULL = 0.35

# Components that may not DEFINE the worst case. ``saddle_fit`` is derived
# entirely from knee-at-BDC (see ``_assess_saddle_height``), so letting it set
# the floor counts one measurement twice; and it is categorical -- "acceptable"
# maps to 75, which would drag an otherwise perfect clip from 99 to 90 on the
# strength of a verdict that is not a fault.
CYCLING_DERIVED_COMPONENTS = frozenset({"saddle_fit"})


def compute_weighted_score(
    component_scores: dict[str, float], weights: dict[str, float],
    *,
    worst_pull: float = 0.0,
    exclude_from_worst: frozenset[str] = frozenset(),
) -> int:
    """Weighted average of the component scores, optionally pulled toward the
    worst one.

    ``worst_pull`` of 0 (the default) is the plain mean. See
    :data:`WORST_COMPONENT_PULL` for why cycling does not use the plain mean and
    how the value was chosen.
    """
    total_weight = 0.0
    weighted_sum = 0.0

    for component, weight in weights.items():
        if component in component_scores:
            weighted_sum += component_scores[component] * weight
            total_weight += weight

    if total_weight <= 0:
        return 50  # Default if no data

    overall = weighted_sum / total_weight

    if worst_pull > 0:
        # Only WEIGHTED components can define the worst case -- an extra score
        # that carries no weight in the average must not set the floor of it.
        candidates = [
            v for k, v in component_scores.items()
            if k in weights and k not in exclude_from_worst
        ]
        if candidates:
            overall -= worst_pull * (overall - min(candidates))

    # The epsilon is floating-point dust, not leniency: with weights that do
    # not sum to exactly 1.0 a position perfect on every component averaged
    # to 99.99999 and truncated to 99.
    return int(np.clip(overall + 1e-9, 0, 100))


def score_coverage(
    component_scores: dict[str, float], weights: dict[str, float],
    unscorable: dict[str, str] | None = None,
) -> dict[str, Any]:
    """What the score was actually computed from.

    ``compute_weighted_score`` renormalises over whatever components are
    present, which is the right arithmetic and a misleading presentation: a
    clip missing four of nine measures produces a number that looks exactly
    like one measured from all nine. The denominator changes and nothing says
    so. This reports it, so the report can.

    ``unscorable`` maps a component name to why it was deliberately excluded
    (as opposed to simply absent) -- the two read very differently to somebody
    deciding whether to trust the grade.
    """
    unscorable = unscorable or {}
    scored = [c for c in weights if c in component_scores]
    missing = [c for c in weights if c not in component_scores]
    covered = sum(w for c, w in weights.items() if c in component_scores)
    total = sum(weights.values()) or 1.0
    return {
        "scored": scored,
        "missing": missing,
        "excluded": unscorable,
        "measures_scored": len(scored),
        "measures_total": len(weights),
        "weight_covered": round(covered / total, 3),
    }


# The most a score can read when part of its rubric was not graded.
#
# ``compute_weighted_score`` averages over what was measured, so a clip whose
# knee at the bottom of the stroke was never read could still say 100: the
# missing quarter of the rubric was counted as if it were perfect. The
# coverage line already said "scored on 5 of 7"; the number above it did not.
# Artur, 2026-11-28: a 100 is every measure graded and in range, and nothing
# less. 95 keeps the A a clean partial has earned and leaves the top of the
# scale to a complete reading. A measure that does not apply to the position
# (the forearm off aero bars, an ungraded band) is not in the rubric at all,
# so it holds nothing back.
PARTIAL_COVERAGE_MAX = 95

# A run stops lower: one point under an A (GRADE_A_MIN - 1).
#
# Twenty-eight run clips and thirty-eight run photos were read on 2026-11-29
# and every scored one came back an A, a clip filmed as the WRONG example
# among them. The run rubric finds gross faults and little else -- what
# separates runners (overstride, contact time) moves with pace and is shown,
# not graded -- so an A already means "nothing wrong in what was measured".
# With part of the rubric not measured it does not mean even that. Artur,
# 2026-11-29: an A on a run is every measure graded, and nothing red.
RUN_PARTIAL_COVERAGE_MAX = 89


def apply_coverage_ceiling(
    overall: int, coverage: dict[str, Any], maximum: int = PARTIAL_COVERAGE_MAX,
) -> int:
    """``overall`` held at ``maximum`` when a measure in the rubric was not
    graded; the coverage says which (``ceiling``)."""
    held = list(coverage.get("missing") or [])
    if held and overall > maximum:
        coverage["ceiling"] = {"max": maximum, "because": held}
        return maximum
    return overall


def assign_grade(score: int) -> str:
    """Convert 0-100 score to letter grade."""
    if score >= 90:
        return "A"
    elif score >= 75:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 40:
        return "D"
    else:
        return "F"


def score_running(
    summary: dict[str, Any], angle_stats: dict[str, dict[str, float]],
    leg_identity_unstable: bool | None = None,
) -> dict[str, Any]:
    """Score running technique using near-side angles only."""
    from app.services.video_analysis.biomechanics.sport_configs import RUNNING_REFERENCE

    components: dict[str, float] = {}
    # Components we refuse to score, and why. A guessed time base is the case
    # this exists for: when the analyzer has to multiply an observed frequency
    # by 4 or 8 to land on a plausible cadence, it says so in a warning -- and
    # the score used to grade that guess as though it were a measurement. It
    # cannot tell 8x slow motion of a runner from normal speed of somebody
    # walking away in the distance, so the honest move is to grade what does
    # not depend on the answer, and say the rest was left out.
    excluded: dict[str, str] = {}
    time_base_guessed = bool(summary.get("slow_motion_factor"))

    # The same refusal, for the other thing the analyzer knows it got wrong.
    #
    # ``stride_consistency`` counts how often the two ankles swapped vertical
    # order against how often running allows (exactly twice per cycle), and
    # sets ``unstable`` when the excess says the labels traded legs. When it
    # fires, the quality warning already tells the athlete in plain words that
    # "any single-leg number here is mixed from both" -- and the score then
    # graded those very numbers at full weight and handed out an A.
    #
    # Measured on IMG_4262 (2026-08-31): 46.8% of frames with the legs
    # confused, instability 0.205 against a 0.15 bar, `unstable` True -- and
    # 94/100, grade A, the HIGHEST of the four run clips, on coverage that
    # reported 9 of 9 measures scored. The clip the pipeline distrusted most
    # scored best, and nothing in the number said why.
    #
    # So the per-leg half of the rubric is excluded rather than graded. Not the
    # whole rubric: trunk lean, vertical oscillation and elbow swing are read
    # off the torso and arms and do not care which leg is which.
    # The caller passes this; the summary fallback is for stored analyses and
    # direct callers, NOT the live path -- see score_analysis on why reading it
    # from the summary alone was silently inert.
    _identity = (
        (summary.get("tracking_stability") or {}).get("leg_identity") or {}
    ).get("stability") or {}
    legs_unstable = bool(
        _identity.get("unstable") if leg_identity_unstable is None
        else leg_identity_unstable
    )
    _instability = _identity.get("instability")
    _legs_reason = (
        "the pose model swapped which leg is which too often for a per-leg "
        f"number to mean anything (instability {_instability}; the stride "
        "itself says the legs traded places more than running allows)"
    )

    def _score_or_exclude(name: str, value: float, identity_bound: bool = True) -> None:
        """Record a component, unless the legs it was measured on kept moving."""
        if identity_bound and legs_unstable:
            excluded[name] = _legs_reason
        else:
            components[name] = value

    # Trunk lean. Presence is tested with `is not None`, NOT `> 0`: the value
    # is signed now (negative = leaning back), and the analyzer already omits
    # the key entirely when it has no valid samples. Under the old `> 0` guard
    # every backward lean -- the one trunk posture that is unambiguously a
    # fault -- would have been silently dropped from the score instead.
    trunk = summary.get("trunk_lean_avg")
    if trunk is not None:
        components["trunk_lean"] = score_in_range(trunk, *RUNNING_REFERENCE["trunk_lean"])

    # Cadence -- the one component that is a rate, and so the one the time base
    # decides. Still reported to the athlete (with its warning); just not graded.
    cadence = summary.get("cadence_spm") or 0
    if cadence > 0:
        if time_base_guessed:
            excluded["cadence"] = (
                f"the clip reads as {summary['slow_motion_factor']}x slow motion, "
                "so its timing is assumed rather than measured"
            )
        else:
            # One-sided: any cadence from the floor up is full marks (a fast
            # runner is not penalised for being fast); below it the penalty
            # runs on the typical band's slope, unchanged.
            from app.services.video_analysis.biomechanics.sport_configs import (
                CADENCE_TYPICAL,
            )
            components["cadence"] = (
                100.0 if cadence >= RUNNING_REFERENCE["cadence_spm"][0]
                else score_in_range(cadence, *CADENCE_TYPICAL)
            )

    # Knee angles (unprefixed key -- near-side only from running_analyzer).
    # Score the two gait-phase extremes, not the full-cycle mean: knee_max is
    # peak extension near footstrike/contact, knee_min is peak flexion in swing.
    # (The old code compared the whole-cycle mean to the midstance band, which
    # a normal runner -- mean ~110-130 deg -- always fails.) This mirrors the
    # bike BDC/TDC scoring and the running action plan (knee_max/knee_min).
    if "knee" in angle_stats:
        # p95/p05 rather than max/min: a graded component must not hang on the
        # single most extreme frame of the clip. Older stored analyses have no
        # percentiles, so fall back to the raw extremes for those.
        _knee = angle_stats["knee"]
        knee_max = _knee.get("p95", _knee.get("max"))   # ~ contact / extension
        knee_min = _knee.get("p05", _knee.get("min"))   # ~ swing flexion
        # Both are read off the NEAR leg's knee series. When the labels traded
        # legs the series is spliced from both, which is what the athlete's own
        # warning already tells them -- so it cannot also be graded.
        if knee_max is not None:
            # One-sided (2026-11-08): the fault is a knee near-locked at
            # contact. A more flexed landing is not a fault and comes with
            # speed; past the ceiling the penalty keeps the typical band's
            # slope (KNEE_CONTACT_TYPICAL), as the swing knee does.
            from app.services.video_analysis.biomechanics.sport_configs import (
                KNEE_CONTACT_TYPICAL,
            )
            _score_or_exclude("knee_contact", (
                100.0 if knee_max <= RUNNING_REFERENCE["knee_at_initial_contact"][1]
                else score_in_range(knee_max, *KNEE_CONTACT_TYPICAL)
            ))
        if knee_min is not None:
            # One-sided: any fold up to the ceiling is full marks; past it the
            # penalty runs on the typical band's slope (KNEE_SWING_TYPICAL),
            # not on the much wider display band's.
            from app.services.video_analysis.biomechanics.sport_configs import (
                KNEE_SWING_TYPICAL,
            )
            swing_hi = RUNNING_REFERENCE["knee_at_swing"][1]
            _score_or_exclude("knee_swing", 100.0 if knee_min <= swing_hi else score_in_range(
                knee_min, *KNEE_SWING_TYPICAL
            ))

    if "elbow" in angle_stats:
        elbow_mean = angle_stats["elbow"].get("mean")
        if elbow_mean is not None:
            # One-sided: any carry up to the ceiling is full marks (elite
            # runners carry 62-69 deg); past it the typical band's slope.
            from app.services.video_analysis.biomechanics.sport_configs import (
                ELBOW_TYPICAL,
            )
            components["elbow_swing"] = (
                100.0 if elbow_mean <= RUNNING_REFERENCE["elbow_angle"][1]
                else score_in_range(elbow_mean, *ELBOW_TYPICAL)
            )

    # Vertical oscillation
    vert_osc = summary.get("vertical_oscillation_m") or 0
    if vert_osc > 0:
        vert_osc_cm = vert_osc * 100
        components["vertical_osc"] = score_in_range(
            vert_osc_cm, *RUNNING_REFERENCE["vertical_oscillation_cm"]
        )

    # Overstride is reported, not scored (see RUNNING_WEIGHTS).

    # Advanced biomechanics components
    bio = summary.get("biomechanics")
    if bio:
        # Phase stability (from phase portraits module). Built from the
        # per-joint angle trajectories of the near leg -- a label that keeps
        # jumping produces a phase portrait of two legs averaged together, and
        # a "stability" score computed from it describes the tracking rather
        # than the runner.
        pp = bio.get("phase_portraits")
        if (pp and pp.get("overall_stability_score") is not None):
            _score_or_exclude(
                "phase_stability", float(pp["overall_stability_score"]),
            )

        # Waveform similarity is reported, not scored (see RUNNING_WEIGHTS).

    overall = compute_weighted_score(components, RUNNING_WEIGHTS)
    coverage = score_coverage(components, RUNNING_WEIGHTS, excluded)
    overall = apply_coverage_ceiling(overall, coverage, RUN_PARTIAL_COVERAGE_MAX)
    # An A is a stride with nothing red in it, as on the bike. The plain mean
    # let one failed part hide: an arm swing scoring 19 of 100 still read 90/A
    # (2026-11-29). A row the table shows red now holds the grade at B.
    reds = running_red_components(summary, angle_stats, components)
    if reds and overall >= GRADE_A_MIN:
        overall = GRADE_A_MIN - 1
        coverage["capped_by"] = reds
    return {
        "overall_score": overall,
        "letter_grade": assign_grade(overall),
        "component_scores": components,
        "coverage": coverage,
    }


def running_red_components(
    summary: dict[str, Any], angle_stats: dict[str, dict[str, float]],
    components: dict[str, float],
) -> list[str]:
    """Graded run components whose reading the report shows RED: past its band
    by more than the warning margin (overlay_style.status_for, the table's
    rule) AND marked down by the score. The second half matters because most
    run bands are one-sided: a knee more bent at contact than the band is
    outside it on paper and full marks by design."""
    from app.services.video_analysis import overlay_style
    from app.services.video_analysis.biomechanics.sport_configs import RUNNING_REFERENCE

    knee = angle_stats.get("knee") or {}
    elbow = angle_stats.get("elbow") or {}
    vert = summary.get("vertical_oscillation_m") or 0
    readings: dict[str, tuple[Any, str]] = {
        "trunk_lean": (summary.get("trunk_lean_avg"), "trunk_lean"),
        "cadence": (summary.get("cadence_spm") or None, "cadence_spm"),
        "knee_contact": (knee.get("p95", knee.get("max")), "knee_at_initial_contact"),
        "knee_swing": (knee.get("p05", knee.get("min")), "knee_at_swing"),
        "elbow_swing": (elbow.get("mean"), "elbow_angle"),
        "vertical_osc": (vert * 100 if vert > 0 else None, "vertical_oscillation_cm"),
    }
    reds = []
    for name, (value, band_key) in readings.items():
        if value is None or components.get(name, 100.0) >= 100.0:
            continue
        lo, hi = RUNNING_REFERENCE[band_key]
        if overlay_style.status_for(float(value), lo, hi) == "bad":
            reds.append(name)
    return reds


def helmet_component_score(value: float) -> float:
    """The helmet reading as a 0-100 component: the photo scorer's rule."""
    from app.services.video_analysis.biomechanics.head_silhouette import helmet_points

    return helmet_points(value)


def score_cycling(
    summary: dict[str, Any],
    angle_stats: dict[str, dict[str, float]],
    cycling_position: str | None = None,
) -> dict[str, Any]:
    """Score cycling technique (bike fit) using near-side angles."""
    from app.services.video_analysis.biomechanics.cycling_positions import (
        get_cycling_reference,
        knee_bdc_band,
        pose_detector_of,
    )

    ref = get_cycling_reference(cycling_position)
    components: dict[str, float] = {}
    near = summary.get("near_side", "left")
    knee_band = knee_bdc_band(cycling_position, summary.get("camera_side"), pose_detector_of(summary))

    # Knee at BDC (near-side primary, fall back to any available). Not graded
    # when it read far apart from stroke to stroke (knee_bdc_steadiness).
    from app.services.video_analysis.biomechanics.cycling_positions import knee_bdc_unsteady

    unsteady = knee_bdc_unsteady(summary)
    excluded: dict[str, str] = {}
    near_bdc = summary.get(f"{near}_knee_at_bdc") or 0
    if unsteady:
        excluded["knee_bdc"] = ("the knee at the bottom of the stroke read too differently "
                                "from one pedal stroke to the next")
    elif near_bdc > 0:
        components["knee_bdc"] = score_in_range(near_bdc, *knee_band)
    else:
        # Fallback: check backward-compat key
        bdc = summary.get("knee_at_bdc") or 0
        if bdc > 0:
            components["knee_bdc"] = score_in_range(bdc, *knee_band)

    # Knee at TDC (near-side primary)
    near_tdc = summary.get(f"{near}_knee_at_tdc") or 0
    if near_tdc > 0:
        components["knee_tdc"] = score_in_range(near_tdc, *ref["knee_at_tdc"])
    else:
        tdc = summary.get("knee_at_tdc") or 0
        if tdc > 0:
            components["knee_tdc"] = score_in_range(tdc, *ref["knee_at_tdc"])

    # Trunk angle
    trunk = summary.get("trunk_angle_avg") or 0
    if trunk > 0:
        # On aero bars a trunk flatter than the band costs nothing -- the photo
        # and the fit plan already said so; the clip was the one surface that
        # still took points for it. The concern is shown instead
        # (cycling_positions.AERO_TRUNK_LOW_CONCERN).
        from app.services.video_analysis.biomechanics.cycling_positions import (
            ROAD_TRUNK_LOW_FORGIVENESS,
            trunk_below_aero_floor,
            trunk_below_road_floor,
        )
        tr_lo, tr_hi = ref["trunk_angle"]
        if trunk_below_aero_floor(cycling_position, trunk):
            components["trunk_angle"] = 100.0
        elif trunk_below_road_floor(cycling_position, trunk):
            # A road trunk lower than the band: a racing position, a third of
            # the penalty (cycling_positions.ROAD_TRUNK_LOW_FORGIVENESS).
            graded = tr_lo - (tr_lo - trunk) / ROAD_TRUNK_LOW_FORGIVENESS
            components["trunk_angle"] = score_in_range(graded, tr_lo, tr_hi)
        else:
            components["trunk_angle"] = score_in_range(trunk, tr_lo, tr_hi)

    # No saddle component: the verdict is knee_bdc against the same band
    # (CYCLING_WEIGHTS, 2026-11-10).

    # Elbow angle (near-side from elbow_angle_avg which is now near-side)
    # A band of None: measured, shown, not graded on this position (no study
    # measured it there -- cycling_positions.UNGRADED_METRICS). Like the
    # forearm off aero bars it leaves the rubric rather than counting missing.
    weights = dict(CYCLING_WEIGHTS)
    for comp in ("elbow_angle", "shoulder_angle"):
        if ref.get(comp) is None:
            weights.pop(comp, None)

    elbow = summary.get("elbow_angle_avg") or 0
    if elbow > 0 and ref.get("elbow_angle"):
        components["elbow_angle"] = score_in_range(elbow, *ref["elbow_angle"])

    # Shoulder angle (near-side). On aero bars a shoulder closed past the band
    # is the athlete's choice (Empfield 2007) -- it costs a third as much per
    # degree, the same forgiveness the photo path applies. Opened past it is a
    # fault at the full rate. See cycling_positions.SHOULDER_CLOSED_OK_POSITIONS.
    shoulder = summary.get("shoulder_angle_avg") or 0
    if shoulder > 0 and ref.get("shoulder_angle"):
        from app.services.video_analysis.biomechanics.cycling_positions import (
            SHOULDER_CLOSED_FORGIVENESS,
            SHOULDER_CLOSED_OK_POSITIONS,
        )
        sh_lo, sh_hi = ref["shoulder_angle"]
        graded = shoulder
        if cycling_position in SHOULDER_CLOSED_OK_POSITIONS and shoulder < sh_lo:
            graded = sh_lo - (sh_lo - shoulder) / SHOULDER_CLOSED_FORGIVENESS
        components["shoulder_angle"] = score_in_range(graded, sh_lo, sh_hi)

    # Forearm tilt -- an AERO-BAR metric: the extension/armrest tilt the UCI
    # regulates and the wind-tunnel work describes, measured wrist against
    # elbow. On the hoods or the drops the forearm slopes DOWN to the bar as a
    # matter of geometry, and the band that was scored here ((5, 20) for
    # hoods, the aero source pasted over) made it a lottery: two hoods clips
    # of one rider read -42 deg and were silently dropped by the summary
    # bound, a third read -25, passed, and lost five points to a target no
    # road fit has ever stated. Off aero bars it is not a measure of the fit
    # at all, so it leaves the rubric rather than being listed as ungraded:
    # a road position is scored on eight measures, and says eight.
    from app.services.video_analysis.biomechanics.cycling_positions import AERO_POSITIONS

    forearm = summary.get("forearm_tilt_avg")
    if cycling_position in AERO_POSITIONS:
        if forearm is not None and not (forearm == 0 and summary.get("frames_analyzed", 0) == 0):
            components["forearm_tilt"] = score_in_range(forearm, *ref["forearm_tilt"])
    else:
        weights.pop("forearm_tilt", None)

    # Helmet above the top of the back (video_helmet.py): free up to where
    # twenty-eight of the thirty-one Kona pros sat, amber with a small penalty
    # above, never red -- the photo rule, from the same constants. Off aero
    # bars, or when the reading flagged itself (a helmet tail lying flush on
    # the back can put the top-of-back point on the helmet), it is shown and
    # not graded, so it leaves the rubric rather than counting as missing.
    from app.services.video_analysis.biomechanics.head_silhouette import graded_helmet

    helmet = graded_helmet(summary.get("helmet_above_back"), summary.get("helmet_check"))
    if cycling_position in AERO_POSITIONS and helmet is not None:
        components["helmet_above_back"] = helmet_component_score(helmet)
    else:
        weights.pop("helmet_above_back", None)

    # Pelvic ratio: shown in the report, not graded (CYCLING_WEIGHTS, 2026-11-10).

    # The hip, closed side only (GRADE_CLOSED_HIP): in the rubric only when closed.
    hip_score = closed_hip_component(summary, cycling_position)
    if hip_score is not None:
        components["hip_tdc"] = hip_score
        weights["hip_tdc"] = HIP_TDC_WEIGHT

    overall = compute_weighted_score(
        components, weights,
        worst_pull=WORST_COMPONENT_PULL,
        exclude_from_worst=CYCLING_DERIVED_COMPONENTS,
    )
    if hip_score is not None:
        # A closed hip may only take points away. Averaged into a clip that is
        # already worse than it (FB-02 75, the saddle ladder's +2 cm 61), its
        # 85 lifted the mean by a point: a fault reading as a reward.
        overall = min(overall, compute_weighted_score(
            {k: v for k, v in components.items() if k != "hip_tdc"},
            {k: v for k, v in weights.items() if k != "hip_tdc"},
            worst_pull=WORST_COMPONENT_PULL,
            exclude_from_worst=CYCLING_DERIVED_COMPONENTS,
        ))
    coverage = score_coverage(components, weights, excluded)
    overall = apply_coverage_ceiling(overall, coverage)
    # An A is a position with nothing red in it. Gona's clip (2026-11-11) read
    # 90/A in green beside a knee at the top 7 deg past its band: the mean and
    # the pull toward the worst part both left it at 90. A row the table shows
    # red now holds the grade at B, whatever the average says.
    reds = cycling_red_components(summary, cycling_position, components)
    if reds and overall >= GRADE_A_MIN:
        overall = GRADE_A_MIN - 1
        coverage["capped_by"] = reds
    # A 100 is every row in its range. A Borderline row (just outside, inside
    # the warning margin) used to cost nothing up to 2 deg and about a point at
    # 3: Artur's 160 mm cranks read 100 three times with the knee at the bottom
    # 0.9-1.9 deg under its band, the table saying "Borderline" beside the 100
    # (2026-12-10, "давай за это наказывать"). It still costs the A nothing --
    # that is red's job -- but it costs the top of it.
    near = [] if reds else cycling_borderline_components(summary, cycling_position, components)
    if near:
        top = BORDERLINE_ONE_MAX if len(near) == 1 else BORDERLINE_MORE_MAX
        if overall > top:
            overall = top
            coverage["borderline"] = {"max": top, "because": near}
    # A 100 is the golden position, not merely nothing wrong (Artur,
    # 2026-12-14; golden_position.py). Off while GOLDEN_TOP is.
    from app.services.video_analysis.biomechanics import golden_position

    overall, golden = golden_position.apply(overall, cycling_position, {
        "trunk_angle_avg": summary.get("trunk_angle_avg"),
        "helmet_above_back": helmet if cycling_position in AERO_POSITIONS else None,
        "shoulder_angle_avg": summary.get("shoulder_angle_avg"),
        "elbow_angle_avg": summary.get("elbow_angle_avg"),
        "forearm_tilt_avg": summary.get("forearm_tilt_avg"),
    })
    if golden is not None:
        coverage["golden"] = golden
    return {
        "overall_score": overall,
        "letter_grade": assign_grade(overall),
        "component_scores": components,
        "coverage": coverage,
    }


GRADE_A_MIN = 90

# The most a bike clip reads with one Borderline row, and with two or more.
# Inside the A on purpose: a Borderline row sits within the instrument's own
# clip-to-clip spread (Artur's crank test: two clips of one setup 0.8 deg apart
# at the median, up to 7), so it moves the top of the scale, not the grade.
BORDERLINE_ONE_MAX = 95
BORDERLINE_MORE_MAX = 92


def cycling_borderline_components(
    summary: dict[str, Any], cycling_position: str | None, components: dict[str, float],
) -> list[str]:
    """Graded rows the table calls Borderline: outside the band, not red.

    The table's rule (overlay_style.status_for, the SPA's grZone), plus the
    rows that are amber however far out they read: an aero or road shoulder
    closed past its band and the helmet above where the pros sat. Not an aero
    trunk flatter than its band: Artur's call (2026-10-11) is that it costs no
    points anywhere. The hip counts on its closed side only, as in the table's
    grading, whether or not it is far enough down to be a component."""
    from app.services.video_analysis import overlay_style
    from app.services.video_analysis.biomechanics.cycling_positions import (
        SHOULDER_CLOSED_OK_POSITIONS,
        get_cycling_reference,
        knee_bdc_band,
        pose_detector_of,
        trunk_below_aero_floor,
    )
    from app.services.video_analysis.biomechanics.head_silhouette import KONA_PRO_FREE_UP_TO

    ref = get_cycling_reference(cycling_position)
    near_side = summary.get("near_side", "left")

    def read(*keys: str) -> float | None:
        for k in keys:
            v = summary.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        return None

    rows = {
        "knee_bdc": (read(f"{near_side}_knee_at_bdc", "knee_at_bdc"),
                     knee_bdc_band(cycling_position, summary.get("camera_side"), pose_detector_of(summary))),
        "knee_tdc": (read(f"{near_side}_knee_at_tdc", "knee_at_tdc"), ref["knee_at_tdc"]),
        "trunk_angle": (read("trunk_angle_avg"), ref["trunk_angle"]),
        "elbow_angle": (read("elbow_angle_avg"), ref.get("elbow_angle")),
        "shoulder_angle": (read("shoulder_angle_avg"), ref.get("shoulder_angle")),
        "forearm_tilt": (summary.get("forearm_tilt_avg"), ref.get("forearm_tilt")),
    }
    out = []
    for comp, (value, band) in rows.items():
        if comp not in components or value is None or not band:
            continue
        lo, hi = band
        value = float(value)
        if lo <= value <= hi:
            continue
        if comp == "trunk_angle" and trunk_below_aero_floor(cycling_position, value):
            continue
        if comp == "shoulder_angle" and value < lo and cycling_position in SHOULDER_CLOSED_OK_POSITIONS:
            out.append(comp)  # never red (cycling_red_components): amber however far
            continue
        if overlay_style.status_for(value, lo, hi) == "warn":
            out.append(comp)
    hip, hip_band = read("hip_at_tdc"), ref.get("hip_at_tdc")
    if hip is not None and hip_band and hip < hip_band[0] \
            and overlay_style.status_for(hip, *hip_band) == "warn":
        out.append("hip_tdc")
    helmet = summary.get("helmet_above_back")
    if "helmet_above_back" in components and isinstance(helmet, (int, float)) \
            and helmet > KONA_PRO_FREE_UP_TO:
        out.append("helmet_above_back")
    return out


def cycling_red_components(
    summary: dict[str, Any], cycling_position: str | None, components: dict[str, float],
) -> list[str]:
    """Graded components whose reading the report shows RED: past its band by
    more than the warning margin (overlay_style.status_for, the table's rule),
    after the leniencies the score already grants -- an aero torso flatter than
    the band and an aero shoulder closed past it are amber, the helmet never
    goes red."""
    from app.services.video_analysis import overlay_style
    from app.services.video_analysis.biomechanics.cycling_positions import (
        SHOULDER_CLOSED_OK_POSITIONS,
        get_cycling_reference,
        knee_bdc_band,
        pose_detector_of,
        trunk_low_is_amber,
    )

    ref = get_cycling_reference(cycling_position)
    near = summary.get("near_side", "left")

    def read(*keys: str) -> float | None:
        for k in keys:
            v = summary.get(k)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        return None

    bands = {
        "knee_bdc": (read(f"{near}_knee_at_bdc", "knee_at_bdc"),
                     knee_bdc_band(cycling_position, summary.get("camera_side"), pose_detector_of(summary))),
        "knee_tdc": (read(f"{near}_knee_at_tdc", "knee_at_tdc"), ref["knee_at_tdc"]),
        "trunk_angle": (read("trunk_angle_avg"), ref["trunk_angle"]),
        "elbow_angle": (read("elbow_angle_avg"), ref["elbow_angle"]),
        "shoulder_angle": (read("shoulder_angle_avg"), ref["shoulder_angle"]),
        "forearm_tilt": (summary.get("forearm_tilt_avg"), ref.get("forearm_tilt")),
        # Only ever in the components when closed (closed_hip_component), so
        # "bad" here is the low side.
        "hip_tdc": (read("hip_at_tdc"), ref.get("hip_at_tdc")),
    }
    reds = []
    for comp, (value, band) in bands.items():
        if comp not in components or value is None or not band:
            continue
        lo, hi = band
        if value < lo and (
            (comp == "trunk_angle" and trunk_low_is_amber(cycling_position, value))
            or (comp == "shoulder_angle" and cycling_position in SHOULDER_CLOSED_OK_POSITIONS)
        ):
            continue
        if overlay_style.status_for(float(value), lo, hi) == "bad":
            reds.append(comp)
    return reds


def score_swimming(
    summary: dict[str, Any],
    angle_stats: dict[str, dict[str, float]],
    landmark_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score swimming technique."""
    from app.services.video_analysis.biomechanics.sport_configs import SWIMMING_REFERENCE

    components: dict[str, float] = {}

    # Swim summary fields may be None when a landmark was fully gated by
    # P0 visibility. Treat None as "no measurement" -- skip that component
    # rather than crashing on NoneType > int comparisons.
    def _num(key: str) -> float | None:
        v = summary.get(key)
        if v is None:
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        if math.isnan(f) or math.isinf(f):
            return None
        return f

    catch = _num("elbow_at_catch_avg")
    if catch is not None and catch > 0:
        components["elbow_catch"] = score_in_range(catch, *SWIMMING_REFERENCE["elbow_at_catch"])

    rotation = _num("body_rotation_avg")
    if rotation is not None and rotation > 0:
        components["body_rotation"] = score_in_range(rotation, *SWIMMING_REFERENCE["body_rotation"])

    streamline = _num("streamline_avg")
    if streamline is not None and streamline > 0:
        components["streamline"] = score_in_range(streamline, *SWIMMING_REFERENCE["streamline"])

    stroke_rate = _num("stroke_rate_spm")
    if stroke_rate is not None and stroke_rate > 0:
        components["stroke_rate"] = score_in_range(stroke_rate, *SWIMMING_REFERENCE["stroke_rate_spm"])

    # Symmetry (left vs right elbow). angle_statistics now carries None
    # instead of 0.0 when a landmark was fully gated, so guard both sides.
    # Also exclude pairs where either side had >40% NaN in the raw signal
    # -- interpolation fills those gaps so the mean looks plausible, but
    # asymmetry comparisons against a mostly-synthetic series produce
    # huge false positives.
    if "left_elbow" in angle_stats and "right_elbow" in angle_stats:
        le = angle_stats["left_elbow"]
        re = angle_stats["right_elbow"]
        l_mean = le.get("mean")
        r_mean = re.get("mean")
        l_nan_pct = float(le.get("nan_pct") or 0.0)
        r_nan_pct = float(re.get("nan_pct") or 0.0)
        if (
            l_mean is not None and r_mean is not None
            and l_nan_pct <= ASYMMETRY_NAN_PCT_LIMIT
            and r_nan_pct <= ASYMMETRY_NAN_PCT_LIMIT
        ):
            avg = (l_mean + r_mean) / 2
            if avg > 0:
                asym_pct = abs(l_mean - r_mean) / avg * 100
                components["symmetry"] = max(0.0, 100.0 - asym_pct * 5)

    # Entry angle
    entry = summary.get("entry_angle_avg")
    if entry is not None:
        components["entry_angle"] = score_in_range(entry, *SWIMMING_REFERENCE["entry_angle"])

    # Head position (0 is perfect -- in optimal range 0-15)
    head = summary.get("head_position_avg")
    if head is not None:
        components["head_position"] = score_in_range(head, *SWIMMING_REFERENCE["head_position"])

    # Kick amplitude
    kick = summary.get("kick_amplitude_avg")
    if kick is not None and kick > 0:
        components["kick_amplitude"] = score_in_range(kick, *SWIMMING_REFERENCE["kick_amplitude"])

    overall = compute_weighted_score(components, SWIMMING_WEIGHTS)
    result: dict[str, Any] = {
        "overall_score": overall,
        "letter_grade": assign_grade(overall),
        "component_scores": components,
    }

    # Add confidence metadata when landmark quality is available
    if landmark_quality:
        result["analysis_confidence"] = landmark_quality.get("confidence", "unknown")
        if landmark_quality.get("confidence") == "low":
            result["confidence_note"] = (
                "Low landmark detection quality. "
                "Score may not reflect actual technique."
            )

    return result


def score_analysis(
    sport_type: str,
    summary: dict[str, Any],
    angle_stats: dict[str, dict[str, float]],
    cycling_position: str | None = None,
    landmark_quality: dict[str, Any] | None = None,
    leg_identity_unstable: bool | None = None,
) -> dict[str, Any]:
    """Score technique for any sport type.

    ``leg_identity_unstable`` (run) is passed EXPLICITLY rather than read back
    out of ``summary``. The first version of this looked it up under
    ``summary["tracking_stability"]`` -- which the runner does set, 53 lines
    AFTER it calls this function. The lookup found nothing, the exclusion
    never fired, and the fix was inert while looking correct. A parameter
    cannot be defeated by moving an assignment.
    """
    if sport_type == "bike":
        return score_cycling(summary, angle_stats, cycling_position=cycling_position)

    if sport_type == "swim":
        return score_swimming(summary, angle_stats, landmark_quality=landmark_quality)

    if sport_type == "run":
        return score_running(
            summary, angle_stats, leg_identity_unstable=leg_identity_unstable,
        )

    return {"overall_score": 50, "letter_grade": "C", "component_scores": {}}


# ---------------------------------------------------------------------------
# Evidence-based severity classification (uses META warning thresholds)
# ---------------------------------------------------------------------------

def classify_metric_severity(
    position: str | None, metric_key: str, value: float,
) -> str:
    """Classify a cycling metric as OPTIMAL, ACCEPTABLE, WARNING, CRITICAL, or MEDICAL_RISK.

    Uses CYCLING_POSITIONS_META warning thresholds for richer classification
    than the simple in-range/out-of-range check.
    """
    from app.services.video_analysis.biomechanics.cycling_positions import (
        CYCLING_POSITIONS_META,
        get_cycling_reference,
    )

    ref = get_cycling_reference(position)
    opt = ref.get(metric_key)
    if not opt:
        return "UNKNOWN"

    opt_min, opt_max = opt
    if opt_min <= value <= opt_max:
        return "OPTIMAL"

    # Check META for warning thresholds. The closed-hip evidence (floor,
    # medical warning) is filed under hip_angle_max; hip_at_tdc is the
    # measurement it was written about.
    pos = position or "road_hoods"
    meta_key = "hip_angle_max" if metric_key == "hip_at_tdc" else metric_key
    meta = CYCLING_POSITIONS_META.get(pos, {}).get(meta_key, {})
    warning_low = meta.get("warning_low")
    warning_high = meta.get("warning_high")
    has_medical = "medical_warning" in meta

    # ASYMMETRIC scoring for hip angle: above optimal = comfort (OK), below = risk
    if metric_key in ("hip_angle_max", "hip_at_tdc"):
        if value > opt_max:
            # Above optimal = more open hip = comfort trade-off, always OK
            return "ACCEPTABLE"
        # Below optimal = closing hip = bad
        if value < 45 and has_medical:
            return "MEDICAL_RISK"
        if warning_low is not None and value >= warning_low:
            return "ACCEPTABLE"
        distance = opt_min - value
        if distance > 15:
            return "CRITICAL"
        return "WARNING"

    # Trunk on aero bars, flatter than the band: no points, never past
    # ACCEPTABLE -- the concern is said, the rider is not marked down.
    if metric_key == "trunk_angle" and value < opt_min:
        from app.services.video_analysis.biomechanics.cycling_positions import (
            AERO_POSITIONS,
            ROAD_POSITIONS,
        )
        # Road too, lower than the band: a racing position, amber at most
        # (cycling_positions.ROAD_TRUNK_LOW_CONCERN).
        if pos in AERO_POSITIONS or pos in ROAD_POSITIONS:
            return "ACCEPTABLE"

    # Shoulder on aero bars, closed past the band: the athlete's choice, never
    # past ACCEPTABLE (Empfield 2007; SHOULDER_CLOSED_OK_POSITIONS).
    if metric_key == "shoulder_angle" and value < opt_min:
        from app.services.video_analysis.biomechanics.cycling_positions import (
            SHOULDER_CLOSED_OK_POSITIONS,
        )
        if pos in SHOULDER_CLOSED_OK_POSITIONS:
            return "ACCEPTABLE"

    # Symmetric scoring for all other metrics
    # Check medical risk first (hip angle closure)
    if has_medical and value < 45:
        return "MEDICAL_RISK"

    # Within warning thresholds -> ACCEPTABLE
    effective_low = warning_low if warning_low is not None else (opt_min - 5)
    effective_high = warning_high if warning_high is not None else (opt_max + 5)

    if effective_low <= value <= effective_high:
        return "ACCEPTABLE"

    # Beyond warning thresholds
    if value < opt_min:
        distance = opt_min - value
    else:
        distance = value - opt_max

    if distance > 15:
        return "CRITICAL"
    return "WARNING"


def build_severity_map(
    position: str | None, summary: dict[str, Any],
) -> dict[str, str]:
    """Build severity classification for all cycling metrics in a summary.

    Returns dict like {"trunk_angle": "WARNING", "knee_at_bdc": "OPTIMAL", ...}
    """
    metric_keys_map = {
        "trunk_angle_avg": "trunk_angle",
        "elbow_angle_avg": "elbow_angle",
        "shoulder_angle_avg": "shoulder_angle",
        "forearm_tilt_avg": "forearm_tilt",
        "pelvic_ratio": "pelvic_ratio",
    }

    severity_map: dict[str, str] = {}

    # Near-side knee angles
    near = summary.get("near_side", "left")
    bdc = summary.get(f"{near}_knee_at_bdc") or summary.get("knee_at_bdc")
    if bdc and bdc > 0:
        severity_map["knee_at_bdc"] = classify_metric_severity(position, "knee_at_bdc", bdc)
        if severity_map["knee_at_bdc"] != "OPTIMAL":
            from app.services.video_analysis.biomechanics.cycling_positions import (
                knee_bdc_band,
                pose_detector_of,
            )
            lo, hi = knee_bdc_band(position, summary.get("camera_side"), pose_detector_of(summary))
            if lo <= bdc <= hi:
                severity_map["knee_at_bdc"] = "ACCEPTABLE"

    tdc = summary.get(f"{near}_knee_at_tdc") or summary.get("knee_at_tdc")
    if tdc and tdc > 0:
        severity_map["knee_at_tdc"] = classify_metric_severity(position, "knee_at_tdc", tdc)

    # Hip angle: the closed value at the top of the stroke, which is what the
    # band describes. No fallback to the stroke mean -- graded against a
    # closed-hip band it can only ever read "open", which is not a verdict.
    hip = summary.get("hip_at_tdc")
    if hip and hip > 0:
        severity_map["hip_at_tdc"] = classify_metric_severity(position, "hip_at_tdc", hip)

    # Other metrics. One without a band on this position (UNGRADED_METRICS) has
    # no severity: it is a reading, not a verdict.
    from app.services.video_analysis.biomechanics.cycling_positions import is_graded

    for summary_key, ref_key in metric_keys_map.items():
        if not is_graded(position, ref_key):
            continue
        val = summary.get(summary_key)
        if val is not None and (not isinstance(val, (int, float)) or val != 0):
            severity_map[ref_key] = classify_metric_severity(position, ref_key, float(val))

    # Helmet above the back: graded where score_cycling grades it -- amber
    # above where twenty-eight of the thirty-one Kona pros sat, a warning above
    # the highest of them.
    from app.services.video_analysis.biomechanics.head_silhouette import graded_helmet

    helmet = graded_helmet(summary.get("helmet_above_back"), summary.get("helmet_check"))
    if helmet is not None:
        from app.services.video_analysis.biomechanics.cycling_positions import AERO_POSITIONS
        from app.services.video_analysis.biomechanics.head_silhouette import (
            KONA_PRO_FREE_UP_TO,
            KONA_PRO_HIGHEST,
        )

        if position in AERO_POSITIONS:
            severity_map["helmet_above_back"] = (
                "OPTIMAL" if helmet <= KONA_PRO_FREE_UP_TO
                else "ACCEPTABLE" if helmet <= KONA_PRO_HIGHEST else "WARNING")

    return severity_map
