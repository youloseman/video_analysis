"""A bike clip whose knee at the bottom of the stroke could not be read.

The knee at the bottom is a quarter of the bike score and the whole of the
saddle verdict. ``compute_weighted_score`` averages over what is left, so a clip
where that knee was the worst reading scored HIGHER without it: one ride with
the saddle 4 cm up read 46/D, and 89/B when the knee dropped out (2026-12-17).
On production 15 of 231 clips carried such a score in five weeks, 5 of them an A
beside a note that the saddle height cannot be judged.

So the clip gets no score (Artur, 2026-12-17). Unlike the quality gate, this is
about the legs only: the torso and arms do not swap from stroke to stroke, so
their angles, ranges and fit cards stay -- on every tier, because without a
score a free reader would otherwise be left with nothing. Everything read off
the legs is shown without a grade and moves nothing on the bike.
"""

from __future__ import annotations

from typing import Any

REASON = "knee_unread"

# What the torso and arms measure, as summary fields and as fit-plan metrics.
UPPER_FIELDS = ("trunk_angle_avg", "shoulder_angle_avg", "elbow_angle_avg",
                "forearm_tilt_avg", "helmet_above_back")
_UPPER_METRICS = frozenset({"trunk_angle", "shoulder_angle", "elbow_angle",
                            "forearm_tilt", "helmet_above_back"})
# Read off the legs: shown, not graded, when the legs were not read.
LEG_FIELDS = frozenset({"knee_at_bdc", "knee_at_tdc", "hip_at_tdc", "hip_angle_avg", "pelvic_ratio"})
NOT_GRADED = "not graded: the legs were not read steadily on this clip"

UPPER_PLAN_NOTE = (
    "Torso and arms only: the legs were not read steadily on this clip. Saddle height comes "
    "first and moves the torso too, so film again before you move the bars."
)
UPPER_PLAN_CLEAN = (
    "Nothing to change in the torso and arms on this clip. The saddle still needs a clip "
    "where the legs read steadily."
)
_REFILM = ("To get a score and the saddle height, film again: the near leg in full view, steady "
           "light, the phone still, you filling most of the picture")


def withheld_for(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """The ``score_withheld`` block when the knee at the bottom is not graded."""
    from app.services.video_analysis.biomechanics.cycling_positions import knee_bdc_unsteady

    s = summary or {}
    if knee_bdc_unsteady(s):
        steady = ((s.get("diagnostics") or {}).get("bdc_tdc") or {}).get("steadiness") or {}
        lo, hi = (steady.get("range_deg") or [None, None])[:2]
        spread = f" ({lo:.0f}-{hi:.0f}°)" if lo is not None and hi is not None else ""
        detail = ("The knee at the bottom of the stroke read differently from one pedal stroke to "
                  f"the next{spread}, so this clip cannot tell your saddle height.")
    elif not isinstance(s.get("knee_at_bdc"), (int, float)):
        detail = ("The knee at the bottom of the stroke could not be read on this clip, so it "
                  "cannot tell your saddle height.")
    else:
        return None
    return {"reason": REASON, "detail": detail, "refilm": _REFILM}


def legs_unread(result: dict[str, Any] | None) -> bool:
    """Whether a stored or fresh result was left unscored for its legs alone."""
    w = (result or {}).get("score_withheld")
    return isinstance(w, dict) and w.get("reason") == REASON


def plan_for(
    score_withheld: dict[str, Any] | None, plan: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """The fit plan a clip may show. Scored: all of it. Not scored: none of it
    (IMG_7140, 2026-12-10) -- except a clip that only lost its legs, which keeps
    the cards for the torso and arms."""
    if not score_withheld:
        return plan
    if not legs_unread({"score_withheld": score_withheld}) or not isinstance(plan, dict):
        return None
    cards = [d for d in plan.get("diagnostics") or [] if d.get("metric_name") in _UPPER_METRICS]
    return {
        **plan,
        "technique_score": None,
        "letter_grade": None,
        "diagnostics": cards,
        "good_metrics": [g for g in plan.get("good_metrics") or [] if g.get("metric") in _UPPER_METRICS],
        "medical_warnings": [w for w in plan.get("medical_warnings") or [] if w.get("type") == "extreme_trunk"],
        "fitting_sequence_note": UPPER_PLAN_NOTE if cards else UPPER_PLAN_CLEAN,
    }


def graded_bands(score_withheld: dict[str, Any] | None, bands: dict[str, Any]) -> dict[str, Any]:
    """The served bands without the legs', on a clip whose legs were not read."""
    if not legs_unread({"score_withheld": score_withheld}):
        return bands
    return {k: v for k, v in (bands or {}).items() if k not in LEG_FIELDS}


def hold_torso_for(
    score_withheld: dict[str, Any] | None, summary: dict[str, Any], position: str | None,
) -> None:
    """No flatter torso to chase before the saddle is known. Mutates ``summary``."""
    if summary.get("aero_estimate") and legs_unread({"score_withheld": score_withheld}):
        from app.services.video_analysis.biomechanics.aero_estimator import hold_torso

        summary["aero_estimate"] = hold_torso(summary["aero_estimate"], "saddle_first", position)


def upper_issues(issues: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The findings that are about the torso. "Saddle may be too low" used to sit
    beside the note that this clip cannot judge the saddle."""
    return [i for i in issues or [] if str(i.get("type") or "").startswith("trunk")]


def upper_body_public(result: dict[str, Any]) -> dict[str, Any]:
    """What a free reader gets of such a clip: the torso and arm readings, their
    ranges and the plan for them. Named fields only."""
    s = result.get("sport_specific_metrics") or {}
    bands = result.get("reference_bands") or {}
    pro = result.get("pro_field")
    out: dict[str, Any] = {
        "sport_specific_metrics": {k: s[k] for k in (*UPPER_FIELDS, "helmet_check") if s.get(k) is not None},
        "reference_bands": {k: bands[k] for k in UPPER_FIELDS if k in bands},
        "fit_plan": plan_for(result.get("score_withheld"), result.get("fit_plan")),
        "detected_issues": upper_issues(result.get("detected_issues")),
    }
    if isinstance(pro, dict):
        out["pro_field"] = {**pro, "metrics": {k: v for k, v in (pro.get("metrics") or {}).items()
                                               if k in UPPER_FIELDS}}
    return out
