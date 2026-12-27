"""The trunk and the forearm read against the wheel axles, once they are marked.

Both are lines measured against the horizontal, and until the athlete marks
the wheel axles that horizontal is the edge of the picture. A phone held 2 deg
off level, or a bike pitched on a trainer, moves them 1:1. The joint angles
(knee, hip, elbow, shoulder) do not move at all. Corbin (2026-12-08) levelled
his own photo on the axles and read 25.5 deg where the report said 28: the
axle line was ~2 deg off the frame, and 27.8 - 2.1 is his number.

The axles are the right reference, not the true vertical: every band was read
off riders on the road, where the axle line is level, so on a trainer without
a riser block the axles still say how the position sits on the road.

The hip-over-crank reading already levels on them (hip_over_bb.py). Marking
them now levels the trunk and the forearm too, and what is read off those two
follows: the score, the fit plan, the aero card, the next steps, the "what's
left" block; the coach writes again. The overlay video and the kinogram keep
the camera's numbers, burnt in: the result says which is which (``level``).

Only the levelling moves the score. A clip can be marked up to 30 days after
it was scored, under rules that have moved since (the example clip reads 87
today against its stored 89, from a knee band changed in between), so the
score is the stored one plus what levelling changes under today's rules, and
unmarking puts back exactly what was there (``level_base``).

Only on the athlete's own mark, never on opening an old report: a stored
result is not changed without its owner's say (support rules).
"""
from __future__ import annotations

import copy
from typing import Any

LEVELLED_SUMMARY = ("trunk_angle_avg", "forearm_tilt_avg")
LEVELLED_STATS = ("trunk_angle", "forearm_tilt", "left_forearm_tilt", "right_forearm_tilt")
# The per-frame curves carry the side in the forearm's name (timeline.py), and
# until 2026-12-24 it was missed here: the player and the board showed a
# levelled trunk beside the camera's forearm.
LEVELLED_SERIES = ("trunk_angle", "forearm_tilt", "left_forearm_tilt", "right_forearm_tilt")
_SERIES_BEFORE = ("trunk_angle", "forearm_tilt")
LEVELLED_COMPONENTS = ("trunk_angle", "forearm_tilt")
_SHIFTED = ("min", "max", "p05", "p95", "mean", "median")
# What the levelling rebuilds, kept as it was the first time so unmarking
# restores it exactly. The summary's own keys are kept apart (``frame``).
_REBUILT = ("technique_score", "letter_grade", "score_breakdown", "score_coverage",
            "fit_plan", "detected_issues", "next_steps", "whats_left")
# Below this the picture was level: nothing moves, nothing is said.
MIN_TILT_DEG = 0.3


def front_up_deg(block: dict[str, Any] | None) -> float | None:
    """How far the bike's front sits above the picture's horizontal, in
    degrees, from a hip-over-crank reading levelled on the axles. Positive:
    the front axle is higher in the picture, so a line read against the frame
    edge reads that much steeper than against the bike. None without axles."""
    if not isinstance(block, dict) or block.get("ref") != "axles":
        return None
    tilt = block.get("tilt_deg")
    if not isinstance(tilt, (int, float)):
        return None
    # hip_over_bb's tilt is the ground line's turn in the picture (y up),
    # counter-clockwise from the direction the rider faces.
    return float(tilt) if block.get("facing") == "right" else -float(tilt)


def _shift(value: Any, delta: float, nd: int) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value) - delta, nd)
    return value


def level_for_drawing(analyzer: Any, angle_stats: dict[str, Any], summary: dict[str, Any],
                      front_up: float) -> None:
    """The trunk and forearm an overlay is about to print, against the axles.

    IN PLACE, on an analysis run only for its pictures (runner
    ``picture_level``): the report's own numbers were levelled by
    ``level_video_result`` and nothing measured here is kept."""
    for key in LEVELLED_SERIES:
        hist = analyzer.angle_history.get(key)
        if hist is not None:
            analyzer.angle_history[key] = [_shift(v, front_up, 4) for v in hist]
    for fr in getattr(analyzer, "frame_results", None) or []:
        for key in LEVELLED_SERIES:
            if key in fr.angles:
                fr.angles[key] = _shift(fr.angles[key], front_up, 4)
    for key in LEVELLED_STATS:
        st = angle_stats.get(key)
        if isinstance(st, dict):
            for s in _SHIFTED:
                st[s] = _shift(st.get(s), front_up, 1)
    for key in LEVELLED_SUMMARY:
        if key in summary:
            summary[key] = _shift(summary[key], front_up, 2)


def level_video_result(
    result: dict[str, Any], block: dict[str, Any] | None,
    crank_length_mm: float | None = None,
) -> dict[str, Any]:
    """The clip's result with the trunk and forearm read against the axles of
    ``block`` (or back on the frame edge when it has none), and the parts of
    the report built from them built again. A new dict; ``result`` is left
    alone. The same object back when nothing would move."""
    if (result.get("sport_type") or "bike") != "bike":
        return result
    if not isinstance(result.get("sport_specific_metrics"), dict):
        return result
    fu = front_up_deg(block)
    fu = fu if fu is not None and abs(fu) >= MIN_TILT_DEG else 0.0
    prev = result.get("level") or {}
    old = float(prev.get("front_up_deg") or 0.0)
    if abs(fu - old) < 0.05:
        return result

    out = copy.deepcopy({k: v for k, v in result.items()
                         if not (isinstance(v, str) and len(v) > 4096)})
    for k, v in result.items():          # pictures and paths, as they were
        if k not in out:
            out[k] = v
    summary = out["sport_specific_metrics"]

    # The camera's reading, kept the first time this clip is levelled.
    frame = dict(prev.get("frame") or {})
    base = out.get("level_base")
    if not prev:
        for key in LEVELLED_SUMMARY:
            if isinstance(summary.get(key), (int, float)):
                frame[key] = round(float(summary[key]), 2)
        base = {k: copy.deepcopy(out.get(k)) for k in _REBUILT if k in out}
        base["aero_estimate"] = copy.deepcopy(summary.get("aero_estimate"))

    # The series and the statistics move by the change; the summary is set
    # from the camera's own reading.
    delta = fu - old
    for key in LEVELLED_STATS:
        st = (out.get("angle_statistics") or {}).get(key)
        if isinstance(st, dict):
            for s in _SHIFTED:
                st[s] = _shift(st.get(s), delta, 1)
    series = ((out.get("timeline") or {}).get("series")) or {}
    # A report levelled before the sides were in the list has those curves still
    # at the camera's reading: they move by the whole tilt, not by the change.
    done = tuple(prev.get("series") or _SERIES_BEFORE)
    for key in LEVELLED_SERIES:
        if isinstance(series.get(key), list):
            move = delta if key in done else fu
            series[key] = [_shift(v, move, 1) for v in series[key]]
    for key, v in frame.items():
        summary[key] = _shift(v, fu, 2)

    # Written to the old numbers: the coach writes again on the next open
    # (api/me._ensure_coaching), as after a crank reading that moves the plan.
    out.pop("ai_recommendations", None)

    if not fu:
        # Unmarked: everything back as it was scored.
        for k in _REBUILT:
            if k in (base or {}):
                out[k] = copy.deepcopy(base[k])
        if (base or {}).get("aero_estimate") is not None:
            summary["aero_estimate"] = copy.deepcopy(base["aero_estimate"])
        out.pop("level", None)
        out.pop("level_base", None)
        return out

    _rebuild(out, summary, frame, base or {}, crank_length_mm)
    out["level"] = {"ref": "axles", "front_up_deg": round(fu, 1), "frame": frame,
                    "series": list(LEVELLED_SERIES)}
    out["level_base"] = base
    return out


def _coverage_now(stored: dict[str, Any], now: dict[str, Any], overall: int) -> tuple[int, dict[str, Any]]:
    """(score, coverage) with every ceiling as the levelled reading has it."""
    from app.services.video_analysis.biomechanics import golden_position

    coverage = {k: v for k, v in stored.items() if k not in ("capped_by", "borderline", "golden")}
    if now.get("capped_by"):
        coverage["capped_by"] = now["capped_by"]
    # The Borderline hold (technique_scorer.cycling_borderline_components): a
    # row levelled into range lets the score go, one levelled out of it holds
    # the score. The golden position may already hold it lower: the row is
    # still named, or the report says every row is in range over it.
    near = now.get("borderline")
    golden = now.get("golden") if "golden" in stored else None
    if near and not coverage.get("capped_by"):
        if overall >= near["max"]:
            overall = near["max"]
            coverage["borderline"] = near
        elif golden and golden.get("held_from") and overall == golden["max"]:
            coverage["borderline"] = near
    # The golden position from the levelled trunk and forearm: left at the
    # camera's reading, it advised "Trunk angle 22.4 -> 20" over a trunk of
    # 19.4 (Artur, 2026-12-26). Only on a report scored with that rule.
    if golden:
        coverage["golden"] = golden_position.held(golden, overall, golden.get("held_from"))
    return overall, coverage


def current_level(result: dict[str, Any]) -> dict[str, Any]:
    """A levelled report with its golden position read from the levelled trunk.

    Reports levelled before 2026-12-26 store the gaps the camera saw. Every
    surface that reads the stored report shows them against today's trunk, on a
    copy; the stored row and the score stay as they were."""
    from app.services.video_analysis import whats_left
    from app.services.video_analysis.biomechanics import golden_position
    from app.services.video_analysis.biomechanics.technique_scorer import score_cycling

    if not isinstance(result, dict) or not result.get("level"):
        return result
    cov = result.get("score_coverage") or {}
    summary, position = result.get("sport_specific_metrics") or {}, result.get("cycling_position")
    score = result.get("technique_score")
    assessed = golden_position.assess(position, summary)
    if not cov.get("golden") or not assessed or score is None:
        return result

    def moved(a: dict[str, Any]) -> dict[str, Any]:
        return {g["field"]: g.get("value") for g in a.get("gaps") or [] if g.get("field") in frame_read}

    frame_read = ("trunk_angle_avg", "forearm_tilt_avg")   # what levelling moves
    if moved(cov["golden"]) == moved(assessed):
        return result
    now = score_cycling(summary, result.get("angle_statistics") or {}, cycling_position=position)
    _, coverage = _coverage_now(cov, now.get("coverage") or {}, score)
    out = {**result, "score_coverage": coverage}
    if result.get("whats_left"):
        out["whats_left"] = whats_left.build(
            "bike", position, summary,
            {"overall_score": score, "coverage": coverage}, result.get("score_withheld"))
    return out


def _rebuild(out: dict[str, Any], summary: dict[str, Any], frame: dict[str, Any],
             base: dict[str, Any], crank_length_mm: float | None) -> None:
    """What the runner reads off the trunk and forearm, in its order: the
    trunk issue, the score, the aero card, the fit plan, the torso hold, the
    next steps, what's left."""
    from app.services.video_analysis import concern_hints, whats_left
    from app.services.video_analysis.biomechanics.action_plan_builder import (
        action_plan_to_json,
        build_action_plan,
    )
    from app.services.video_analysis.biomechanics.aero_estimator import (
        estimate_aero,
        with_helmet_lever,
    )
    from app.services.video_analysis.biomechanics.cycling_analyzer import trunk_issue
    from app.services.video_analysis.biomechanics.cycling_positions import get_cycling_reference
    from app.services.video_analysis.biomechanics.kona_field import pro_gaps
    from app.services.video_analysis.biomechanics.legs_unread import hold_torso_for, plan_for
    from app.services.video_analysis.biomechanics.technique_scorer import (
        assign_grade,
        score_cycling,
    )
    from app.services.video_analysis.runner import (
        _hold_torso_for_saddle,
        _withhold_aero_next_zone,
    )

    position = out.get("cycling_position")
    ref = get_cycling_reference(position)

    issues = [i for i in base.get("detected_issues") or out.get("detected_issues") or []
              if not str((i or {}).get("type", "")).startswith("trunk_")]
    trunk = summary.get("trunk_angle_avg")
    if isinstance(trunk, (int, float)):
        issue = trunk_issue(float(trunk), ref, position)
        if issue:
            issues.append(issue)
    out["detected_issues"] = issues

    # The score: the stored one, moved by what levelling changes today.
    stats = out.get("angle_statistics") or {}
    now = score_cycling(summary, stats, cycling_position=position)
    cam = score_cycling({**summary, **frame}, stats, cycling_position=position)
    breakdown = dict(base.get("score_breakdown") or now.get("component_scores") or {})
    for comp in LEVELLED_COMPONENTS:
        if comp in now.get("component_scores", {}):
            breakdown[comp] = now["component_scores"][comp]
        else:
            breakdown.pop(comp, None)
    stored = base.get("technique_score")
    overall = now["overall_score"] if stored is None else max(
        0, min(100, int(round(stored + now["overall_score"] - cam["overall_score"]))))
    overall, coverage = _coverage_now(
        base.get("score_coverage") or now.get("coverage") or {}, now.get("coverage") or {}, overall)
    grade = assign_grade(overall)
    withheld = out.get("score_withheld")
    out["technique_score"] = None if withheld else overall
    out["letter_grade"] = None if withheld else grade
    out["score_breakdown"] = breakdown
    out["score_coverage"] = coverage
    scoring = {"overall_score": overall, "letter_grade": grade,
               "component_scores": breakdown, "coverage": coverage}

    if base.get("aero_estimate") is not None and isinstance(trunk, (int, float)):
        aero = estimate_aero(
            trunk, position, optimal_trunk_band=ref.get("trunk_angle"),
            elbow_angle=summary.get("elbow_angle_avg"),
            elbow_optimal_band=ref.get("elbow_angle"),
        )
        if aero is not None:
            aero = with_helmet_lever(aero, summary.get("helmet_above_back"),
                                     summary.get("helmet_check"), position)
            summary["aero_estimate"] = aero
            _withhold_aero_next_zone(summary, out.get("mobility_fit"))

    if isinstance(base.get("fit_plan"), dict):
        # No score, no fit plan (runner, IMG_7140); a clip that only lost its
        # legs keeps the torso and arm cards.
        out["fit_plan"] = plan_for(withheld, action_plan_to_json(build_action_plan(
            position=position or "road_hoods",
            angle_statistics=stats,
            sport_specific_metrics=summary,
            technique_score=overall,
            letter_grade=grade,
            detected_issues=issues,
            mobility_fit=out.get("mobility_fit"),
            crank_length_mm=crank_length_mm,
        )))
    _hold_torso_for_saddle(summary, out.get("fit_plan"), position)
    hold_torso_for(withheld, summary, position)

    if "next_steps" in base:
        out["next_steps"] = concern_hints.video_next_steps(
            "bike", position, summary, pro_gaps(position, summary),
            fit_plan=out.get("fit_plan"), component_scores=breakdown,
            withheld=bool(withheld),
            withheld_reason=(withheld or {}).get("reason") if isinstance(withheld, dict) else None,
            borderline=((scoring.get("coverage") or {}).get("borderline") or {}).get("because"),
        )
    if "whats_left" in base:
        out["whats_left"] = whats_left.build("bike", position, summary, scoring, withheld)
