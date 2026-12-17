"""Did the saddle change work: this bike clip against the one before it.

A report that says "lower the saddle 10 mm, then film again" is answered by
the next clip, and until 2026-12-17 that next report started from zero. On
prod 57 of 133 bike riders filmed a second clip in the same position, half of
them within 28 minutes, and 20 ever opened Compare.

What is compared: the knee at the bottom of the stroke in two clips of one
athlete, setup, position, camera side and detector, with the foot taken out
(knee_foot.comparison_shift, the same rule as Compare). Only when the earlier
report asked for a saddle move on that knee: the saddle is the one change the
report gives in millimetres and the one whose effect was measured on real
bikes (saddle ladder 2026-11-30, crank test 2026-12-10).

Whether the saddle was actually moved is not in the video, so the block asks,
and both answers are worked out here: ``changed`` (they moved it) and ``same``
(they did not, so the two clips are two readings of one setup).

A free reader gets the outcome and no number (``public``): which way and how
far is the report.
"""

from __future__ import annotations

import json
import re
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

# The athlete says the saddle moved: how far the knee must follow to say so too.
# Crank test clips (2026-12-10, same side, foot taken out): two clips of one
# setup differ by SD 1.2 deg, 2.3 at most (11 pairs); 1 cm of saddle is 3.5 deg
# (30 pairs). 27 of those 30 pass 2 deg, 20 pass the 3 deg of one clip's floor.
MOVED_MIN_DEG = 2.0
# Without that word from the athlete, or against it, the floor of one clip's
# knee holds (saddle_estimate.ANGLE_FLOOR_DEG, the Compare page's too).
SAME_MAX_DEG = 3.0
# How many earlier clips to look through for one filmed the same way.
LOOK_BACK = 12


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) != float("inf") else None


def _mm(card: dict[str, Any]) -> int | None:
    """The move a saddle card asks for now: its first step, else its amount."""
    m = re.search(r"\d+(?:\.\d+)?", str(card.get("step") or card.get("amount") or ""))
    return int(round(float(m.group(0)))) if m else None


def _saddle_card(result: dict[str, Any]) -> dict[str, Any] | None:
    for d in (result.get("fit_plan") or {}).get("diagnostics") or []:
        if isinstance(d, dict) and d.get("action") in ("raise_saddle", "lower_saddle"):
            return {"direction": "raise" if d["action"] == "raise_saddle" else "lower",
                    "mm": _mm(d), "metric": d.get("metric_name")}
    return None


def digest(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """What this module reads off one result, or None when its knee at the
    bottom cannot be held against another clip's."""
    from app.services.video_analysis.biomechanics.cycling_positions import (
        knee_bdc_unsteady,
        pose_detector_of,
    )
    from app.services.video_analysis.biomechanics.knee_foot import ankle_of, applied_of

    if not isinstance(result, dict) or result.get("kind") == "photo" or result.get("score_withheld"):
        return None
    sm = result.get("sport_specific_metrics") or {}
    knee = _num(sm.get("knee_at_bdc"))
    side = result.get("camera_side") or sm.get("camera_side")
    detector = pose_detector_of(sm)
    if knee is None or side not in ("left", "right") or not detector or knee_bdc_unsteady(sm):
        return None
    est = sm.get("saddle_estimate") or {}
    return {
        "knee": knee, "ankle": ankle_of(result), "applied": applied_of(result),
        "side": side, "detector": detector, "position": result.get("cycling_position"),
        "crank": _num(est.get("crank_length_mm")) if est.get("crank_source") == "given" else None,
        "card": _saddle_card(result),
    }


def build(previous: list[dict[str, Any]] | None, result: dict[str, Any]) -> dict[str, Any] | None:
    """The block for this result, or None.

    ``previous``: digests of the athlete's earlier clips of this setup and
    position, newest first, each with ``id`` and ``at`` (``load_previous``).
    """
    from app.services.video_analysis.biomechanics.cycling_positions import (
        get_cycling_reference,
        knee_bdc_high_margin,
    )
    from app.services.video_analysis.biomechanics.knee_foot import (
        ANKLE_JUMP_MAX_DEG,
        comparison_shift,
    )

    now = digest(result)
    if now is None:
        return None
    then = next((p for p in previous or [] if p.get("side") == now["side"]
                 and p.get("detector") == now["detector"]
                 and p.get("position") == now["position"]), None)
    asked = (then or {}).get("card")
    if not then or not asked or asked.get("metric") != "knee_at_bdc" or not asked.get("mm"):
        return None
    # Another crank moves the knee by itself: not a saddle question.
    if then.get("crank") and now["crank"] and then["crank"] != now["crank"]:
        return None
    # A foot that jumped is a lost ankle, and the knee is read off that ankle.
    if then.get("ankle") is not None and now["ankle"] is not None \
            and abs(now["ankle"] - then["ankle"]) > ANKLE_JUMP_MAX_DEG:
        return None

    lo, hi = get_cycling_reference(now["position"])["knee_at_bdc"]
    foot = comparison_shift(then.get("ankle"), now["ankle"], then.get("applied") or 0.0, now["applied"])
    delta = round(now["knee"] - then["knee"] + foot, 1)
    toward = delta if asked["direction"] == "raise" else -delta
    in_range = lo <= now["knee"] <= hi + knee_bdc_high_margin(now["side"], now["detector"])
    card = now["card"]

    if card is None:
        changed = "in_range" if in_range else "near"
    elif card["direction"] != asked["direction"]:
        changed = "past"
    elif toward >= MOVED_MIN_DEG:
        changed = "closer"
    elif card["metric"] != "knee_at_bdc":
        # In range by the knee, and the toe card still asks for a move: there
        # is no one-line answer to give.
        return None
    else:
        changed = "away" if toward <= -SAME_MAX_DEG else "not_moved"
    # Nothing was moved: either the two clips agree and the advice stands, or
    # they do not, and a third clip comes before the saddle.
    repeat = card is not None and card["direction"] == asked["direction"] and abs(delta) < SAME_MAX_DEG
    return {
        "previous_id": then.get("id"), "previous_at": then.get("at"),
        "changed": changed, "same": "repeat" if repeat else "unsure",
        "asked": {"direction": asked["direction"], "mm": asked["mm"]},
        "next": {"direction": card["direction"], "mm": card["mm"]} if card and card["mm"] else None,
        "knee_then": round(then["knee"], 1), "knee_now": round(now["knee"], 1),
        "delta": delta, "foot_shift": foot, "range": [lo, hi],
    }


_PUBLIC = ("previous_id", "previous_at", "changed", "same")


def public(block: Any) -> dict[str, Any] | None:
    """The free copy: the outcome, with no direction, degree or millimetre."""
    if not isinstance(block, dict) or not block.get("changed"):
        return None
    return {**{k: block.get(k) for k in _PUBLIC}, "locked": True}


def attach(result: dict[str, Any], previous: list[dict[str, Any]] | None) -> None:
    """Put the block on a finished result, in place. Never costs the report."""
    try:
        block = build(previous, result)
    except Exception as e:  # noqa: BLE001 -- an extra line, never a reason to fail an analysis
        logger.warning("SINCE_LAST_FAILED", err=str(e))
        return
    if block:
        result["since_last"] = block


async def load_previous(
    db: Any, user: Any, position: str | None, profile_id: Any, athlete_id: Any,
) -> list[dict[str, Any]]:
    """Digests of this athlete's earlier bike clips of this setup and position,
    newest first. Narrowed like main._foot_reference: ids the caller does not
    own count as none, so nothing crosses accounts or rosters."""
    from sqlalchemy import select

    from app.api.athletes import owned_athlete_id
    from app.api.me import _owned_profile_id
    from app.models.analysis import Analysis

    r, sm = Analysis.result, "sport_specific_metrics"
    # Only the fields read here, never whole results (hundreds of KB each).
    paths: dict[str, tuple[str, ...]] = {
        "kind": ("kind",), "withheld": ("score_withheld",), "side": ("camera_side",),
        "position": ("cycling_position",), "fit": ("fit_plan", "diagnostics"),
        "knee": (sm, "knee_at_bdc"), "ankle": (sm, "ankle_at_bdc"),
        "det": (sm, "pose_detector"), "det_old": (sm, "sampling", "pose_detector"),
        "shift": (sm, "foot_reference", "shift"), "est": (sm, "saddle_estimate"),
        "steady": (sm, "diagnostics", "bdc_tdc", "steadiness"),
    }
    try:
        pid = await _owned_profile_id(db, user, profile_id)
        aid = await owned_athlete_id(db, user, athlete_id)
        async with db.begin_nested():
            rows = (await db.execute(
                select(Analysis.client_id, Analysis.created_at_ms,
                       *(r[p].as_string().label(k) for k, p in paths.items())).where(
                    Analysis.user_id == user.id, Analysis.sport == "bike",
                    Analysis.athlete_id.is_(None) if aid is None else Analysis.athlete_id == aid,
                    Analysis.profile_id.is_(None) if pid is None else Analysis.profile_id == pid,
                    Analysis.result.is_not(None),
                ).order_by(Analysis.created_at_ms.desc()).limit(LOOK_BACK)
            )).mappings().all()
    except Exception as e:  # noqa: BLE001 -- never a reason to refuse a clip
        logger.warning("SINCE_LAST_LOAD_FAILED", user_id=user.id, err=str(e))
        return []

    def obj(v: Any) -> Any:
        if not isinstance(v, str):
            return v
        try:
            return json.loads(v)
        except ValueError:
            return None

    out = []
    for m in rows:
        if m["position"] != position:
            continue
        d = digest({
            "kind": m["kind"], "camera_side": m["side"], "cycling_position": m["position"],
            "score_withheld": m["withheld"] not in (None, "", "null", "0", "false", 0, False),
            "fit_plan": {"diagnostics": obj(m["fit"]) or []},
            "sport_specific_metrics": {
                "knee_at_bdc": _num(m["knee"]), "ankle_at_bdc": _num(m["ankle"]),
                "pose_detector": m["det"] or m["det_old"],
                "foot_reference": {"shift": _num(m["shift"])},
                "saddle_estimate": obj(m["est"]) or {},
                "diagnostics": {"bdc_tdc": {"steadiness": obj(m["steady"]) or {}}},
            },
        })
        if d:
            out.append({**d, "id": m["client_id"], "at": m["created_at_ms"]})
    return out
