"""Free-tier teaser gating: trim a full analysis result down to what a starter
(or anonymous) caller is allowed to see.

Single source of truth for the paywall. The backend never ships locked content
to a free caller -- the client only ever renders a blurred *placeholder*, not
real data hidden with CSS. Paid tiers (enthusiast/full/admin) pass through
untouched.

The trimmed payload keeps enough to make the value obvious (score, grade, the
annotated keyframe with the skeleton) and replaces the paid parts with a
``locked`` marker the frontend turns into an upgrade prompt.
"""

from __future__ import annotations

from typing import Any

from app.models.user import User, TIER_STARTER
from app.services.video_analysis.biomechanics.corrections import FREE_DRAGGABLE_LANDMARKS
from app.services.video_analysis.biomechanics.legs_unread import legs_unread, upper_body_public

# ALLOWLIST (not denylist): only these keys survive for a free caller. An
# allowlist is the safe default -- a new paid field added later is withheld by
# default rather than leaking. Two result shapes share this module:
#   video (runner.run_analysis) and photo (photo_analyzer.analyze_photo).
_SAFE_KEYS = frozenset({
    # identity / status -- harmless, needed to render the card
    "status", "sport_type", "sport", "cycling_position",
    "cycling_position_label", "camera_side", "frames_analyzed",
    "processing_time_seconds",
    # headline score + grade (the hook that makes them want the detail)
    "technique_score", "letter_grade", "score",
    # Why there is no score, when there is no score. A free result IS the
    # number, so withholding it without the reason leaves an empty card that
    # reads as a broken page rather than as a deliberate refusal -- and the
    # one thing that reader most needs is the sentence explaining how to get
    # a clip we can measure. Same reasoning as _QUALITY_KEYS below.
    "score_withheld",
    # how much of the rubric that score was actually computed from. Same
    # reasoning as _QUALITY_KEYS below: the free result IS the number, so a
    # score built on five of nine measures must not read as a complete one.
    # It names measures, never their values -- no paid number rides along.
    "score_coverage",
    # the annotated keyframe -- rendered number-free + watermarked upstream
    "keyframe_base64", "thumbnail_base64",
    # whether the analyzer distrusted its own measurement (see _quality_block)
    "quality_gate_triggered",
    # A free photo re-drawn after the athlete moved the hip or knee: what was
    # moved, what the geometry said about it, and that the score is the
    # automatic one. Names and offsets, never an angle value.
    "corrections", "plausibility_warnings", "score_kept",
    # What a photo's score does not cover (photo_analyzer.PHOTO_LIMITS): the
    # caveat on the number a free reader is shown, and no measurement in it.
    "photo_limits",
})

# Fields lifted out of the (paid) ``sport_specific_metrics`` blob into a compact
# ``quality`` block that free callers DO get.
#
# This is not a paid feature being given away -- it is the caveat attached to the
# number we already show them. A free result is a score with no angles and no
# coaching to argue with, so if the analyzer only half-tracked the athlete, or
# the clip was shot from the wrong angle, the headline score is the ONLY thing
# they see and they have no way to tell it is unreliable. Withholding that turns
# a "we couldn't measure this properly" into a confident-looking verdict.
#
# Everything here is explicitly named: nothing is copied wholesale out of
# ``sport_specific_metrics``, so a paid field added to that dict later cannot
# ride along.
#
# ``capture_report`` belongs here for the same reason and then some: it is the
# only part of a free result that tells the reader how to get a BETTER one. A
# paywall in front of "your clip was filmed too far away, here is the fix" would
# be charging admission to the instructions.
_QUALITY_KEYS = (
    "quality_warnings", "time_base_uncertain", "sampling_degraded",
    "capture_report", "clip_trimmed",
)

# Where each result shape keeps its capture warnings. The video path files them
# under ``sport_specific_metrics["quality_warnings"]``; the photo path returns a
# top-level ``warnings`` list. Reading only the video location dropped every
# photo warning here -- and the client's "Clean side-view capture." all-clear is
# an ELSE branch, so a free caller was actively told the opposite of the truth.
_PHOTO_WARNINGS_KEY = "warnings"

# What an upgrade unlocks (shown by the frontend on the blurred sections).
#
# ``second_phase`` used to be on this list. Nothing has ever produced a second
# phase photo -- the entire feature was a label on the paywall card and two
# entries in these lists. It was being sold, at $4 a time, for real money.
#
# ``video`` stays, but the frontend must not offer it on the one-off unlock:
# the overlay is a subscription feature, it is only ever rendered for a paying
# run, and it lives on the job, which expires in ``job_ttl_hours``. Buying a
# stored report can never produce one. See UNLOCK_SCOPE below.
_UNLOCKS = [
    "coaching", "angles", "issues", "ranges", "kinogram", "video",
    "export", "fit",
]

# Of those, what buying THIS ONE report actually delivers. The subscription
# card and the $4 button sat on one bullet list promising the same nine things,
# and three of them could not arrive: a video that is never rendered for a free
# run, a second phase photo that does not exist, and -- until the kinogram
# started being built for every run -- a kinogram nobody had made either.
UNLOCK_SCOPE = ["coaching", "angles", "issues", "ranges", "kinogram", "export", "fit"]

# --------------------------------------------------------------------------
# The preview: one report, once per account, that is worth reading.
#
# The teaser above shows a score and nothing else. That demonstrates the
# product *exists*; it does not demonstrate that the hidden part is worth $9,
# because the reader has no idea what is behind the blur. Somebody who has once
# seen the whole thing is deciding whether to get it back -- a much stronger
# position than deciding whether to gamble on it.
#
# So the first analysis on a free account keeps the two sections that explain
# the score in words -- what we found, and what a coach makes of it -- and holds
# back the two that are the ongoing product: the measurement table, and the
# drills that say what to actually do about it.
#
# ``detected_issues`` quote the measurement they fired on ("18.4 deg"), so
# showing findings does leak a handful of numbers. That is deliberate: a finding
# with the number stripped out reads as an accusation with no evidence, and the
# paid product is the *complete* table plus the plan, not the three numbers that
# happen to be broken.
_PREVIEW_EXTRA = ("detected_issues", "ai_recommendations")

# What is still behind the paywall after a preview. Note ``coaching`` and
# ``issues`` are absent -- they were just shown, and listing them would promise
# the reader something they already have.
_PREVIEW_UNLOCKS = [
    "plan", "fit", "angles", "ranges", "kinogram", "video", "export",
]

ACCESS_FULL = "full"
ACCESS_PREVIEW = "preview"
ACCESS_TEASER = "teaser"


def is_free(user: User | None) -> bool:
    """Free = anonymous, or signed in on the starter tier."""
    return user is None or user.tier == TIER_STARTER


def access_for(user: User | None, preview: bool = False) -> str:
    """How much of a result this caller may see.

    An anonymous caller never gets the preview, whatever the flag says. The
    preview is spent from an account -- there is nothing to charge it against
    here, so granting it would be an unlimited preview for anyone who simply
    does not sign in. Analysis requires an account today, so this is a guard on
    a door rather than a live path; it is also the exact door that would open
    quietly if anonymous analysis ever came back.
    """
    if user is None:
        return ACCESS_TEASER
    if not is_free(user):
        return ACCESS_FULL
    return ACCESS_PREVIEW if preview else ACCESS_TEASER


def gate_result_for_tier(result: dict[str, Any], user: User | None) -> dict[str, Any]:
    """Return the result the caller is allowed to see.

    Paid tiers get the full object unchanged. Free callers get score + grade +
    the (number-free, watermarked) keyframe, with paid fields removed and a
    ``locked`` block describing what an upgrade unlocks.
    """
    if not is_free(user):
        return result
    return gate_free_result(result)


def quality_block(result: dict[str, Any]) -> dict[str, Any]:
    """Build the caveat that travels with a free score.

    Reads from the paid ``sport_specific_metrics`` blob but copies only the
    named quality fields out of it -- never the blob itself. ``confidence`` is
    reduced to its level (``high``/``medium``/``low``); the per-factor
    breakdown behind it stays paid.

    ``warnings`` merges both result shapes (see ``_PHOTO_WARNINGS_KEY``) so the
    client has one place to look regardless of whether it rendered a clip or a
    still. A cycling photo also files its MEDICAL warnings there (closed hip ->
    iliac-artery risk); one of those strings quotes the measured trunk angle,
    which is otherwise a paid number. That is a deliberate trade: a paywall is
    not a reason to withhold "this position carries a documented injury risk".
    """
    metrics = result.get("sport_specific_metrics") or {}
    gate = metrics.get("quality_gate") or {}
    confidence = metrics.get("analysis_confidence") or {}

    block: dict[str, Any] = {
        "triggered": bool(result.get("quality_gate_triggered")),
        "reasons": list(gate.get("reasons") or []),
        "warnings": [str(w) for w in (result.get(_PHOTO_WARNINGS_KEY) or [])],
    }
    for key in _QUALITY_KEYS:
        value = metrics.get(key)
        if key == "quality_warnings":
            block["warnings"].extend(str(w) for w in (value or []))
        elif value:
            block[key] = value
    level = confidence.get("level")
    if level:
        block["confidence"] = level
    # Where to go from a photo (next_steps) travels with the free score for the
    # same reason capture_report does: it is the part that says how to get a
    # better result, and a paywall in front of that would be charging admission
    # to the instructions.
    if result.get("next_steps"):
        block["next_steps"] = list(result["next_steps"])
    # How small the rider sits in the frame: the report's top banner reads it,
    # and it is the commonest capture fault -- a free reader needs it most.
    framing = (metrics.get("tracking_stability") or {}).get("framing")
    if isinstance(framing, dict) and framing.get("verdict"):
        block["framing"] = {k: framing.get(k) for k in ("verdict", "subject_height_frac")}
    return block


def _trim(
    result: dict[str, Any], keys: Any, reason: str, unlocks: list[str],
) -> dict[str, Any]:
    """Allowlist a result down to ``keys`` and attach the paywall markers."""
    kept: dict[str, Any] = {k: v for k, v in result.items() if k in keys}
    kept["overlay_video_path"] = None  # never a video on a free plan
    # The signed pose, so a free reader can drag a hip or knee the model put in
    # the wrong place -- those two points only (the draggable list is not
    # signed; the recompute endpoint enforces the same list).
    pose = result.get("pose")
    if isinstance(pose, dict) and pose.get("camera_side") in FREE_DRAGGABLE_LANDMARKS:
        free_pts = FREE_DRAGGABLE_LANDMARKS[pose["camera_side"]]
        kept["pose"] = {**pose, "scope": "free",
                        "draggable": [i for i in pose.get("draggable") or [] if i in free_pts]}
    # The stored frame is drawn WITH its angle values, because it has to still
    # be worth something on the day somebody pays for it. Free readers get the
    # number-free copy rendered alongside it -- served under the same key, so
    # no client has to know there are two, and never exposed under its own name.
    free_frame = result.get("keyframe_free_base64")
    if free_frame:
        kept["keyframe_base64"] = free_frame
    kept.pop("keyframe_free_base64", None)
    kept["quality"] = quality_block(result)
    # No score because the legs were not read (legs_unread.py): the torso and
    # arms are all this clip has to give, so they are given. Otherwise "Not
    # scored" would be the whole of a free report (Artur, 2026-12-17).
    open_upper = legs_unread(result)
    if open_upper:
        kept.update(upper_body_public(result))
        unlocks = [u for u in unlocks if u != "fit"]
    # The coverage names measures; its golden position also carried the angles.
    cov = kept.get("score_coverage")
    if isinstance(cov, dict) and cov.get("golden"):
        from app.services.video_analysis.biomechanics.golden_position import public as golden_public
        kept["score_coverage"] = {**cov, "golden": golden_public(cov["golden"])}
    # What a 90+ clip has left to gain, with every number taken out: the line
    # says where, the plan says how much (whats_left.public).
    from app.services.video_analysis.whats_left import public as whats_left_public
    wl = whats_left_public(result.get("whats_left"))
    if wl:
        kept["whats_left"] = wl
    # Did the saddle change work: the outcome is free, how far and what next
    # are the report (since_last.public).
    from app.services.since_last import public as since_last_public
    since = since_last_public(result.get("since_last"))
    if since:
        kept["since_last"] = since
    rc = run_changes_public(result)
    if rc is not None:
        kept["run_changes"] = rc
    kept["locked"] = {
        "reason": reason,
        "unlocks": list(unlocks),
        # Which of those the one-off unlock actually delivers. The card shows
        # both buttons against one list, so without this it promises the $4
        # reader a video that buying a stored report cannot produce.
        "unlock_scope": [u for u in unlocks if u in UNLOCK_SCOPE],
        "lock_summary": lock_summary(result),
    }
    if open_upper:
        # Nothing already on the page is counted as waiting behind the lock.
        kept["locked"]["lock_summary"].update(findings=0, adjustments=0, worst=None)
    return kept


# What a free reader sees of a running plan (Artur 2026-12-09): every change,
# in order, with what is off and how much to move it. The drill and how to
# check it are the paid part. Named fields only, so a field added to a change
# later stays behind the lock.
_RUN_CHANGE_PUBLIC = ("rank", "key", "label", "what", "size")


def run_changes_public(result: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The ranked running changes without their drills; None when the result
    has no ranked plan (a ride, a photo, or a report stored before 2026-12-09).
    An empty list is an answer too: nothing to change at this pace."""
    plan = result.get("training_plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("changes"), list):
        return None
    return [{k: c.get(k) for k in _RUN_CHANGE_PUBLIC}
            for c in plan["changes"] if isinstance(c, dict)]


# The order a running plan's issues are read in when picking the one to name.
_RUN_SEVERITY = {"critical": 0, "significant": 1, "minor": 2}


def _worst_finding(result: dict[str, Any]) -> dict[str, Any] | None:
    """The one finding the paywall names, WITHOUT its value.

    A bike report's fit plan is already in priority order (saddle before
    cockpit, because each change moves the ones below it); the first
    diagnostic is the one a fitter would start with. A running plan's issues
    carry a severity; the worst wins. Without either, the first detected
    issue gives a type and nothing else. The measured number stays behind the
    lock in every branch -- the card shows the name and the range, and a blur
    where the value goes.
    """
    for d in (result.get("fit_plan") or {}).get("diagnostics") or []:
        if isinstance(d, dict) and d.get("metric_name"):
            rng = d.get("target_range")
            ok = isinstance(rng, (list, tuple)) and len(rng) == 2
            return {
                "metric": str(d["metric_name"]),
                "label": str(d["metric_name"]).replace("_", " "),
                "range": [rng[0], rng[1]] if ok else None,
            }
    issues = [i for i in (result.get("training_plan") or {}).get("issues") or []
              if isinstance(i, dict) and i.get("metric")]
    if issues:
        i = min(issues, key=lambda x: _RUN_SEVERITY.get(str(x.get("severity")), 9))
        rng = None
        if isinstance(i.get("optimal_range"), str) and "-" in i["optimal_range"]:
            lo, hi = i["optimal_range"].split("-", 1)
            try:
                rng = [float(lo), float(hi)]
            except ValueError:
                rng = None
        return {"metric": str(i["metric"]), "label": str(i.get("label") or i["metric"]), "range": rng}
    for i in result.get("detected_issues") or []:
        if isinstance(i, dict) and i.get("type"):
            t = str(i["type"])
            return {"metric": t, "label": t.replace("_", " "), "range": None}
    return None


def lock_summary(result: dict[str, Any]) -> dict[str, Any]:
    """What sits behind the lock, counted and named, with no value in it.

    The paywall card used to list nine generic bullets; the preview card
    already counted its drills and angles, and that card sold. This is the
    same idea for every gated result: how many findings, how many drills or
    fit adjustments, how many measured angles, whether a kinogram was built,
    and the one finding to name (see _worst_finding). Nothing here carries a
    measurement: the card draws a blur where the number goes, and the number
    is what the $4 and the plan are for.
    """
    issues = result.get("detected_issues") or []
    fit = (result.get("fit_plan") or {}).get("diagnostics") or []
    plan = (result.get("training_plan") or {}).get("top_3_priorities") or []
    # A ranked running plan is on the free card already, numbers and all: the
    # drill count is the whole list, and the card names no blurred "worst"
    # beside a number the reader can see.
    changes = run_changes_public(result)
    drills = (len(changes) if changes is not None
              else sum(1 for p in plan if isinstance(p, dict) and p.get("drill")))
    return {
        "findings": sum(1 for i in issues if isinstance(i, dict)),
        "drills": drills,
        "adjustments": sum(1 for d in fit if isinstance(d, dict)),
        "angles": len(result.get("angle_statistics") or {}),
        "kinogram": bool(result.get("kinogram") or result.get("kinogram_base64")),
        "worst": None if changes is not None else _worst_finding(result),
    }


def gate_free_result(result: dict[str, Any]) -> dict[str, Any]:
    """Trim a result to the free teaser payload (caller already known free).

    Keeps only allowlisted keys (works for both video + photo result shapes),
    forces the overlay video off, attaches the ``quality`` caveat block, and
    adds the ``locked`` paywall marker.
    """
    return _trim(result, _SAFE_KEYS, "starter", _UNLOCKS)


def gate_preview_result(result: dict[str, Any]) -> dict[str, Any]:
    """The one report a free account gets in full-enough form to judge us by.

    Same allowlist discipline as the teaser -- a paid field added later is
    withheld by default rather than joining the preview by accident -- with the
    two explanatory sections added on top.
    """
    kept = _trim(
        result, _SAFE_KEYS.union(_PREVIEW_EXTRA), "preview", _PREVIEW_UNLOCKS,
    )
    # Count what is behind the blur, so the upgrade prompt can say "3 drills and
    # 7 measured angles" instead of "more". The reader has just been shown what
    # our writing is worth; a vague promise is a strange thing to follow it with.
    kept["locked"]["counts"] = {
        "plan": kept["locked"]["lock_summary"]["drills"],
        "angles": len(result.get("angle_statistics") or {}),
    }
    return kept


def access_for_stored(user: User | None, row: Any) -> str:
    """Access level for a saved analysis, which can be bought a la carte.

    Order matters: the tier is checked first, so subscribing opens everything
    the account ever ran -- including reports it looked at months ago through a
    teaser. That retroactive opening is most of why the full result is stored
    at all, and it is a better argument for a plan than any wording on the
    pricing page.
    """
    if user is not None and not is_free(user):
        return ACCESS_FULL
    if getattr(row, "unlocked_at_ms", None):
        return ACCESS_FULL
    if getattr(row, "preview", False):
        return ACCESS_PREVIEW
    return ACCESS_TEASER


def gate_for_access(result: dict[str, Any], access: str) -> dict[str, Any]:
    """Dispatch on the access level from ``access_for``."""
    if access == ACCESS_FULL:
        # A paid reader has no use for the teaser's copy of the frame, and
        # shipping a second full-size image they will never look at is a real
        # cost on a report that already carries two.
        if result.get("keyframe_free_base64") is None:
            return result
        return {k: v for k, v in result.items() if k != "keyframe_free_base64"}
    if access == ACCESS_PREVIEW:
        return gate_preview_result(result)
    return gate_free_result(result)
