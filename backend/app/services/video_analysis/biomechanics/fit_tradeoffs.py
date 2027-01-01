"""Which fit adjustment fixes which metric -- and what it costs elsewhere.

The coach used to see a flat list of metrics with statuses and nothing about how
they are coupled, so it would praise a trunk angle and then, two lines later,
prescribe raising the aerobar stack to open a hip -- an adjustment whose whole
effect is to raise that trunk. Every joint angle on a bike is downstream of the
same handful of contact points; moving one moves several.

This module encodes that coupling, so the ranking of "what should they actually
change" is computed here rather than guessed by a language model:

* which adjustments move a problem metric in the direction it needs to go
* what else each one moves, and whether the metric it disturbs has room left
* the costs a band cannot express -- raising the trunk is a drag penalty
  whether or not the result is still inside the optimal range

Adjustment names match the ``action`` vocabulary in action_plan_builder.

Sources: Retul fit windows; Burt 'Bike Fit' 2014; Steinmetz 2024 on aero
position archetypes; standard TT/tri fitting practice for the ordering
(pelvic rotation before front-end height when a hip is closed).
"""

from __future__ import annotations

from typing import Any

from app.services.video_analysis.biomechanics.cycling_positions import (
    AERO_POSITIONS,
)

# Direction convention: +1 = the adjustment increases the metric (opens the
# angle / raises the ratio), -1 = decreases it.
#
# ``label`` is the coach's line and carries the fitter's standard step ("tilt
# the extensions up 10-20 deg"). ``action`` is the rider's and carries none:
# a standard step is not the step THIS rider needs, and printed beside their
# own numbers the two contradict each other -- "tilt the extensions up 10-20
# deg" over "Forearm tilt 19.1 -> 20" reads as a typo, because a 10-20 deg
# tilt is worth some 10 deg of forearm, not one (Artur, 2026-12-24). The
# amount a rider gets is the target beside each reading.
#
# ``aero_cost`` is the penalty a band cannot express: a trunk at 28 deg and a
# trunk at 24 deg are both "optimal", and one of them is measurably faster.
ADJUSTMENTS: dict[str, dict[str, Any]] = {
    "rotate_pelvis_forward": {
        "label": "rotate the pelvis forward -- saddle nose down 1-2 deg, "
                 "and/or saddle forward ~5mm",
        "action": "Rotate the pelvis forward: saddle nose down, or saddle forward",
        "moves": {"hip": +1, "pelvic_ratio": +1},
        "aero_cost": None,
        "note": "the aero-preserving way to open a hip: it changes how the "
                "rider sits ON the saddle, so the trunk does not move. Try "
                "this before touching the front end.",
    },
    "consider_shorter_cranks": {
        "label": "shorter cranks (-2.5 to -5mm)",
        "action": "Shorter cranks",
        "moves": {"hip": +1, "knee": +1},
        "aero_cost": None,
        "note": "opens the top of the pedal stroke without moving the front "
                "end at all. A workshop change, not a roadside one.",
    },
    # Saddle height is a knee lever only. The leg alone would open the hip
    # too, but with the bars left where they are the torso tips lower and
    # takes it back: about 1 deg of hip over 8 cm and over 2 cm of saddle
    # (2026-11-30, 2026-12-10). See directions.py.
    "lower_saddle": {
        "label": "lower the saddle ~5mm",
        "moves": {"knee": -1},
        "aero_cost": None,
    },
    "raise_saddle": {
        "label": "raise the saddle ~5mm",
        "moves": {"knee": +1},
        "aero_cost": None,
    },
    "raise_bars": {
        "label": "raise the aerobar stack 10-15mm",
        "action": "Raise the aerobar stack",
        "moves": {"hip": +1, "shoulder": +1, "trunk": +1},
        "aero_cost": "raises the trunk, which is the largest single term in "
                     "frontal area -- a direct drag penalty even if the trunk "
                     "angle stays inside its band",
    },
    "lower_bars": {
        "label": "lower the aerobar stack 10-15mm",
        "action": "Lower the aerobar stack",
        "moves": {"hip": -1, "shoulder": -1, "trunk": -1},
        "aero_cost": None,
        "note": "an aero gain, but it closes the hip. Never the answer when "
                "the hip is already at or below its band.",
    },
    "extend_reach": {
        "label": "lengthen the extensions / move the pads forward",
        "action": "Lengthen the extensions, or move the pads forward",
        "moves": {"elbow": +1, "shoulder": +1, "trunk": -1},
        "aero_cost": None,
    },
    "shorten_reach": {
        "label": "shorten the extensions / move the pads back",
        "action": "Shorten the extensions, or move the pads back",
        "moves": {"elbow": -1, "shoulder": -1, "trunk": +1},
        "aero_cost": "shortening reach sits the rider up slightly",
    },
    "tilt_extensions_up": {
        # It closes the elbow too: the hands rise while the pads stay, so the
        # forearm swings up about the elbow. The app's own fix table has told
        # a rider with an open elbow to tilt the extensions up since it was
        # written; the coupling was missing here, so one change read as two
        # separate pieces of advice (Artur, 2026-12-24).
        "label": "tilt the extensions up 10-20 deg",
        "action": "Tilt the extensions up",
        "moves": {"forearm_tilt": +1, "head_alignment": +1, "elbow": -1},
        "aero_cost": None,
        "note": "creates a pocket for the head (Steinmetz 2024).",
        # Printed to the rider when the elbow is what the step moves: "Tilt the
        # extensions up" over "Elbow angle 91 -> 88" named one thing and
        # measured another, with nothing between them (2026-12-31).
        "why": {"elbow": "The hands rise while the pads stay where they are, so the elbow closes"},
    },
}

# The same levers on a road or casual bike, which has no pads or extensions.
# The coach is told to recommend from the top of this list, so an aero label
# here reached the report word for word: a rider on the hoods was told to
# "raise the aerobar stack".
_OFF_AERO_LABELS = {
    "raise_bars": "raise the bars 10-15mm (headset spacers or stem angle)",
    "lower_bars": "lower the bars 10-15mm (headset spacers or stem angle)",
    "extend_reach": "a stem about 10mm longer",
    "shorten_reach": "a stem about 10mm shorter",
}
# Rotating the pelvis forward (saddle forward / nose down) is the aero answer to
# a closed hip. On the hoods it moves the body over the bottom bracket and the
# weight onto the hands, and a nose-down saddle slides the rider forward on top
# of that -- the road plan opens the hip with shorter cranks instead.
_AERO_ONLY = frozenset({"tilt_extensions_up", "rotate_pelvis_forward"})

# What a photo at the BOTTOM of the stroke cannot ask for. Shorter cranks open
# the knee and the hip at the top only: at the bottom, with the saddle where it
# is, they bend the knee 3-5 deg MORE (172.5 -> 160 mm, 2026-12-10), yet a knee
# too bent there used to get them ranked above raising the saddle.


def _at_bottom(angles: dict[str, dict[str, Any]]) -> bool:
    return any((angles.get(k) or {}).get("phase") == "bdc" for k in ("knee", "hip"))


# Below this share of its band remaining in the direction of travel, a metric
# that is currently in range is treated as about to leave it.
_HEADROOM_TIGHT = 0.25


def _needed_direction(entry: dict[str, Any]) -> int | None:
    """+1 if this metric must increase to reach its band, -1 if decrease."""
    value, lo, hi = entry.get("value"), entry.get("optimal_min"), entry.get("optimal_max")
    if value is None or lo is None or hi is None:
        return None
    if value < lo:
        return +1
    if value > hi:
        return -1
    return None


def _headroom_fraction(entry: dict[str, Any], direction: int) -> float | None:
    """How much of its band a currently-in-range metric has left, that way."""
    value, lo, hi = entry.get("value"), entry.get("optimal_min"), entry.get("optimal_max")
    if value is None or lo is None or hi is None:
        return None
    width = hi - lo
    if width <= 0:
        return None
    room = (hi - value) if direction > 0 else (value - lo)
    return max(0.0, room / width)


def _is_aero_gain(metric: str, direction: int, position: str | None) -> bool:
    """True when leaving the band this way is the point, not a side effect.

    A trunk flatter than its comfort band costs no points in an aero position
    (cycling_positions.AERO_TRUNK_LOW_CONCERN) -- the report states the trade,
    it does not call it a fault. Without this, the ranking warns
    that a lever would "push the trunk out of its band" and steers the coach
    away from an adjustment that made the rider faster.
    """
    return metric == "trunk" and direction < 0 and position in AERO_POSITIONS


def rank_adjustments(
    angles: dict[str, dict[str, Any]],
    cycling_position: str | None = None,
) -> list[dict[str, Any]]:
    """Rank the adjustments that address the material problems in ``angles``.

    ``angles`` is a photo result's ``angles_with_context``. Returns dicts with
    ``label``, ``fixes``, ``costs`` and ``aero_cost``, best option first --
    "best" meaning it fixes the most while disturbing the least of what already
    works.
    """
    problems: dict[str, int] = {}
    for key, entry in angles.items():
        if entry.get("status") != "needs_work":
            continue
        direction = _needed_direction(entry)
        if direction is not None:
            problems[key] = direction
    if not problems:
        return []

    aero = cycling_position in AERO_POSITIONS
    bottom = _at_bottom(angles)
    ranked: list[dict[str, Any]] = []
    for name, adj in ADJUSTMENTS.items():
        if name in _AERO_ONLY and not aero:
            continue
        if bottom and name == "consider_shorter_cranks":
            continue
        moves = adj["moves"]
        fixes = [
            angles[k].get("label", k)
            for k, need in problems.items()
            if moves.get(k) == need
        ]
        if not fixes:
            continue

        costs, breaks = [], 0
        for metric, direction in moves.items():
            if metric in problems or metric not in angles:
                continue
            entry = angles[metric]
            if entry.get("status") not in ("optimal", "acceptable"):
                continue
            room = _headroom_fraction(entry, direction)
            if room is None:
                continue
            label = entry.get("label", metric)
            if _is_aero_gain(metric, direction, cycling_position):
                costs.append(
                    f"flattens {label} ({entry.get('value')}) -- an aero gain, "
                    f"not a cost, as long as the rider can hold it"
                )
            elif room < _HEADROOM_TIGHT:
                breaks += 1
                costs.append(
                    f"pushes {label} ({entry.get('value')}) out of its band"
                )
            else:
                costs.append(
                    f"moves {label} ({entry.get('value')}, in range, room to spare)"
                )

        ranked.append({
            "label": adj["label"] if aero else _OFF_AERO_LABELS.get(name, adj["label"]),
            "fixes": fixes,
            "costs": costs,
            "breaks": breaks,
            "aero_cost": adj.get("aero_cost"),
            "note": adj.get("note"),
        })

    ranked.sort(key=lambda r: (
        -len(r["fixes"]),                 # fix more of the problem
        r["breaks"],                      # without breaking what works
        1 if r["aero_cost"] else 0,       # and without paying drag for it
    ))
    return ranked


# A golden-position field -> the metric name the levers above move.
_GOLDEN_METRIC = {
    "trunk_angle_avg": "trunk", "elbow_angle_avg": "elbow",
    "shoulder_angle_avg": "shoulder", "forearm_tilt_avg": "forearm_tilt",
    "helmet_above_back": "head_alignment",
}
# ...and the one whose good direction is the other way round: the levers count
# head ALIGNMENT up as better, while the helmet is measured as height above the
# back, where lower is better. Mapped without this, a head too high asked the
# levers to spoil the alignment.
_GOLDEN_INVERTED = frozenset({"helmet_above_back"})


def faster_steps(
    gaps: list[dict[str, Any]],
    cycling_position: str | None = None,
    summary: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """The gaps to the golden position, grouped by the ONE change that closes
    each group (Artur, 2026-12-24).

    A report that lists "elbow near the top of its band" and "forearms almost
    flat" as two separate things to look at is describing one adjustment
    twice: tilting the extensions up raises the hands and closes the elbow in
    the same move. The levers already know what they move (ADJUSTMENTS);
    this reads the golden gaps through that table, so what the rider gets is
    a short ordered scenario instead of five loose observations.

    Each step: ``label``, the readings it moves (``moves``: label, now,
    target, unit) and the lever's own ``note`` / ``aero_cost``.
    """
    from app.services.video_analysis.biomechanics.technique_scorer import (
        SCORE_ANGLE_TOLERANCE,
    )

    wanted: dict[str, tuple[int, dict[str, Any]]] = {}
    for gap in gaps or []:
        field = str(gap.get("field"))
        metric = _GOLDEN_METRIC.get(field)
        # A degree closer than the instrument can tell is not a change to
        # make: a forearm 0.9 deg under the golden floor asked for an
        # adjustment no fitter can execute and nothing could verify (Artur,
        # 2026-12-24). The score already grants the same tolerance.
        off = gap.get("off")
        if ((gap.get("unit") or "°") == "°" and isinstance(off, (int, float))
                and abs(float(off)) < SCORE_ANGLE_TOLERANCE):
            continue
        if metric and isinstance(gap.get("value"), (int, float)):
            # side "high": the reading has to come down to reach the target.
            need = -1 if gap.get("side") == "high" else +1
            wanted[metric] = (-need if field in _GOLDEN_INVERTED else need, gap)
    if not wanted:
        return []

    aero = cycling_position in AERO_POSITIONS
    # Lowering the front is never the answer with a hip already at or below
    # its band (the lever's own note) -- the closed hip is the thing it would
    # make worse.
    hip = (summary or {}).get("hip_at_tdc")
    hip_band = None
    if isinstance(hip, (int, float)):
        from app.services.video_analysis.biomechanics.cycling_positions import (
            get_cycling_reference,
        )
        hip_band = get_cycling_reference(cycling_position).get("hip_at_tdc")
    hip_closed = bool(hip_band and isinstance(hip, (int, float)) and hip <= hip_band[0])

    steps = []
    for name, adj in ADJUSTMENTS.items():
        if name in _AERO_ONLY and not aero:
            continue
        if name == "lower_bars" and hip_closed:
            continue
        # A lever that moves one of these readings the WRONG way is not an
        # option for this rider, whatever else it fixes: lengthening the
        # reach flattens the torso by opening the elbow, and the elbow is
        # one of the things being closed.
        if any(adj["moves"].get(metric) == -need for metric, (need, _) in wanted.items()):
            continue
        moves = [g for metric, (need, g) in wanted.items() if adj["moves"].get(metric) == need]
        if not moves:
            continue
        steps.append({
            "key": name,
            "label": adj["label"] if aero else _OFF_AERO_LABELS.get(name, adj["label"]),
            "action": adj.get("action") if aero else _OFF_AERO_LABELS.get(name, adj.get("action")),
            "moves": sorted(moves, key=lambda g: -abs(float(g.get("off") or 0))),
            "all_moves": dict(adj["moves"]),
            "note": adj.get("note"),
            "aero_cost": adj.get("aero_cost"),
            "why": next((w for m, w in (adj.get("why") or {}).items() if any(
                _GOLDEN_METRIC.get(str(g.get("field"))) == m for g in moves)), None),
        })
    # The change that moves the most, among equals the one that costs no drag
    # (the order rank_adjustments uses), and among those the one with the most
    # to gain: a reading 7 deg from the golden end is worth more than one 5 deg
    # from it, and the rider should spend their first session on it.
    steps.sort(key=lambda s: (-len(s["moves"]), 1 if s["aero_cost"] else 0,
                              -sum(abs(float(g.get("off") or 0)) for g in s["moves"])))
    # One reading is closed by one step: a second step repeating it reads as
    # two jobs for the same degree.
    seen: set[str] = set()
    applied: dict[str, int] = {}
    out = []
    for step in steps:
        fresh = [g for g in step["moves"] if str(g.get("field")) not in seen]
        if not fresh:
            continue
        # ...and a step must not undo one above it on a reading neither of
        # them was asked to move.
        if any(applied.get(m) == -d for m, d in step["all_moves"].items()):
            continue
        seen.update(str(g.get("field")) for g in fresh)
        for m, d in step["all_moves"].items():
            applied.setdefault(m, d)
        out.append({k: v for k, v in step.items() if k != "all_moves"} | {"moves": fresh})
    return out


def build_tradeoff_block(
    angles: dict[str, dict[str, Any]],
    cycling_position: str | None = None,
) -> str:
    """Prompt text: the ranked levers and their costs. '' if nothing to fix."""
    ranked = rank_adjustments(angles, cycling_position)
    if not ranked:
        return ""

    lines = [
        "Adjustment options for those problems, RANKED (best first -- ranked by "
        "how much they fix against how much they disturb what already works). "
        "Recommend from the top of this list, and state the cost of whatever "
        "you recommend:",
    ]
    for i, r in enumerate(ranked[:5], 1):
        lines.append(f"{i}. {r['label']}")
        lines.append(f"   fixes: {', '.join(r['fixes'])}")
        detail = list(r["costs"])
        if r["aero_cost"]:
            detail.append(f"AERO COST: {r['aero_cost']}")
        lines.append(
            "   cost: " + ("; ".join(detail) if detail
                           else "nothing else currently in range")
        )
        if r.get("note"):
            lines.append(f"   note: {r['note']}")
    return "\n".join(lines)
