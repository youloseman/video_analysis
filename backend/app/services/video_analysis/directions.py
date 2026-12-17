"""Which way a bike change moves each joint: one text for the coach and the chat.

The chat was given these rules on 2026-11-22, after it told bent elbows to
shorten the reach. The coach never was: in the first live measurement
(2026-12-15, scripts/coach_eval) it called a knee that stays too OPEN at the
top "cramped" in five reports of five where that led, and promised that a
lower saddle opens the hip. Both writers now read the same words from here.

Saddle height and the hip (2026-12-17): on two tests of one rider, 8 cm and 2 cm
of saddle with the bars left alone, the hip at the top moved about 1 deg: the
torso tips lower as the saddle goes up and takes back what the leg gives. So
the saddle is never offered, or charged, for the hip.
"""
from __future__ import annotations

from typing import Any

# field: (below the band, above the band)
DIRECTIONS: dict[str, tuple[str, str]] = {
    "knee_at_bdc": ("the knee is more bent than the target at the bottom: raising the saddle straightens it, "
                    "lowering it bends it more",
                    "the knee is straighter than the target at the bottom: lowering the saddle bends it, "
                    "raising it straightens it further"),
    "knee_at_tdc": ("the knee is more closed than the target at the top: a higher saddle or shorter cranks open it",
                    "the knee is more open than the target at the top (it bends too little there; it is NOT "
                    "cramped, tight, pinched or too high): a lower saddle closes it"),
    "hip_at_tdc": ("the hip is more closed than the target at the top: moving the saddle forward, more stack, a "
                   "shorter reach or shorter cranks open it; less stack or a longer reach closes it further",
                   "the hip is more open than the target: that is comfort, not a fault"),
    "trunk_angle_avg": ("the torso is lower than the band: more stack or a shorter reach raises it",
                        "the torso is more upright than the band: a longer or lower front (longer stem, fewer "
                        "spacers) lowers it; a shorter or higher front raises it further"),
    "shoulder_angle_avg": ("the shoulder is more closed than the band: a longer reach opens it; a shorter "
                           "reach closes it further",
                           "the shoulder is more open than the band: a shorter reach closes it; a longer reach "
                           "opens it further"),
    "elbow_angle_avg": ("the arms are more bent than the target: a LONGER reach straightens them; a SHORTER "
                        "reach bends them more",
                        "the arms are straighter than the band: a SHORTER reach bends them; a longer reach straightens "
                        "them further"),
    "forearm_tilt_avg": ("the forearms lie flatter than the band: tilting the extensions and pads up raises the "
                         "hands; tilting them down flattens the forearms further",
                         "the forearms tilt up more than the band: tilting the extensions and pads down lowers "
                         "the hands"),
    "helmet_above_back": ("the head is lower than the band: that is not a fault",
                          "the head sits high above the back: lowering the head and shoulders brings it down. A "
                          "change of posture, not of the bike; keep the eyes up the road"),
}

GEOMETRY_RULES = (
    "- Directions, never reversed (angles are internal, 180 = straight): a LONGER "
    "reach (longer stem, bars further forward) straightens the elbow, opens the "
    "shoulder and lowers the trunk; a SHORTER reach bends the elbow more and "
    "raises the trunk. More stack (spacers, riser) raises the trunk and opens "
    "the hip; less stack does the opposite. A higher saddle straightens the knee "
    "at the bottom of the stroke and opens the knee at the top; a lower saddle "
    "bends the knee at the bottom and CLOSES the knee at the top. Saddle height is "
    "not a way to change the hip: with the bars where they are the hip at the top "
    "hardly moves, so never say a saddle move opens or closes it. An elbow below its "
    "band is bent more than the target, so shortening the reach makes it worse.\n"
    "- Saddle fore-aft: moving the saddle FORWARD rotates the rider forward over "
    "the cranks. It OPENS the hip angle, shortens the reach to the pads or bars, "
    "puts more weight on the front, and lowers the saddle a little in effect "
    "(it comes closer to the crank axle), so the knee bends slightly more at the "
    "bottom. Moving it back does the opposite. On aero bars forward is the usual "
    "direction; on a road bike it loads the hands.\n"
)

_COACH_RULES = (
    "- The elbow angle is the bend of the arm seen from the side. Pushing the elbows out "
    "or the knees out does not change it and is not measured: never cue it.\n"
    "- Never move the saddle to fix the reach: saddle position is set by the legs.\n"
    "- Sizes: a fit adjustment listed below carries its own size. With none listed for a "
    "change in **Fix first**, the size is ONE STEP and no other number: 3-5 mm at the saddle or "
    "the pads, one 5 mm spacer, or one stem size (10 mm). Then film again. Under **Nothing to "
    "fix** change nothing on the bike: a reading within tolerance gets no move and no size."
)

# The second live run (2026-12-15) raised a saddle that "slightly closes your
# hip": the cost of the move, said backwards. The listed move says its own.
_MOVE_COST = {
    "raise_saddle": "RAISING the saddle OPENS the knee at the top, it never closes it. Its cost is a longer reach down "
                    "to the bars and a pelvis that starts to rock if it goes too far. Do not mention the hip angle.",
    "lower_saddle": "LOWERING the saddle CLOSES the knee at the top. That is its cost; it never opens it. Do not "
                    "mention the hip angle.",
}

# With the hip out of it the knee was the only cost left, and on a knee that is
# already open at the top it is none: the run of 2026-12-17 sold the saddle drop
# at the price of "pushing it further from its 60-72 band" at 75.9 deg.
_LOWER_CLOSES_OPEN_KNEE = (
    "LOWERING the saddle CLOSES the knee at the top. That knee is too open on this clip, so the same move brings it "
    "TOWARDS its band: a second gain, never a cost, and no other cost is needed. Do not mention the hip angle."
)


def move_cost(card: dict[str, Any], concerns: list[dict[str, Any]]) -> str:
    """What the listed saddle move does at the top of the stroke, for this rider."""
    if card["action"] == "lower_saddle" and any(c["field"] == "knee_at_tdc" and c["value"] > c["hi"] for c in concerns):
        return _LOWER_CLOSES_OPEN_KNEE
    return _MOVE_COST[card["action"]]


# Open at the top, fine at the bottom: the coach and the chat say one thing.
# Told only to check the cranks, the coach went on to "moving to shorter cranks
# will bring your knee angle down" (second live run): shorter opens it more.
OPEN_KNEE_TOP = (
    "The knee at the top is open while the knee at the bottom asks for no saddle change. Do NOT prescribe a saddle "
    "move for it, not even a small one: lowering the saddle would bend the knee at the bottom more. "
    "Say the usual cause is short cranks, often a deliberate choice, and that on cranks of 165 mm or shorter it "
    "is expected and not a fault; LONG cranks never cause it. The thing to do is check the crank length. Never advise changing the cranks for "
    "it: SHORTER cranks open this knee even more. If the cranks turn out longer than 165 mm, film once more to "
    "confirm the reading before touching the bike."
)


def open_knee_top(concerns: list[dict[str, Any]], card: dict[str, Any] | None) -> bool:
    """The knee at the top is the finding and no saddle change explains it."""
    return (not card
            and any(c["field"] == "knee_at_tdc" and c["side"] == "high" and c["material"] for c in concerns)
            and not any(c["field"] == "knee_at_bdc" and c["material"] for c in concerns))


def saddle_card(fit_plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """The fit card that raises or lowers the saddle, or None."""
    for d in (fit_plan or {}).get("diagnostics") or []:
        if (isinstance(d, dict) and d.get("status") == "needs_adjustment"
                and d.get("action") in ("raise_saddle", "lower_saddle")):
            return d
    return None


def coach_block(concerns: list[dict[str, Any]], card: dict[str, Any] | None = None) -> str:
    """The geometry for a bike report: the rules, then each reading to fix."""
    lines = [f"- {c['label']}: {DIRECTIONS[c['field']][0 if c['side'] == 'low' else 1]}."
             for c in concerns if c["field"] in DIRECTIONS and c["material"]]
    out = "WHICH WAY THINGS MOVE (worked out from the bike's geometry; never reverse it):\n" + GEOMETRY_RULES + _COACH_RULES
    if lines:
        out += "\nOn this clip:\n" + "\n".join(lines)
    if card:
        out += "\nThe saddle move listed below: " + move_cost(card, concerns)
    if open_knee_top(concerns, card):
        out += "\n" + OPEN_KNEE_TOP
    return out
