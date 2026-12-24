"""The ranking that decides which fit adjustment the coach recommends.

The failure this module exists to prevent: the coach praising a trunk angle and
then, two lines later, prescribing the one adjustment whose whole effect is to
undo it. The ordering is the product here, so it is worth pinning.
"""

from app.services.video_analysis.biomechanics.fit_tradeoffs import (
    build_tradeoff_block,
    rank_adjustments,
)


def angle(label, value, lo, hi, status):
    return {
        "label": label, "value": value,
        "optimal_min": lo, "optimal_max": hi, "status": status,
    }


# The real 2026-07-30 run: closed hip, unrotated pelvis, everything else clean.
CLOSED_HIP = {
    "knee": angle("Knee Angle", 56.4, 48, 80, "optimal"),
    "hip": angle("Hip Angle", 34.7, 45, 62, "needs_work"),
    "elbow": angle("Elbow Angle", 81.9, 75, 110, "optimal"),
    "shoulder": angle("Shoulder Angle", 89.1, 80, 105, "optimal"),
    "trunk": angle("Trunk Angle", 24.3, 20, 30, "optimal"),
    "pelvic_ratio": angle("Pelvic Rotation", 1.43, 2.0, 4.0, "needs_work"),
}


def test_pelvic_rotation_outranks_raising_the_bars():
    """The aero-preserving lever wins: it fixes both problems and costs nothing.

    Raising the stack also opens a hip, which is why the coach reached for it
    unprompted -- but it does so by sitting the rider up.
    """
    ranked = rank_adjustments(CLOSED_HIP, "triathlon")
    labels = [r["label"] for r in ranked]

    assert "rotate the pelvis forward" in labels[0]
    raise_bars = next(i for i, text in enumerate(labels) if "raise the aerobar" in text)
    assert raise_bars > 0, "raising the stack must never be the first suggestion here"


def test_top_option_fixes_both_problems_without_a_cost():
    top = rank_adjustments(CLOSED_HIP, "triathlon")[0]
    assert set(top["fixes"]) == {"Hip Angle", "Pelvic Rotation"}
    assert top["costs"] == []
    assert top["breaks"] == 0


def test_raising_the_bars_carries_its_aero_cost():
    """The cost a band cannot express: 24 deg and 28 deg are both "optimal"."""
    ranked = rank_adjustments(CLOSED_HIP, "triathlon")
    bars = next(r for r in ranked if "raise the aerobar" in r["label"])
    assert bars["aero_cost"], "raising the trunk must be reported as a drag penalty"
    assert "Trunk Angle" in " ".join(bars["costs"])


def test_no_material_problems_yields_no_options():
    """Nothing to fix must not produce a menu of things to change anyway."""
    clean = {k: {**v, "status": "optimal"} for k, v in CLOSED_HIP.items()}
    assert rank_adjustments(clean, "triathlon") == []
    assert build_tradeoff_block(clean, "triathlon") == ""


def test_a_metric_about_to_leave_its_band_is_flagged():
    angles = {
        "elbow": angle("Elbow Angle", 60, 75, 110, "needs_work"),
        "shoulder": angle("Shoulder Angle", 103, 80, 105, "optimal"),
    }
    top = rank_adjustments(angles, "triathlon")[0]
    assert top["breaks"] == 1
    assert "out of its band" in " ".join(top["costs"])


def test_flatter_trunk_is_a_gain_in_aero_and_a_cost_on_the_hoods():
    """Consistent with _classify_angle_status returning "aero_optimized"."""
    angles = {
        "elbow": angle("Elbow Angle", 60, 75, 110, "needs_work"),
        "trunk": angle("Trunk Angle", 21, 20, 30, "optimal"),
    }
    aero = rank_adjustments(angles, "triathlon")[0]
    road = rank_adjustments(angles, "road_hoods")[0]

    assert "aero gain" in " ".join(aero["costs"])
    assert aero["breaks"] == 0
    assert "out of its band" in " ".join(road["costs"])
    assert road["breaks"] == 1


def test_direction_matters():
    """A hip that is too OPEN needs the opposite levers to one that is closed.

    This test shipped for months asserting the inverse and thereby PINNED the
    inverted sign that had the coach telling a closed-hip rider to lower the
    saddle. If it fails again, check the sign convention before the test.
    """
    too_open = {"hip": angle("Hip Angle", 70, 45, 62, "needs_work")}
    labels = [r["label"] for r in rank_adjustments(too_open, "triathlon")]

    assert any("lower the aerobar" in text for text in labels)
    assert not any("raise" in text or "crank" in text for text in labels)


def test_saddle_height_is_not_a_hip_lever():
    """With the bars left alone the hip moved about 1 deg over 8 cm of saddle (2026-11-30)."""
    labels = [r["label"] for r in rank_adjustments(CLOSED_HIP, "triathlon")]
    assert labels
    assert not any("the saddle ~5mm" in text for text in labels)


def test_fore_aft_direction_agrees_with_the_action_plan():
    """Two modules advise on the same lever; they must pull the same way.

    fit_tradeoffs encodes the steep-seat-tube doctrine: rotating the pelvis
    forward (saddle nose down / saddle FORWARD) opens the hip. The action
    plan's fore-aft diagnostic for a closed hip shipped pointing BACK -- the
    direction that stretches the reach, drops the torso and closes the hip
    further. One rider, one report, two opposite instructions.
    """
    from app.services.video_analysis.biomechanics.action_plan_builder import (
        build_action_plan,
    )
    from app.services.video_analysis.biomechanics.fit_tradeoffs import ADJUSTMENTS

    assert ADJUSTMENTS["rotate_pelvis_forward"]["moves"]["hip"] == +1
    assert "forward" in ADJUSTMENTS["rotate_pelvis_forward"]["label"]

    plan = build_action_plan(
        position="triathlon",
        angle_statistics={},
        sport_specific_metrics={"knee_at_bdc": 141.0, "hip_at_tdc": 25.0},
        technique_score=70,
        letter_grade="B",
        detected_issues=[],
    )
    fore_aft = next(
        d for d in plan.diagnostics if d.component == "saddle_fore_aft"
    )
    assert fore_aft.action == "move_saddle_forward"
    assert "forward" in fore_aft.reason
    assert "back" not in fore_aft.reason.split("Reassess")[0].lower()


def test_block_names_the_cost_of_every_option():
    block = build_tradeoff_block(CLOSED_HIP, "triathlon")
    options = [line for line in block.splitlines() if line and line[0].isdigit()]
    assert len(options) >= 3
    assert block.count("cost:") == len(options)


def _bike_photo(phase, knee, hip, position):
    from app.services.video_analysis.biomechanics.cycling_positions import get_cycling_reference

    ref = get_cycling_reference(position)
    out = {}
    for key, value in (("knee", knee), ("hip", hip)):
        lo, hi = ref[f"{key}_at_{phase}"]
        status = "optimal" if lo <= value <= hi else "needs_work"
        out[key] = {**angle(key.title(), value, lo, hi, status), "phase": phase}
    return [r["label"] for r in rank_adjustments(out, position)]


def test_a_low_knee_at_the_bottom_raises_the_saddle_and_never_shortens_the_cranks():
    """Shorter cranks bend the knee at the bottom more; they were ranked first (2026-12-17)."""
    for position, hip in (("triathlon", 100), ("road_hoods", 110)):
        labels = _bike_photo("bdc", 128, hip, position)
        assert "raise the saddle" in labels[0]
        assert not any("crank" in text for text in labels)


def test_at_the_bottom_a_closed_hip_alone_does_not_move_the_saddle():
    for position in ("triathlon", "road_hoods"):
        labels = _bike_photo("bdc", 141, 60, position)
        assert labels
        assert not any("the saddle ~5mm" in text or "crank" in text for text in labels)


def test_at_the_top_shorter_cranks_are_still_offered():
    for position in ("triathlon", "road_hoods"):
        assert any("crank" in text for text in _bike_photo("tdc", 70, 35, position))


def test_one_change_that_moves_two_readings_is_said_once():
    """Artur, 2026-12-24: "elbow near the top of its band" and "forearms
    almost flat" were two of five loose lines, and they are one adjustment --
    tilting the extensions up raises the hands and closes the elbow in the
    same move. The gaps to the golden position are grouped by the lever that
    closes them."""
    from app.services.video_analysis.biomechanics.fit_tradeoffs import faster_steps

    gaps = [
        {"field": "trunk_angle_avg", "label": "Trunk angle", "value": 25.1,
         "target": 20.0, "side": "high", "off": 5.1, "unit": "°"},
        {"field": "elbow_angle_avg", "label": "Elbow angle", "value": 92.1,
         "target": 85.0, "side": "high", "off": 7.1, "unit": "°"},
        {"field": "forearm_tilt_avg", "label": "Forearm tilt", "value": 14.0,
         "target": 20.0, "side": "low", "off": 6.0, "unit": "°"},
    ]
    steps = faster_steps(gaps, "triathlon", {"hip_at_tdc": 50.8})
    assert [s["key"] for s in steps] == ["tilt_extensions_up", "lower_bars"]
    assert [g["field"] for g in steps[0]["moves"]] == ["elbow_angle_avg", "forearm_tilt_avg"]
    assert [g["field"] for g in steps[1]["moves"]] == ["trunk_angle_avg"]


def test_the_faster_plan_never_lowers_a_front_end_over_a_closed_hip():
    """The lever's own rule, applied rather than printed: and what is left
    must not undo what came before it -- lengthening the reach flattens the
    torso by OPENING the elbow that step one just closed."""
    from app.services.video_analysis.biomechanics.fit_tradeoffs import faster_steps

    gaps = [
        {"field": "trunk_angle_avg", "label": "Trunk angle", "value": 25.1,
         "target": 20.0, "side": "high", "off": 5.1, "unit": "°"},
        {"field": "elbow_angle_avg", "label": "Elbow angle", "value": 92.1,
         "target": 85.0, "side": "high", "off": 7.1, "unit": "°"},
    ]
    steps = faster_steps(gaps, "triathlon", {"hip_at_tdc": 44.0})   # band starts at 45
    assert [s["key"] for s in steps] == ["tilt_extensions_up"]


def test_the_faster_plan_is_empty_without_gaps_and_off_the_aero_bars():
    from app.services.video_analysis.biomechanics.fit_tradeoffs import faster_steps

    assert faster_steps([], "triathlon", {}) == []
    gaps = [{"field": "forearm_tilt_avg", "label": "Forearm tilt", "value": 19.0,
             "target": 20.0, "side": "low", "off": 1.0, "unit": "°"}]
    # tilting extensions is an aero-bar lever: a rider on the hoods has none
    assert faster_steps(gaps, "road_hoods", {}) == []


def test_a_gap_the_instrument_cannot_see_is_not_a_change_to_make():
    """Artur, 2026-12-24: step one read "Tilt the extensions up 10-20 deg" over
    "Forearm tilt 19.1 -> 20". Nine tenths of a degree is inside the
    instrument's own spread; no fitter can execute it and nothing could
    verify it. And the step's own heading no longer carries a standard amount
    that contradicts the rider's numbers."""
    from app.services.video_analysis.biomechanics.fit_tradeoffs import faster_steps

    small = [{"field": "forearm_tilt_avg", "label": "Forearm tilt", "value": 19.1,
              "target": 20.0, "side": "low", "off": 0.9, "unit": "°"}]
    assert faster_steps(small, "triathlon", {}) == []
    real = [{"field": "elbow_angle_avg", "label": "Elbow angle", "value": 92.1,
             "target": 85.0, "side": "high", "off": 7.1, "unit": "°"}]
    step = faster_steps(real, "triathlon", {})[0]
    assert step["action"] == "Tilt the extensions up"
    assert "10-20" not in step["action"] and "deg" not in step["action"]


def test_the_bigger_gain_is_offered_first():
    """Two changes that each move one reading: the one with more to close."""
    from app.services.video_analysis.biomechanics.fit_tradeoffs import faster_steps

    gaps = [
        {"field": "trunk_angle_avg", "label": "Trunk angle", "value": 25.1,
         "target": 20.0, "side": "high", "off": 5.1, "unit": "°"},
        {"field": "elbow_angle_avg", "label": "Elbow angle", "value": 92.1,
         "target": 85.0, "side": "high", "off": 7.1, "unit": "°"},
    ]
    assert [s["key"] for s in faster_steps(gaps, "triathlon", {"hip_at_tdc": 50.8})] == [
        "tilt_extensions_up", "lower_bars"]
