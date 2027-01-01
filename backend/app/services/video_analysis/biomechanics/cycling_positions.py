"""Cycling position profiles with evidence-based optimal ranges.

Different bike positions have dramatically different optimal angles:
- Road bike on hoods: moderate trunk, bent elbows on brake hoods
- Road bike in drops: more aggressive trunk, still road geometry
- TT/Tri in aero: low trunk, elbows bent on aero pads (~90 deg)
- Triathlon: like TT but slightly more conservative (run preservation)
- Casual/commuter: upright trunk, relaxed arms

Ranges are sourced from Retul fit windows, Bini et al. 2011,
Burt 'Bike Fit' 2014, Fintelman et al. 2015, and wind tunnel studies.

Knee BDC is mostly saddle-height dependent (similar across positions).
Knee TDC varies: TT aero has a more closed hip angle at TDC.
"""

import math
from typing import Any


# ---------------------------------------------------------------------------
# Position-specific optimal angle ranges
# ---------------------------------------------------------------------------

# Positions where a trunk flatter than the comfort band is the GOAL, not a
# fault. Scoring, status classification and the action plan all key off this.
AERO_POSITIONS = frozenset({"tt_aero", "triathlon"})

# On aero bars a shoulder CLOSED past the band is the rider's choice, not a
# fault; one OPENED past it is. Empfield (Slowtwitch, 2007), defining the
# torso-to-upper-arm angle: "there should be a 90 deg angle"; "less than 90
# degrees ... is the personal choice of the athlete"; "an angle more obtuse
# than 90 degrees can become an issue". No source names a number below 80 as a
# target or a fault, and five of fourteen Kona 2026 pros rode 70-77. The band
# stays where the fitters put it (Empfield's 90; BikeFit's "around 90" is a
# road page); below it the penalty is a third
# as steep and the status never goes past amber, on every surface.
#
# Road joined 2026-11-13. The fitters' road number (BikeFit, "around 90"
# between torso and upper arm) measures to the ELBOW, as we do, and is a static
# fit-day number.
# Riding, the elbows bend and the upper arm swings in toward the torso: ten
# race-fit riders on the hoods (upload/landing/test_roadbike) read 65-81, eight
# of them under 80, and the gap to the same angle taken to the wrist grew with
# the elbow bend (+6 deg near-straight arms, +21 at an elbow of 128). Graded at
# the full rate, a bent elbow was marked down twice -- once as the elbow, once
# as the shoulder -- and the most race-like position of the ten scored worst.
# No source names a closed road shoulder as a fault; an OPEN one (over-reach)
# still costs the full rate.
ROAD_POSITIONS = frozenset({"road_hoods", "road_drops"})
SHOULDER_CLOSED_OK_POSITIONS = AERO_POSITIONS | ROAD_POSITIONS
SHOULDER_CLOSED_FORGIVENESS = 3.0

# On the road a trunk LOWER than the band is a racing position, not a fault:
# the hoods band was Retul's recreational 40-55 until 2026-11-22 and is now the
# measured 32-50 (CYCLING_POSITIONS_META), and racers on the hoods ride 30-40. A third of the penalty per degree and amber at most, as for the
# closed shoulder -- unlike aero, it is not free, because a road rider well
# under the band on the hoods may simply be over-reached. Too UPRIGHT keeps the
# full penalty. Added 2026-11-13 with the shoulder rule above: before it, a
# rider at 36 deg on the hoods was marked "needs work" for the trunk while one
# at 31 deg was auto-filed under drops and scored 100 -- lower read better and
# a bit less low read worse.
ROAD_TRUNK_LOW_FORGIVENESS = 3.0
ROAD_TRUNK_LOW_CONCERN = (
    "Lower than the {lo:.0f}-{hi:.0f} deg band -- a racing position, not a "
    "fault, and it costs only a little in the score. Keep it if you can hold it "
    "comfortably, breathe and still see the road; if your neck or lower back "
    "complains, a shorter or higher reach is the usual fix."
)


def trunk_below_road_floor(position: str | None, trunk: float | None) -> bool:
    """True when a road trunk is lower than its band: a third of the penalty,
    amber with :data:`ROAD_TRUNK_LOW_CONCERN` everywhere it is shown."""
    if position not in ROAD_POSITIONS or trunk is None or trunk != trunk:
        return False
    return trunk < CYCLING_POSITIONS[position]["trunk_angle"][0]


def trunk_low_is_amber(position: str | None, trunk: float | None) -> bool:
    """A trunk under its band that every surface shows amber, never red: flatter
    on aero bars (free) or lower on the road (a third of the penalty)."""
    return trunk_below_aero_floor(position, trunk) or trunk_below_road_floor(position, trunk)

# On aero bars a trunk flatter than the band costs NO points and is never
# called a strength either: amber, with this concern, on the photo, the video
# score and tile, the overlay and the fit plan alike. Artur's call
# (2026-10-11): six of fourteen Kona 2026 pros rode under the triathlon floor,
# and they can -- years of conditioning, four-plus hours at a time. Most
# age-groupers cannot, and the evidence says what it costs them: maximal power
# and every physiological variable fall as the torso drops, and a flat back
# changed them significantly against every other position (Fintelman 2015,
# J Sports Sci, n=19 TT riders and triathletes). The band's floor stays where
# it is; under it the rider is told the trade, not marked down for making it.
AERO_TRUNK_LOW_CONCERN = (
    "Flatter than the {lo:.0f}-{hi:.0f} deg band. That is faster through the "
    "air and costs nothing in the score -- but it is the position pros hold for "
    "four-plus hours after years of conditioning; age-group athletes can build "
    "toward it, but a lower torso cuts the power you can make and raises the "
    "cost of making it (Fintelman 2015). Keep it only if you can breathe, push and hold "
    "it late in the race."
)
AERO_TRUNK_LOW_CONCERN_SHORT = "Flatter than the band: faster, if you can hold it and still make power"


def trunk_below_aero_floor(position: str | None, trunk: float | None) -> bool:
    """True when an aero-bar trunk is flatter than its band: no points lost,
    amber with :data:`AERO_TRUNK_LOW_CONCERN` everywhere it is shown."""
    if position not in AERO_POSITIONS or trunk is None or trunk != trunk:
        return False
    return trunk < CYCLING_POSITIONS[position]["trunk_angle"][0]

# Below this a trunk angle stops being "more aero" and becomes a question about
# whether the rider can hold it, breathe and make power for the full event.
# Still not a fit error -- the honest read is a caveat, not "raise your bars".
AERO_TRUNK_EXTREME_DEG = 12.0

# Hip closure below this carries a documented medical risk (iliac artery
# endofibrosis), so it is the point where "closed hip = aero gain" stops being
# true. Scoring must not forgive the low side past it.
HIP_MEDICAL_MIN_DEG = 45.0


# Measured and shown, never graded: no study has measured these angles on that
# position, so any band would be invented. Their band is None in
# CYCLING_POSITIONS and get_cycling_reference; every surface that grades reads
# None as "no band" (the score leaves them out of the rubric, the table and the
# overlay show them neutral).
UNGRADED_NOTE = "no study has measured this angle in the drops: shown, not graded"
UNGRADED_METRICS: dict[str, frozenset[str]] = {
    "road_drops": frozenset({"elbow_angle", "shoulder_angle"}),
}


def is_graded(position: str | None, metric: str) -> bool:
    """False for a metric that is measured but has no band on this position."""
    return metric not in UNGRADED_METRICS.get(position or "road_hoods", frozenset())


# Which reading in ``reference_bands`` a per-frame series is graded against.
# The overlay's keys are side-prefixed and the report's are not, and three
# surfaces have to agree on the pairing: the evidence behind a band
# (band_evidence.EVIDENCE is keyed by the report's name), a fitter's own band
# on the Workbench board, and the timeline the board reads. Kept here, with the
# bands themselves, rather than guessed from a key's suffix in three places.
BAND_FIELD_FOR_SERIES: dict[str, str] = {
    "knee": "knee_at_bdc",
    "hip": "hip_at_tdc",
    "trunk_angle": "trunk_angle_avg",
    "elbow": "elbow_angle_avg",
    "shoulder": "shoulder_angle_avg",
    "forearm_tilt": "forearm_tilt_avg",
}


def band_field_for(series_key: str) -> str | None:
    """``"left_knee"`` -> ``"knee_at_bdc"``, or None when there is no pairing."""
    key = str(series_key or "")
    for prefix in ("left_", "right_"):
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    return BAND_FIELD_FOR_SERIES.get(key)


# Road bands re-read against measured riders on 2026-11-22 (Artur asked for
# the studies, not the fitters): docs/research/road-fit-bands-2026-11-22.md.
# Trunk, shoulder and elbow moved; the knee band stays until the marker study
# (the model reads the knee ~9 deg off Retul markers, flapp-hip-convention-gap);
# the hip band has no study in this definition and is fitter guidance.
CYCLING_POSITIONS: dict[str, dict[str, Any]] = {
    "road_hoods": {
        "label": "Road - Hoods",
        "category": "road",
        "trunk_angle": (32, 50),        # measured trained riders 37-42; see META
        "elbow_angle": (145, 170),      # measured 145-161, static and riding; see META
        "knee_at_bdc": (135, 145),      # Retul: 35-45 deg extension = 135-145 internal
        "knee_at_tdc": (65, 75),        # Retul fit window
        "hip_angle_max": (55, 65),      # avg hip angle (above optimal = comfort/OK)
        "hip_at_tdc": (55, 70),         # hip angle at top of stroke (closed)
        "hip_at_bdc": (100, 120),       # hip angle at bottom of stroke (open)
        "shoulder_angle": (70, 90),     # measured 76-78 in this convention; see META
        "forearm_tilt": (5, 20),
        "head_alignment": (50, 100),    # less critical on road
        "pelvic_ratio": (1.5, 3.5),
    },
    "road_drops": {
        "label": "Road - Drops",
        "category": "road",
        "trunk_angle": (22, 38),        # measured 8-10 deg under the hoods; see META
        # No study has measured the elbow or the shoulder in the drops: the two
        # bands here were made up (the shoulder one "derived" from the hoods).
        # Shown, not graded -- see UNGRADED_METRICS.
        "elbow_angle": None,
        "knee_at_bdc": (135, 145),      # Retul; Bini et al. 2011
        "knee_at_tdc": (65, 75),        # Retul fit window
        "hip_angle_max": (50, 65),      # avg hip angle in drops (above = OK)
        "hip_at_tdc": (52, 68),
        "hip_at_bdc": (95, 118),
        "shoulder_angle": None,
        "forearm_tilt": (0, 15),
        "head_alignment": (60, 100),
        "pelvic_ratio": (1.8, 3.5),
    },
    "tt_aero": {
        "label": "TT - Aero",
        "category": "tt",
        # Upper end 30 -> 25 (Artur, 2026-10-13): a rider sitting up at 29 deg
        # on a TT bike read "in range" and scored 98. See META for why 25.
        "trunk_angle": (15, 25),        # Kona 2026 pros median 22; see META
        # 75-110 -> 70-95 (Artur, 2026-12-11): the old band called 7 of the
        # 32 Kona pros too closed and let an open 105 through; see META.
        "elbow_angle": (70, 95),        # Kona 2026 pros median 83, middle half 78-88
        "knee_at_bdc": (138, 145),      # Retul TT/Tri: 37-42 deg extension
        "knee_at_tdc": (60, 72),        # more closed hip angle in aero
        "hip_angle_max": (35, 55),      # TT avg hip angle; above 55 = comfort/OK
        "hip_at_tdc": (42, 60),         # aggressive closed hip at TDC
        "hip_at_bdc": (85, 110),        # open hip at BDC
        "shoulder_angle": (80, 100),    # fitters ~90 (Empfield); no study sets it
        # Floor 5 -> 15 (Artur, 2026-12-11): a flat forearm read as good as the
        # pros' 24. 15 sits under the Kona age groupers (~21) by more than the
        # reading's own spread. Two of the 79 pros ride under it (9 and 13
        # deg, the 80-rider field, 2026-12-30); the floor was not moved.
        "forearm_tilt": (15, 30),       # UCI pad cap 30 deg (2023); see META
        "head_alignment": (75, 100),    # head tuck saves ~4.6% drag
        "pelvic_ratio": (2.0, 4.0),    # forward rotation enables aero
    },
    "triathlon": {
        "label": "Triathlon - Aero",
        "category": "tt",
        "trunk_angle": (20, 25),        # ~25 recommended as the upper end; Kona pros 19-24
        "elbow_angle": (70, 95),        # same pad setup as TT; see META
        "knee_at_bdc": (138, 145),      # Retul TT/Tri fit window
        "knee_at_tdc": (60, 72),
        "hip_angle_max": (40, 55),      # tri avg hip; more conservative min for run
        "hip_at_tdc": (45, 62),
        "hip_at_bdc": (88, 112),
        "shoulder_angle": (80, 105),
        "forearm_tilt": (15, 35),       # no tilt rule in triathlon; 30 = UCI cap, marked; see META
        "head_alignment": (70, 100),
        "pelvic_ratio": (2.0, 4.0),
    },
    "casual": {
        "label": "Casual / Commuter",
        "category": "casual",
        "trunk_angle": (45, 60),        # very upright, comfort focus
        "elbow_angle": (130, 165),      # nearly straight, relaxed
        "knee_at_bdc": (135, 150),      # wider window for casual
        "knee_at_tdc": (60, 80),
        "hip_angle_max": (65, 85),      # casual: wide open, comfort focus
        "hip_at_tdc": (68, 88),
        "hip_at_bdc": (110, 138),
        "shoulder_angle": (100, 140),
        "forearm_tilt": (-5, 15),
        "head_alignment": (40, 100),
        "pelvic_ratio": (1.5, 3.5),
    },
}


# ---------------------------------------------------------------------------
# Evidence metadata: sources, warning thresholds, medical risks
# Parallel dict keyed by position, then by metric name.
# ---------------------------------------------------------------------------

CYCLING_POSITIONS_META: dict[str, dict[str, dict[str, Any]]] = {
    "road_hoods": {
        "trunk_angle": {
            # Hip-shoulder line from horizontal, measured on the hoods: trained
            # riders 37-42 in three datasets (~108 riders). The old 40-55 was
            # Retul's recreational norm, and 55 had no measurement behind it.
            # The top stays at 50, not the 47 the data alone gives, so a
            # recreational rider (42 +/- 4) is not told to get lower.
            "source": (
                "Skovereng 2020 PLoS ONE (pros 38, recreational 42, 3D); "
                "Jongerius 2022 J Biomech (road group of 55 club riders, 42); "
                "Bini, Hume & Croft 2014 (competitive 37-38, recreational 41-43)"
            ),
            "warning_low": 27,
            "warning_high": 55,
        },
        "elbow_angle": {
            # Included angle on the hoods: 157-161 +/- 8 standing on the bike
            # (n=50, n=19), 145-149 riding (3D), bending more with effort.
            # Mostly one lab (Holliday/Swart), male riders.
            "source": (
                "Holliday & Swart 2021 (n=50, 161 +/- 8); Holliday 2017 (n=19, "
                "157 static, 145 riding); Holliday 2019 (n=17, 3D, 137-149); "
                "Bouillod 2016 (n=3, 158)"
            ),
            "warning_low": 140,
            "warning_high": 175,
        },
        "knee_at_bdc": {
            "source": "Retul fit window; Burt 'Bike Fit' 2014",
            "warning_low": 130,
            "warning_high": 150,
            "note": "Read while pedalling the knee is ~8 deg MORE bent than the static fit-day reading (Bini & Hume 2016: 142 vs 150)",
        },
        "knee_at_tdc": {
            "source": "Retul fit window",
        },
        "hip_angle_max": {
            # No study measures the hip as shoulder-hip-knee at the top of the
            # stroke; the band is fitter guidance, and is labelled so.
            "source": "Fitter guidance (Burt 'Bike Fit' 2014: 55-65); no study measures this angle",
            "warning_low": 50,
            "note": "ASYMMETRIC: above optimal = comfort (OK). Below optimal = closed hip (risk).",
        },
        "shoulder_angle": {
            # Checked against sources on 2026-09-18. Fitters converge on the
            # torso-to-upper-arm angle at the shoulder being ABOUT 90 on the
            # hoods: BikeFit "around 90 degrees" (bikefit.com, handlebar
            # adjustments; BikeDynamics' 85-90 page dropped 2026-11-22, its
            # HTTPS certificate is broken), and
            # one approach at 90-100. The band this replaced was 90-120 --
            # its FLOOR sat on the textbook value and it ran 30 deg above it,
            # so every road clip in the repo failed it (73-88 measured) while
            # the same rider's TT clips passed their own sourced band. One
            # study of 50 trained cyclists reports a shoulder angle of 112 +/- 7
            # "as a true clinical joint" (Sports Med Health Sci 2021); as
            # clinical flexion from arm-at-side that is 68 in this convention
            # and the rider is inside it, as an included angle it is not --
            # the paper's definition could not be checked, so it is recorded
            # and not used.
            # 2026-11-22: it was checked. That 112 is the humerus against the
            # T1-T4 thoracic spine (inclinometer, paper appendix), as is the
            # same lab's 103-115 against C7-T5 (2017, 2019) -- not the
            # hip-shoulder line, and not convertible. The two studies that
            # measured this convention read 76-78: Bouillod 2016 (Vicon, n=3,
            # 77.7 +/- 4.5) and Branco 2022 (Retul, n=10 amateurs, 76.2 +/- 6.4,
            # 65-88). The fitters' 85-90 is a static fit-day number. Band
            # 80-100 -> 70-90. Weak evidence: thirteen riders.
            "source": (
                "Bouillod 2016 icSPORTS (n=3, 77.7); Branco 2022 J Sci Cycling "
                "(n=10, 76.2, 65-88); fitters ~90 static (BikeFit 2019)"
            ),
            "warning_low": 65,
            "warning_high": 98,
            "note": "The angle at the shoulder between torso and upper arm. Less critical than the knee; a closed reading usually means a short reach.",
        },
    },
    "road_drops": {
        "trunk_angle": {
            # One 3D study gives hoods and drops for the same riders: the drops
            # read 8-10 deg under the hoods (pros 28 +/- 4, recreational
            # 34 +/- 4). The band is the hoods band moved down by that much.
            "source": "Skovereng 2020 PLoS ONE (drops: pros 28, recreational 34, n=18, 3D)",
            "warning_low": 17,
            "warning_high": 43,
        },
        "elbow_angle": {
            "source": UNGRADED_NOTE,
        },
        "knee_at_bdc": {
            "source": "Retul fit window; Bini et al. 2011",
            "warning_low": 130,
            "warning_high": 150,
        },
        "hip_angle_max": {
            "source": "Fitter guidance (Burt 'Bike Fit' 2014), a little more closed in the drops; no study measures this angle",
            "warning_low": 45,
            "note": "ASYMMETRIC: above optimal = comfort (OK). Below optimal = closed hip.",
        },
        "shoulder_angle": {
            # Was the hoods band shifted down ~10 deg -- derived, never
            # measured. No study measures it in the drops (2026-11-22).
            "source": UNGRADED_NOTE,
        },
    },
    "tt_aero": {
        "trunk_angle": {
            "source": (
                "Fintelman 2014 J Biomech (19 riders): a fully flat torso is not "
                "optimal, power falls faster than drag; upper end 25: "
                "Kona 2026 pro field (80 riders) median 22, middle half 19-24, max 29"
            ),
            "warning_low": 10,
            "warning_high": 35,
        },
        "elbow_angle": {
            "source": (
                "Kona 2026 pro field (80 riders): median 83, middle half 78-88, "
                "range 66-108; fitters set the elbow near 90 on the pads"
            ),
            "note": (
                "70-95: the pros' range less its two most open readings. A more "
                "open elbow means the pads sit far back or low under a rider "
                "who has sat up; hands up and forward close it."
            ),
        },
        "knee_at_bdc": {
            "source": "Retul TT/Triathlon fit window",
            "warning_low": 133,
            "warning_high": 148,
            "note": "Read while pedalling the knee is ~8 deg MORE bent than the static fit-day reading (Bini & Hume 2016: 142 vs 150)",
        },
        "hip_angle_max": {
            "source": "Retul TT fit window; Fintelman et al. 2015",
            "warning_low": 30,
            "note": "ASYMMETRIC: above optimal = comfort (OK). Below 45 = medical risk.",
            "medical_warning": (
                "Hip angle <45 deg carries risk of iliac artery endofibrosis. "
                "Monitor for sudden power loss or leg numbness during hard efforts."
            ),
        },
        "shoulder_angle": {
            # Was "Wind tunnel: surplus power 88.9-105.3 deg" -- not in
            # Fintelman 2014 (the abstract has no shoulder range), unconfirmed
            # anywhere else (link check, 2026-11-22). Fitter guidance only.
            "source": (
                "Fitter guidance: Empfield 2007 (Slowtwitch), about 90 deg, below "
                "is the athlete's choice, above can become an issue; no study sets it"
            ),
            "note": (
                "Elbow directly below shoulder (~90 deg) provides skeletal support. "
                "Closed past the band: amber, a third of the penalty "
                "(Empfield 2007; SHOULDER_CLOSED_OK_POSITIONS)."
            ),
        },
"forearm_tilt": {
            "source": (
                "UCI (in force 1 Jan 2023): forearm-support inclination cap raised "
                "from 15 to 30 deg; Maddocks & Walker 2025 (Sports Eng 28:11, CFD, "
                "one rider, bike left out): high hands with narrow elbows cut drag "
                "area 7.7%, at ~35 deg (past the cap) 11.2%; "
                "Steinmetz 2024 (Slowtwitch): Kona pros add 10-20 deg of bar tilt"
            ),
            "note": (
                "Ceiling 30 = the UCI pad cap. No source we checked shows tilt "
                "hurting inside the cap; the gain is rider-specific and tied to "
                "elbow width. Kona 2026 pros: median 24, half above 24, only "
                "two of 79 under 15 -- the floor 15 leaves the flat forearm of "
                "a few years ago just outside."
            ),
        },
        "pelvic_ratio": {
            "source": "Pelvic rotation studies",
            "note": "Forward rotation allows low trunk while keeping hip open.",
        },
        "head_alignment": {
            "source": "Track testing: head tuck saves ~4.6% drag (~4.17s over pursuit distance)",
        },
    },
    "triathlon": {
        "forearm_tilt": {
            "source": (
                "IRONMAN 2026 Competition Rules: no limit on forearm-support tilt "
                "(only: extensions not past the front wheel). UCI's 30 deg cap is a "
                "time-trial rule. Maddocks & Walker 2025 (Sports Eng 28:11, CFD, "
                "one rider, bike left out): high hands with narrow elbows cut drag "
                "area 7.7%, at ~35 deg 11.2%; Kona 2026 pros rode up to 42"
            ),
            "note": (
                "Ceiling 35 (Artur, 2026-12-12): 30 was the UCI cap and graded a "
                "legal triathlon setup down. The client marks 30 on the band as "
                "the UCI cap, so a rider who also races UCI time trials sees it. "
                "Floor 15 as for TT."
            ),
        },
        "shoulder_angle": {
            "source": (
                "Fitter guidance: Empfield 2007 (Slowtwitch), about 90 deg, below "
                "is the athlete's choice, above can become an issue; no study sets it"
            ),
            "note": "Closed past the band: amber, a third of the penalty (SHOULDER_CLOSED_OK_POSITIONS).",
        },
        "trunk_angle": {
            "source": (
                "Triathlon position norms: ~25 deg recommended as the upper end; "
                "Kona 2026 pro field (80 riders): median 22, middle half 19-24, max 29"
            ),
            "note": (
                "Upper end 30 -> 25 (Artur, 2026-10-13). At 30 a rider sitting up on "
                "a tri bike like a road bike (29 deg, above every Kona pro) read "
                "'in range' and scored 98. 26-28 is amber, above 28 costs points."
            ),
            "warning_low": 15,
            "warning_high": 35,
        },
        "hip_angle_max": {
            "source": "Retul; adjusted for triathlon (run preservation)",
            "warning_low": 35,
            "note": "ASYMMETRIC: above optimal = comfort (OK). Below 45 = medical risk. More conservative than TT for run.",
            "medical_warning": (
                "Hip angle <45 deg carries risk of iliac artery endofibrosis. "
                "Monitor for sudden power loss or leg numbness during hard efforts."
            ),
        },
        "knee_at_bdc": {
            "source": "Retul TT/Triathlon fit window",
            "warning_low": 133,
            "warning_high": 148,
        },
    },
    "casual": {
        "trunk_angle": {
            "source": "Recreational/commuter norms",
            "warning_high": 65,
        },
        "knee_at_bdc": {
            "source": "Retul; Burt 'Bike Fit'",
            "warning_low": 130,
            "warning_high": 155,
        },
    },
}


# ---------------------------------------------------------------------------
# Public API: range lookups
# ---------------------------------------------------------------------------

# How far above its band the knee at BDC may read, on a clip filmed with the
# chainring away from the camera, before it counts as high. Measured 2026-11-06 on
# four same-session pairs: MediaPipe reads these clips 151-153 where RTMPose reads
# 144-148, while on the chainring side the two agree within a degree. Without this,
# all four were told to lower a saddle the better model puts about in range. Nine
# because 145 + 9 clears the highest of those readings (153.5). Goes when the
# detector changes: it is a margin for one model's error, not a fact about knees.
# It does not apply to a clip RTMPose measured (detectors/rtmpose_refiner.py):
# through the real pipeline on the same four pairs the gap fell from -9.2 to
# -2.5 deg (2026-11-07), the non-drive knees reading 144-148. A result with no
# detector stamp predates the switch and was MediaPipe alone.
NON_DRIVE_KNEE_MARGIN_DEG = 9.0
NON_DRIVE_KNEE_NOTE = (
    "The top of this range is 9 degrees wider on this clip: filmed with the chainring "
    "away from the camera, the knee at the bottom of the stroke reads several degrees "
    "high, so a reading in the extra 9 is no reason to move the saddle."
)


def measured_by_rtmpose(pose_detector: str | None) -> bool:
    """Whether a clip's body joints were placed by RTMPose."""
    return bool(pose_detector) and "rtmpose" in str(pose_detector)


def pose_detector_of(summary: dict[str, Any] | None) -> str | None:
    """The detector a video summary was measured with (runner stamps both)."""
    s = summary or {}
    return s.get("pose_detector") or (s.get("sampling") or {}).get("pose_detector")


def knee_bdc_high_margin(camera_side: str | None, pose_detector: str | None = None) -> float:
    """Extra room above the knee-at-BDC band for this clip's side. ``both`` is a
    merged session, whose knee does not come from one side's reading. None on a
    clip RTMPose measured: the margin is MediaPipe's error, not the knee's."""
    if measured_by_rtmpose(pose_detector):
        return 0.0
    return NON_DRIVE_KNEE_MARGIN_DEG if camera_side == "left" else 0.0


# How much the knee at the bottom of the stroke may differ from one pedal stroke
# to the next before the clip's reading of it is not trusted. A rider's real
# stroke-to-stroke difference is a degree or two; a tracker that swaps or loses
# the leg on some strokes reads 20 deg apart (IMG_5577 before 7474849:
# 120-141 deg over eight strokes, "raise the saddle 43 mm"). Measured robustly,
# because one bad stroke in ten does not move the median the report prints
# (IMG_5571: nine strokes at 143-144, one at 128.5; plain SD 4.6, median right):
#  - spread: 1.4826 x the median absolute deviation, a standard deviation that
#    one or two wild strokes do not inflate;
#  - off share: the share of strokes more than KNEE_BDC_OFF_DEG from the median.
# Either past its limit and the reading is unsteady: no saddle verdict, no
# millimetres, no score (legs_unread.py), and "film again".
# The spread counts only with at least one stroke past KNEE_BDC_OFF_DEG. On nine
# strokes in two loose groups the median deviation jumps on nothing: one ride
# (saddle +4 cm, every stroke 162-172 deg) read 1.6, 2.4, 3.8 and 4.6 over four
# encodes of the same clip, and at 4.6 lost "lower the saddle" (2026-12-17). A
# swapped leg is some 20 deg away, so a clip with no stroke past 8 has none: all
# sixteen unsteady clips on production had one.
# Thresholds from 37 bike clips in upload/ (2026-11-09), see KNEE_BDC_* below.
KNEE_BDC_OFF_DEG = 8.0
KNEE_BDC_SPREAD_MAX_DEG = 4.0
KNEE_BDC_OFF_SHARE_MAX = 0.34
KNEE_BDC_MIN_STROKES = 4


def knee_bdc_steadiness(values: list[float] | None) -> dict[str, Any] | None:
    """Spread, off share and the verdict for the per-stroke knee-at-BDC peaks,
    or None with too few strokes to say."""
    import numpy as np

    vals = [float(v) for v in (values or []) if v is not None and np.isfinite(v)]
    if len(vals) < KNEE_BDC_MIN_STROKES:
        return None
    arr = np.asarray(vals)
    med = float(np.median(arr))
    spread = 1.4826 * float(np.median(np.abs(arr - med)))
    off = float(np.mean(np.abs(arr - med) > KNEE_BDC_OFF_DEG))
    return {
        "spread_deg": round(spread, 1),
        "off_share": round(off, 2),
        "strokes": len(vals),
        "range_deg": [round(float(arr.min()), 1), round(float(arr.max()), 1)],
        "unsteady": (spread > KNEE_BDC_SPREAD_MAX_DEG and off > 0) or off >= KNEE_BDC_OFF_SHARE_MAX,
    }


def knee_bdc_unsteady(summary: dict[str, Any] | None) -> bool:
    """Whether a bike summary's knee at the bottom of the stroke is unsteady."""
    diag = ((summary or {}).get("diagnostics") or {}).get("bdc_tdc") or {}
    return bool((diag.get("steadiness") or {}).get("unsteady"))


# The saddle verdict is a step: "acceptable" a hair inside the edge, "too high"
# a hair past it, and the saddle_fit component used to jump 75 -> 40 with it.
# The same clip measured 150.0 on one machine and 149.75 on Railway (float drift
# between CPUs, 2026-11-07) and flipped verdict, issue and 2 points of score.
# So: "too high/low" only when the knee is clearly past the edge, and the
# score crosses every edge on a ramp of this half-width instead of a step.
SADDLE_VERDICT_DEADBAND_DEG = 1.0
SADDLE_EDGE_MARGIN_DEG = 5.0


def saddle_verdict(knee: float, opt_min: float, opt_max: float,
                   high_margin: float = SADDLE_EDGE_MARGIN_DEG) -> str:
    """optimal / acceptable / too_low / too_high for a knee angle at BDC.

    ``high_margin`` is how far above the band "too high" starts (at least
    SADDLE_EDGE_MARGIN_DEG; wider for the non-drive side, see
    knee_bdc_high_margin). Within SADDLE_VERDICT_DEADBAND_DEG past either edge
    the milder verdict stands.
    """
    db = SADDLE_VERDICT_DEADBAND_DEG
    if knee < opt_min - SADDLE_EDGE_MARGIN_DEG - db:
        return "too_low"
    if knee > opt_max + max(SADDLE_EDGE_MARGIN_DEG, high_margin) + db:
        return "too_high"
    if opt_min <= knee <= opt_max:
        return "optimal"
    return "acceptable"


def saddle_fit_score(knee: float, opt_min: float, opt_max: float,
                     high_margin: float = SADDLE_EDGE_MARGIN_DEG) -> float:
    """The saddle_fit component, continuous and in step with saddle_verdict.

    100 in the band ("optimal"), 75 between the band and the too-low/too-high
    edge ("acceptable"), 40 once saddle_verdict says too low/high. The steps
    are linear ramps 2 x SADDLE_VERDICT_DEADBAND_DEG wide: from the band edge
    outwards, and centred on the too-low/too-high edge so they reach 40 exactly
    where the verdict turns. A few tenths of a degree now move this component by
    a few points, not 35.
    """
    db = SADDLE_VERDICT_DEADBAND_DEG
    if opt_min <= knee <= opt_max:
        return 100.0
    if knee > opt_max:
        out, edge = knee - opt_max, max(SADDLE_EDGE_MARGIN_DEG, high_margin)
    else:
        out, edge = opt_min - knee, SADDLE_EDGE_MARGIN_DEG

    def clip01(x: float) -> float:
        return min(max(x, 0.0), 1.0)

    return 100.0 - 25.0 * clip01(out / (2 * db)) - 35.0 * clip01((out - edge + db) / (2 * db))


def knee_bdc_band(position: str | None, camera_side: str | None = None,
                  pose_detector: str | None = None) -> tuple[float, float]:
    """The knee-at-BDC band this clip is graded against."""
    lo, hi = get_cycling_reference(position)["knee_at_bdc"]
    return lo, hi + knee_bdc_high_margin(camera_side, pose_detector)


def get_cycling_reference(position: str | None = None) -> dict[str, tuple[float, float]]:
    """Get optimal ranges for a cycling position.

    Falls back to road_hoods if position is None or invalid.
    Returns dict matching CYCLING_REFERENCE format from sport_configs.py.
    """
    pos = CYCLING_POSITIONS.get(position or "road_hoods", CYCLING_POSITIONS["road_hoods"])
    return {
        "knee_at_bdc": pos["knee_at_bdc"],
        "knee_at_tdc": pos["knee_at_tdc"],
        "trunk_angle": pos["trunk_angle"],
        "elbow_angle": pos["elbow_angle"],
        "hip_angle_max": pos["hip_angle_max"],
        "hip_at_bdc": pos["hip_at_bdc"],
        "hip_at_tdc": pos["hip_at_tdc"],
        "shoulder_angle": pos["shoulder_angle"],
        "forearm_tilt": pos["forearm_tilt"],
        "head_alignment": pos["head_alignment"],
        "pelvic_ratio": pos["pelvic_ratio"],
    }


def get_position_label(position: str | None) -> str:
    """Get display label for a cycling position."""
    if position and position in CYCLING_POSITIONS:
        return CYCLING_POSITIONS[position]["label"]
    return "Road - Hoods"


def is_valid_position(position: str | None) -> bool:
    """Check if a cycling position string is valid."""
    return position is not None and position in CYCLING_POSITIONS


def get_position_meta(position: str | None, metric: str) -> dict[str, Any]:
    """Get evidence metadata for a specific metric in a position.

    Returns empty dict if no metadata is available.
    """
    pos_meta = CYCLING_POSITIONS_META.get(position or "road_hoods", {})
    return pos_meta.get(metric, {})


# ---------------------------------------------------------------------------
# Auto-detection: resolve cycling config from measured metrics
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Medical warnings based on measured metrics + position
# ---------------------------------------------------------------------------

def get_medical_warnings(
    position: str | None,
    metrics: dict[str, Any],
) -> list[dict[str, str]]:
    """Check measured metrics against medical risk thresholds.

    Returns list of warning dicts with type, message, source.
    """
    warnings: list[dict[str, str]] = []
    pos = position or "road_hoods"
    category = CYCLING_POSITIONS.get(pos, {}).get("category", "road")

    # Hip angle closure risk (primarily TT/triathlon). The closed hip is the
    # value at the top of the stroke; the older keys are kept for callers
    # that still pass them.
    hip_min = metrics.get("hip_at_tdc")
    if hip_min is None:
        hip_min = metrics.get("hip_angle_min")
    if hip_min is None:
        hip_min = metrics.get("hip_angle_max")

    if hip_min is not None and hip_min < HIP_MEDICAL_MIN_DEG and category == "tt":
        meta = get_position_meta(pos, "hip_angle_max")
        warnings.append({
            "type": "iliac_artery_risk",
            "message": meta.get(
                "medical_warning",
                "Hip angle <45 deg carries risk of iliac artery endofibrosis. "
                "Monitor for sudden power loss or leg numbness.",
            ),
            "source": "Burt 'Bike Fit'; Fintelman et al. 2015",
        })

    # Extreme trunk angle. NOT a fit error in an aero position -- the number
    # itself is aerodynamically ideal. What is genuinely open is whether the
    # rider can sustain it, so the warning is worded as a caveat, not a fix.
    trunk = metrics.get("trunk_angle_avg", 0)
    if trunk > 0 and trunk < AERO_TRUNK_EXTREME_DEG and category == "tt":
        warnings.append({
            "type": "extreme_trunk",
            "message": (
                f"Trunk angle {trunk:.0f} deg is extremely aggressive. "
                "Aerodynamically this is as good as it gets -- the open "
                "question is sustainability: breathing, power and holding the "
                "tuck for the full event. Judge it late in a long ride, not "
                "on the number."
            ),
            "source": "Track cycling research; positional drift studies",
        })

    return warnings


# ---------------------------------------------------------------------------
# Position archetype classification (Steinmetz framework)
# ---------------------------------------------------------------------------

_ARCHETYPE_INFO: dict[str, dict[str, str]] = {
    "bar_chaser": {
        "label": "Bar Chaser",
        "description": (
            "Your position pattern is compact: you tend to keep your "
            "shoulder angle tight and may shift forward on the saddle to "
            "reach the bars. This can work well but watch for closed hip "
            "angles at the top of the pedal stroke."
        ),
    },
    "saddle_chaser": {
        "label": "Saddle Chaser",
        "description": (
            "Your position is extended: you stay anchored on the saddle "
            "with open shoulder and arm angles. This superman style can "
            "be very aero but ensure you feel stable on the front end."
        ),
    },
    "balanced": {
        "label": "Balanced",
        "description": (
            "Your position shows a good balance between reach and "
            "compactness. This is similar to what we see in athletes like "
            "Magnus Ditlev and Sam Laidlow, effective all-day aero "
            "positions."
        ),
    },
}


def detect_position_archetype(
    shoulder_angle: float,
    elbow_angle: float,
    trunk_angle: float,
    hip_angle: float,
    cycling_position: str | None = None,
) -> dict[str, Any] | None:
    """Classify rider as bar_chaser, saddle_chaser, or balanced.

    Based on Mat Steinmetz's archetype framework:
    - Bar chasers preserve shoulder angle, shift forward on saddle
    - Saddle chasers stay seated, extend arm/shoulder angles (superman)
    - Balanced riders have good reach/compactness equilibrium

    Returns dict with type/label/confidence/description (the app shows the
    label, the coach reads the description; a per-archetype "recommendation"
    shipped in the JSON and was read by nothing, dropped 2026-12-01),
    or None if inputs are insufficient or confidence is too low.
    """
    # Guard: need valid angle measurements
    for val in (shoulder_angle, elbow_angle, trunk_angle, hip_angle):
        if val == 0 or (isinstance(val, float) and math.isnan(val)):
            return None

    # Get position-specific optimal ranges for normalization
    pos = CYCLING_POSITIONS.get(
        cycling_position or "road_hoods", CYCLING_POSITIONS["road_hoods"],
    )
    # Read against the position's bands: with none (the drops elbow and
    # shoulder, UNGRADED_METRICS) there is nothing to read it against.
    if not pos["shoulder_angle"] or not pos["elbow_angle"]:
        return None
    sh_min, sh_max = pos["shoulder_angle"]
    el_min, el_max = pos["elbow_angle"]

    # Normalize each angle relative to the position's optimal range
    # 0 = at lower bound (compact), 1 = at upper bound (extended)
    sh_range = max(1, sh_max - sh_min)
    el_range = max(1, el_max - el_min)

    sh_norm = (shoulder_angle - sh_min) / sh_range
    el_norm = (elbow_angle - el_min) / el_range
    hip_norm = (hip_angle - 35) / 35  # general hip range 35-70 deg

    # Weighted extension score (0 = very compact, 1 = very extended)
    extension_score = (
        sh_norm * 0.4
        + el_norm * 0.3
        + hip_norm * 0.3
    )
    extension_score = max(0.0, min(1.0, extension_score))

    if extension_score < 0.35:
        archetype = "bar_chaser"
        # Further from center = more confident it's bar_chaser
        confidence = round((0.5 - extension_score) * 2, 2)
    elif extension_score > 0.65:
        archetype = "saddle_chaser"
        # Further from center = more confident it's saddle_chaser
        confidence = round((extension_score - 0.5) * 2, 2)
    else:
        archetype = "balanced"
        # Closer to center = more confident it's balanced
        confidence = round(1.0 - abs(extension_score - 0.5) * 2 / 0.3, 2)
        confidence = max(0.0, min(1.0, confidence))

    # Don't report if too uncertain
    if confidence < 0.3:
        return None

    info = _ARCHETYPE_INFO[archetype]
    return {
        "type": archetype,
        "label": info["label"],
        "confidence": confidence,
        "extension_score": round(extension_score, 3),
        "description": info["description"],
    }
