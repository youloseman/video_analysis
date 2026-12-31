"""Bike photos: the rider found by RTMPose, not by MediaPipe's face finder.

The model file is not in CI, so ``predict`` is a stand-in here; the real model
was measured on 150 hand-marked Kona photos (2026-12-30).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from app.services.video_analysis import photo_analyzer as PA
from app.services.video_analysis.detectors import rider_finder as RF
from app.services.video_analysis.detectors.rtmpose_refiner import BLAZE_FROM_HALPE

W, H = 1200, 800
# A rider heading right: near (right) side chain, in pixels, BlazePose numbers.
RIDER = {12: (700, 250), 14: (740, 400), 16: (860, 350), 24: (450, 330), 26: (590, 480),
         28: (520, 640), 30: (500, 670), 32: (580, 680)}


def _body(shift=(0, 0), scale=1.0, near=0.9, far=0.7, mirror=False):
    """(26, 2) points and scores in RTMPose's own order."""
    k, s = np.zeros((26, 2)), np.full(26, near)
    for b, h in BLAZE_FROM_HALPE.items():
        right = b % 2 == 0
        x, y = RIDER[b if right else b + 1]
        k[h] = (x + (0 if right else 25), y)
        s[h] = near if right else far
    for h in (0, 1, 2, 3, 4, 17):
        k[h] = (800, 200)
    if mirror:
        k[:, 0] = W - k[:, 0]
    return k * scale + np.array(shift, float), s


def _photo():
    return np.zeros((H, W, 3), np.uint8)


@pytest.fixture
def no_wheels(monkeypatch):
    monkeypatch.setattr(RF, "_on_a_bike", lambda *a: False)


def test_the_side_in_view_is_the_side_he_rides_toward(monkeypatch, no_wheels):
    monkeypatch.setattr(RF, "predict", lambda *a: _body())
    assert RF.find_rider(None, _photo())["side"] == "right"
    monkeypatch.setattr(RF, "predict", lambda *a: _body(mirror=True))
    assert RF.find_rider(None, _photo())["side"] == "left"


@pytest.mark.parametrize("near, far, taken", [(0.75, 0.79, "near"), (0.6, 0.9, "far")])
def test_the_far_leg_needs_to_be_much_surer(monkeypatch, no_wheels, near, far, taken):
    # IMG_7151: 0.75 against 0.79 handed the report the far leg. #149: 0.59
    # against 0.89, a twisted rider whose labels came out crossed.
    monkeypatch.setattr(RF, "predict", lambda *a: _body(near=near, far=far))
    knee = RF.find_rider(None, _photo())["points"][26]
    assert knee[0] == RIDER[26][0] + (0 if taken == "near" else 25)


def test_nobody_is_none(monkeypatch, no_wheels):
    monkeypatch.setattr(RF, "predict", lambda *a: _body(near=0.45, far=0.4))
    assert RF.find_rider(None, _photo()) is None


def test_the_person_on_the_bicycle_wins(monkeypatch):
    # The motorbike's cameraman is seen as clearly as the rider.
    rider, other = _body(near=0.80), _body(shift=(700, 0), scale=0.4, near=0.92)
    # Every start on the right half of the frame lands on the other person.
    monkeypatch.setattr(RF, "predict", lambda s, im, box: rider if (box[0] + box[2]) / 2 < 750 else other)
    monkeypatch.setattr(RF, "_on_a_bike", lambda im, pts, side: pts[24][0] < 700)
    got = RF.find_rider(None, _photo())
    assert got["people"] == 2 and got["on_bike"] and got["confidence"] == pytest.approx(0.80)


def test_landmarks_read_and_keep_an_unsure_joint_out(monkeypatch, no_wheels):
    k, s = _body()
    s[BLAZE_FROM_HALPE[16]] = 0.4   # the near wrist is hidden
    s[BLAZE_FROM_HALPE[14]] = 0.6   # the elbow is weak but measured
    monkeypatch.setattr(RF, "predict", lambda *a: (k, s))
    rider = RF.find_rider(None, _photo())
    nl, wl = RF.as_landmarks(rider, W, H)
    assert len(nl) == len(wl) == 33 and all(math.isfinite(p.x) and math.isfinite(p.y) for p in nl)
    assert nl[16].visibility < 0.7 <= nl[14].visibility
    assert PA._detect_camera_side(wl) == "right"
    assert nl[20].visibility == 0.0, "a stand-in hand point is never read"


def test_a_photo_that_cannot_use_it_is_read_the_old_way(monkeypatch, tmp_path):
    from types import SimpleNamespace

    jpg = cv2.imencode(".jpg", _photo())[1].tobytes()
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")

    def use(**kw):
        base = {"photo_finder": True, "rtmpose_sports": ("bike",), "rtmpose_model_path": model}
        monkeypatch.setattr(PA, "settings", SimpleNamespace(**{**base, **kw}))
        return PA._find_rider_pose(jpg)

    assert use(photo_finder=False) is None
    assert use(rtmpose_sports=("run",)) is None
    assert use(rtmpose_model_path=tmp_path / "absent.onnx") is None
    assert use() is None, "a model that will not load must not fail the photo"


def test_an_aero_photo_without_arms_gets_no_score():
    whole = {"knee": 140.0, "trunk": 20.0, "elbow": 85.0, "shoulder": 88.0}
    assert PA._bike_photo_withheld(whole, "triathlon") is None
    for lost in ("elbow", "shoulder"):
        assert PA._bike_photo_withheld({**whole, lost: math.nan}, "triathlon") == "arms_not_measured"
        # On the hoods the arms weigh little and are often behind the bar.
        assert PA._bike_photo_withheld({**whole, lost: math.nan}, "road_hoods") is None
    assert "arms_not_measured" in PA._WITHHELD_MESSAGES


def test_helmet_points_mirror_and_read():
    from app.services.video_analysis.biomechanics.head_silhouette import (
        helmet_from_points,
        helmet_points_from_body,
    )
    right = helmet_points_from_body((0.6, 0.3), (0.35, 0.4), (0.72, 0.25), 1.5)
    left = helmet_points_from_body((0.4, 0.3), (0.65, 0.4), (0.28, 0.25), 1.5)
    for (rx, ry), (lx, ly) in zip(right, left):
        assert rx == pytest.approx(1 - lx) and ry == pytest.approx(ly)
    assert right[0][1] < 0.3 and right[1][1] < 0.25, "both points sit above the joints"
    a = helmet_from_points(right, (0.6, 0.3), (0.35, 0.4), 1.5)
    b = helmet_from_points(left, (0.4, 0.3), (0.65, 0.4), 1.5)
    assert a["value"] == b["value"] and a["check"] is True
    # Cut off by the top of the frame: no reading rather than a low one.
    assert helmet_points_from_body((0.6, 0.12), (0.35, 0.2), (0.72, 0.03), 1.5) is None


def test_the_helmet_points_come_back_signed(monkeypatch, no_wheels):
    from app.services import photo_corrections as PC

    monkeypatch.setattr(RF, "predict", lambda *a: _body())
    rider = RF.find_rider(None, _photo())
    nl, wl = RF.as_landmarks(rider, W, H)
    blob = PC.build_pose_blob(b"x", {"camera_side": "right", "normalized": nl, "world": wl,
                                     "helmet_auto": [[0.4, 0.2], [0.6, 0.1]]}, helmet_points=True)
    assert PC.verify_pose_blob(blob, b"x")["helmet_auto"] == [[0.4, 0.2], [0.6, 0.1]]
    blob["helmet_auto"][0][1] = 0.3
    with pytest.raises(ValueError):
        PC.verify_pose_blob(blob, b"x")


def test_the_outline_is_used_only_for_the_same_rider(monkeypatch, no_wheels):
    monkeypatch.setattr(RF, "predict", lambda *a: _body())
    rider = RF.find_rider(None, _photo())
    nl, _ = RF.as_landmarks(rider, W, H)
    s, h = (11, 23) if rider["side"] == "left" else (12, 24)
    contour = [0.2] * 8
    monkeypatch.setattr(PA, "helmet_above_back", lambda *a: {"value": 18.0})
    monkeypatch.setattr(PA, "detect_pose_in_image",
                        lambda b: {"silhouette_top": contour, "normalized": nl})
    assert PA._outline_of_the_same_rider(b"", nl, s, h, W / H) == contour

    from types import SimpleNamespace
    away = [SimpleNamespace(x=p.x + 0.4, y=p.y) for p in nl]
    monkeypatch.setattr(PA, "detect_pose_in_image",
                        lambda b: {"silhouette_top": contour, "normalized": away})
    assert PA._outline_of_the_same_rider(b"", nl, s, h, W / H) is None

    # A hip off the body does not cost the outline: head and back are still right.
    hip_off = [SimpleNamespace(x=p.x + (0.4 if i in (23, 24) else 0.0), y=p.y)
               for i, p in enumerate(nl)]
    monkeypatch.setattr(PA, "detect_pose_in_image",
                        lambda b: {"silhouette_top": contour, "normalized": hip_off})
    assert PA._outline_of_the_same_rider(b"", nl, s, h, W / H) == contour

    def nobody(_):
        raise ValueError("No body pose detected")
    monkeypatch.setattr(PA, "detect_pose_in_image", nobody)
    assert PA._outline_of_the_same_rider(b"", nl, s, h, W / H) is None
