"""The rescue pass for bike clips MediaPipe loses (detectors/rider_track.py)."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.services.video_analysis import runner
from app.services.video_analysis.detectors import rider_finder as RF
from app.services.video_analysis.detectors import rider_track as RT
from app.services.video_analysis.detectors.base import DetectorConfig
from tests.test_rider_finder import H, W, _body, _photo

CFG = DetectorConfig("bike", None, 0.0, 0.0, 0.0)


@pytest.fixture(autouse=True)
def no_wheels(monkeypatch):
    monkeypatch.setattr(RF, "_on_a_bike", lambda *a: False)


def _sees(monkeypatch, fn):
    monkeypatch.setattr(RF, "predict", fn)
    monkeypatch.setattr(RT, "predict", fn)


def _record(i, shift=0.0, hip_shift=0.0, leg=0.9):
    pts, scores, side = RF.named_points(*_body())
    rider = {"points": pts, "scores": scores, "side": side, "torso": 300.0}
    lms, _ = RF.as_landmarks(rider, W, H)
    lms = [SimpleNamespace(x=p.x + shift + (hip_shift if k in (23, 24) else 0), y=p.y,
                           visibility=leg if k in (25, 26, 27, 28) else 0.9)
           for k, p in enumerate(lms)]
    return {"frame_idx": i, "normalized_landmarks": lms}


def _probes(n=20):
    ok, jpeg = cv2.imencode(".jpg", _photo())
    assert ok
    return [(i, jpeg.tobytes()) for i in range(n)]


def test_he_is_searched_for_once_and_then_followed(monkeypatch):
    _sees(monkeypatch, lambda *a: _body())
    t = RT.RiderTracker(CFG, None)
    frames = [t.detect(_photo(), i * 33) for i in range(5)]
    assert all(f is not None for f in frames) and t.searches == 1


def test_the_hidden_leg_is_handed_on_as_unsure(monkeypatch):
    # FB-02: handed on as sure, the leg-identity step traded the legs.
    _sees(monkeypatch, lambda *a: _body(far=0.9))
    out = RT.RiderTracker(CFG, None).detect(_photo(), 0).normalized_landmarks
    assert all(out[i].visibility >= 0.7 for i in (12, 24, 26, 28))
    assert all(out[i].visibility <= RT.HIDDEN_LEG_VISIBILITY for i in (25, 27))


def test_an_empty_road_is_not_searched_on_every_frame(monkeypatch):
    _sees(monkeypatch, lambda *a: _body(near=0.3, far=0.3))
    t = RT.RiderTracker(CFG, None)
    assert [t.detect(_photo(), i) for i in range(RT.SEARCH_EVERY)] == [None] * RT.SEARCH_EVERY
    assert t.searches == 1


def test_a_clip_that_reads_is_left_alone(monkeypatch):
    _sees(monkeypatch, lambda *a: _body())
    got = RT.rider_lost(None, _probes(), [_record(i) for i in range(20)])
    assert got == {"checked": 20, "seen": 20, "off": 0, "unread": 0, "lost": False}


@pytest.mark.parametrize("frames", [
    [], [_record(i) for i in range(10)],                    # no skeleton on some frames
    [_record(i, shift=0.3) for i in range(20)],             # somewhere else
    [_record(i, hip_shift=0.3) for i in range(20)],         # the trunk off the body
    [_record(i, leg=0.3) for i in range(20)],               # a leg the stabiliser drops
])
def test_a_lost_rider_is_noticed(monkeypatch, frames):
    _sees(monkeypatch, lambda *a: _body())
    assert RT.rider_lost(None, _probes(), frames)["lost"]


def test_a_leg_hidden_now_and_then_is_ordinary(monkeypatch):
    # IMG_7154, on a trainer: a fifth of the frames, and the report is right.
    _sees(monkeypatch, lambda *a: _body())
    frames = [_record(i, leg=0.3 if i % 5 == 0 else 0.9) for i in range(20)]
    got = RT.rider_lost(None, _probes(), frames)
    assert got["unread"] == 4 and not got["lost"]


def test_nobody_in_the_picture_is_not_a_lost_rider(monkeypatch):
    _sees(monkeypatch, lambda *a: _body(near=0.3, far=0.3))
    assert not RT.rider_lost(None, _probes(), [])["lost"]


def test_the_leg_bar_is_the_stabilisers():
    from app.services.video_analysis.biomechanics.landmark_stabilizer import MIN_VISIBILITY
    assert RT.HIDDEN_LEG_VISIBILITY < RT.LEG_SEEN == MIN_VISIBILITY[("bike", None)]


def _rescue(monkeypatch, checks, again=None):
    detector = SimpleNamespace(inner=SimpleNamespace(session=None), close=lambda: None)
    monkeypatch.setattr(runner, "build_rescue_detector", lambda: detector)
    checks = iter(checks)
    monkeypatch.setattr(RT, "rider_lost", lambda *a: next(checks))

    def extract(*a, meta=None, **k):
        if isinstance(again, Exception):
            raise again
        meta["sample_rate"] = 1
        return again
    monkeypatch.setattr(runner, "extract_frames", extract)
    return runner._rescue_if_rider_lost("x", ["first"], {"m": 1}, 30.0, _probes(1), None)


LOST = {"checked": 16, "seen": 10, "off": 3, "unread": 0, "lost": True}


def test_the_second_reading_stands_when_it_is_right_more_often(monkeypatch):
    frames, meta = _rescue(monkeypatch, [LOST, {**LOST, "off": 0}], ["second"])
    assert frames == ["second"]
    assert meta["rider_rescue"] == {"checked": 10, "off": 3, "unread": 0}


@pytest.mark.parametrize("checks, again", [
    ([{**LOST, "off": 0, "lost": False}], ["second"]),     # nothing was lost
    ([LOST, LOST], ["second"]),                             # no better
    ([LOST], []),                                           # found nobody
    ([LOST], RuntimeError("decode")),                       # broke
])
def test_otherwise_the_first_reading_stands(monkeypatch, checks, again):
    assert _rescue(monkeypatch, checks, again) == (["first"], {"m": 1})


def test_it_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(runner, "build_rescue_detector", lambda: None)
    assert runner._rescue_if_rider_lost("x", ["first"], {}, 30.0, _probes(1), None) == (["first"], {})


def test_the_rescue_reads_with_its_own_margin_and_the_ordinary_way_keeps_its(monkeypatch):
    from app.services.video_analysis.detectors import rtmpose_refiner as ref
    from app.services.video_analysis.detectors.rider_track import READ_PADDING

    image = np.zeros((400, 400, 3), np.uint8)
    box = (100.0, 100.0, 200.0, 300.0)
    assert ref.BOX_PADDING == 1.25 and READ_PADDING == 1.1
    np.testing.assert_allclose(ref._crop(image, box)[2][1], 250.0)
    np.testing.assert_allclose(ref._crop(image, box, READ_PADDING)[2][1], 220.0)

    import app.services.video_analysis.detectors as det
    monkeypatch.setattr(ref, "load_session", lambda path: object())
    monkeypatch.setattr("app.core.config.settings", SimpleNamespace(
        video_rescue=True, rtmpose_sports=("bike",),
        rtmpose_model_path=SimpleNamespace(is_file=lambda: True)))
    rescue = det.build_rescue_detector()
    assert rescue is not None and rescue._padding == READ_PADDING
