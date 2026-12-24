"""Re-measuring a clip with joint corrections, end to end without a detector.

A finished bike job with stored frames is the starting point; the endpoint
functions are called directly (the pattern the API tests use), and the
background re-measurement is run by hand. No MediaPipe anywhere -- the whole
point of the feature -- but ``app.main`` still needs the analysis stack to
import, hence the skip.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import BackgroundTasks, HTTPException, Response

main = pytest.importorskip(
    "app.main", reason="needs the analysis stack (mediapipe/opencv)",
)

from app.core.jobs import JOBS  # noqa: E402
from app.services.correction_limits import reset as reset_caps  # noqa: E402
from app.services.video_analysis.landmark_store import save_frames  # noqa: E402
from tests.test_analyze_from_frames import (  # noqa: E402
    FPS,
    N_FRAMES,
    VIDEO_INFO,
    _analyze,
    _frames,
)


def _user(tier="enthusiast", uid=41):
    return SimpleNamespace(id=uid, tier=tier, height_cm=None,
                           mobility_hamstring_deg=None, mobility_hip_flexion_deg=None,
                           mobility_goal=None, mobility_measured_at=None)


@pytest.fixture
def bike_job(tmp_path):
    """A completed bike analysis whose frames are on disk."""
    reset_caps()
    frames = _frames()
    store = tmp_path / "landmarks.npz"
    save_frames(store, frames, meta={
        "sport_type": "bike", "cycling_position": "triathlon",
        "camera_side_override": None, "video_info": VIDEO_INFO,
        "sampling_meta": {}, "stabilizer_ctx": {},
    })
    result = _analyze(_frames())
    job_id = "corrtest01"
    JOBS[job_id] = {
        "status": "completed", "sport": "bike", "cycling_position": "triathlon",
        "result": result, "error": None, "overlay_path": None,
        "created_at": 0.0, "job_dir": str(tmp_path), "token": "tok",
        "owner_user_id": 41, "params": {}, "frames_store": str(store),
        "input_path": str(tmp_path / "input.mp4"), "corrections": [],
        "recompute_rounds": 0, "baseline": None,
    }
    yield job_id
    JOBS.pop(job_id, None)
    reset_caps()


def _run_background(bt: BackgroundTasks) -> None:
    for task in bt.tasks:
        task.func(*task.args, **task.kwargs)


# --- reading the points -----------------------------------------------------

async def test_the_editor_gets_the_near_side_points_and_the_corrections_in_force(bike_job, db):
    out = await main.job_landmarks(bike_job, "tok", _user(), db)
    assert out["camera_side"] == "right"
    assert out["draggable"] == [8, 12, 14, 16, 24, 26, 28, 30, 32]
    assert len(out["frames"]) == N_FRAMES
    assert out["fps"] == FPS and out["frame_width"] == 1080
    assert len(out["frames"][0]["p"]) == 9
    assert out["corrections"] == [] and out["rounds_left"] == 3


async def test_a_free_account_is_refused_before_anything_is_read(bike_job, db):
    with pytest.raises(HTTPException) as e:
        await main.job_landmarks(bike_job, "tok", _user(tier="starter"), db)
    assert e.value.status_code == 402


async def test_somebody_else_cannot_read_the_points(bike_job, db):
    with pytest.raises(HTTPException) as e:
        await main.job_landmarks(bike_job, "wrong-token", _user(uid=99), db)
    assert e.value.status_code == 404


async def test_expired_frames_say_so(bike_job, db):
    Path(JOBS[bike_job]["frames_store"]).unlink()
    with pytest.raises(HTTPException) as e:
        await main.job_landmarks(bike_job, "tok", _user(), db)
    assert e.value.status_code == 410


# --- applying ---------------------------------------------------------------

async def test_a_correction_re_measures_the_clip_and_keeps_the_baseline(bike_job):
    before = JOBS[bike_job]["result"]["sport_specific_metrics"]["knee_at_bdc"]
    bt = BackgroundTasks()
    out = await main.job_corrections(
        bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.0, "dy": 0.05, "frame_idx": 12}]),
        bt, Response(), "tok", _user(),
    )
    assert out["status"] == "processing" and out["rounds_left"] == 2
    assert out["corrections"] == [{"landmark": 24, "dx": 0.0, "dy": 0.05, "frame_idx": 12}]
    assert JOBS[bike_job]["status"] == "processing"

    _run_background(bt)

    job = JOBS[bike_job]
    assert job["status"] == "completed" and job["recompute_error"] is None
    res = job["result"]
    assert res["sport_specific_metrics"]["knee_at_bdc"] < before - 3
    assert res["corrections"] == out["corrections"]
    assert res["baseline"]["metrics"]["knee_at_bdc"] == before
    assert res["baseline"]["technique_score"] is not None
    assert (Path(job["job_dir"]) / "corrections.json").is_file()


async def test_the_status_poll_reports_the_corrections_and_rounds(bike_job):
    bt = BackgroundTasks()
    await main.job_corrections(
        bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.01, "dy": 0.0}]),
        bt, Response(), "tok", _user(),
    )
    _run_background(bt)
    st = main.job_status(bike_job, "tok", _user())
    assert st.status == "completed"
    assert st.corrections == [{"landmark": 24, "dx": 0.01, "dy": 0.0}]
    assert st.rounds_left == 2 and st.recompute_error is None


async def test_rounds_accumulate_and_run_out(bike_job):
    for k in range(3):
        bt = BackgroundTasks()
        await main.job_corrections(
            bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.005, "dy": 0.0}]),
            bt, Response(), "tok", _user(),
        )
        _run_background(bt)
    assert JOBS[bike_job]["corrections"][0]["dx"] == pytest.approx(0.015)
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.005, "dy": 0.0}]),
            BackgroundTasks(), Response(), "tok", _user(),
        )
    assert e.value.status_code == 429 and "3 rounds" in e.value.detail


async def test_an_impossible_move_costs_nothing(bike_job):
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            bike_job, main.CorrectionsIn(corrections=[{"landmark": 32, "dx": 0.0, "dy": 0.24}]),
            BackgroundTasks(), Response(), "tok", _user(),
        )
    assert e.value.status_code == 422 and "outside the picture" in e.value.detail
    assert JOBS[bike_job]["recompute_rounds"] == 0
    assert JOBS[bike_job]["status"] == "completed"


async def test_the_far_leg_is_refused(bike_job):
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            bike_job, main.CorrectionsIn(corrections=[{"landmark": 23, "dx": 0.01, "dy": 0.0}]),
            BackgroundTasks(), Response(), "tok", _user(),
        )
    assert e.value.status_code == 422


async def test_a_free_account_cannot_apply(bike_job):
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.01, "dy": 0.0}]),
            BackgroundTasks(), Response(), "tok", _user(tier="starter"),
        )
    assert e.value.status_code == 402


async def test_a_running_job_is_refused(bike_job):
    JOBS[bike_job]["sport"] = "run"
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            bike_job, main.CorrectionsIn(corrections=[{"landmark": 23, "dx": 0.01, "dy": 0.0}]),
            BackgroundTasks(), Response(), "tok", _user(),
        )
    assert e.value.status_code == 400


# --- reset ------------------------------------------------------------------

async def test_reset_restores_the_automatic_measurement(bike_job):
    original = JOBS[bike_job]["result"]["sport_specific_metrics"]["knee_at_bdc"]
    bt = BackgroundTasks()
    await main.job_corrections(
        bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.0, "dy": 0.05}]),
        bt, Response(), "tok", _user(),
    )
    _run_background(bt)
    assert JOBS[bike_job]["result"]["sport_specific_metrics"]["knee_at_bdc"] != original

    bt = BackgroundTasks()
    out = await main.job_corrections_reset(bike_job, bt, Response(), "tok", _user())
    assert out["status"] == "processing"
    _run_background(bt)

    job = JOBS[bike_job]
    assert job["corrections"] == [] and job["recompute_rounds"] == 0
    assert job["result"]["corrections"] is None and job["result"]["baseline"] is None
    assert job["result"]["sport_specific_metrics"]["knee_at_bdc"] == original


async def test_reset_with_nothing_to_reset_is_a_no_op(bike_job):
    out = await main.job_corrections_reset(bike_job, BackgroundTasks(), Response(), "tok", _user())
    assert out["status"] == "completed" and out["corrections"] == []


# --- a failed re-measurement leaves the previous result standing ------------

async def test_a_failed_re_measurement_keeps_the_previous_result(bike_job, monkeypatch):
    previous = JOBS[bike_job]["result"]
    bt = BackgroundTasks()
    await main.job_corrections(
        bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.01, "dy": 0.0}]),
        bt, Response(), "tok", _user(),
    )
    import app.services.video_analysis.runner as runner

    def _boom(*a, **k):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(runner, "analyze_from_frames", _boom)
    _run_background(bt)

    job = JOBS[bike_job]
    assert job["status"] == "completed"
    assert job["result"] is previous
    assert "unchanged" in job["recompute_error"]
    assert job["recompute_rounds"] == 0, "an undelivered round is not spent"
    assert not math.isnan(previous["sport_specific_metrics"]["knee_at_bdc"])


# --- where the rider sits over the crank ------------------------------------

async def test_the_crank_axle_gives_the_hip_over_bb_from_the_clips_median_hip(bike_job, db):
    out = await main.job_bike_points(
        bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}), "tok", _user(tier="full"), db,
    )
    hob = out["hip_over_bb"]
    assert hob["hip_source"] == "video_median" and hob["frames"] > 0
    assert 40 < hob["angle_deg"] < 140 and hob["ref"] == "frame"
    job = JOBS[bike_job]
    assert job["result"]["hip_over_bb"] == hob
    assert job["result"]["sport_specific_metrics"]["hip_over_bb"] == hob
    assert job["bike_points"] == {"C": [0.5, 0.95]}


async def test_a_free_account_cannot_mark_the_crank(bike_job, db):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        await main.job_bike_points(
            bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}), "tok", _user(tier="starter"), db,
        )
    assert e.value.status_code == 402 and "paid plan" in e.value.detail


async def test_enthusiast_cannot_take_the_crank_reading_either(bike_job, db):
    """Full only since 2026-10-26: the reading is what Full sells over Enthusiast."""
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        await main.job_bike_points(
            bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}), "tok", _user(tier="enthusiast"), db,
        )
    assert e.value.status_code == 402 and "Full" in e.value.detail


async def test_enthusiast_levels_the_trunk_on_the_wheel_axles(bike_job, db):
    """Levelling is accuracy, on every paid plan (Artur 2026-12-10): both wheel
    axles re-read the trunk, but no crank reading comes back or is kept."""
    out = await main.job_bike_points(
        bike_job, main.BikePointsIn(points={"C": [0.5, 0.95], "FA": [0.85, 0.80], "RA": [0.15, 0.84]}),
        "tok", _user(tier="enthusiast"), db,
    )
    assert out["hip_over_bb"] is None
    job = main.JOBS[bike_job]
    assert job["result"]["axles_marked"] is True
    assert "hip_over_bb" not in job["result"] and "bike_points" not in job["result"]


async def test_an_enthusiast_who_paid_before_the_move_keeps_the_crank(bike_job, db):
    """crank_until: the end of the period they had paid for when it moved."""
    from datetime import datetime, timedelta, timezone

    from fastapi import HTTPException

    kept = _user(tier="enthusiast")
    kept.crank_until = datetime.now(timezone.utc) + timedelta(days=20)
    out = await main.job_bike_points(
        bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}), "tok", kept, db,
    )
    assert out["hip_over_bb"]["angle_deg"] > 0

    lapsed = _user(tier="enthusiast")
    lapsed.crank_until = datetime.now(timezone.utc) - timedelta(days=1)
    with pytest.raises(HTTPException) as e:
        await main.job_bike_points(
            bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}), "tok", lapsed, db,
        )
    assert e.value.status_code == 402


async def test_a_bad_crank_point_is_refused_with_its_reason(bike_job, db):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        await main.job_bike_points(
            bike_job, main.BikePointsIn(points={"P": [0.5, 0.95]}), "tok", _user(tier="full"), db,
        )
    assert e.value.status_code == 422 and "crank axle first" in e.value.detail


async def test_the_clip_crank_search_is_paid_and_needs_the_clip(bike_job, db):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        await main.job_bike_auto(bike_job, "tok", _user(tier="starter"))
    assert e.value.status_code == 402
    for tier in ("full", "enthusiast"):     # the axles' editor starts from it on every paid plan
        with pytest.raises(HTTPException) as e:
            await main.job_bike_auto(bike_job, "tok", _user(tier=tier))
        assert e.value.status_code == 410 and "by hand" in e.value.detail


async def test_where_the_crank_came_from_rides_with_the_reading(bike_job, db):
    out = await main.job_bike_points(
        bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}, c_source="auto_chainring"), "tok", _user(tier="full"), db,
    )
    assert out["hip_over_bb"]["c_source"] == "auto_chainring"
    out = await main.job_bike_points(
        bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}, c_source="<script>"), "tok", _user(tier="full"), db,
    )
    assert out["hip_over_bb"]["c_source"] == "user"


# --- from a saved report: the job store has forgotten the job ----------------

async def _saved_report(db, make_user, tmp_path, monkeypatch, tier="full"):
    """A bike analysis saved to the account, its files on the volume, and the
    in-memory job gone -- what History sees after a deploy."""
    import time

    import dataclasses

    import app.core.jobs as jobstore
    from app.models.analysis import Analysis

    user = await make_user()
    user.tier = tier
    job_id = "histcrank01"
    root = tmp_path / "uploads"
    monkeypatch.setattr(jobstore, "settings", dataclasses.replace(jobstore.settings, uploads_dir=root))
    d = root / job_id
    d.mkdir(parents=True)
    frames = _frames()
    save_frames(d / "landmarks.npz", frames, meta={
        "sport_type": "bike", "cycling_position": "triathlon", "camera_side_override": None,
        "video_info": VIDEO_INFO, "sampling_meta": {}, "stabilizer_ctx": {}})
    (d / "input.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42clip")
    result = _analyze(_frames())
    db.add(Analysis(user_id=user.id, client_id="h1", job_id=job_id, created_at_ms=int(time.time() * 1000),
                    sport="bike", kind="video", data={"id": "h1"}, result=result))
    await db.commit()
    JOBS.pop(job_id, None)
    return user, job_id


async def test_a_saved_report_can_mark_the_crank_after_the_job_is_gone(db, make_user, tmp_path, monkeypatch):
    """Corbin, 2026-10-27: he left the page while the clip was measured and
    came back through History, where the marking did not exist."""
    from sqlalchemy import select

    from app.models.analysis import Analysis

    user, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    pts = await main.job_landmarks(job_id, None, user, db)
    assert len(pts["frames"]) == N_FRAMES
    out = await main.job_bike_points(job_id, main.BikePointsIn(points={"C": [0.5, 0.95]}), None, user, db)
    assert out["hip_over_bb"]["hip_source"] == "video_median"
    row = (await db.execute(select(Analysis).where(Analysis.job_id == job_id))).scalar_one()
    await db.refresh(row)
    assert row.result["hip_over_bb"]["angle_deg"] == out["hip_over_bb"]["angle_deg"], "the reading is kept"


async def test_nobody_else_can_rebuild_someone_elses_job(db, make_user, tmp_path, monkeypatch):
    _, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    stranger = await make_user()
    stranger.tier = "full"
    with pytest.raises(HTTPException) as e:
        await main.job_landmarks(job_id, None, stranger, db)
    assert e.value.status_code == 404


async def test_the_stored_clip_is_served_to_its_owner_only(db, make_user, tmp_path, monkeypatch):
    from app.core.security import create_media_token

    user, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    resp = await main.job_source(job_id, None, user, db)
    assert Path(resp.path).name == "input.mp4"
    resp = await main.job_source(job_id, create_media_token(user.id, job_id), None, db)
    assert Path(resp.path).name == "input.mp4"
    stranger = await make_user()
    with pytest.raises(HTTPException):
        await main.job_source(job_id, None, stranger, db)
    with pytest.raises(HTTPException):
        await main.job_source(job_id, None, None, db)


# --- the marks and the joints together (2026-12-24) ---------------------------

AXLES = {"C": [0.5, 0.95], "FA": [0.85, 0.80], "RA": [0.15, 0.84]}


async def test_marking_the_axles_answers_with_the_report_read_again(bike_job, db):
    was = JOBS[bike_job]["result"]["sport_specific_metrics"]["trunk_angle_avg"]
    out = await main.job_bike_points(bike_job, main.BikePointsIn(points=AXLES), "tok", _user(tier="full"), db)
    now = JOBS[bike_job]["result"]["sport_specific_metrics"]["trunk_angle_avg"]
    assert out["relevelled"] is True and now != was
    assert out["changed"]["trunk_angle_avg"] == [was, now]
    assert out["result"]["sport_specific_metrics"]["trunk_angle_avg"] == now


PIC = "data:image/jpeg;base64,QUJD"


@pytest.fixture
def drawn(monkeypatch):
    """The drawing itself needs a real clip; here only when it is asked for,
    with which report, and where its pictures go."""
    calls = []

    def fake(job, result, corrections, overlay_to):
        calls.append({"level": main._pictures_level(result)[0], "score": result.get("technique_score"),
                      "corrections": list(corrections), "to": overlay_to})
        if overlay_to:
            Path(overlay_to).write_bytes(b"new video")
        return {"pictures": {"keyframe_base64": PIC}, "notes": {"keyframe_crop": [0.1, 0.9]},
                "level": main._pictures_level(result)[0]}

    monkeypatch.setattr(main, "_draw_on_axles", fake)
    return calls


async def test_moving_a_joint_keeps_the_axles_and_the_crank(bike_job, db, drawn):
    """A joint is measured again from the frames, which know nothing about the
    marks: the trunk went back to the camera's number (a 54 became a 91)."""
    camera = JOBS[bike_job]["result"]["sport_specific_metrics"]["trunk_angle_avg"]
    out = await main.job_bike_points(bike_job, main.BikePointsIn(points=AXLES), "tok", _user(tier="full"), db)
    before = JOBS[bike_job]["result"]
    levelled, tilt = before["sport_specific_metrics"]["trunk_angle_avg"], before["level"]["front_up_deg"]

    bt = BackgroundTasks()
    # the ankle: the trunk itself does not move
    await main.job_corrections(
        bike_job, main.CorrectionsIn(corrections=[{"landmark": 28, "dx": 0.0, "dy": 0.02, "frame_idx": 12}]),
        bt, Response(), "tok", _user(tier="full"), db)
    _run_background(bt)
    res = JOBS[bike_job]["result"]
    assert res["axles_marked"] is True and res["level"]["front_up_deg"] == tilt
    # and the pictures are drawn once, after the levelling, with that score
    assert [c["level"] for c in drawn] == [tilt] and drawn[0]["score"] == res["technique_score"]
    assert res["pictures_level"] == tilt and res["keyframe_base64"] == PIC
    assert res["sport_specific_metrics"]["trunk_angle_avg"] == pytest.approx(levelled, abs=0.05)
    assert levelled != pytest.approx(camera, abs=0.5)
    assert res["hip_over_bb"]["points"] == out["hip_over_bb"]["points"] == res["bike_points"]
    assert res["hip_over_bb"]["angle_deg"] == pytest.approx(out["hip_over_bb"]["angle_deg"], abs=0.1)


async def test_moving_the_hip_moves_the_hip_over_the_crank(bike_job, db):
    out = await main.job_bike_points(
        bike_job, main.BikePointsIn(points={"C": [0.5, 0.95]}), "tok", _user(tier="full"), db)
    bt = BackgroundTasks()
    await main.job_corrections(
        bike_job, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.05, "dy": 0.0, "frame_idx": 12}]),
        bt, Response(), "tok", _user(tier="full"), db)
    _run_background(bt)
    res = JOBS[bike_job]["result"]
    assert abs(res["hip_over_bb"]["angle_deg"] - out["hip_over_bb"]["angle_deg"]) > 1
    assert not res.get("level")


async def test_the_joints_of_a_saved_report_can_be_measured_again(db, make_user, tmp_path, monkeypatch):
    """404 after every deploy until 2026-12-24: the points could be read and
    dragged from History, and nothing could measure them."""
    user, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    try:
        bt = BackgroundTasks()
        out = await main.job_corrections(
            job_id, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.0, "dy": 0.05, "frame_idx": 12}]),
            bt, Response(), None, user, db)
        assert out["status"] == "processing" and JOBS[job_id]["status"] == "processing"
        _run_background(bt)
        assert JOBS[job_id]["status"] == "completed" and JOBS[job_id]["recompute_error"] is None
        assert JOBS[job_id]["result"]["corrections"] == out["corrections"]
    finally:
        JOBS.pop(job_id, None)


async def test_a_saved_report_without_its_clip_says_so(db, make_user, tmp_path, monkeypatch):
    user, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    (tmp_path / "uploads" / job_id / "input.mp4").unlink()
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            job_id, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.0, "dy": 0.05, "frame_idx": 12}]),
            BackgroundTasks(), Response(), None, user, db)
    assert e.value.status_code == 410 and job_id not in JOBS


async def test_a_stranger_cannot_move_the_joints_of_a_saved_report(db, make_user, tmp_path, monkeypatch):
    _, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    stranger = await make_user()
    stranger.tier = "full"
    with pytest.raises(HTTPException) as e:
        await main.job_corrections(
            job_id, main.CorrectionsIn(corrections=[{"landmark": 24, "dx": 0.0, "dy": 0.05, "frame_idx": 12}]),
            BackgroundTasks(), Response(), None, stranger, db)
    assert e.value.status_code == 404 and job_id not in JOBS


# --- the video follows the marks (2026-12-24) ---------------------------------

async def _run_all(bt):
    for task in bt.tasks:
        await task()


async def _marked_saved_report(db, make_user, tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def same_session():
        yield db

    user, job_id = await _saved_report(db, make_user, tmp_path, monkeypatch)
    monkeypatch.setattr(main, "SessionLocal", same_session)
    (tmp_path / "uploads" / job_id / "overlay.mp4").write_bytes(b"old video")
    bt = BackgroundTasks()
    out = await main.job_bike_points(job_id, main.BikePointsIn(points=AXLES), None, user, db, bt)
    return user, job_id, bt, out


async def test_marking_the_axles_draws_the_video_again_and_keeps_it(db, make_user, tmp_path, monkeypatch, drawn):
    """"92" was burned into the video beside a report that said 75."""
    from sqlalchemy import select

    from app.models.analysis import Analysis

    user, job_id, bt, out = await _marked_saved_report(db, make_user, tmp_path, monkeypatch)
    try:
        assert out["redrawing"] is True and len(bt.tasks) == 1
        assert (await main.job_redraw(job_id, None, user, db))["status"] == "running"
        await _run_all(bt)
        done = await main.job_redraw(job_id, None, user, db)
        tilt = out["level"]["front_up_deg"]
        assert done["status"] == "done" and done["keyframe_base64"] == PIC and done["pictures_level"] == tilt
        assert drawn[0]["score"] == JOBS[job_id]["result"]["technique_score"]
        folder = tmp_path / "uploads" / job_id
        assert (folder / "overlay.mp4").read_bytes() == b"new video"
        assert not list(folder.glob("redraw_*"))
        row = (await db.execute(select(Analysis).where(Analysis.job_id == job_id))).scalar_one()
        assert row.result["pictures_level"] == tilt and row.result["keyframe_base64"] == PIC
        # the same marks again: numbers and pictures agree, nothing to draw
        bt2 = BackgroundTasks()
        again = await main.job_bike_points(job_id, main.BikePointsIn(points=AXLES), None, user, db, bt2)
        assert again["redrawing"] is False and not bt2.tasks
    finally:
        JOBS.pop(job_id, None)


async def test_a_redraw_overtaken_by_newer_marks_is_dropped(db, make_user, tmp_path, monkeypatch, drawn):
    user, job_id, bt, _ = await _marked_saved_report(db, make_user, tmp_path, monkeypatch)
    try:
        JOBS[job_id]["redraw_seq"] += 1
        await _run_all(bt)
        assert not drawn and "pictures_level" not in JOBS[job_id]["result"]
        assert (tmp_path / "uploads" / job_id / "overlay.mp4").read_bytes() == b"old video"
    finally:
        JOBS.pop(job_id, None)


async def test_a_failed_redraw_leaves_the_report_and_says_so(db, make_user, tmp_path, monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no video")

    monkeypatch.setattr(main, "_draw_on_axles", broken)
    user, job_id, bt, _ = await _marked_saved_report(db, make_user, tmp_path, monkeypatch)
    try:
        await _run_all(bt)
        assert (await main.job_redraw(job_id, None, user, db)) == {"status": "failed"}
        assert JOBS[job_id]["result"]["axles_marked"] is True
        assert (tmp_path / "uploads" / job_id / "overlay.mp4").read_bytes() == b"old video"
    finally:
        JOBS.pop(job_id, None)


def test_the_pictures_print_the_trunk_and_forearm_against_the_axles_only():
    from app.services.video_analysis.biomechanics.axle_level import level_for_drawing

    an = SimpleNamespace(
        angle_history={"trunk_angle": [22.0, float("nan")], "left_forearm_tilt": [17.0], "left_knee": [90.0]},
        frame_results=[SimpleNamespace(angles={"trunk_angle": 22.0, "left_knee": 90.0})])
    stats, summary = {"trunk_angle": {"mean": 22.0, "std": 1.0}}, {"trunk_angle_avg": 22.0, "knee_at_bdc": 144.0}
    level_for_drawing(an, stats, summary, -10.0)
    assert an.angle_history["trunk_angle"][0] == 32.0 and math.isnan(an.angle_history["trunk_angle"][1])
    assert an.angle_history["left_forearm_tilt"] == [27.0] and an.angle_history["left_knee"] == [90.0]
    assert an.frame_results[0].angles == {"trunk_angle": 32.0, "left_knee": 90.0}
    assert stats["trunk_angle"]["mean"] == 32.0 and stats["trunk_angle"]["std"] == 1.0
    assert summary == {"trunk_angle_avg": 32.0, "knee_at_bdc": 144.0}
