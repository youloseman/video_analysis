"""A video job that burns a quota slot at upload time but never delivers a
result worth it -- no pose found, or the server never got to it -- gives the
slot back (``main._refund_quota_slot``). A crash is a different, rarer kind
of failure and is deliberately not refunded.

Unit-tested in two layers, like the ready-mail cross-thread calls this reuses
(see test_ready_email.py): the SQL half (``refund_usage``) against a real
session in test_usage_limits.py, and here the decision of *when* to call it,
with ``_submit_to_server_loop``/``_refund_quota_slot`` stubbed so these tests
do not depend on the two-database split between ``SessionLocal`` and the
per-test ``db`` fixture.
"""
from __future__ import annotations

import time

import pytest

main = pytest.importorskip("app.main", reason="needs the analysis stack (mediapipe/opencv)")
from app.core.jobs import JOBS  # noqa: E402


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(main, "job_progress_hook", lambda *a, **k: None)
    monkeypatch.setattr(main.ANALYSIS_SLOTS, "release", lambda: None)
    monkeypatch.setattr(main, "_schedule_ready_mail", lambda job_id: None)
    monkeypatch.setattr(main, "_lifecycle_failure", lambda job: None)


def _job(jid: str, tmp_path, **over):
    JOBS[jid] = {
        "status": "queued", "sport": "bike", "job_dir": str(tmp_path),
        "overlay_path": None, "token": "tok",
        "owner_user_id": 1, "created_at": time.time(),
        "usage_event_id": 42,
    }
    JOBS[jid].update(over)
    return JOBS[jid]


def test_a_clean_no_pose_failure_refunds(tmp_path, monkeypatch, quiet):
    monkeypatch.setattr(main.ANALYSIS_SLOTS, "acquire", lambda timeout=None: True)
    monkeypatch.setattr(
        main, "run_analysis",
        lambda *a, **k: {"status": "failed", "error_message": "No pose landmarks detected."},
    )
    calls: list = []
    monkeypatch.setattr(main, "_refund_quota_slot", lambda jid, job: calls.append(jid))

    _job("q-nopose", tmp_path)
    main._process_job("q-nopose", str(tmp_path / "in.mp4"), "bike", "tt_aero", None)

    assert JOBS["q-nopose"]["status"] == "failed"
    assert calls == ["q-nopose"]


def test_a_slot_timeout_also_refunds(tmp_path, monkeypatch, quiet):
    monkeypatch.setattr(main.ANALYSIS_SLOTS, "acquire", lambda timeout=None: False)
    calls: list = []
    monkeypatch.setattr(main, "_refund_quota_slot", lambda jid, job: calls.append(jid))

    _job("q-busy", tmp_path)
    main._process_job("q-busy", str(tmp_path / "in.mp4"), "bike", "tt_aero", None)

    assert JOBS["q-busy"]["status"] == "failed"
    assert calls == ["q-busy"]


def test_a_completed_job_does_not_refund(tmp_path, monkeypatch, quiet):
    monkeypatch.setattr(main.ANALYSIS_SLOTS, "acquire", lambda timeout=None: True)
    monkeypatch.setattr(
        main, "run_analysis", lambda *a, **k: {"status": "completed", "technique_score": 80},
    )
    calls: list = []
    monkeypatch.setattr(main, "_refund_quota_slot", lambda jid, job: calls.append(jid))

    _job("q-ok", tmp_path)
    main._process_job("q-ok", str(tmp_path / "in.mp4"), "bike", "tt_aero", None)

    assert JOBS["q-ok"]["status"] == "completed"
    assert calls == []


def test_a_crash_does_not_refund(tmp_path, monkeypatch, quiet):
    """A bug in the analysis itself is not the clip's fault, but it is also
    not proof the slot was wasted on nothing -- leave it charged and let the
    crash log (failure_log.report_crash) be the signal, not a silent refund
    that could mask a real outage as if it cost nobody anything."""
    monkeypatch.setattr(main.ANALYSIS_SLOTS, "acquire", lambda timeout=None: True)

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "run_analysis", boom)
    calls: list = []
    monkeypatch.setattr(main, "_refund_quota_slot", lambda jid, job: calls.append(jid))

    _job("q-crash", tmp_path)
    main._process_job("q-crash", str(tmp_path / "in.mp4"), "bike", "tt_aero", None)

    assert JOBS["q-crash"]["status"] == "failed"
    assert calls == []


def test_refund_quota_slot_noops_without_an_event_id(monkeypatch):
    """Pair jobs and guest/Expert-Review orders never set usage_event_id (they
    either charge twice up front or don't use this quota at all) -- make sure
    the lookup is a quiet no-op for them, not a KeyError in a background
    thread nobody is watching."""
    submitted: list = []
    monkeypatch.setattr(
        main, "_submit_to_server_loop", lambda coro, what, **ctx: submitted.append(ctx) or coro.close(),
    )
    main._refund_quota_slot("job-x", {"owner_user_id": 1})
    assert submitted == []


def test_refund_quota_slot_submits_to_the_server_loop(monkeypatch):
    submitted: list = []
    monkeypatch.setattr(
        main, "_submit_to_server_loop",
        lambda coro, what, **ctx: submitted.append((what, ctx)) or coro.close(),
    )
    main._refund_quota_slot("job-y", {"usage_event_id": 77})
    assert len(submitted) == 1
    what, ctx = submitted[0]
    assert what == "QUOTA_REFUND"
    assert ctx == {"job_id": "job-y", "event_id": 77}
