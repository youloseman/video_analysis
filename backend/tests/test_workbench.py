"""The Workbench board: who may open it, and what it is served from.

Stage W0 of docs/WORKBENCH_PLAN_RU.md. Three things can ship broken here and
still look right in a browser, so each gets a test:

* the gate opening for everybody. The board is Artur's pilot -- the default is
  admin alone, and a plan check that reads "Full and up" from day one would
  hand it to every paying athlete;
* the board's script riding inside index.html after all, which is the one thing
  the separate file exists to prevent;
* the scrubbing proxy being built for anyone who asks. It is 2 s of ffmpeg and
  ~4.6 MB of a 4.8 GB volume per clip, and the URL is handed out by
  /me/analyses/{id}/overlays, so the gate has to be on the OWNER rather than on
  whoever holds the media token.
"""

from __future__ import annotations

import dataclasses
import time
import uuid

import pytest

from app.core import config as config_mod
from app.core.config import settings
from app.models.user import (
    TIER_ADMIN,
    TIER_COACH,
    TIER_ENTHUSIAST,
    TIER_FULL,
    TIER_STARTER,
    User,
    workbench_access,
)
from tests.conftest import read_app_css, read_spa


def _settings(monkeypatch, **over):
    monkeypatch.setattr(config_mod, "settings", dataclasses.replace(settings, **over))


def _user(tier: str, email: str = "a@b.c") -> User:
    return User(email=email, password_hash="x", tier=tier)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def test_the_pilot_default_is_admin_alone(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=())
    assert workbench_access(_user(TIER_ADMIN)) is True
    for tier in (TIER_STARTER, TIER_ENTHUSIAST, TIER_FULL, TIER_COACH):
        assert workbench_access(_user(tier)) is False, tier


def test_widening_to_full_and_up_is_a_setting_not_a_deploy(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("full", "coach", "admin"))
    assert workbench_access(_user(TIER_FULL)) is True
    assert workbench_access(_user(TIER_COACH)) is True
    assert workbench_access(_user(TIER_ADMIN)) is True
    # Still not the plans below it.
    assert workbench_access(_user(TIER_ENTHUSIAST)) is False
    assert workbench_access(_user(TIER_STARTER)) is False


def test_one_named_account_gets_in_without_opening_their_plan(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=("mike@fit.cc",))
    assert workbench_access(_user(TIER_ENTHUSIAST, "mike@fit.cc")) is True
    # Case and spacing come from a Railway variable typed by hand.
    assert workbench_access(_user(TIER_ENTHUSIAST, "  MIKE@fit.cc ")) is True
    assert workbench_access(_user(TIER_ENTHUSIAST, "someone@else.cc")) is False


def test_an_account_without_an_email_is_not_let_in_by_the_allowlist(monkeypatch):
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=("",))
    assert workbench_access(_user(TIER_FULL, "")) is False


def test_the_env_parser_drops_a_tier_that_is_not_one(monkeypatch):
    monkeypatch.setenv("VA_WORKBENCH_TIERS", "full, nonsense ,ADMIN")
    monkeypatch.setenv("VA_WORKBENCH_EMAILS", " A@B.c , ,d@e.f ")
    s = config_mod._load_settings()
    assert s.workbench_tiers == ("full", "admin")
    assert s.workbench_emails == ("a@b.c", "d@e.f")


# ---------------------------------------------------------------------------
# The front end
# ---------------------------------------------------------------------------

def test_the_board_code_is_not_inlined_in_the_shell():
    spa = read_spa()
    # The door is in the document...
    assert "openWorkbench" in spa
    assert 'id="workbench"' in spa
    assert "/workbench.js" in spa
    # ...the board is not. These live in workbench.js and nowhere else; if they
    # ever appear here, the file split has quietly been undone.
    assert "FlappWorkbench = {" not in spa
    assert "function zoomAt(" not in spa


def test_the_shell_carries_a_version_token_for_the_board_script():
    # Replaced per build in main._render_shell; the app refuses to append a
    # query when it still reads as the token, so a missing replacement serves
    # an unversioned (revalidating) URL rather than a broken one.
    assert 'content="__WB_V__"' in read_spa()


def test_the_board_is_styled_by_app_css_not_by_the_board_script():
    css = read_app_css()
    for cls in (".wb-stage", ".wb-canvas", ".wb-inspector", ".wb-tbl"):
        assert cls in css, cls


def test_nothing_offers_the_board_to_an_account_it_is_closed_for():
    spa = read_spa()
    # wbCanOpen is the single answer the button, the route and the open() path
    # all ask. Three call sites, one rule.
    assert spa.count("wbCanOpen(") >= 3
    assert "auth.workbench" in spa


def test_the_board_script_is_valid_standalone_javascript():
    # It is loaded with a <script src>, so a stray `export` or a `const` at the
    # top level clashing with the app would only show up in a browser.
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "app" / "static" / "workbench.js").read_text(
        encoding="utf-8")
    assert js.lstrip().startswith("/*")
    assert "window.FlappWorkbench" in js
    assert "export " not in js
    # The board reads the host API and nothing else off the window.
    assert "window.FLAPP_WB" in js


# ---------------------------------------------------------------------------
# Serving the script
# ---------------------------------------------------------------------------

main = pytest.importorskip(
    "app.main", reason="needs the analysis stack (mediapipe/opencv)",
)

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.core.jobs import JOBS  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def test_the_board_script_is_served_and_cached_by_its_hash(client):
    r = client.get("/workbench.js")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/javascript")
    # No hash: the client cannot know the copy it holds is current.
    assert "no-cache" in r.headers["cache-control"]
    version = main._static_version("workbench.js")
    r2 = client.get(f"/workbench.js?v={version}")
    assert r2.status_code == 200
    assert "immutable" in r2.headers["cache-control"]
    # A substring, not equality: CORS adds "Origin" to Vary wherever an
    # origin list is configured, and the point here is that a shared cache
    # keys on the encoding.
    assert "accept-encoding" in r2.headers.get("vary", "").lower()


def test_the_shell_stamps_the_board_version(client):
    r = client.get("/app")
    assert r.status_code == 200
    body = r.text
    assert "__WB_V__" not in body
    assert f'content="{main._static_version("workbench.js")}"' in body


# ---------------------------------------------------------------------------
# The scrubbing proxy
# ---------------------------------------------------------------------------

@pytest.fixture
def stored_job(tmp_path, monkeypatch):
    """A finished job whose clip is on disk, in a throwaway uploads dir."""
    job_id = uuid.uuid4().hex[:12]
    root = tmp_path / "uploads"
    (root / job_id).mkdir(parents=True)
    (root / job_id / "input.mp4").write_bytes(b"not really a video")
    import app.core.jobs as jobs_mod
    monkeypatch.setattr(
        jobs_mod, "settings", dataclasses.replace(settings, uploads_dir=root))
    JOBS[job_id] = {
        "status": "completed", "sport": "bike", "result": {"camera_side": "left"},
        "created_at": time.time(), "token": "tok", "owner_user_id": 7,
    }
    yield job_id, root
    JOBS.pop(job_id, None)


async def _call_proxy(monkeypatch, job_id, user, *, owns=True, owner=None):
    import app.services.retention as retention_mod

    async def _owns(db, user_id, jid):
        return owns
    monkeypatch.setattr(retention_mod, "user_owns_job", _owns)

    class _DB:
        async def get(self, model, pk):
            return owner
    return await main.job_proxy(job_id, mt=None, user=user, db=_DB())


@pytest.mark.anyio
async def test_a_stranger_gets_a_404_not_a_402(stored_job, monkeypatch):
    job_id, _ = stored_job
    _settings(monkeypatch, workbench_tiers=("admin",))
    with pytest.raises(HTTPException) as e:
        await _call_proxy(monkeypatch, job_id, _user(TIER_ADMIN), owns=False)
    # 404 first: whether this clip exists is not a stranger's business.
    assert e.value.status_code == 404


@pytest.mark.anyio
async def test_an_owner_outside_the_pilot_is_refused(stored_job, monkeypatch):
    job_id, _ = stored_job
    _settings(monkeypatch, workbench_tiers=("admin",), workbench_emails=())
    u = _user(TIER_FULL)
    u.id = 7
    with pytest.raises(HTTPException) as e:
        await _call_proxy(monkeypatch, job_id, u, owner=u)
    assert e.value.status_code == 402


@pytest.mark.anyio
async def test_an_existing_proxy_is_served_without_rebuilding(stored_job, monkeypatch):
    job_id, root = stored_job
    (root / job_id / "proxy.mp4").write_bytes(b"already built")
    _settings(monkeypatch, workbench_tiers=("admin",))
    u = _user(TIER_ADMIN)
    u.id = 7

    def _never(*a, **k):
        raise AssertionError("rebuilt an existing proxy")
    import app.services.clip_store as cs
    monkeypatch.setattr(cs, "build_proxy", _never)

    r = await _call_proxy(monkeypatch, job_id, u, owner=u)
    assert r.media_type == "video/mp4"
    assert str(r.path).endswith("proxy.mp4")


@pytest.mark.anyio
async def test_a_clip_that_cannot_be_proxied_says_so_without_losing_the_board(
    stored_job, monkeypatch,
):
    job_id, _ = stored_job
    _settings(monkeypatch, workbench_tiers=("admin",))
    u = _user(TIER_ADMIN)
    u.id = 7
    import app.services.clip_store as cs
    monkeypatch.setattr(cs, "build_proxy", lambda *a, **k: None)
    with pytest.raises(HTTPException) as e:
        await _call_proxy(monkeypatch, job_id, u, owner=u)
    # 409, not 404: there IS a clip, there is no scrubbing copy of it, and the
    # board falls back to the stored one.
    assert e.value.status_code == 409


# ---------------------------------------------------------------------------
# build_proxy itself
# ---------------------------------------------------------------------------

def test_the_proxy_recipe_is_the_measured_one():
    from app.services import clip_store
    # Measured in Chrome 2026-12-19: 720p + GOP 5 steps a frame in 6 ms against
    # the stored clip's 103 ms. Changing these is a product decision, not a
    # tidy-up, so the numbers are pinned.
    assert clip_store.PROXY_LONG_EDGE == 1280
    assert clip_store.PROXY_GOP == 5
    assert clip_store.PROXY_CRF == 26


def test_build_proxy_returns_none_when_there_is_no_source(tmp_path):
    from app.services.clip_store import build_proxy
    assert build_proxy(tmp_path / "nope.mp4", tmp_path / "out.mp4") is None


def test_the_proxy_is_not_refused_over_a_container_frame_count(monkeypatch, tmp_path):
    """The guard that cost an afternoon, pinned.

    An iPhone clip's container claims more frames than actually decode
    (IMG_4088: 594 claimed, 570 decoded), so comparing frame counts refused a
    perfectly good proxy -- on exactly the 4K clips that need one most, and the
    board silently fell back to a clip that steps in 103 ms. The check is on
    DURATION now, and a re-encode's sub-frame drift must pass it.
    """
    from app.services import clip_store

    src, dest = tmp_path / "in.mp4", tmp_path / "out.mp4"
    src.write_bytes(b"x")
    calls = {"n": 0}

    def _run(*a, **k):
        calls["n"] += 1
        dest.with_name("out.building.mp4").write_bytes(b"encoded")
        class R:
            returncode = 0
        return R()

    monkeypatch.setattr(clip_store.subprocess, "run", _run)
    monkeypatch.setattr(clip_store.shutil, "which", lambda n: "ffmpeg")
    # 9.501667 s in, 9.492817 s out -- the real pair measured on IMG_4088.
    # Exact paths: the temporary file is "out.building.mp4", and a substring
    # test for "in" matches "building".
    monkeypatch.setattr(clip_store, "_duration_s",
                        lambda p: 9.501667 if p == src else 9.492817)
    assert clip_store.build_proxy(src, dest) == dest
    assert calls["n"] == 1

    # A proxy that really did lose frames is still refused.
    dest.unlink()
    monkeypatch.setattr(clip_store, "_duration_s",
                        lambda p: 9.5 if p == src else 7.2)
    assert clip_store.build_proxy(src, dest) is None
    assert not dest.exists()


def test_build_proxy_never_raises_on_a_file_that_is_not_a_video(tmp_path):
    from app.services.clip_store import build_proxy
    src = tmp_path / "input.mp4"
    src.write_bytes(b"not really a video")
    # ffmpeg fails, the board degrades to the stored clip, nothing raises into
    # the request.
    assert build_proxy(src, tmp_path / "proxy.mp4") is None
    assert not (tmp_path / "proxy.mp4").exists()
