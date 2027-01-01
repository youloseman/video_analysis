"""Test fixtures.

Two constraints shape this file.

1. ``app.core.db`` builds its engine at import time from ``settings``, and
   ``settings`` is read from the environment at import time too. So the
   environment has to be set up **before** anything under ``app`` is imported --
   hence the ``os.environ`` block at the top, above the app imports.

2. The analysis core (mediapipe/opencv) is a heavy native dependency and is not
   needed to test billing, gating or quotas. Nothing here imports ``app.main``
   or ``app.services.video_analysis``, so the suite runs on a plain Python
   install with no ML stack.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import pytest

# --- must precede any `app.*` import (see note 1 above) --------------------
_TMP_DB_DIR = Path(tempfile.mkdtemp(prefix="flapp-tests-"))
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TMP_DB_DIR / 'test.db'}"
os.environ["JWT_SECRET"] = "test-secret-not-the-prod-one"
os.environ.pop("ADMIN_EMAIL", None)
# No DNS from the suite: lifecycle asks a domain for its MX before a letter.
os.environ["LIFECYCLE_MX_CHECK"] = "0"
# ``Settings`` is a frozen dataclass loaded once from the environment, so price
# IDs have to be planted here rather than monkeypatched onto it later. These are
# the ids the webhook tests map to tiers.
os.environ["STRIPE_PRICE_ENTHUSIAST_M"] = "price_test_enthusiast_monthly"
os.environ["STRIPE_PRICE_ENTHUSIAST_Y"] = "price_test_enthusiast_yearly"
os.environ["STRIPE_PRICE_FULL_M"] = "price_test_full_monthly"
os.environ["STRIPE_PRICE_FULL_Y"] = "price_test_full_yearly"
os.environ["STRIPE_PRICE_EXPERT_BUMP"] = "price_test_expert_bump"
os.environ["STRIPE_PRICE_EXPERT_MEMBER"] = "price_test_expert_member"
os.environ["STRIPE_PRICE_EXPERT"] = "price_test_expert"
os.environ["STRIPE_PRICE_UNLOCK"] = "price_test_unlock"
os.environ["STRIPE_PRICE_NOTES"] = "price_test_notes"
os.environ["STRIPE_PRICE_EXPERT_RECHECK"] = "price_test_recheck"
# --------------------------------------------------------------------------

from sqlalchemy.ext.asyncio import (  # noqa: E402
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.db import Base  # noqa: E402
# Every model, so ``Base.metadata`` is complete before create_all. Missing one
# does not fail here -- it fails in whichever module runs first without another
# test having imported it, which is how the suite passed for a while by luck of
# import order.
from app.models import (  # noqa: E402,F401
    analysis, athlete, cda, chat, coach, coach_link, coach_upload, feedback, gift, lifecycle,
    order, part_report, profile, squad, store, usage, user,
)
from app.models.user import TIER_STARTER, User  # noqa: E402


@pytest.fixture
async def db() -> AsyncSession:
    """A session on a fresh, empty database — one file per test.

    Per-test isolation (rather than rollback-per-test on a shared DB) keeps the
    quota tests honest: they count rows in a window, so leftovers from another
    test would quietly change their answers.
    """
    path = _TMP_DB_DIR / f"{uuid.uuid4().hex}.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session
    await engine.dispose()
    try:
        path.unlink(missing_ok=True)
    except PermissionError:
        # Windows will not unlink a file another handle still holds, and
        # aiosqlite's connection thread can outlive engine.dispose() by a beat
        # -- reliably so after a test that rolled back a failed INSERT. The
        # directory is a mkdtemp() the OS reclaims anyway, so failing teardown
        # over it would turn a passing test red for no product reason.
        pass


@pytest.fixture
async def make_user(db: AsyncSession):
    """Factory for persisted users: ``await make_user(tier=...)``."""
    counter = {"n": 0}

    async def _make(tier: str = TIER_STARTER, **kwargs) -> User:
        counter["n"] += 1
        u = User(
            email=kwargs.pop("email", f"u{counter['n']}@example.com"),
            password_hash="x",
            tier=tier,
            **kwargs,
        )
        db.add(u)
        await db.commit()
        await db.refresh(u)
        return u

    return _make


# ---------------------------------------------------------------------------
# The golden-clip guard (tests/test_golden_clips.py)
#
# Deselected by default: each of those tests runs the whole pipeline over a
# real clip, which is 40-55 s of MediaPipe, and the clips are gitignored so on
# most machines they would only skip anyway. Opt in with `-m golden` or
# `--golden`.
# ---------------------------------------------------------------------------

def pytest_addoption(parser):
    parser.addoption(
        "--golden", action="store_true", default=False,
        help="also run the slow golden-clip regression guard",
    )


def pytest_collection_modifyitems(config, items):
    # `-m golden` is an explicit request for exactly these; don't second-guess it.
    if config.getoption("--golden") or "golden" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(
        reason="golden-clip guard: run with --golden (slow: real clips through "
               "the full pipeline)"
    )
    for item in items:
        if "golden" in item.keywords:
            item.add_marker(skip)


# ---------------------------------------------------------------------------
# The shipped front end, for the tests that read it as a string.
#
# The stylesheet used to be inlined in index.html and is now app.css, served
# from its own content-hashed URL. Several tests reach into the CSS -- the
# print rules, a class name the pair mode owns -- and every one of them broke
# on that move. They go through here now, so the next time a chunk of the
# front end changes address it is one edit rather than five.
# ---------------------------------------------------------------------------

_STATIC = Path(__file__).resolve().parents[1] / "app" / "static"


def read_spa() -> str:
    """index.html: markup, JS, and no longer the CSS."""
    return (_STATIC / "index.html").read_text(encoding="utf-8")


def read_app_css() -> str:
    """The SPA's stylesheet, wherever it currently lives."""
    return (_STATIC / "app.css").read_text(encoding="utf-8")


def read_front_end() -> str:
    """Both, concatenated -- for a check that does not care which file a
    string is in, only that the page ships it."""
    return read_spa() + "\n" + read_app_css()


@pytest.fixture(scope="session")
def app_css() -> str:
    return read_app_css()


@pytest.fixture
def first_field_forearm(monkeypatch):
    """The Kona forearm field of the first 32 positions (19-32 deg).

    A reading short of the field and still inside its band is what the "next
    gain" wording is for. The 80-rider field (9-42 deg) is wider than every arm
    band on both sides, so the logic is tested against the narrower one.
    """
    from app.services.video_analysis.biomechanics import kona_field as KF

    monkeypatch.setitem(KF.KONA_PRO_FIELD, "forearm_tilt_avg",
                        {"median": 25.4, "q1": 21.9, "q3": 27.8, "lo": 18.8, "hi": 31.6})
    monkeypatch.setitem(KF.KONA_PRO_FIELD_N, "forearm_tilt_avg", 32)
