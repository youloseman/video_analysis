"""Async SQLAlchemy engine + session + Base for accounts.

Local dev uses SQLite (default DATABASE_URL); production uses Postgres on
Railway. Tables are created on startup (``init_db``) -- fine for the current
simple schema; switch to Alembic migrations when the schema starts evolving.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.core.config import settings

logger = structlog.get_logger()


class Base(DeclarativeBase):
    pass


engine = create_async_engine(settings.async_database_url, pool_pre_ping=True)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding a scoped async session."""
    async with SessionLocal() as session:
        yield session


def _existing_columns(conn, table: str) -> set[str]:
    """Column names on ``table`` via SQLAlchemy's dialect inspector (works for
    both SQLite and Postgres)."""
    from sqlalchemy import inspect

    insp = inspect(conn)
    if table not in insp.get_table_names():
        return set()
    return {c["name"] for c in insp.get_columns(table)}


def _migrate_users(conn) -> None:
    """Lightweight, idempotent schema evolution for the ``users`` table.

    We don't use Alembic yet and ``create_all`` never ALTERs existing tables,
    so newly added columns must be back-filled here on startup. Safe to run on
    every boot: each step checks the current schema first.
    """
    from app.models.user import TIER_STARTER

    cols = _existing_columns(conn, "users")
    if not cols:  # fresh DB -- create_all already built the current schema.
        return

    if "tier" not in cols:
        # Add the column with a safe default, then backfill from is_pro:
        # legacy pro accounts -> enthusiast, everyone else -> starter.
        conn.execute(text(
            f"ALTER TABLE users ADD COLUMN tier VARCHAR(20) "
            f"NOT NULL DEFAULT '{TIER_STARTER}'"
        ))
        if "is_pro" in cols:
            conn.execute(text(
                "UPDATE users SET tier = 'enthusiast' WHERE is_pro = true"
            ))
        logger.info("MIGRATED", change="users.tier added + backfilled")

    # Billing columns (Stage 4). Nullable -> no backfill needed.
    if "stripe_customer_id" not in cols:
        conn.execute(text("ALTER TABLE users ADD COLUMN stripe_customer_id VARCHAR(64)"))
        logger.info("MIGRATED", change="users.stripe_customer_id added")
    if "subscription_status" not in cols:
        conn.execute(text("ALTER TABLE users ADD COLUMN subscription_status VARCHAR(32)"))
        logger.info("MIGRATED", change="users.subscription_status added")
    # A plan bought in the store app (services/store_billing). Nullable, no
    # backfill: nobody had one before the columns. No index from the ALTER,
    # as for stripe_customer_id: a lookup per webhook over a few thousand rows.
    for _col, _ddl in (
        ("store_customer_id", "ALTER TABLE users ADD COLUMN store_customer_id VARCHAR(64)"),
        ("store_tier", "ALTER TABLE users ADD COLUMN store_tier VARCHAR(20)"),
        ("store_until", "ALTER TABLE users ADD COLUMN store_until TIMESTAMP WITH TIME ZONE"),
        ("store_name", "ALTER TABLE users ADD COLUMN store_name VARCHAR(20)"),
    ):
        if _col not in cols:
            conn.execute(text(_ddl))
            logger.info("MIGRATED", change=f"users.{_col} added")
    if "expert_credits" not in cols:
        # NOT NULL with a default, unlike the nullable billing columns above:
        # every read of this is arithmetic ("do they have one left?"), and a
        # NULL balance would make that a three-way answer.
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN expert_credits INTEGER NOT NULL DEFAULT 0"
        ))
        # Anyone already on Full paid for a term that included a review they
        # had no way to claim, because the mechanism did not exist. Grant it.
        conn.execute(text(
            "UPDATE users SET expert_credits = 1 WHERE tier = 'full'"
        ))
        logger.info("MIGRATED", change="users.expert_credits added + granted to full")
    if "unlock_credits" not in cols:
        # Same shape as expert_credits: arithmetic on every read, so never NULL.
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN unlock_credits INTEGER NOT NULL DEFAULT 0"
        ))
        logger.info("MIGRATED", change="users.unlock_credits added")
    if "free_preview_job_id" not in cols:
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN free_preview_job_id VARCHAR(64)"
        ))
        # Left NULL for everyone, including existing accounts: they signed up
        # when the free tier showed a score and nothing else, so giving them
        # the preview is a reason to come back rather than a giveaway.
        logger.info("MIGRATED", change="users.free_preview_job_id added")
    if "expert_credit_grant_ref" not in cols:
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN expert_credit_grant_ref VARCHAR(255)"
        ))
        logger.info("MIGRATED", change="users.expert_credit_grant_ref added")
    if "height_cm" not in cols:
        # Nullable with no backfill on purpose: NULL means "not told", which
        # the analysis handles by falling back to a population average and
        # saying so. Inventing a height for existing accounts would silently
        # change their centimetre readings on the next clip.
        conn.execute(text("ALTER TABLE users ADD COLUMN height_cm INTEGER"))
        logger.info("MIGRATED", change="users.height_cm added")
    if "notify_on_ready" not in cols:
        # Existing accounts opt in, same as new ones: the mail only fires when
        # somebody has already left the page their result landed on, and every
        # copy of it carries a one-click unsubscribe.
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN notify_on_ready BOOLEAN "
            "NOT NULL DEFAULT true"
        ))
        logger.info("MIGRATED", change="users.notify_on_ready added")
    if "news_opt_out" not in cols:
        # Spelled ``false``, never an integer: Postgres refuses a numeric
        # default for a BOOLEAN (that mistake once took prod down for 4 h).
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN news_opt_out BOOLEAN "
            "NOT NULL DEFAULT false"
        ))
        logger.info("MIGRATED", change="users.news_opt_out added")
    if "promo_code" not in cols:
        conn.execute(text("ALTER TABLE users ADD COLUMN promo_code VARCHAR(32)"))
        logger.info("MIGRATED", change="users.promo_code added")
    # Consent (models/user.py). Existing accounts get NO marketing consent:
    # nobody ticked a box for them, and consent cannot be backfilled. Spelled
    # ``false`` and WITH TIME ZONE for the Postgres reasons recorded above.
    for _col, _ddl in (
        ("privacy_accepted_at",
         "ALTER TABLE users ADD COLUMN privacy_accepted_at TIMESTAMP WITH TIME ZONE"),
        ("marketing_opt_in",
         "ALTER TABLE users ADD COLUMN marketing_opt_in BOOLEAN NOT NULL DEFAULT false"),
        ("marketing_changed_at",
         "ALTER TABLE users ADD COLUMN marketing_changed_at TIMESTAMP WITH TIME ZONE"),
        # Aero research (2026-11-10): the same shape, the same reason for no
        # backfill -- nobody has said yes yet.
        ("research_opt_in",
         "ALTER TABLE users ADD COLUMN research_opt_in BOOLEAN NOT NULL DEFAULT false"),
        ("research_changed_at",
         "ALTER TABLE users ADD COLUMN research_changed_at TIMESTAMP WITH TIME ZONE"),
    ):
        if _col not in cols:
            conn.execute(text(_ddl))
            logger.info("MIGRATED", change=f"users.{_col} added")
    # Off-bike mobility. All nullable with no backfill: NULL means "has not
    # done the screens", and that is a state the analysis has to handle
    # anyway -- no data is not a verdict.
    for _col, _ddl in (
        ("mobility_hamstring_deg",
         "ALTER TABLE users ADD COLUMN mobility_hamstring_deg FLOAT"),
        ("mobility_hip_flexion_deg",
         "ALTER TABLE users ADD COLUMN mobility_hip_flexion_deg FLOAT"),
        # WITH TIME ZONE, spelled out: the model declares DateTime(timezone=True)
        # and the value written is tz-aware. A bare TIMESTAMP is *without* time
        # zone in Postgres, so create_all on a fresh database and this ALTER on
        # an existing one would produce two different columns -- and the
        # existing one would reject every write. SQLite parses the long form
        # fine. Same class of bug as the notify_on_ready DEFAULT 1 that took
        # production down: SQLite accepts what Postgres refuses, and the test
        # suite only ever sees SQLite.
        ("mobility_measured_at",
         "ALTER TABLE users ADD COLUMN mobility_measured_at TIMESTAMP WITH TIME ZONE"),
        ("mobility_goal",
         "ALTER TABLE users ADD COLUMN mobility_goal VARCHAR(16)"),
        # The athlete card's kept half (services/athlete_card.py), 2026-12-03.
        # TEXT with no DEFAULT: one spelling, both dialects, NULL = nothing told.
        ("athlete_about",
         "ALTER TABLE users ADD COLUMN athlete_about TEXT"),
    ):
        if _col not in cols:
            conn.execute(text(_ddl))
            logger.info("MIGRATED", change=f"users.{_col} added")

    if "tier_until" not in cols:
        # WITH TIME ZONE spelled out, for the reason the mobility column above
        # records: the model declares DateTime(timezone=True) and a bare
        # TIMESTAMP is *without* time zone on Postgres, so create_all on a
        # fresh database and this ALTER on an existing one would produce two
        # different columns -- and the existing one would reject every write.
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN tier_until TIMESTAMP WITH TIME ZONE"
        ))
        # NULL for everyone, and that is correct rather than lazy: every tier
        # that exists today is either free, bought through Stripe, or admin.
        # None of those expire, and inventing an end date for them would
        # revoke a plan somebody is paying for.
        logger.info("MIGRATED", change="users.tier_until added")

    if "crank_until" not in cols:
        # WITH TIME ZONE for the reason tier_until spells out above. NULL for
        # everyone until scripts/keep_crank.py writes the Enthusiasts' dates.
        conn.execute(text(
            "ALTER TABLE users ADD COLUMN crank_until TIMESTAMP WITH TIME ZONE"
        ))
        logger.info("MIGRATED", change="users.crank_until added")

    if "tier_after_grant" not in cols:
        # Nullable, no default: NULL is the truth for every account today.
        conn.execute(text("ALTER TABLE users ADD COLUMN tier_after_grant VARCHAR(20)"))
        logger.info("MIGRATED", change="users.tier_after_grant added")

    # Promote the configured admin account (idempotent).
    admin = (settings.admin_email or "").strip().lower()
    if admin:
        conn.execute(
            text("UPDATE users SET tier = 'admin' WHERE lower(email) = :e"),
            {"e": admin},
        )


def _migrate_orders(conn) -> None:
    """Same idempotent, Alembic-less evolution as ``_migrate_users``.

    The Expert Review deliverable (which analysis was bought, the report itself,
    when it shipped) landed after the first orders were already in the table.
    """
    cols = _existing_columns(conn, "orders")
    if not cols:  # fresh DB -- create_all already built the current schema.
        return
    # Match what the model declares per dialect (JSONB on Postgres), or the
    # column ends up a plain JSON that the ORM then treats as JSONB.
    json_type = "JSONB" if conn.dialect.name == "postgresql" else "JSON"
    # All nullable, so no backfill: an order placed before this existed simply
    # has no linked analysis, which is the truth about it.
    for name, ddl in (
        ("analysis_client_id", "ALTER TABLE orders ADD COLUMN analysis_client_id VARCHAR(64)"),
        ("report", f"ALTER TABLE orders ADD COLUMN report {json_type}"),
        ("delivered_at_ms", "ALTER TABLE orders ADD COLUMN delivered_at_ms BIGINT"),
        ("read_at_ms", "ALTER TABLE orders ADD COLUMN read_at_ms BIGINT"),
    ):
        if name not in cols:
            conn.execute(text(ddl))
            logger.info("MIGRATED", change=f"orders.{name} added")


def _migrate_analyses(conn) -> None:
    """Same idempotent, Alembic-less evolution as the two above.

    ``job_id`` links a stored analysis to the footage it came from. Rows written
    before it existed keep NULL, which is the truth about them: those clips were
    swept hours after the analysis and nothing recorded where they had been.
    """
    cols = _existing_columns(conn, "analyses")
    if not cols:  # fresh DB -- create_all already built the current schema.
        return
    if "job_id" not in cols:
        conn.execute(text("ALTER TABLE analyses ADD COLUMN job_id VARCHAR(64)"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_analyses_job_id ON analyses (job_id)"
        ))
        logger.info("MIGRATED", change="analyses.job_id added")
    json_type = "JSONB" if conn.dialect.name == "postgresql" else "JSON"
    if "result" not in cols:
        # NULL for every row written before this: those analyses were trimmed
        # before anything could store them, so there is genuinely nothing to
        # back-fill. They stay unsellable, and the reader says so rather than
        # offering an unlock that would reveal an empty report.
        conn.execute(text(f"ALTER TABLE analyses ADD COLUMN result {json_type}"))
        logger.info("MIGRATED", change="analyses.result added")
    if "preview" not in cols:
        conn.execute(text(
            "ALTER TABLE analyses ADD COLUMN preview BOOLEAN NOT NULL DEFAULT false"
        ))
        logger.info("MIGRATED", change="analyses.preview added")
    if "unlocked_at_ms" not in cols:
        conn.execute(text("ALTER TABLE analyses ADD COLUMN unlocked_at_ms BIGINT"))
        logger.info("MIGRATED", change="analyses.unlocked_at_ms added")
    if "keyframe" not in cols:
        # TEXT, not VARCHAR(n): it holds a base64 data URI of an annotated
        # frame, which is ~45 KB and has no sensible upper bound. Nullable with
        # no SQL backfill -- moving the existing frames out of ``data`` means
        # parsing JSON per row, which is a different operation in every dialect
        # and exactly the kind of thing that has taken this service down
        # before. services/keyframe_store.py does it in Python instead, after
        # startup, through the ORM.
        conn.execute(text("ALTER TABLE analyses ADD COLUMN keyframe TEXT"))
        logger.info("MIGRATED", change="analyses.keyframe added")
    if "profile_id" not in cols:
        # No FK in the ALTER: SQLite cannot add one to an existing table, and
        # the column is nullable anyway -- a deleted profile is meant to leave
        # its analyses behind rather than take them with it.
        conn.execute(text("ALTER TABLE analyses ADD COLUMN profile_id INTEGER"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_analyses_profile_id "
            "ON analyses (profile_id)"
        ))
        logger.info("MIGRATED", change="analyses.profile_id added")
    if "athlete_id" not in cols:
        # Same shape as profile_id, for the same reasons: nullable, no
        # default, no FK in the ALTER. NULL is the truth about every row
        # written before rosters existed -- the account holder's own clip.
        conn.execute(text("ALTER TABLE analyses ADD COLUMN athlete_id INTEGER"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_analyses_athlete_id "
            "ON analyses (athlete_id)"
        ))
        logger.info("MIGRATED", change="analyses.athlete_id added")


def _migrate_profiles(conn) -> None:
    """Same idempotent, Alembic-less evolution as the ones above.

    Both columns are nullable with no default: a profile made before them was
    never told its crank or position, and NULL is the truth about that.
    """
    cols = _existing_columns(conn, "profiles")
    if not cols:  # fresh DB -- create_all already built the current schema.
        return
    if "crank_length_mm" not in cols:
        conn.execute(text("ALTER TABLE profiles ADD COLUMN crank_length_mm FLOAT"))
        logger.info("MIGRATED", change="profiles.crank_length_mm added")
    if "bike_position" not in cols:
        conn.execute(text("ALTER TABLE profiles ADD COLUMN bike_position VARCHAR(16)"))
        logger.info("MIGRATED", change="profiles.bike_position added")
    if "athlete_id" not in cols:
        conn.execute(text("ALTER TABLE profiles ADD COLUMN athlete_id INTEGER"))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_profiles_athlete_id ON profiles (athlete_id)"
        ))
        logger.info("MIGRATED", change="profiles.athlete_id added")
    # What the bike is (services/bike_catalog.py). Plain types both engines
    # spell the same way, nullable, no DEFAULT.
    for col, ddl in (
        ("bike_family", "VARCHAR(40)"),
        ("bike_model", "VARCHAR(80)"),
        ("frame_size", "VARCHAR(12)"),
        ("bike_year", "INTEGER"),
        ("bike_generation", "VARCHAR(80)"),
    ):
        if col not in cols:
            conn.execute(text(f"ALTER TABLE profiles ADD COLUMN {col} {ddl}"))
            logger.info("MIGRATED", change=f"profiles.{col} added")


def _migrate_cda(conn) -> None:
    """Measured CdA rows learn what each test changed (services/cda_math).
    Nullable, no DEFAULT: a row logged before the tag was never told."""
    cols = _existing_columns(conn, "cda_measurements")
    if not cols:
        return
    if "variable" not in cols:
        conn.execute(text("ALTER TABLE cda_measurements ADD COLUMN variable VARCHAR(16)"))
        logger.info("MIGRATED", change="cda_measurements.variable added")


def _migrate_chat(conn) -> None:
    """Chat answers learn what they cost (services/report_chat budget).
    Nullable, no DEFAULT: an answer stored before was never measured."""
    cols = _existing_columns(conn, "chat_messages")
    if not cols:
        return
    for col in ("tokens_in", "tokens_out"):
        if col not in cols:
            conn.execute(text(f"ALTER TABLE chat_messages ADD COLUMN {col} INTEGER"))
            logger.info("MIGRATED", change=f"chat_messages.{col} added")


async def init_db() -> None:
    # Import models so they register on Base.metadata before create_all.
    from app.models import (  # noqa: F401
        analysis, athlete, cda, chat, coach, coach_link, coach_upload, feedback, gift, lifecycle,
        order, part_report, profile, squad, store, usage, user,
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.run_sync(_migrate_users)
        await conn.run_sync(_migrate_orders)
        await conn.run_sync(_migrate_analyses)
        await conn.run_sync(_migrate_profiles)
        await conn.run_sync(_migrate_cda)
        await conn.run_sync(_migrate_chat)
    logger.info("DB_READY", backend=settings.async_database_url.split("://", 1)[0])
