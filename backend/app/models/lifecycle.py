"""The letters an account is owed, and the ones it has had (services/lifecycle.py).

One row is one letter for one person: queued when something happens (a sign-up,
a failed analysis, a payment) or when a scan finds the account in a state the
customer-journey map answers, and kept after it is sent. The unique key is what
makes the engine safe to run every ten minutes and after every restart: the
same letter cannot be queued, or sent, twice.
"""

from __future__ import annotations

from sqlalchemy import BigInteger, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base

STATE_PENDING = "pending"
STATE_SENT = "sent"
STATE_SKIPPED = "skipped"    # the reason it no longer applied is in ``note``
STATE_FAILED = "failed"      # the provider refused it; not retried


class LifecycleMail(Base):
    __tablename__ = "lifecycle_mail"
    __table_args__ = (UniqueConstraint("user_id", "kind", "ref", name="uq_lifecycle_mail"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False,
    )
    # Which rule queued it (services.lifecycle.LETTERS).
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    # What it is about, when one person can get the kind more than once: an
    # analysis id, a tier, a week. Empty for a once-per-account letter.
    ref: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    created_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    due_at_ms: Mapped[int] = mapped_column(BigInteger, index=True, nullable=False)
    state: Mapped[str] = mapped_column(String(12), default=STATE_PENDING, index=True, nullable=False)
    sent_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # The template that went out (a kind can have variants), or why it did not.
    note: Mapped[str | None] = mapped_column(String(80), nullable=True)
