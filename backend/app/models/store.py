"""Events from the app stores' subscriptions, as RevenueCat delivers them.

One row per webhook event, keyed by RevenueCat's own event id: they deliver at
least once and retry with the same id, and a second delivery must not announce
a sale twice. What an account is entitled to does not live here -- it is on the
user row (``store_tier`` / ``store_until``), read back from RevenueCat by
services/store_billing.
"""

from __future__ import annotations

from sqlalchemy import BigInteger, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


class StoreEvent(Base):
    __tablename__ = "store_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    # No foreign key: the event outlives a lookup that found nobody.
    user_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    type: Mapped[str] = mapped_column(String(40), nullable=False)
    product_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    environment: Mapped[str | None] = mapped_column(String(16), nullable=True)
    received_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
