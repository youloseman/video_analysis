"""A Season Pass bought as a gift (services/gift_pass.py).

One row per paid Checkout Session: the code it made, who paid, who it is for,
and whether it has been used. Nobody has to have an account to buy one, so the
row carries emails rather than a user id until the code is redeemed.

``stripe_session_id`` is unique for the same reason as on ``orders``: Stripe
redelivers a webhook until it gets a 2xx, and a retry must not mint a second
code for one payment.
"""

from __future__ import annotations

from sqlalchemy import BigInteger, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base

GIFT_PAID = "paid"          # a code that can be used
GIFT_REDEEMED = "redeemed"  # used: Full is on the account that redeemed it
GIFT_VOID = "void"          # refunded or withdrawn by hand: no longer opens anything
GIFT_STATUSES = (GIFT_PAID, GIFT_REDEEMED, GIFT_VOID)


class Gift(Base):
    __tablename__ = "gifts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(16), unique=True, index=True, nullable=False)
    stripe_session_id: Mapped[str] = mapped_column(
        String(255), unique=True, index=True, nullable=False,
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default=GIFT_PAID)
    buyer_email: Mapped[str] = mapped_column(String(320), nullable=False)
    # Empty when bought "for me": the code goes to the buyer, who redeems it.
    recipient_email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    recipient_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    from_name: Mapped[str | None] = mapped_column(String(80), nullable=True)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    amount_total: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str | None] = mapped_column(String(8), nullable=True)
    created_at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    # When the recipient's letter goes, and when it went. A gift "for me" has
    # no recipient letter: both stay empty.
    send_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    sent_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    redeemed_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True,
    )
    redeemed_at_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
