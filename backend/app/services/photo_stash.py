"""What a $4 unlock of a free photo would open, held until its history entry is saved.

A free photo comes back as the teaser: the score and a skeleton with its
numbers held back. To sell that report for $4 (Artur, 2026-11-28) the server
must hold what the buyer gets, because the client never received it and
cannot be the authority on what it paid for -- the same rule
``api/me._attach_result`` applies to a clip, which takes the full result from
the job store. A photo has no job, so the photo route parks the result here
under a short token, returns the token with the teaser, and the history save
(``/me/analyses``, ``photoToken`` on the entry) copies it onto the row.

What is held is small on purpose (main._hold_free_photo): the numbers already
measured, the pose, and one reduced frame with the numbers drawn. Photos are
the cheapest thing to upload and most are never bought, so nothing is
prepared for a sale that costs money or much space: the coaching is written
on the unlock, not before (api/me._ensure_coaching).

In memory, like the job store, and for the same reason it is enough: the
client saves the entry within a second of the result appearing. Owner-checked:
a token is useless to anybody but the account it was issued to.
"""
from __future__ import annotations

import secrets
import threading
import time
from typing import Any

# The client saves within seconds; an hour covers a tab left open over a
# joint adjustment and a re-save, and nothing longer is worth the memory.
TTL_SECONDS = 3600
# A held photo is 100-240 KB, nearly all of it the frame. A ceiling keeps a
# burst of free photos from holding the box's memory for the hour.
MAX_ENTRIES = 300

_lock = threading.Lock()
_store: dict[str, tuple[int, float, dict[str, Any]]] = {}


def _sweep(now: float) -> None:
    for k in [k for k, (_, exp, _) in _store.items() if exp <= now]:
        del _store[k]
    while len(_store) >= MAX_ENTRIES:
        # Dicts keep insertion order: the first key is the oldest.
        del _store[next(iter(_store))]


def put(user_id: int, result: dict[str, Any]) -> str:
    """Hold ``result`` for ``user_id``; returns the token that names it."""
    token = "p" + secrets.token_urlsafe(12)
    now = time.time()
    with _lock:
        _sweep(now)
        _store[token] = (user_id, now + TTL_SECONDS, result)
    return token


def get(user_id: int, token: str | None) -> dict[str, Any] | None:
    """The held result, if ``token`` is this account's and still live."""
    if not token or not isinstance(token, str):
        return None
    with _lock:
        item = _store.get(token)
    if item is None:
        return None
    owner, exp, result = item
    if owner != user_id or exp <= time.time():
        return None
    return result


def clear() -> None:
    """Tests only."""
    with _lock:
        _store.clear()
