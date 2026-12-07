"""A letter is not sent to an address that cannot take it.

Resend, 2026-12-04..07: 9 of the first 126 lifecycle letters bounced (7%), all
sign-ups nobody confirms. The shapes are checked by hand; the domain by its MX
record (the suite runs with LIFECYCLE_MX_CHECK=0, so the resolver is faked).
"""

from __future__ import annotations

import asyncio

import dns.asyncresolver
import dns.resolver
import pytest

from app.services import lifecycle


@pytest.mark.parametrize("email", [
    "kim@gmail.com", "r.u.n@gmail.com", "abcde+flapp@gmail.com", "lee12@googlemail.com",
    "g@yahoo.com", "dima.test.account@getflapp.com", "", None, "no-at-sign",
])
def test_shapes_that_bounce(email):
    assert not lifecycle.address_shape_ok(email)


@pytest.mark.parametrize("email", [
    "rider1@gmail.com", "a.b.c.d.e.f@gmail.com", "Rider.One@Gmail.com", "joey@yahoo.com",
    "x@icloud.com", "j@club.ca",
])
def test_shapes_that_deliver(email):
    assert lifecycle.address_shape_ok(email)


class _MX:
    def __init__(self, host: str):
        self.exchange = host


def _resolver(answers: dict):
    async def resolve(domain, rdtype, lifetime=None):
        a = answers[domain]
        if isinstance(a, Exception):
            raise a
        return [_MX(h) for h in a]
    return resolve


@pytest.fixture
def mx(monkeypatch):
    monkeypatch.setenv("LIFECYCLE_MX_CHECK", "1")
    monkeypatch.setattr(lifecycle, "_domain_ok", {})

    def use(answers):
        monkeypatch.setattr(dns.asyncresolver, "resolve", _resolver(answers))
    return use


def test_the_domain_decides(mx):
    mx({
        "gmail.com": ["gmail-smtp-in.l.google.com."],
        "gahah.com": ["."],                                   # null MX: takes no mail
        "gonrr.net": ["prd-smtp.10minutemail.com."],          # a ten-minute mailbox
        "nowhere.zz": dns.resolver.NXDOMAIN(),
        "plain.ca": dns.resolver.NoAnswer(),                  # no MX: the A record takes it
        "slow.com": dns.exception.Timeout(),                  # DNS trouble: let it go
    })
    ok = {d: asyncio.run(lifecycle.domain_takes_mail(d))
          for d in ("gmail.com", "gahah.com", "gonrr.net", "nowhere.zz", "plain.ca", "slow.com")}
    assert ok == {"gmail.com": True, "gahah.com": False, "gonrr.net": False,
                  "nowhere.zz": False, "plain.ca": True, "slow.com": True}
    assert "slow.com" not in lifecycle._domain_ok            # asked again next time
    assert asyncio.run(lifecycle.deliverable("rider1@gmail.com"))
    assert not asyncio.run(lifecycle.deliverable("kim@gmail.com"))
    assert not asyncio.run(lifecycle.deliverable("jamie@gahah.com"))
