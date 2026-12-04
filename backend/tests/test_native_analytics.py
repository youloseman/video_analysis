"""The store apps send analytics too.

On the web the server injects the PostHog loader into every page it serves.
The app bundle is a copy of index.html off disk, so for a month the iOS and
Android apps sent nothing and their use could not be read at all.
``mobile/scripts/sync-www.mjs`` now takes the loader the live server serves,
ships PostHog's library inside the app, and the bridge tags every event with
the platform. Pinned here: the shape the build script looks for is the shape
the server writes, so a change to one cannot silently switch the apps off.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYNC = (ROOT / "mobile" / "scripts" / "sync-www.mjs").read_text(encoding="utf-8")
BRIDGE = (ROOT / "mobile" / "bridge" / "bridge.js").read_text(encoding="utf-8")


def _server_snippet(monkeypatch) -> str:
    import dataclasses

    from app.services import analytics

    monkeypatch.setattr(analytics, "settings", dataclasses.replace(
        analytics.settings, posthog_key="phc_test", posthog_host="https://us.i.posthog.com"))
    analytics.snippet_html.cache_clear()
    try:
        return analytics.snippet_html()
    finally:
        analytics.snippet_html.cache_clear()


def test_the_build_finds_the_loader_the_server_writes(monkeypatch) -> None:
    snippet = _server_snippet(monkeypatch)
    assert snippet, "snippet_html returned nothing with a key set"
    # The same three patterns sync-www.mjs uses, in Python's dialect.
    m = re.search(r"<script>\(function\(w,d\)\{\s*var KEY=[\s\S]*?</script>", snippet)
    assert m, "sync-www.mjs would not find the loader in the served page"
    assert re.search(r'ASSETS=("[^"]+")', m.group(0))
    assert "ASSETS+'/static/array.js'" in m.group(0), "the library path the build rewrites is gone"
    assert "ASSETS+'/static/array.js'" in SYNC and "vendor/posthog-array.js" in SYNC


def test_the_library_ships_inside_the_app() -> None:
    """No code fetched at run time: the bundle carries PostHog's library."""
    assert "writeFileSync(join(wwwDir, VENDOR_JS)" in SYNC
    assert "/static/array.js')" in SYNC


def test_the_loader_runs_before_the_bridge_and_the_bridge_tags_events() -> None:
    inject = SYNC[SYNC.index("const inject = ["):]
    assert inject.index("analytics.script") < inject.index('<script src="bridge.js">')
    assert "flappAnalytics.register(" in BRIDGE
    assert "app_shell: 'native'" in BRIDGE and "getPlatform()" in BRIDGE


def test_no_network_means_no_analytics_not_a_failed_build() -> None:
    body = SYNC[SYNC.index("async function analyticsLoader"):SYNC.index("const analytics = await")]
    assert "catch (err)" in body and "return null" in body
