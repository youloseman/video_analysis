"""A clip upload that drops is sent again before the athlete sees an error.

"Network error during upload" was the most common failure in PostHog (29
times, 13 people, Aug to Dec 2026); 11 of the 13 tapped Try again and it went
through. ``postUpload`` in index.html now makes that tap for them.

What must hold:

* both video uploads (one clip and the two-sided pair) go through it;
* a drop mid-file is sent again, up to UPLOAD_TRIES, then the same error as
  before (so PostHog keeps grouping it);
* a drop AFTER the last byte left is NOT sent again: the server may have
  started the job and only its answer was lost, and a second send would count
  a second analysis;
* Cancel during the pause stops the resend.

The behaviour is run in node against a fake XMLHttpRequest (skipped where node
is missing); the wiring is plain string checks, like test_pair_spa.py.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SPA = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"


@pytest.fixture(scope="module")
def html() -> str:
    return SPA.read_text(encoding="utf-8")


def _fn(html: str, name: str) -> str:
    i = html.index(f"function {name}(")
    j = html.index("\nfunction ", i + 10)
    return html[i:j]


def test_both_video_uploads_go_through_the_retry(html):
    assert "postUpload('/analyze', fd," in _fn(html, "analyze")
    assert "postUpload('/analyze-pair', fd," in _fn(html, "analyzePair")
    # No second, bare XHR left behind in either.
    assert "new XMLHttpRequest" not in _fn(html, "analyze")
    assert "new XMLHttpRequest" not in _fn(html, "analyzePair")


def test_cancel_stops_a_waiting_resend(html):
    assert "clearTimeout(state.uploadRetry)" in _fn(html, "cancelRun")


_HARNESS = r"""
const SRC = %(src)s, CONSTS = %(consts)s, SCRIPT = %(script)s;
const log = [];
const state = {mode:'video', sport:'bike', duration:14};
let attempt = 0, clock = 0;
Date.now = () => clock;
const timers = [];
function setTimeout(f){ timers.push(f); return timers.length; }
function clearTimeout(id){ if(id) timers[id-1] = null; }
function getToken(){ return null; }
function track(ev, p){ log.push(['track', ev, p.try, p.at_pct]); }
function stage(){} function announce(){} function setFill(){}
function fail(msg){ log.push(['fail', msg]); }
class XMLHttpRequest {
  constructor(){ this.upload = {}; this.n = ++attempt; }
  open(){} setRequestHeader(){}
  send(){
    const plan = SCRIPT[this.n-1];
    const total = 36500000, sent = plan === 'drop_after_upload' ? total : 27600000;
    if(plan === 'cut') clock += 300000;   // Railway's edge closes the request at 300 s
    this.upload.onprogress({lengthComputable:true, loaded:sent, total});
    if(plan === 'ok'){ this.status = 200; this.onload(); }
    else this.onerror();
  }
}
eval(CONSTS + '\n' + SRC);
postUpload('/analyze', null, ()=>{}, xhr=>log.push(['loaded', xhr.n]));
while(timers.some(Boolean)){ const i = timers.findIndex(Boolean); const f = timers[i]; timers[i] = null; f(); }
console.log(JSON.stringify({attempts: attempt, log}));
"""


def _run(html: str, script: list[str]) -> dict:
    src = _fn(html, "postUpload")
    consts = (re.search(r"const UPLOAD_TRIES=.*?;\n", html).group(0)
              + re.search(r"const UPLOAD_CAP_MS=.*?;\n", html).group(0) + _fn(html, "slowUploadMsg"))
    js = _HARNESS % {"src": json.dumps(src), "consts": json.dumps(consts),
                     "script": json.dumps(script)}
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@needs_node
def test_one_drop_then_through(html):
    r = _run(html, ["drop", "ok"])
    assert r["attempts"] == 2
    assert r["log"][-1] == ["loaded", 2]
    assert not any(e[0] == "fail" for e in r["log"])
    assert ["track", "upload_retried", 2, 76] in r["log"]


@needs_node
def test_gives_up_after_three_with_the_old_message(html):
    r = _run(html, ["drop", "drop", "drop", "ok"])
    assert r["attempts"] == 3
    fails = [e for e in r["log"] if e[0] == "fail"]
    assert len(fails) == 1
    assert fails[0][1].startswith("Network error during upload")


@needs_node
def test_a_drop_after_the_whole_file_is_not_sent_twice(html):
    r = _run(html, ["drop_after_upload", "ok"])
    assert r["attempts"] == 1
    assert [e[0] for e in r["log"]] == ["fail"]


@needs_node
def test_a_try_cut_at_the_five_minute_cap_is_not_sent_again(html):
    """2026-12-07: 36.5 MB at 0.1 MB/s, cut at 70-85% three times. The next
    try starts from zero at the same speed, so: one try, and the way out."""
    r = _run(html, ["cut", "ok"])
    assert r["attempts"] == 1
    assert ["track", "upload_too_slow", 1, 76] in r["log"]
    fails = [e[1] for e in r["log"] if e[0] == "fail"]
    assert len(fails) == 1
    assert "about 7 minutes" in fails[0] and "the limit is 5" in fails[0]
    assert "Trim it to 9 seconds" in fails[0]
    assert "—" not in fails[0]
