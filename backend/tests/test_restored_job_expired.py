"""An old tab polling a long-expired job is not an error.

PostHog, 18 Nov to 7 Dec 2026: 13 "We lost track of this analysis" errors,
every one from a tab restored on #job= (a reload, a Back, Safari reopening),
12 of them from athletes whose report was already done and saved. They read
"Please try again" and some filmed again. What must hold in index.html:

* a restored tab that gets 404/410 clears the job and opens the saved report
  if this browser holds it, else History when signed in, else the start;
* it is tracked as its own event, not as analysis_failed;
* a live run (not restored) still gets the resend after a deploy and the
  error after that, unchanged.
"""

from __future__ import annotations

from pathlib import Path

SPA = Path(__file__).resolve().parents[1] / "app" / "static" / "index.html"


def _poll_404_branch() -> str:
    html = SPA.read_text(encoding="utf-8")
    i = html.index("if(r.status===404 || r.status===410){")
    return html[i:html.index("if(!r.ok) throw new Error('http '+r.status);", i)]


def test_restored_tab_goes_to_the_saved_report_not_an_error():
    b = _poll_404_branch()
    restored = b[b.index("if(state.restored){"):]
    restored = restored[:restored.index("return;") + len("return;")]
    assert "track('restored_job_expired'" in restored
    assert "e.jobId===id" in restored
    assert "openHistory(saved.id)" in restored
    assert "else if(auth) openHistoryView()" in restored
    assert "reset(false)" in restored
    assert "fail(" not in restored


def test_restored_check_comes_after_the_deploy_resend_and_before_the_error():
    b = _poll_404_branch()
    resend = b.index("state.resubmitted=true")
    restored = b.index("if(state.restored){")
    error = b.index("We lost track of this analysis")
    assert resend < restored < error
