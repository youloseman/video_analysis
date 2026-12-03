"""An A is never told to "Fix first" (Artur 2026-12-03).

The TT sample on the landing read 100 A over "Fix first: Lower the saddle 5mm".
On the bike an A already has nothing red (a red row caps the score at 89), so
what an A still gets is the fit plan's next step or a reading at the edge: the
label says "Worth a look", in amber, wherever the same analysis speaks.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from app.services.report_pdf import render_report_html

ROOT = Path(__file__).resolve().parents[1]
SPA = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
APP = (ROOT / "app" / "static" / "app.css").read_text(encoding="utf-8")
FLAGGED = json.loads((ROOT / "tests" / "data" / "run-treadmill-flagged.json").read_text(encoding="utf-8"))


def _fn(name: str) -> str:
    return re.search(r"function %s\(.*?\n}\n" % name, SPA, re.S).group(0)


def test_the_verdict_of_an_a_is_worth_a_look():
    body = _fn("resultVerdict")
    assert "const gradeA=r.letter_grade==='A';" in body
    assert "if(gradeA&&level==='bad') level='warn';" in body
    assert "gradeA};" in body                                  # handed on to Findings
    assert "VERDICT_CHIP={bad:'Fix first',warn:'Worth a look'" in SPA


def test_findings_and_the_home_card_say_the_same():
    assert "${v.gradeA?'Worth a look':'Fix first'}" in SPA
    assert "tips.level==='edge'||e.grade==='A'?'Worth a look'" in SPA
    assert "chip==='Worth a look'?' dfx-warn'" in SPA
    assert ".dfx-chip.dfx-warn{color:var(--m-near-text)}" in APP


def test_the_printed_report_of_an_a_says_worth_a_look():
    a = render_report_html({**FLAGGED, "letter_grade": "A"}, {})
    b = render_report_html({**FLAGGED, "letter_grade": "B"}, {})
    assert "<div class='eyebrow'>Worth a look</div>" in a
    assert "<div class='eyebrow'>Fix first</div>" not in a
    assert "<div class='eyebrow'>Fix first</div>" in b
