"""The Full plan's PDF report: a designed A4 document per analysis.

Built from the committed /examples samples -- real measurements of real
footage -- so the document is checked against the shapes the analyzer
actually produces: a run with a training plan, a bike with a fit plan.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.api import me
from app.models.analysis import Analysis
from app.models.user import TIER_ENTHUSIAST, TIER_FULL
from app.services.report_pdf import markdown, plan_rows, render_report_html

EXAMPLES = Path(__file__).resolve().parents[1] / "content" / "examples"


def example(slug: str) -> dict:
    return json.loads((EXAMPLES / f"{slug}.json").read_text(encoding="utf-8"))


# The run sample as it read until 2026-12-02 (94, overstride flagged, a drill in
# its plan). The sample was rerun then and now reads 99 with nothing to fix, so a
# PDF with a plan to print needs this one.
FLAGGED_RUN = Path(__file__).resolve().parent / "data" / "run-treadmill-flagged.json"


def flagged_run() -> dict:
    return json.loads(FLAGGED_RUN.read_text(encoding="utf-8"))


def test_the_coach_markdown_is_escaped_and_structured():
    html = markdown("## Fix first\n**Saddle** <script>x</script>\n\n- one\n- two")
    assert "<h3>Fix first</h3>" in html
    assert "<b>Saddle</b>" in html and "<script>" not in html
    assert "<ul><li>one</li><li>two</li></ul>" in html


def test_a_run_reads_its_numbers_from_the_plan():
    rows = plan_rows(flagged_run())
    by = {r["field"]: r for r in rows}
    assert by["cadence"]["status"] == "good" and by["cadence"]["band"] == (170.0, 190.0)
    assert by["overstride"]["status"] == "bad" and by["overstride"]["band"] == (0.0, 0.15)


def test_a_run_report_has_the_plan_and_the_numbers():
    html = render_report_html(flagged_run(), {"athlete": "a@b.c"})
    assert "Technique Report" in html and "Fix these, in this order" in html
    assert "Quick-Feet Cadence Drill" in html
    assert "Every measurement, against its range" in html


def test_a_bike_report_turns_the_fit_plan_into_the_plan():
    sample = example("bike-road")
    # The sample's own bar step raised the bars for a low road trunk, which is a
    # racing position now (current_road_trunk, 2026-11-22): a bar step that still
    # stands is given here.
    bars = {"component": "bar_position", "status": "needs_adjustment", "metric_name": "trunk_angle",
            "current_value": 60.0, "target_range": [40, 55], "action": "lower_bars", "amount": "",
            "reason": "Trunk angle is 60 deg (optimal 40-55 deg).", "priority": 3}
    sample = {**sample, "fit_plan": {**sample["fit_plan"], "diagnostics": [bars]}}
    assert "Bar position:" in render_report_html(sample, {})
    # In the order the fit plan gives: saddle before the bars.
    saddle = {"component": "saddle_height", "status": "needs_adjustment", "metric_name": "knee_at_bdc",
              "action": "lower_saddle", "amount": "5mm", "reason": "Knee reads open.", "priority": 1}
    fit = {**sample["fit_plan"], "diagnostics": [saddle, *sample["fit_plan"]["diagnostics"]]}
    html = render_report_html({**sample, "fit_plan": fit}, {})
    assert "Lower saddle 5mm" in html
    assert html.index("Saddle height:") < html.index("Bar position:")


def _filmed(*checks: dict) -> dict:
    return {"sport_type": "bike", "camera_side": "right",
            "sport_specific_metrics": {"capture_report": {"checks": list(checks)}}}


CHAIN = {"id": "drive_side", "status": "warn", "measured": "drive side"}
SMALL = {"id": "framing", "status": "warn", "label": "How much of the frame you fill",
         "measured": "320 px tall (25% of the frame height)"}


def test_the_report_says_how_the_clip_was_filmed():
    html = render_report_html(_filmed(CHAIN, SMALL), {})
    assert "How this clip was filmed" in html and "reads about 8 to 10" not in html
    assert "Small in the frame: 320 px tall" in html and "right side · chainring side" in html
    # "Keep filming the same way" can't stand under "film the other side".
    assert "Keep filming the same way" not in html


def test_a_coachs_note_is_not_followed_by_nothing_to_report():
    """The coach has just said what to work on; "nothing is outside its range" argues with them."""
    clean = _filmed({"id": "framing", "status": "good"})
    assert "Nothing in this clip" in render_report_html(clean, {})
    html = render_report_html(clean, {"coach_note": "Drop the saddle 5 mm."})
    assert "Drop the saddle 5 mm." in html and "Nothing in this clip" not in html


def test_a_clean_clip_has_no_filming_note():
    assert "How this clip was filmed" not in render_report_html(_filmed({"id": "framing", "status": "good"}), {})


def test_a_coachs_bars_reach_the_report():
    html = render_report_html(_filmed(CHAIN, SMALL), {"capture_bars": {"small_px": 300, "drive_side": False}})
    assert "How this clip was filmed" not in html


def test_the_document_has_a_phone_layout_and_stays_a4_in_print():
    css = render_report_html(_filmed(), {})
    assert "@media screen and (max-width:720px)" in css
    assert "size:A4" in css


def test_nothing_from_the_result_is_written_unescaped():
    res = example("run-treadmill")
    res["detected_issues"] = [{"type": "x", "value": "<b>v</b>", "recommendation": "<img src=x onerror=1>"}]
    html = render_report_html(res, {"athlete": "<script>"})
    assert "<img src=x" not in html and "<script>" not in html


async def _stored(db, user, slug="run-treadmill"):
    row = Analysis(user_id=user.id, client_id="h1", job_id="j1", created_at_ms=1,
                   data={"id": "h1"}, result={**example(slug), "ai_recommendations": {"report": "## Fix first\nX"}})
    db.add(row)
    await db.commit()
    return row


async def test_full_gets_the_report(db, make_user):
    user = await make_user(tier=TIER_FULL)
    await _stored(db, user)
    resp = await me.analysis_report("h1", user, db)
    assert resp.status_code == 200 and b"Technique Report" in resp.body


async def test_the_report_is_a_full_plan_feature(db, make_user):
    user = await make_user(tier=TIER_ENTHUSIAST)
    await _stored(db, user)
    with pytest.raises(HTTPException) as exc:
        await me.analysis_report("h1", user, db)
    assert exc.value.status_code == 402


async def test_someone_elses_analysis_is_a_404(db, make_user):
    owner = await make_user(tier=TIER_FULL)
    other = await make_user(tier=TIER_FULL)
    await _stored(db, owner)
    with pytest.raises(HTTPException) as exc:
        await me.analysis_report("h1", other, db)
    assert exc.value.status_code == 404


def test_the_cover_shows_what_the_score_is_built_from():
    from app.services.report_pdf import breakdown_items

    items = breakdown_items(example("bike-road"))
    assert items and items[0]["name"] == "Knee at bottom" and items[0]["weight"] == 0.25
    html = render_report_html(example("bike-road"), {})
    assert "Score built from" in html


def test_a_photo_breakdown_comes_from_its_own_score():
    from app.services.report_pdf import breakdown_items

    res = {"sport": "bike", "score": {"overall_score": 80, "per_angle": {
        "knee": {"score": 90, "weight": 0.24}, "elbow": {"score": 41, "weight": 0.11}}}}
    items = breakdown_items(res)
    assert [i["name"] for i in items] == ["Knee", "Elbow"]
    assert "80" in render_report_html(res, {})


def test_the_numbers_are_drawn_like_the_app():
    html = render_report_html(example("bike-road"), {})
    assert "class='mt'" in html and "class='gr-band'" in html and "class='gr-mk " in html


# --- the clip a report is read against

async def _clip(db, user, cid, at, **kw) -> Analysis:
    result = {"sport_type": "bike", "technique_score": kw.pop("score", 70), "camera_side": kw.pop("side", "left"),
              "cycling_position": kw.pop("position", "road_hoods"), "sport_specific_metrics": kw.pop("metrics", {})}
    row = Analysis(user_id=user.id, client_id=cid, created_at_ms=at, sport="bike", kind="video",
                   result=result, data=kw.pop("data", {}), **kw)
    db.add(row)
    await db.commit()
    return row


async def test_the_previous_clip_is_the_latest_like_for_like_one(db, make_user):
    user = await make_user(TIER_FULL)
    await _clip(db, user, "old", 1_000_000)
    await _clip(db, user, "prev", 2_000_000, score=71)
    now = await _clip(db, user, "now", 3_000_000)
    await _clip(db, user, "later", 4_000_000, score=99)
    prev = await me._previous_clip(db, now, None)
    assert prev["result"]["technique_score"] == 71 and prev["filmed"] == "1 Jan 1970"


async def test_a_different_side_or_position_is_no_before(db, make_user):
    """The two sides of a bike read the knee apart, so the gap would be the camera."""
    user = await make_user(TIER_FULL)
    await _clip(db, user, "side", 1_000_000, side="right")
    await _clip(db, user, "pos", 1_500_000, position="road_drops")
    now = await _clip(db, user, "now", 3_000_000)
    assert await me._previous_clip(db, now, None) is None


async def test_a_clip_with_doubtful_numbers_is_no_before(db, make_user):
    user = await make_user(TIER_FULL)
    bad = {"capture_report": {"checks": [{"id": "framing", "status": "bad", "label": "How much of the frame you fill",
                                          "measured": "200 px tall"}]}}
    await _clip(db, user, "bad", 1_000_000, metrics=bad)
    now = await _clip(db, user, "now", 3_000_000)
    assert await me._previous_clip(db, now, None) is None
    # A coach whose own size bar passes it can read against it.
    assert await me._previous_clip(db, now, {"small_px": 150}) is not None


async def test_the_date_filmed_decides_what_came_before(db, make_user):
    user = await make_user(TIER_FULL)
    await _clip(db, user, "uploaded_late", 5_000_000, data={"filmedAt": 1_000_000})
    now = await _clip(db, user, "now", 3_000_000)
    assert (await me._previous_clip(db, now, None)) is not None


async def test_a_preview_or_another_account_is_no_before(db, make_user):
    user = await make_user(TIER_FULL)
    other = await make_user(TIER_FULL)
    await _clip(db, user, "preview", 1_000_000, preview=True)
    await _clip(db, other, "theirs", 2_000_000)
    now = await _clip(db, user, "now", 3_000_000)
    assert await me._previous_clip(db, now, None) is None


async def test_the_report_route_reads_against_the_previous_clip(db, make_user):
    user = await make_user(TIER_FULL)
    bands = {"knee_at_bdc": {"lo": 135, "hi": 145}}
    await _clip(db, user, "prev", 1_000_000, metrics={"knee_at_bdc": 172.0})
    now = await _clip(db, user, "now", 3_000_000, metrics={"knee_at_bdc": 150.0}, score=80)
    for row in (now, (await db.execute(select(Analysis).where(Analysis.client_id == "prev"))).scalar_one()):
        row.result = {**row.result, "reference_bands": bands}
    await db.commit()
    html = await me.render_saved_report(db, reader=user, owner=user, row=now, athlete_id=None)
    assert "172° → 150°" in html and "70 → 80" in html


async def test_a_report_marked_before_the_seatpost_card_gets_it_and_a_new_coach_text(db, make_user, monkeypatch):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_report_pdf_verdicts import _far

    user = await make_user(TIER_FULL)
    res = {**_far(), "ai_recommendations": {"report": "**Fix first**\n- Move saddle forward 5mm"}}
    row = Analysis(user_id=user.id, client_id="far", created_at_ms=1, sport="bike", kind="video", result=res, data={})
    db.add(row)
    await db.commit()
    written = []

    def fake(*a, **k):
        written.append(k.get("fit_plan"))
        return {"report": "**Fix first**\n- A seatpost", "model": "fake"}

    import app.services.video_analysis.llm_recommendations as llm
    monkeypatch.setattr(llm, "generate_recommendations", fake)
    resp = await me.analysis_report("far", user, db)
    html = resp.body.decode()
    assert "A seatpost" in html and "Move saddle forward 5mm" not in html
    assert written and written[0]["diagnostics"][0]["action"] == "move_saddle_forward_far"


# --- the report as a file (services/pdf_render, Gotenberg)

class _FakeGotenberg:
    def __init__(self, status=200, body=b"%PDF-1.7 fake"):
        self.status, self.body, self.calls = status, body, []

    def install(self, monkeypatch):
        import httpx

        from app.services import pdf_render

        def handler(request):
            self.calls.append(request)
            return httpx.Response(self.status, content=self.body)

        real = httpx.AsyncClient
        monkeypatch.setattr(httpx, "AsyncClient",
                            lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        monkeypatch.setattr(pdf_render, "service_url", lambda: "http://pdf.internal:3000")
        return self


async def test_the_report_downloads_as_a_file_named_after_the_athlete(db, make_user, monkeypatch):
    fake = _FakeGotenberg().install(monkeypatch)
    user = await make_user(tier=TIER_FULL)
    await _stored(db, user)
    resp = await me.analysis_report_pdf("h1", user, db)
    assert resp.media_type == "application/pdf" and resp.body.startswith(b"%PDF")
    assert "filename*=UTF-8''" in resp.headers["content-disposition"] and "Running" in resp.headers["content-disposition"]
    sent = fake.calls[0]
    assert str(sent.url) == "http://pdf.internal:3000/forms/chromium/convert/html"
    body = sent.content.decode("utf-8", "ignore")
    # A4, the page count in the footer, and the document's own footer row gone.
    assert 'name="paperWidth"' in body and "8.27" in body and 'class="pageNumber"' in body
    assert ".flow tfoot{display:none}" in body


async def test_no_pdf_service_is_a_503_and_the_app_prints_instead(db, make_user, monkeypatch):
    from app.services import pdf_render

    monkeypatch.setattr(pdf_render, "service_url", lambda: None)
    user = await make_user(tier=TIER_FULL)
    await _stored(db, user)
    with pytest.raises(HTTPException) as e:
        await me.analysis_report_pdf("h1", user, db)
    assert e.value.status_code == 503


async def test_a_failed_render_is_a_503_too(db, make_user, monkeypatch):
    _FakeGotenberg(status=500, body=b"boom").install(monkeypatch)
    user = await make_user(tier=TIER_FULL)
    await _stored(db, user)
    with pytest.raises(HTTPException) as e:
        await me.analysis_report_pdf("h1", user, db)
    assert e.value.status_code == 503


async def test_the_pdf_file_is_a_full_plan_feature_like_the_page(db, make_user, monkeypatch):
    _FakeGotenberg().install(monkeypatch)
    user = await make_user(tier=TIER_ENTHUSIAST)
    await _stored(db, user)
    with pytest.raises(HTTPException) as e:
        await me.analysis_report_pdf("h1", user, db)
    assert e.value.status_code == 402


def test_the_file_name_is_safe_everywhere():
    from app.services.pdf_render import file_name

    name = file_name('Maya: "Chen"/Cycling, 6 Nov')
    assert name.endswith(".pdf") and not any(ch in name for ch in '\/:*?"<>|') and "Cycling, 6 Nov" in name
    assert file_name("") == "Flapp report.pdf"


def test_a_photo_report_does_not_say_nothing_is_out_of_range_over_a_red_angle():
    # Tom's run photo on /coach (2026-12-02): hip 129 against 138-165, red, and
    # the printed report read "Nothing in this clip is outside its range".
    photo = {"sport": "run", "camera_side": "left", "score": {"overall_score": 89, "grade": "Good"},
             "angles_with_context": {
                 "hip": {"value": 129.1, "status": "needs_work", "optimal_min": 138.0, "optimal_max": 165.0},
                 "trunk": {"value": 5.8, "status": "optimal", "optimal_min": -2, "optimal_max": 10}}}
    html = render_report_html(photo, {"athlete": "a@b.c"})
    assert "Nothing in this" not in html
    assert "Worth a look" in html and "Hip 129° against 138-165°" in html
    clean = {**photo, "angles_with_context": {"trunk": photo["angles_with_context"]["trunk"]}}
    html = render_report_html(clean, {"athlete": "a@b.c"})
    assert "Nothing in this photo is outside its range" in html


def aero_clip(**over: float) -> dict:
    """Artur's own triathlon clip (2026-12-24), scored by the live scorer: a
    knee and a torso just outside their bands, everything else in range."""
    from app.services.video_analysis.biomechanics.kona_field import pro_field
    from app.services.video_analysis.biomechanics.sport_configs import reference_bands
    from app.services.video_analysis.biomechanics.technique_scorer import score_cycling

    r = example("bike-road")
    r = {**r, "cycling_position": "triathlon", "camera_side": "left", "frames_analyzed": 570,
         "fit_plan": None, "detected_issues": []}
    s = {**r["sport_specific_metrics"],
         "knee_at_bdc": 147.8, "left_knee_at_bdc": 147.8, "knee_at_tdc": 69.9, "left_knee_at_tdc": 69.9,
         "hip_at_tdc": 50.8, "hip_angle_avg": 74.9, "trunk_angle_avg": 25.1, "elbow_angle_avg": 92.1,
         "shoulder_angle_avg": 86.0, "forearm_tilt_avg": 19.0, "helmet_above_back": 15.8,
         "ankle_at_bdc": 111.0, "near_side": "left", "camera_side": "left",
         "pose_detector": "rtmpose", "frames_analyzed": 570}
    s.pop("head_alignment_avg", None)
    s.update(over)
    sc = score_cycling(s, r["angle_statistics"], "triathlon")
    return {**r, "sport_specific_metrics": s, "technique_score": sc["overall_score"],
            "letter_grade": sc["letter_grade"], "score_breakdown": sc["component_scores"],
            "score_coverage": sc["coverage"], "pro_field": pro_field("triathlon"),
            "reference_bands": reference_bands("bike", "triathlon", camera_side="left", pose_detector="rtmpose")}


def test_every_ceiling_the_score_ran_into_is_named_on_the_cover():
    """Artur, 2026-12-24: six 100s and one 94 printed over a 90.

    Two rows just outside their bands hold the clip at 92 and the golden
    position takes it to 90, but only the last ceiling was named -- and its
    sentence claimed "every row is in range" over a knee and a torso the next
    page calls Borderline. Both ceilings are named now, with how far out each
    row is and why a row 0.1 deg out still scores 100 in the column.
    """
    r = aero_clip(shoulder_angle_avg=101.0)  # past the pros' middle half
    assert r["technique_score"] == 90
    assert r["score_coverage"]["borderline"]["max"] == 92
    html = render_report_html(r, {})
    assert "which holds the score at 92" in html
    assert "The score stops at 90" in html
    assert "every row is in range" not in html, "the golden note still claims a clean clip"
    # only the row that still scores 100 carries its gap: the table states the
    # knee's from the number as printed ("+3"), and 2.8 beside it would be the
    # same gap twice in two numbers
    from app.services.report_pdf import _rows_of, _score_notes
    notes = " ".join(_score_notes(r, r["technique_score"], _rows_of(r, "bike")))
    assert "Trunk 0.1° out" in notes and "2.8" not in notes
    assert "instrument&#x27;s spread" in html


def test_the_hip_is_in_the_table_when_it_is_closed_and_explained_when_it_is_not():
    """Artur, 2026-12-24: the cover counted 8 measurements over a 7-row table.

    The eighth is the hip, which is measured against its range but joins the
    rubric only when it is closed past it (HIP_TDC_WEIGHT). A closed hip was
    missing from the table altogether -- with its 10% of the weight.
    """
    from app.services.report_pdf import breakdown_items

    open_hip = aero_clip()
    assert "hip_tdc" not in open_hip["score_breakdown"]
    assert "Hip at top" not in [i["name"] for i in breakdown_items(open_hip)]
    assert "counts in the score only when it is closed" in render_report_html(open_hip, {})

    closed = aero_clip(hip_at_tdc=40.0)
    assert closed["score_breakdown"]["hip_tdc"] < 100
    items = {i["name"]: i["weight"] for i in breakdown_items(closed)}
    assert items.get("Hip at top") == 0.10
    html = render_report_html(closed, {})
    assert "Hip at top" in html
    assert "counts in the score only when it is closed" not in html


def test_a_borderline_row_prints_the_decimal_that_makes_it_borderline():
    """Artur's own report, 2026-12-24: "Torso from horizontal 25°, 20-25°,
    Borderline". By the three numbers on the page that is a row inside its
    range wearing the wrong word; the reading is 25.1. Degrees stay whole
    except where rounding would hide the finding."""
    from app.services.report_pdf import _row_value, _status_cell

    torso = {"value": 25.1, "unit": "°", "band": (20.0, 25.0), "status": "warn"}
    assert _row_value(torso) == "25.1°"
    assert "+0.1°" in _status_cell(torso)
    # a row whose rounding does not hide anything keeps whole degrees, and its
    # delta still reads off the printed number (147.8 against 138-145 = +3)
    knee = {"value": 147.8, "unit": "°", "band": (138.0, 145.0), "status": "warn"}
    assert _row_value(knee) == "148°" and "+3°" in _status_cell(knee)
    assert _row_value({"value": 69.9, "unit": "°", "band": (60.0, 72.0), "status": "good"}) == "70°"
    assert _row_value({"value": 15.8, "unit": "%", "band": (0.0, 23.0), "status": "good"}) == "15.8%"


def test_the_pdf_prices_the_position_in_watts_and_minutes():
    """Artur, 2026-12-24: the three things that make a triathlete move the
    bike -- what the position costs in drag, in watts and in minutes -- were
    in the AI export and nowhere in the PDF, which priced the position in
    degrees only. They carry the app panel's own caveat."""
    r = aero_clip()
    html = render_report_html(r, {})
    # the section leads with the plan when there is one to make, and with the
    # price when there is not
    assert "If you want to go faster" in html
    no_gaps = {**r, "score_coverage": {**r["score_coverage"], "golden": {}}}
    assert "What the position is worth" in render_report_html(no_gaps, {})
    assert "% of upright drag" in html and "estimate, not measured" in html
    assert "W at 40 km/h" in html and "min</b>over 40 km at 35 km/h" in html
    assert "not a measured CdA" in html
    # a run has no aero read-out, and no empty section either
    assert "What the position is worth" not in render_report_html(flagged_run(), {})


def test_the_position_archetype_is_on_the_page():
    r = aero_clip()
    r["sport_specific_metrics"] = {**r["sport_specific_metrics"], "position_archetype": {
        "label": "Saddle Chaser", "description": "Your position is extended."}}
    html = render_report_html(r, {})
    assert "Saddle Chaser" in html and "Your position is extended." in html


def test_the_foot_at_the_bottom_is_shown_as_context_for_the_knee():
    """A toe pointed down can hide a high saddle from the knee angle, so the
    knee's reading has to be read beside it (Artur, 2026-12-24). Shown, never
    graded."""
    from app.services.report_pdf import _rows_of

    rows = {x["field"]: x for x in _rows_of(aero_clip(), "bike")}
    foot = rows["ankle_at_bdc"]
    assert foot["value"] == 111.0 and foot["band"] is None and foot["status"] == "info"
    assert "not pointing down" in foot["noband"] and "125" in foot["noband"]
    toe_down = {x["field"]: x for x in _rows_of(aero_clip(ankle_at_bdc=131.0), "bike")}
    assert "the toe points down" in toe_down["ankle_at_bdc"]["noband"]
    # ...and the knee is read next to it, where the saddle question is asked:
    # the foot row itself sorts three groups below, under "not graded"
    assert "not toe-down, so nothing is hiding" in rows["knee_at_bdc"]["how"]
    assert "may be the foot rather than the saddle" in toe_down["knee_at_bdc"]["how"]
    # it is a reading without a band, so it does not join the counted numbers
    assert "8 number" in render_report_html(aero_clip(), {})


def test_an_account_email_is_not_a_name():
    """Artur, 2026-12-24: top.raider90@gmail.com stood where the athlete's
    name goes and in the footer of all four pages. _doc_title has kept an
    email out of the saved file name since it was written; now so does the
    page."""
    from app.services.report_pdf import athlete_name, foot_line

    assert athlete_name({"athlete": "a@b.c"}) == ""
    assert athlete_name({"athlete": "Mira K"}) == "Mira K"
    assert foot_line({"athlete": "a@b.c", "filmed": "24 Aug 2026"}, "bike") == "Cycling · Filmed 24 Aug 2026"
    assert foot_line({"athlete": "Mira K", "filmed": "24 Aug 2026"}, "bike").startswith("Mira K · ")
    html = render_report_html(aero_clip(), {"athlete": "top.raider90@gmail.com", "filmed": "24 Aug 2026"})
    assert "top.raider90" not in html
    # a coach's report still names the athlete it is about
    assert "Mira K" in render_report_html(aero_clip(), {"athlete": "Mira K", "filmed": "24 Aug 2026"})


def test_the_already_working_card_counts_before_it_names():
    """It led with one of the six in-range rows and counted the rest, which
    read as a list cut off mid-sentence (Artur, 2026-12-24)."""
    from app.services.report_pdf import _and_more

    assert _and_more(["A"]) == "A"
    assert _and_more(["A", "B"]) == "A and B"
    assert _and_more(["A", "B", "C"]) == "A, B and C"
    assert _and_more(["A", "B", "C", "D"]) == "A, B and 2 more"
    html = render_report_html(aero_clip(), {})
    assert "<b>6 measurements</b>Knee at the top, Hip at the top and 4 more where they should be" in html


def test_the_faster_plan_is_one_numbered_change_per_group():
    """Artur, 2026-12-24: five loose "worth a look" lines, two of them the
    same adjustment said twice. The gaps to the golden position are grouped
    by the change that closes them, numbered, with what each one moves."""
    r = aero_clip(trunk_angle_avg=26.5, forearm_tilt_avg=20.2)
    html = render_report_html(r, {})
    # the heading carries no standard amount to contradict the rider's own
    # numbers, and the forearm's 0.8° gap is inside the instrument's spread
    assert "<b>Tilt the extensions up</b>" in html and "10-20 deg</b>" not in html
    assert "Elbow angle 92.1° → 88°" in html and "Forearm tilt" not in html.split("fstep")[1]
    assert "so the elbow closes" in html and "pocket for the head" not in html
    assert "Trunk angle 26.5° → 24°" in html
    assert "One change at a time, then film it again" in html
    # ...and a rider with something to fix is not handed a second list to
    # weigh against the plan
    with_plan = example("bike-road")
    assert "If you want to go faster" not in render_report_html(with_plan, {})


def test_a_parenthesis_never_has_to_survive_a_line_break():
    """Artur, 2026-12-24: he read an unclosed bracket on the numbers page.

    Every bracket in the document is balanced; what he saw is a parenthesis
    opening at the end of one line of a narrow cell and closing on the next,
    which reads as unclosed at a glance. The cells say it in clauses instead.
    """
    from app.services.review_pdf import HOW_MEASURED
    from app.services.report_pdf import _rows_of

    for field, text in HOW_MEASURED.items():
        assert "(" not in text, f"{field}: a bracket in a narrow cell"
    rows = _rows_of(aero_clip(), "bike")
    for r in rows:
        for key in ("how", "noband"):
            assert "(" not in (r.get(key) or ""), f"{r['field']}.{key}"
    html = render_report_html(aero_clip(), {})
    # ...and the document as a whole still balances, brackets and all
    assert html.count("(") == html.count(")")
