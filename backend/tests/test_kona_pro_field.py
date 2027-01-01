"""The Kona pro field, beside the bands: served, shown, never graded.

Artur, 2026-10-12: a rider on aero bars should see their own number next to
what the pros rode -- in the joint table (a "Kona pros" column), on the metric
tiles (the pros' median as a tick on the range bar, with the middle half
written under it), on the photo table, in the coach's brief and in the AI
export. The field lives in one place (kona_field.py) and is pinned to the
article's table, so the app and the study cannot quote two different Konas.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.services.academy.parser import CONTENT_DIR
from app.services.video_analysis.biomechanics import kona_field as KF

BACKEND = Path(__file__).resolve().parents[1]
STATIC = BACKEND / "app" / "static"
SPA = (STATIC / "index.html").read_text(encoding="utf-8")
CSS = (STATIC / "app.css").read_text(encoding="utf-8")
ARTICLE = (CONTENT_DIR / "kona-2026-pro-bike-positions.md").read_text(encoding="utf-8")


# --- one field, pinned to the article -----------------------------------

def _article_row(label: str) -> tuple[int, int, int]:
    """(median, q1, q3) as the article prints them."""
    m = re.search(rf"^\| {re.escape(label)} \| (\d+)[°%] \| (\d+)–(\d+)[°%] \|", ARTICLE, re.M)
    assert m, label
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


@pytest.mark.parametrize("field,label", [
    ("trunk_angle_avg", "Torso, from horizontal"),
    ("shoulder_angle_avg", "Shoulder, torso to upper arm"),
    ("elbow_angle_avg", "Elbow"),
    ("forearm_tilt_avg", "Forearm tilt, above horizontal"),
    ("helmet_above_back", "Helmet above the back, % of torso length"),
])
def test_the_app_quotes_the_same_kona_as_the_article(field, label):
    v = KF.KONA_PRO_FIELD[field]
    # Half up, as the article prints it: the shoulder's upper quartile is 90.5.
    assert tuple(int(v[k] + 0.5) for k in ("median", "q1", "q3")) == _article_row(label)


def test_the_count_is_the_article_s():
    assert f"What {KF.KONA_PRO_N} Kona Pros Measure" in ARTICLE
    assert KF.KONA_PRO_MEN + KF.KONA_PRO_WOMEN == KF.KONA_PRO_N


def test_the_helmet_reference_is_the_same_field():
    from app.services.video_analysis.biomechanics.head_silhouette import (
        KONA_PRO_MEDIAN,
        KONA_PRO_RANGE,
    )
    h = KF.KONA_PRO_FIELD["helmet_above_back"]
    assert KONA_PRO_MEDIAN == h["median"]
    assert KONA_PRO_RANGE == (int(h["lo"] + 0.5), int(h["hi"] + 0.5))  # half up, as printed


# --- served on aero positions only ----------------------------------------

def test_served_on_the_aero_bars_and_nowhere_else():
    for pos in ("tt_aero", "triathlon"):
        f = KF.pro_field(pos)
        assert f and f["n"] == KF.KONA_PRO_N and set(f["metrics"]) == set(KF.KONA_PRO_FIELD)
        assert f["article"].startswith("/academy/")
    for pos in ("road_hoods", "road_drops", "casual", None):
        assert KF.pro_field(pos) is None


def test_a_video_and_a_photo_result_carry_it():
    runner = (BACKEND / "app" / "services" / "video_analysis" / "runner.py").read_text(encoding="utf-8")
    photo = (BACKEND / "app" / "services" / "video_analysis" / "photo_analyzer.py").read_text(encoding="utf-8")
    assert '"pro_field": pro_field(cycling_position) if is_bike else None' in runner
    assert 'response["pro_field"] = pro_field(cycling_position)' in photo


# --- the coach and the export get it as context, not as a rubric ----------

def test_the_coach_is_told_the_field_and_that_it_is_not_a_band():
    from app.services.video_analysis.llm_recommendations import _build_photo_prompt, _build_prompt
    summary = {"trunk_angle_avg": 24.0, "elbow_angle_avg": 90.0, "shoulder_angle_avg": 88.0}
    tri = _build_prompt("bike", 80, "B", "triathlon", [], {}, summary)
    assert "Kona 2026 pro field (n=80" in tri and "not a band" in tri
    assert "trunk angle 22°" in tri and "forearm tilt 24°" in tri
    road = _build_prompt("bike", 80, "B", "road_hoods", [], {}, summary)
    assert "Kona 2026 pro field" not in road
    res = {"score": {"overall_score": 80, "grade": "B"}, "cycling_position": "tt_aero",
           "angles_with_context": {"trunk": {"value": 22.0, "label": "Trunk", "optimal_min": 15,
                                             "optimal_max": 30, "status": "optimal"}}}
    assert "Kona 2026 pro field" in _build_photo_prompt("bike", res)


def test_the_export_carries_it_beside_the_reference_ranges():
    from app.services.export import ai_export
    aero = ai_export.build_json({"sport_type": "bike", "cycling_position": "triathlon",
                                    "sport_specific_metrics": {}, "angle_statistics": {}}, job_id="j")
    assert aero["kona_pro_field"]["n"] == KF.KONA_PRO_N
    road = ai_export.build_json({"sport_type": "bike", "cycling_position": "road_hoods",
                                    "sport_specific_metrics": {}, "angle_statistics": {}}, job_id="j")
    assert road["kona_pro_field"] is None


# --- the page shows it ------------------------------------------------------

def test_the_joint_table_and_the_photo_table_have_the_column():
    assert SPA.count('class="num col-pro" title="Kona 2026 pros: median, and the middle half of the field under it">Kona 2026</th>') == 2
    assert "state.pro = r.pro_field || null" in SPA
    assert "angleTableRows(merged.stats, sport, r.cycling_position||null, srcMap, pro, legsUnread(r), phaseReadings(r))" in SPA
    assert "classList.toggle('no-pro', !pro)" in SPA
    assert "table.data.no-pro .col-pro{display:none}" in CSS


def test_the_knee_and_hip_carry_a_whole_field_and_their_own_n():
    """Artur 2026-12-31: the knee at the top too, from the frames with the crank
    upright, a smaller sample being fine as long as it says how small."""
    assert set(KF.KONA_PHASE_FIELD) == {"knee_at_bdc", "knee_at_tdc", "hip_at_tdc"}
    for f in KF.KONA_PHASE_FIELD.values():
        assert f["lo"] < f["q1"] < f["median"] < f["q3"] < f["hi"] and 15 <= f["n"] < KF.KONA_PRO_N


def test_the_measurements_table_draws_the_pros_as_a_quartile_ruler():
    """Variant C (Artur 2026-12-31): nobody could tell which quartile a number
    was, so every number stands under a stop that is named in the head."""
    ruler = SPA[SPA.index("const PRO_STOPS"):SPA.index("/* ---------- The Findings bar")]
    for stop in ("Lowest", "25th", "Median", "75th", "Highest"):
        assert f"['{stop}'," in ruler
    assert "[p.lo,p.q1,p.median,p.q3,p.hi]" in ruler
    assert "Kona pros" in ruler and ">Our range</th>" in ruler
    # Two named lines on one axis, all riders and the pros, never one over the other.
    assert ">All riders</span>" in ruler and ">Kona pros</span>" in ruler and "v=>proPos(v,f.pro)" in ruler
    assert "pq-our" not in ruler and "n = ${f.pro.n}" in ruler
    # The helmet is graded up to 23% and has a field: it gets a ruler, not "no published range".
    assert "ht.field={value:hv,lo:null,hi:23" in SPA
    # Findings keeps the strip to scale: dashed ends, solid middle half, upright median.
    strip = SPA[SPA.index("function proStrip("):SPA.index("function fdKeys(")]
    assert all(c in strip and f".{c}{{" in CSS for c in ("fdb-all", "fdb-mid", "fdb-med"))
    from app.services.report_pdf import _grbar
    row = {"value": 24.2, "band": (15, 25), "unit": "°", "status": "good", "pro": KF.KONA_PRO_FIELD["trunk_angle_avg"]}
    pdf = _grbar(row)
    # The PDF draws the app's two lines: all riders, then the pros with five numbers.
    assert all(c in pdf for c in ("gr-all", "gr-mid", "gr-pt", ">All riders<", ">Kona pros<", "15–25°"))
    assert [f">{t}<" in pdf for t in ("11°", "19°", "22°", "24°", "29°")] == [True] * 5
    # The figures follow the angle convention like every printed angle.
    assert "rg.pro=Object.assign({},range.pro,{median:d(range.pro.median)" in SPA


def test_the_pdf_shows_the_pros_knee_only_where_the_report_stored_a_whole_field():
    from app.services.review_pdf import metric_rows
    base = {"sport_specific_metrics": {"knee_at_tdc": 70.0}, "cycling_position": "tt_aero",
            "reference_bands": {"knee_at_tdc": {"lo": 60, "hi": 72}}}
    new = metric_rows({**base, "pro_field": KF.pro_field("tt_aero")})[0]
    assert new["pro"]["n"] == 20
    old = metric_rows({**base, "pro_field": {"n": 32, "metrics": {}, "phase": {"knee_at_tdc": {"median": 70, "q1": 68, "q3": 73}}}})[0]
    assert old["pro"] is None


def test_the_pdf_and_the_app_share_the_ruler():
    from app.services.report_pdf import _PRO_STOPS
    assert "const PRO_STOPS=[" + ",".join(f"['{n}',{x}]" for _, n, x in _PRO_STOPS) + "];" in SPA


def test_the_forearm_gets_a_tile_on_aero_bars():
    i = SPA.index("t.push(tile('Forearm tilt'")
    assert "position==='tt_aero'||position==='triathlon'" in SPA[i - 200:i]


# --- the dashboard -----------------------------------------------------------

async def test_the_dashboard_is_served_the_same_field(make_user):
    """A history entry carries no field, so the dashboard's Kona card asks for
    it: the same median / middle half / range a result is served."""
    from app.api import me
    field = await me.get_kona_field(await make_user())
    assert field["n"] == KF.KONA_PRO_N
    assert field["metrics"]["trunk_angle_avg"] == KF.KONA_PRO_FIELD["trunk_angle_avg"]


def test_the_dashboard_card_shows_it_only_on_the_aero_bars():
    # The field is fetched once (konaField) and drawn on Progress (renderKona)
    # and as a line on the home screen (renderDashLinks), both via konaAero.
    card = SPA[SPA.index("function konaField("):SPA.index("function renderDashboard(")]
    assert "fetch('/me/kona-field'" in card
    assert "position==='tt_aero'||" in card and "position==='triathlon'" in card


def test_the_band_tables_quote_the_live_field_too():
    """Artur, 2026-12-24: the report disagreed with itself about the pros.

    The band's own "source" line (cycling_positions.py) goes to the app, the
    PDF and the coach's brief; it still read "middle half 18-22, max 27" from
    before the field was re-levelled on the wheel axles (2026-12-08). Any
    number quoted from the field there is checked against the field.
    """
    from app.services.video_analysis.biomechanics import cycling_positions as CP

    src = Path(CP.__file__).read_text(encoding="utf-8")
    # The band a quote belongs to: the nearest metric key above it.
    of_band = {"trunk_angle": "trunk_angle_avg", "elbow_angle": "elbow_angle_avg",
               "shoulder_angle": "shoulder_angle_avg", "forearm_tilt": "forearm_tilt_avg"}
    checked = 0
    for m in re.finditer(r'Kona (?:2026 )?pro(?:s| field)[^"\n]*', src):
        before = src[:m.start()]
        keys = [k for k in re.findall(r'"(\w+)":', before) if k in of_band]
        if not keys:
            continue
        f = KF.KONA_PRO_FIELD[of_band[keys[-1]]]
        quote = m.group(0)
        for pattern, key in ((r"median (\d+)", "median"), (r"max (\d+)", "hi")):
            for q in re.finditer(pattern, quote):
                checked += 1
                assert int(q.group(1)) == round(f[key]), (keys[-1], quote, round(f[key]))
        for q in re.finditer(r"(?:middle half |pros )(\d+)-(\d+)", quote):
            checked += 1
            assert (int(q.group(1)), int(q.group(2))) == (round(f["q1"]), round(f["q3"])), (keys[-1], quote)
    assert checked >= 5, f"only {checked} quoted field numbers found -- has the wording changed?"
