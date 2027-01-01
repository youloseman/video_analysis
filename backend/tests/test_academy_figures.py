"""Academy figures, the Kona 2026 draft, and the picture agreeing with its table.

The Kona article is the first Academy piece with images, so the converter
learned one block: a line holding ``![caption](/media/...)``. Only our own
/media/ paths become an <img>; an article never hotlinks someone else's
picture. The article went out as a ``.DRAFT.md`` and was published on Artur's word
(2026-10-11); every figure it points at must exist.
"""
from __future__ import annotations

import re
from pathlib import Path

from app.services.academy.parser import CONTENT_DIR, markdown_to_html

BACKEND = Path(__file__).resolve().parents[1]
MEDIA = BACKEND / "app" / "static" / "media"
DRAFT = CONTENT_DIR / "kona-2026-pro-bike-positions.md"
# Scott Flathouse's photographs in the 80-rider article (2026-12-31): the sharp
# ones without a watermark, and no video still. ``position-NN`` are the first
# edition's figures whose numbers still stand; ``pro-*`` are drawn from the
# hand points by scripts/field_study/figures.py.
INLINE_FRAMES = ("position-02", "pro-sara-svensk", "position-09", "position-16",
                 "position-11", "position-12")
GALLERY_FRAMES = ("position-01", "position-03", "position-06", "position-08", "position-10",
                  "position-13", "position-14", "position-15", "pro-patrick-lange",
                  "position-18", "pro-rachel-zilinskas", "position-21", "position-24", "position-26", "pro-florian-angert",
                  "position-30", "position-29", "position-32")
# The credited frames still on disk (the /research wall shows some of them).
# Nothing outside this set may be served.
SERVED_FRAMES: tuple[int, ...] = (1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
                                  21, 22, 24, 26, 28, 29, 30, 32)


class TestTheFigureBlock:
    def test_our_media_becomes_a_figure_with_its_caption(self):
        html = markdown_to_html("Before.\n![The **field** against the bands](/media/academy/kona-2026/field.webp)\nAfter.")
        assert '<figure><img src="/media/academy/kona-2026/field.webp"' in html
        assert 'alt="The field against the bands"' in html, "markdown stripped from alt"
        assert "<figcaption>The <strong>field</strong> against the bands</figcaption>" in html
        assert 'loading="lazy"' in html
        assert html.count("<p>") == 2, "the figure ends the paragraph before it"

    def test_someone_elses_image_is_never_embedded(self):
        assert "<img" not in markdown_to_html("![x](https://example.com/photo.jpg)")

    def test_an_attribute_injection_stays_text(self):
        html = markdown_to_html('![x](/media/a.webp" onerror="alert(1))')
        assert "<img" not in html and "onerror=\"" not in html


class TestTheKonaDraft:
    @staticmethod
    def _riders(text: str) -> list[tuple[str, list[str]]]:
        """(field, cells) for every row of the two appendix tables."""
        out = []
        for field, block in re.findall(r"^### (Men|Women), \d+ riders\n(.*?)(?=^###|^Values)", text, re.M | re.S):
            out += [(field, [c.strip() for c in ln.strip("|").split("|")])
                    for ln in block.splitlines() if re.match(r"\| (?:[MF]\d+|–) \|", ln)]
        return out

    def test_it_is_published_with_its_sources(self):
        from app.services.academy import get_article, invalidate_cache
        invalidate_cache()
        art = get_article("kona-2026-pro-bike-positions")
        assert art is not None and art.meta.category == "bike-aero"
        assert len(art.sources) >= 8
        # Our chart, the inline frame and Scott's photographs.
        assert art.body_html.count("<figure>") == 1 + len(INLINE_FRAMES) + len(GALLERY_FRAMES)

    def test_every_figure_it_shows_exists(self):
        text = DRAFT.read_text(encoding="utf-8")
        srcs = re.findall(r"^!\[[^\]]*\]\((/media/[^)]+)\)$", text, flags=re.M)
        assert srcs == [f"/media/academy/kona-2026/{name}.webp"
                        for name in ("field", *INLINE_FRAMES, *GALLERY_FRAMES)]
        for src in srcs:
            assert (MEDIA / src.removeprefix("/media/")).is_file(), src

    def test_every_position_is_shown_on_its_photograph(self):
        """Artur's call (2026-10-11): the figures first went out drawn on a
        neutral ground; he asked for the race photographs, every one. The
        frame where the model found the motorbike passenger stays out, and so
        does the age-grouper (kept for a pro-vs-age-group comparison). One is
        Trevor Foley, a reader's photo from an earlier Kona, and its caption
        says so. Twenty-one since 2026-10-12; thirty-two since the broadcast stills came in and the
        duplicates went out,
        every one shown (Artur, 2026-10-12: the stills go in too; the article
        says how many are stills). Then Slowtwitch asked for its photographs to
        come down (2026-10-13): no race photograph is published any more, and
        the thirty-two positions are a table of the numbers. The frames taken
        from video -- broadcast and riders' own posts -- stay (Artur, same day).
        Since 2026-10-14 no frame at all; since 2026-10-28 Scott Flathouse's
        photographs again, with his permission and credit, and only those."""
        text = DRAFT.read_text(encoding="utf-8")
        captions = re.findall(r"^!\[([^\]]*)\]\(/media/academy/kona-2026/(?:position|pro)-", text, flags=re.M)
        assert len(captions) == len(INLINE_FRAMES) + len(GALLERY_FRAMES)
        assert all(c.endswith("Photo: Scott Flathouse (@scottflathousephoto).") for c in captions)
        assert "https://www.instagram.com/scottflathousephoto/" in text
        assert "https://www.scottflathousephoto.com/events/" in text
        assert "The race photographs shown here are Scott Flathouse's, published with his permission." in text
        assert not re.search(r"/media/academy/kona-2026/rider-[abc]\.webp", text)
        rows = self._riders(text)
        assert [f for f, _ in rows] == ["Men"] * 49 + ["Women"] * 31, "one row per rider, men first"
        for field in ("Men", "Women"):
            bibs = [c[0] for f, c in rows if f == field]
            nums = [int(b[1:]) for b in bibs if b != "–"]
            assert nums == sorted(set(nums)) and bibs[len(nums):] == ["–"] * (len(bibs) - len(nums)), "by race number"
        assert sum(c[2] != "–" for _, c in rows) == 79
        assert re.search(r"^\| M3 \| Kristian Blummenfelt \|", text, re.M)
        assert "a row without a name may be a rider named elsewhere" in text
        assert "We do not name the 2026 athletes" not in text
        # Nor are other photographs served: a removed figure is a deleted one.
        gone = [f"position-{n:02d}" for n in range(1, 81) if n not in SERVED_FRAMES]
        for name in gone + ["rider-a", "rider-b", "rider-c"]:
            assert not (MEDIA / "academy" / "kona-2026" / f"{name}.webp").exists(), name

    def test_the_hand_corrections_are_disclosed(self):
        """Readers pointed out points sitting off the joints, so every point is
        checked by hand; the article says so and how many moved."""
        text = DRAFT.read_text(encoding="utf-8")
        # What changed sits at the end, for the reader who came back (Artur, 2026-12-31).
        assert text.index("## What changed in this update") > text.index("## What we changed in Flapp")
        assert "every joint point is checked by hand" in text and "with every joint point checked by hand" in text
        assert "Of 752 joint points we moved 193" in text

    def test_the_answer_names_its_source_first(self):
        """Search engines and assistants quote one passage: it has to say who measured what."""
        from app.services.academy import get_article, invalidate_cache
        invalidate_cache()
        art = get_article("kona-2026-pro-bike-positions")
        m = {r[0]: f"{r[2]:g}°" for r in art.meta.ranges}
        lede = DRAFT.read_text(encoding="utf-8").split("\n---\n", 1)[1].strip().split("\n")[0]
        assert lede.startswith("**Flapp measured the bike positions of 80 pros")
        assert all(m[k] in lede for k in ("Torso", "Shoulder", "Elbow", "Forearm tilt"))

    def test_the_update_date_is_the_one_the_reader_sees(self):
        from datetime import date

        from app.services.academy import get_article
        d = date.fromisoformat(get_article("kona-2026-pro-bike-positions").meta.updated)
        text = DRAFT.read_text(encoding="utf-8")
        assert f"**Updated {d.day} {d:%B %Y}.**" in text and "[date of release]" not in text

    def test_the_download_is_the_appendix(self):
        import csv
        text = DRAFT.read_text(encoding="utf-8")
        href = re.search(r"\((/media/[^)]+\.csv)\)", text).group(1)
        with open(MEDIA / href.removeprefix("/media/"), encoding="utf-8-sig", newline="") as f:
            got = [(r.pop("field"), list(r.values())) for r in csv.DictReader(f)]
        table = [(f, [re.sub(r"^\{t\d\}", "", c).rstrip("°%").replace("–", "") for c in cells])
                 for f, cells in self._riders(text)]
        assert len(got) == 80 and got == table

    def test_the_splits_are_shaded_within_their_own_field(self):
        rows = self._riders(DRAFT.read_text(encoding="utf-8"))
        for field, col, n in (("Men", 7, 39), ("Men", 8, 36), ("Women", 7, 25), ("Women", 8, 22)):
            got = sorted((c[col][4:], int(c[col][2])) for f, c in rows if f == field and ":" in c[col])
            shades = [s for _, s in got]
            assert len(got) == n and shades == sorted(shades) and set(shades) == {1, 2, 3, 4, 5}, "faster is never redder"
        # DNF stands where the race ended: nine on the bike, six on the run.
        assert sum(c[7:] == ["DNF", "–"] for _, c in rows) == 9 and sum(c[8] == "DNF" for _, c in rows) == 6
        html = markdown_to_html("| a |\n|---|\n| {t1}4:11:22 |\n| {t9}x |")
        assert '<td class="t1">4:11:22</td>' in html and "<td>{t9}x</td>" in html

    def test_uci_is_not_presented_as_a_triathlon_rule(self):
        """UCI equipment rules govern road time trials, not Ironman, whose 2025
        rules limit extension length and not tilt (Artur, 2026-10-11)."""
        text = DRAFT.read_text(encoding="utf-8")
        assert "Those rules do not apply to Ironman." in text
        assert "the UCI limit." not in text
        assert "The rules moved first." not in text
        # Not a source for an Ironman article either (Artur, 2026-10-12).
        assert 'author: "UCI"' not in text

    def test_the_numbers_in_the_text_match_the_table(self):
        text = DRAFT.read_text(encoding="utf-8")
        for row in ("| Torso, from horizontal | 22° | 19–24° | 11–29° | about 17°, power and drag model¹ |",
                    "| Shoulder, torso to upper arm | 86° | 81–91° | 72–104° | about 90°, fit guidance² |",
                    "| Elbow | 83° | 78–88° | 66–108° | no study sets one |",
                    "| Forearm tilt, above horizontal | 24° | 21–27° | 9–42° | 30°, UCI cap for road time trials |",
                    "| Helmet above the back, % of torso length | 19% | 14–22% | 4–35% | no study sets one |"):
            assert row in text, row

    def test_the_ranges_it_gives_for_the_app_are_the_apps(self):
        # The table once carried bands the app had moved on from (found 2026-12-31).
        from app.services.video_analysis.biomechanics.cycling_positions import CYCLING_POSITIONS
        tri, text = CYCLING_POSITIONS["triathlon"], DRAFT.read_text(encoding="utf-8")
        said = "20–25° for the torso, 80–105° for the shoulder, 70–95° for the elbow and 15–35° for the forearms"
        bands = [tri[k] for k in ("trunk_angle", "shoulder_angle", "elbow_angle", "forearm_tilt")]
        assert said in text
        assert re.findall(r"(\d+)–(\d+)°", said) == [(str(lo), str(hi)) for lo, hi in bands]

    def test_the_article_column_cannot_be_pushed_wider_than_a_phone(self):
        css = (BACKEND / "app" / "services" / "academy" / "renderer.py").read_text(encoding="utf-8")
        i = css.index(".article-wrap{max-width")
        rule = css[i:css.index("}", i)]
        assert "width:100%" in rule and "min-width:0" in rule


class TestThePictureAgreesWithItsTable:
    def test_chips_take_the_rows_status(self):
        from app.services.video_analysis import photo_analyzer as PA
        assert PA._ROW_TO_CHIP == {
            "optimal": "good", "acceptable": "warn", "needs_work": "bad",
            "phase_dependent": "muted", "insufficient_visibility": "muted",
        }
        src = (BACKEND / "app" / "services" / "video_analysis" / "photo_analyzer.py").read_text(encoding="utf-8")
        assert 'row_status={k: v.get("status") for k, v in angles_with_context.items()}' in src


def test_the_head_section_measures_the_helmet():
    """The helmet reading, its level reference, the hand moves on flush helmet
    tails, and the one study behind the penalty. The old "head position"
    100/100 score is no longer in the app, so the article no longer talks
    about it (Artur, 2026-10-12)."""
    text = DRAFT.read_text(encoding="utf-8")
    assert "100/100" not in text and '"head position"' not in text
    assert "## 4. Helmet height: 19% of a torso length above the back" in text
    # Levelled on the wheel axles since 2026-12-08 (it was the frame).
    assert "a line parallel to the wheel axles, the bike's own level" in text
    assert "level because the wind is" not in text
    assert "on most riders we moved at least one of the two points by hand" in text
    assert "up to 6.4%" in text and "Beaumont" in text
    from app.services.video_analysis.biomechanics.head_silhouette import KONA_PRO_RANGE
    from app.services.video_analysis.biomechanics.head_silhouette import KONA_PRO_FREE_UP_TO
    assert KONA_PRO_RANGE == (4.0, 35.0), "the app's reference is the article's"
    assert KONA_PRO_FREE_UP_TO == 23.0


def test_the_sources_and_the_men_and_women_gap_are_said():
    """The reader is told that not every rider comes from a shown photograph.
    Men against women differ in the helmet only (Mann-Whitney on 80 riders:
    helmet p = 0.0001, every angle p > 0.2)."""
    text = DRAFT.read_text(encoding="utf-8")
    assert "measure but do not reproduce" in text or "measured but do not reproduce" in text
    assert "stills of the broadcast and of riders' own social media" in text
    assert "## 5. Men and women: one difference" in text
    assert "we cannot tell the two apart from noise" in text
    assert "a gap too large to be chance" in text


class TestTheHipOverCrankArticle:
    """Kona 2026, part two (2026-10-25): where the rider sits over the crank."""

    SLUG = "kona-2026-hip-over-crank"

    def test_it_is_published_and_every_figure_exists(self):
        from app.services.academy import get_article, invalidate_cache
        invalidate_cache()
        art = get_article(self.SLUG)
        assert art is not None and art.meta.category == "bike-position" and len(art.sources) == 4
        text = (CONTENT_DIR / f"{self.SLUG}.md").read_text(encoding="utf-8")
        srcs = re.findall(r"^!\[[^\]]*\]\((/media/[^)]+)\)$", text, flags=re.M)
        assert len(srcs) == art.body_html.count("<figure>") == 6
        for src in srcs:
            assert (MEDIA / src.removeprefix("/media/")).is_file(), src

    def test_the_app_links_here_and_the_link_into_the_app_opens_the_crank_goal(self):
        from app.services.video_analysis.biomechanics import hip_over_bb
        assert hip_over_bb.ARTICLE == f"/academy/{self.SLUG}"
        # Since 2026-11-24 the link also opens the photo tile: readers have a race photo.
        assert "(/app?goal=crank&what=bike-photo)" in (CONTENT_DIR / f"{self.SLUG}.md").read_text(encoding="utf-8")

    def test_the_numbers_are_the_fields(self):
        # The article's middle halves are the app's FIELD, rounded: one study, one set of numbers.
        from app.services.video_analysis.biomechanics.hip_over_bb import FIELD
        text = (CONTENT_DIR / f"{self.SLUG}.md").read_text(encoding="utf-8")
        assert f"{FIELD['pro']['n']} pros" in text and f"{FIELD['age_group']['n']} age-groupers" in text
        assert f"{round(FIELD['pro']['q1'])}–{round(FIELD['pro']['q3'])}°" in text
        assert f"{round(FIELD['age_group']['q1'])}–{round(FIELD['age_group']['q3'])}°" in text


def test_every_article_with_figures_opens_them_full_screen():
    # Most readers are on a phone (Artur, 2026-10-25): a figure must open full size.
    from app.services.academy import get_article, invalidate_cache
    from app.services.academy.renderer import render_article
    invalidate_cache()
    page = render_article(get_article("kona-2026-hip-over-crank"), "https://getflapp.com")
    assert "querySelectorAll('.cover img, .prose figure img')" in page and "#zoom{" in page
    assert "cursor:zoom-in" in page


class TestReaderReview20261203:
    """A reader's review of the Kona study (2026-12-03): the article and the
    app must say the same thing, and the gallery must not be the page."""

    def test_six_figures_in_a_row_become_one_grid_and_a_pair_does_not(self):
        fig = "![Cap {0}](/media/academy/kona-2026/position-{0:02d}.webp)"
        six = markdown_to_html("\n\n".join(fig.format(i) for i in range(1, 7)))
        assert six.startswith('<div class="gallery"><figure>') and six.count("<figure>") == 6
        pair = markdown_to_html("Text.\n\n" + fig.format(1) + "\n\n" + fig.format(2) + "\n\nMore.")
        assert "gallery" not in pair and pair.count("<figure>") == 2

    def test_the_kona_gallery_is_a_grid_that_still_opens_full_size(self):
        from app.services.academy import get_article, invalidate_cache
        from app.services.academy.renderer import render_article
        invalidate_cache()
        art = get_article("kona-2026-pro-bike-positions")
        grid = re.search(r'<div class="gallery">(.*?)</div>', art.body_html, flags=re.S)
        assert grid and grid.group(1).count("<figure>") == len(GALLERY_FRAMES)
        page = render_article(art, "https://getflapp.com")
        assert ".prose .gallery{display:grid" in page
        assert "'.cover img, .prose figure img'" in page, "grid photos open in the zoom with the caption"

    def test_a_closed_shoulder_costs_what_the_scorer_charges(self):
        # The chart and a caption said "no points lost"; the scorer charges a third.
        from app.services.video_analysis.biomechanics.cycling_positions import SHOULDER_CLOSED_FORGIVENESS
        assert SHOULDER_CLOSED_FORGIVENESS == 3
        text = DRAFT.read_text(encoding="utf-8")
        assert "no points lost" not in text and "costs no points." not in text
        assert "costs a third of the penalty" in text
        chart = (BACKEND / "scripts" / "field_study" / "field_chart.html").read_text(encoding="utf-8")
        assert "no points lost" not in chart

    def test_the_middle_half_of_the_torso_reads_the_same_twice(self):
        text = DRAFT.read_text(encoding="utf-8")
        assert "| Torso, from horizontal | 22° | 19–24° |" in text
        assert "half the field sat between 19° and 24°" in text
        assert "q1: 19\n    q3: 24" in text

    def test_the_table_says_its_counts_come_from_the_unrounded_readings(self):
        assert "the counts in the text are taken from the unrounded readings" in DRAFT.read_text(encoding="utf-8")
