"""Charts for the Academy article ``road-aero-test`` (draft), EN and RU.

Run from ``backend/``::

    python scripts/road_aero_charts.py            # both languages
    python scripts/road_aero_charts.py --lang ru  # one of them

Writes into ``app/static/media/academy/road-aero-test/`` (EN) and into the
``ru/`` folder beside it (RU):

    cover.webp     1600x900, three tests and three verdicts (card + og:image)
    questions.webp the four questions marked on a Kona pro: what a phone can and cannot see
    head.webp      frontal area and drag disagreeing at the head (Barry et al. 2015)
    laps.webp      how many laps a change of each size needs, with the three tests on it
    cancels.webp   what a difference drops and an absolute number keeps
    band.webp      what makes the band on a single absolute CdA
    protocol.webp  the A, B, A out-and-back the article asks a reader to ride

questions.webp carries Scott Flathouse's Kona 2026 frame, the one already
published in /academy/kona-2026-pro-bike-positions with the credit printed into
it. Using it here needs his yes too, and the draft's checklist says so.

How these are built, after Artur asked for the look an investment bank or a
consultancy would ship. The rules are Clariva's own, from
E:/PROJECTS/Company_analysis/.claude/.skills/references/design-system.md; the
palette is Flapp's tokens, never that document's greens:

* an exhibit is eyebrow, a title that states the finding, a basis line with the
  units and the scope, a hairline, the plot, a hairline and the source. Nothing
  draws its own border: renderer.py already frames a figure on the page;
* warm ground (--c-ground), the way a tearsheet sits on cream rather than on
  lab white;
* forest -> --c-navy-ground for titles, baselines and zero rules; sage -> the
  chart blue; gold -> --c-warn for a threshold, never for data; terracotta ->
  --c-coral and --c-coral-dk for the negative side, two weights each way;
* the three brand faces and nothing else (brandbook-v4.html): Archivo 900
  italic for the mark, straight Plex Sans 600 for a heading, Plex Mono for
  numbers and for eyebrows in caps. Both are variable fonts, so the weights
  are cut with fontTools rather than faked with a stroke;
* the mark is the one in app/static/favicon.svg, point for point. The
  brandbook's rule is that the logo is not redrawn, and that the coral dot
  lives in the tile: a second one after the word is the mark said twice;
* every number is Plex Mono, which is tabular, so columns of figures line up;
* direct labels over legends, and where a key is needed it sits under the
  header rule rather than in the plot's way;
* no label is ever shortened or clipped: titles and basis lines are measured
  and wrapped, and the plot hangs off the measured rule, so a Russian line that
  wraps where its English twin does not simply pushes the chart down;
* colour is never the only channel: every coral bar is named in words too.

Numbers come from the article draft (docs/drafts/road-aero-test.md) and are
pinned in NUMBERS below, so a figure cannot drift from the text silently. Every
word a figure prints lives in TEXT, one entry per language, so the two sets
cannot drift from each other either.
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from fontTools import ttLib  # noqa: E402
from fontTools.varLib import instancer  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle,
)

MEDIA = Path(__file__).resolve().parents[1] / "app" / "static" / "media" / "academy" / "road-aero-test"
FONT_DIR = Path("E:/PROJECTS/Tik-tok/tools/flapp_assets/fonts")

# --- brand tokens (light theme), app/static/tokens.css ---------------------
INK = "#14181F"          # --c-ink
INK_SOFT = "#3C424C"     # --c-ink-soft
INK_FAINT = "#5B6470"    # --c-ink-faint
LINE = "#DEDBD4"         # --c-line
PAPER = "#F6F5F2"        # --c-ground: the warm page every figure sits on
PAPER_WARM = PAPER       # the cover sits on the same ground as the rest
NAVY = "#14294B"         # --c-navy-ground: baselines, zero rules, the ink of a title
BLUE = "#2F6DE0"         # --chart-1: our laps
BLUE_PALE = "#A6C0EF"    # --chart-1 at 45% on the ground: the second weight of the same series
TEAL = "#12B3A6"         # --chart-mean: the air sensor
SLATE = "#5A6B8C"        # --chart-4: frontal area
CORAL = "#F1553F"        # --c-coral: a change that costs
CORAL_DK = "#B8341F"     # --c-coral-dk: the same, with emphasis
GREEN = "#2E9E5B"        # --chart-ok-line: a change that pays
GOLD = "#B7791F"         # --c-warn: thresholds and reference lines, never data
RULE = "#B9B5AC"         # --c-line-strong: the rules that frame an exhibit
BAND = "#EFEDE8"         # --c-panel: a band of noise behind the marks

# --- the article's numbers, in one place -----------------------------------
NUMBERS = {
    "disc": {"road": -9.6, "road_alt": -10.6, "sensor": -10.9},
    "head_up": {"road": 8.5, "road_lo": 8.2, "road_hi": 9.4, "sensor": 8.4},
    "helmets": {"a": -1.9, "b": -1.0, "err": 2.6},
    "laps": [(1, 54), (2, 15), (3, 8), (5, 4), (10, 3)],
    # Barry et al. 2015, Monash tunnel: frontal area against CdA
    "head": [(-1.6, 4.8), (-8.0, -2.1)],
    # (value, shrinks with more laps)
    "band": [(4.5, False), (2.7, False), (2.4, False), (0.3, False), (2.6, True)],
    "case": {"mass": 85, "speed": 40, "rho": 1.2, "cda": 0.25, "crr": 0.005},
    "min_laps": 2,       # road_cda/analysis.py MIN_LAPS
    "repeat_pct": 2,     # how close the repeat of run A came back
}


def _values() -> dict:
    """Every number a figure prints, pulled from NUMBERS so that no string
    carries its own copy of one. The Clariva rule: labels and captions
    generate from computed values."""
    laps = dict(NUMBERS["laps"])
    return {
        "sd": NUMBERS["helmets"]["err"],
        "laps_1": laps[1], "laps_2": laps[2], "laps_10": laps[10],
        "floor": NUMBERS["min_laps"], "repeat": NUMBERS["repeat_pct"],
        **NUMBERS["case"],
    }


class _Keep(dict):
    """A placeholder with no value here is left standing: the cover fills its
    own ``{err}`` and ``{value}`` per column, at drawing time."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def _fmt(t: dict) -> dict:
    """Fill every placeholder in a language's strings from _values()."""
    v = _Keep(_values())

    def one(x):
        if isinstance(x, str):
            return x.format_map(v)
        if isinstance(x, tuple):
            return tuple(one(i) for i in x)
        return x

    return {k: one(x) for k, x in t.items()}

# --- every word the figures print, one entry per language ------------------
TEXT = {
    "en": {
        "cover_eyebrow": "ROAD TEST · CdA",
        "cover_title": "Two changes the road saw, and one it could not",
        "cover_deck": "The same rides, measured two ways. Change in CdA (%) per test",
        "cover_cols": (
            "Disc against alloy wheels",
            "Head up against tucked",
            "Three helmets",
        ),
        "cover_head": ("ROAD LAPS", "AIR SENSOR"),
        "cover_seen": "seen",
        "cover_nosensor": "no sensor",
        "cover_gap": "{gap} points apart",
        "cover_second": "and {v}",
        "cover_noise": "two laps each, inside ±{err}%",
        "cover_too_close": "too close",
        "cover_note": "Change in CdA per test. Our road laps against a Notio air sensor on the same rides",
        "laps_eyebrow": "HOW MANY LAPS",
        "laps_title": "{laps_10} laps catch a 10% change, {laps_1} are needed for 1%",
        "laps_deck": (
            "One lap of ours varies by about {sd}% in CdA. A change counts once it clears the 95% band\n"
            "of its own standard error, so the smaller it is, the more laps it takes to prove"
        ),
        "laps_floor": "floor: {floor} laps",
        "laps_axis": "laps per setup",
        "laps_chip_unseen": "socks, covers, most helmets: not seen",
        "laps_chip_seen": "disc wheel, head up: seen",
        "laps_legend": ("inside one session", "more laps than anyone rides"),
        "laps_note": "Size of the change in CdA against laps per setup. Our roads, no air sensor",
        "head_eyebrow": "WIND TUNNEL · BARRY ET AL. 2015",
        "head_title": "Shape and drag part ways at the head",
        "head_deck": (
            "One rider pedalling in the Monash wind tunnel. Frontal area against measured CdA,\n"
            "both as a change from the same baseline position"
        ),
        "head_rows": ("Eyes down, in the drops", "Shrug, head down"),
        "head_annot": "smaller and slower at once",
        "head_legend": ("frontal area", "CdA, worse", "CdA, better"),
        "head_note": "Barry et al. 2015, Proc IMechE P 229(1). Tunnel repeatability 0.5%",
        "band_eyebrow": "ERROR BUDGET · ONE SETUP",
        "band_title": "Rolling resistance sets the band, and more laps will not move it",
        "band_deck": (
            "A difference between two setups drops most of this. A single absolute number keeps\n"
            "all of it, and only the last bar shrinks when you ride more laps"
        ),
        "band_rows": (
            "Rolling resistance, \u00b10.001",
            "Air density, weather guessed",
            "Power meter, \u00b12%",
            "Mass, \u00b11 kg",
            "Your laps' own spread",
        ),
        "band_legend": ("fixed by what you assumed", "shrinks with more laps"),
        "band_note": "Flapp calculation: {mass} kg, {speed} km/h, air density {rho}, CdA {cda}, Crr {crr}",
        "q_eyebrow": "WHAT WE CAN MEASURE",
        "q_title": "What a phone can see, and what it cannot",
        "q_deck": (
            "The four questions we ask our own app, on one rider. Three are open,\n"
            "and the fourth is what this article is about"
        ),
        "q_open": "not yet",
        "q_done": "checked with tests",
        "q_items": (
            ("Your real CdA", "how much air you push"),
            ("Pressure at the contact points", "saddle, bar, pedals"),
            ("Joint angles on their own", "what the camera measures"),
            ("Aero tested on the road", "the second half of this article"),
        ),
        "q_note": "Photo: Scott Flathouse, Kona 2026. The green joints and chips are Flapp reading the frame",
        "proto_eyebrow": "THE PROTOCOL",
        "proto_title": "How to ride it so the road cannot lie",
        "proto_deck": (
            "One road, out and back, A then B then A again. The repeat of A is what tells you\n"
            "how noisy the road was that day"
        ),
        "proto_out": "out",
        "proto_back": "back",
        "proto_runs": ("A", "B", "A again"),
        "proto_runs_sub": ("baseline", "the one change", "the honesty check"),
        "proto_pair": "one out-and-back pair = two equations: your CdA and the wind along the road",
        "proto_rules": (
            "wind under 2 m/s",
            "early morning, no stops",
            "the same power every lap",
            "the same kit, one thing changed",
        ),
        "proto_note": "Our own protocol. The repeat of A came back inside {repeat}%",
        "cancels_eyebrow": "ERROR BUDGET · WHAT CANCELS",
        "cancels_title": "What cancels, and what you carry with you",
        "cancels_deck": (
            "The same ride answers one of these questions well and the other one badly"
        ),
        "cancels_left": "In the difference between two setups",
        "cancels_left_items": (
            "Rolling resistance",
            "Your mass",
            "The power meter's scale",
            "Wind along the road, the pair solves it",
            "Elevation, from the averaged barometer",
        ),
        "cancels_right": "In one absolute CdA",
        "cancels_right_items": (
            "Rolling resistance",
            "Air density",
            "The power meter",
            "Your mass",
            "And how you sat that morning",
        ),
        "cancels_note": "Left: cancels when only the tested thing changed. Right: stays, at any lap count",
    },
    "ru": {
        "cover_eyebrow": "ДОРОЖНЫЙ ТЕСТ · CdA",
        "cover_title": "Дважды дорога совпала с датчиком, а шлемы нет",
        "cover_deck": "Те же заезды, измеренные двумя способами. Изменение CdA (%) по тестам",
        "cover_cols": (
            "Диск против обычных колёс",
            "Голова поднята против посадки",
            "Три шлема",
        ),
        "cover_head": ("КРУГИ", "ДАТЧИК ВОЗДУХА"),
        "cover_seen": "видно",
        "cover_nosensor": "без датчика",
        "cover_gap": "расхождение {gap}",
        "cover_second": "и {v}",
        "cover_noise": "по два круга, внутри ±{err}%",
        "cover_too_close": "не видно",
        "cover_note": "Изменение CdA по тестам. Наши круги против датчика воздуха Notio на тех же заездах",
        "laps_eyebrow": "СКОЛЬКО КРУГОВ",
        "laps_title": "Изменение в 10% ловится за {laps_10} круга, на 1% нужно {laps_1}",
        "laps_deck": (
            "Один наш круг гуляет примерно на {sd}% по CdA. Изменение засчитано, когда выходит\n"
            "за 95% интервал собственной ошибки: чем оно меньше, тем больше кругов нужно"
        ),
        "laps_floor": "минимум {floor} круга",
        "laps_axis": "кругов на связку",
        "laps_chip_unseen": "носки, чехлы, почти все шлемы: не видно",
        "laps_chip_seen": "диск и голова: видно",
        "laps_legend": ("влезает в одну тренировку", "кругов больше, чем кто-либо катает"),
        "laps_note": "Размер изменения CdA против числа кругов на связку. Наши дороги, без датчика",
        "head_eyebrow": "АЭРОТРУБА · BARRY ET AL. 2015",
        "head_title": "Форма и сопротивление расходятся на голове",
        "head_deck": (
            "Один райдер крутит педали в аэротрубе Monash. Лобовая площадь против измеренного CdA,\n"
            "и то и другое как изменение от одной базовой позиции"
        ),
        # wrapped by hand: at 12.5pt these run into the left edge on one line
        "head_rows": ("Взгляд вниз,\nнижний хват", "Плечи подняты,\nголова вниз"),
        "head_annot": "меньше и медленнее сразу",
        "head_legend": ("лобовая площадь", "CdA, хуже", "CdA, лучше"),
        "head_note": "Barry et al. 2015, Proc IMechE P 229(1). Повторяемость трубы 0.5%",
        "band_eyebrow": "БЮДЖЕТ ОШИБКИ · ОДНА СВЯЗКА",
        "band_title": "Интервал задаёт сопротивление качению, а не ваши круги",
        "band_deck": (
            "Разница между двумя связками теряет почти всё это. Одно абсолютное число несёт всё,\n"
            "и только последний столбик уменьшается от лишних кругов"
        ),
        "band_rows": (
            "Сопротивление качению, \u00b10.001",
            "Плотность воздуха, по погоде",
            "Датчик мощности, \u00b12%",
            "Масса, \u00b11 кг",
            "Собственный разброс кругов",
        ),
        "q_eyebrow": "ЧТО МЫ МОЖЕМ ИЗМЕРИТЬ",
        "q_title": "Что телефон видит, а что нет",
        "q_deck": (
            "Наши четыре вопроса к своему приложению на одном райдере. Три открыты,\n"
            "а четвёртый и есть тема этой статьи"
        ),
        "q_open": "пока нет",
        "q_done": "проверено тестами",
        "q_items": (
            ("Ваш настоящий CdA", "сколько воздуха вы толкаете"),
            ("Давление в точках контакта", "седло, руль, педали"),
            ("Углы суставов сами по себе", "то, что измеряет камера"),
            ("Аэро проверено на дороге", "вторая половина этой статьи"),
        ),
        "q_note": "Фото: Scott Flathouse, Кона 2026. Зелёные точки и углы - это Flapp читает кадр",
        "proto_eyebrow": "ПРОТОКОЛ",
        "proto_title": "Как проехать, чтобы дорога не соврала",
        "proto_deck": (
            "Одна дорога, туда и обратно: А, потом Б, потом снова А. Повтор А и показывает,\n"
            "насколько шумной была дорога в этот день"
        ),
        "proto_out": "туда",
        "proto_back": "обратно",
        "proto_runs": ("А", "Б", "снова А"),
        "proto_runs_sub": ("база", "одно изменение", "проверка честности"),
        "proto_pair": "пара туда-обратно = два уравнения: ваш CdA и ветер вдоль дороги",
        "proto_rules": (
            "ветер меньше 2 м/с",
            "раннее утро, без остановок",
            "одинаковая мощность на круге",
            "та же экипировка, меняем одно",
        ),
        "proto_note": "Наш протокол. Повтор А сошёлся в пределах {repeat}%",
        "cancels_eyebrow": "БЮДЖЕТ ОШИБКИ · ЧТО СОКРАЩАЕТСЯ",
        "cancels_title": "Что сокращается, а что вы несёте с собой",
        "cancels_deck": (
            "Один и тот же заезд на первый вопрос отвечает хорошо, а на второй плохо"
        ),
        "cancels_left": "В разнице между двумя связками",
        "cancels_left_items": (
            "Сопротивление качению",
            "Ваша масса",
            "Масштаб датчика мощности",
            "Ветер вдоль дороги, его решает пара",
            "Высота, с усреднённого барометра",
        ),
        "cancels_right": "В абсолютном CdA одной связки",
        "cancels_right_items": (
            "Сопротивление качению",
            "Плотность воздуха",
            "Датчик мощности",
            "Ваша масса",
            "И то, как вы сели в это утро",
        ),
        "cancels_note": "Слева: сокращается, если менялась только тестируемая вещь. Справа: остаётся при любом числе кругов",
        "band_legend": ("задано вашими допущениями", "уменьшается с числом кругов"),
        "band_note": "Расчёт Flapp: {mass} кг, {speed} км/ч, плотность воздуха {rho}, CdA {cda}, Crr {crr}",
    },
}

# The brandbook's three faces (brandbook-v4.html, section "Шрифты"): Archivo
# 900 italic for the mark, straight Plex Sans 600 for section and card
# headings, Plex Mono for figures and for eyebrows in caps.
SANS = "IBM Plex Sans"            # body, 400
SANS_SB = "Flapp Plex 600"        # headings, straight
BRAND = "Flapp Archivo 900i"      # the mark's word, and nothing else
MONO = "IBM Plex Mono Medium"     # numbers, units, eyebrows
MONO_SB = "IBM Plex Mono SemiBold"
_FONT_CACHE = Path(tempfile.gettempdir()) / "flapp-brand-fonts"


def _cut(src: Path, family: str, axes: dict) -> None:
    """Pin a variable brand font at one weight and hand it to matplotlib.

    Archivo and Plex Sans ship as variable files, and matplotlib draws a
    variable font's default instance: that is why the headings here used to be
    regular Plex with a stroke painted round them to fake a weight. fontTools,
    which matplotlib already depends on, cuts the static instance the
    brandbook asks for. The cut is cached in the temp dir, never in the repo.
    """
    out = _FONT_CACHE / (family.replace(" ", "-") + ".ttf")
    if not out.exists():
        font = ttLib.TTFont(src)
        instancer.instantiateVariableFont(font, axes, inplace=True, updateFontNames=False)
        name = font["name"]
        name.names = [r for r in name.names if r.nameID not in (16, 17, 21, 22)]
        for nid, value in ((1, family), (2, "Regular"), (4, family),
                           (6, family.replace(" ", ""))):
            name.setName(value, nid, 3, 1, 0x409)
            name.setName(value, nid, 1, 0, 0)
        # one cut, one family: let matplotlib match on the name and nothing else
        font["OS/2"].usWeightClass = 400
        font["OS/2"].fsSelection = (font["OS/2"].fsSelection & ~0x21) | 0x40
        font["head"].macStyle = 0
        _FONT_CACHE.mkdir(parents=True, exist_ok=True)
        font.save(out)
    fm.fontManager.addfont(str(out))


def _fonts() -> None:
    if not FONT_DIR.exists():
        print(f"! brand fonts not found at {FONT_DIR}, falling back to Segoe UI", file=sys.stderr)
        globals().update(SANS="Segoe UI", SANS_SB="Segoe UI", BRAND="Segoe UI",
                         MONO="Consolas", MONO_SB="Consolas")
        return
    for name in ("IBMPlexSans.ttf", "IBMPlexMono-Medium.ttf", "IBMPlexMono-SemiBold.ttf"):
        f = FONT_DIR / name
        if f.exists():
            fm.fontManager.addfont(str(f))
    _cut(FONT_DIR / "IBMPlexSans.ttf", SANS_SB, {"wght": 600, "wdth": 100})
    _cut(FONT_DIR / "Archivo-Italic.ttf", BRAND, {"wght": 900, "wdth": 100})


X0, X1 = 0.055, 0.945    # the margins every exhibit is built inside


def _canvas(w: int, h: int, paper: str = PAPER):
    """Bare warm paper. The page already draws a border around a figure
    (renderer.py: ``.prose figure img{border:1px solid var(--c-line)}``), so an
    exhibit that draws its own puts two lines around the same picture."""
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200)
    fig.patch.set_facecolor(paper)
    return fig


def _rule(fig, y: float, colour: str = RULE, lw: float = 1.0) -> None:
    fig.add_artist(Line2D([X0, X1], [y, y], transform=fig.transFigure, color=colour,
                          lw=lw, zorder=9))


def _below(fig, *texts) -> float:
    """The lowest edge of these texts, in figure coordinates. Measured, not
    guessed: the Russian basis lines wrap where the English ones do not."""
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    return min(t.get_window_extent(renderer=renderer).transformed(inv).y0 for t in texts)


def _wrap(fig, text: str, pt: float, width: float, family: str | None = None) -> str:
    """Break a line so it fits the exhibit width, measuring every candidate.

    Clariva's rule is that a label is never shortened to fit and never
    clipped: it wraps and the block grows. Measuring is the only way to hold
    that across two languages, because the Russian line of a sentence runs
    about a fifth wider than the English one."""
    renderer = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()

    def measured(candidate: str) -> float:
        t = fig.text(0, 0, candidate, fontfamily=family or SANS, fontsize=pt)
        w = t.get_window_extent(renderer=renderer).transformed(inv).width
        t.remove()
        return w

    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and measured(trial) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    lines.append(current)
    return "\n".join(lines)


def _exhibit(fig, eyebrow: str, title: str, basis: str = "", y: float = 0.955,
             title_pt: float = 16.5, basis_pt: float = 10.5,
             basis_width: float = 0.80) -> float:
    """The head of an exhibit: eyebrow, a title that states the finding, the
    basis line carrying units and scope, then a hairline across the page.

    The shape is the one the Clariva tearsheets use (the rules live in
    E:/PROJECTS/Company_analysis/.claude/.skills/references/design-system.md);
    the colours are Flapp's own tokens. Returns where the rule landed, so a
    chart can keep clear of it."""
    drawn = []
    if eyebrow:
        drawn.append(fig.text(X0, y, eyebrow, fontfamily=MONO, fontsize=8.5, color=INK_FAINT,
                              va="top", fontweight="medium"))
        y -= 0.034
    title = _wrap(fig, title, title_pt, X1 - X0)
    drawn.append(fig.text(X0, y, title, fontfamily=SANS_SB, fontsize=title_pt, color=NAVY,
                          va="top", linespacing=1.2))
    if basis:
        drawn.append(fig.text(X0, _below(fig, drawn[-1]) - 0.022,
                              _wrap(fig, basis, basis_pt, (X1 - X0) * basis_width),
                              fontfamily=SANS,
                              fontsize=basis_pt, color=INK_FAINT, va="top", linespacing=1.35))
    rule_y = _below(fig, *drawn) - 0.030
    _rule(fig, rule_y, LINE)
    return rule_y


def _source(fig, text: str, y: float = 0.045) -> None:
    """The source line, under its own hairline, the way a tearsheet closes a
    figure block. Wrapped on measure like everything else, because a credit
    that runs off the edge is a credit nobody can read."""
    _rule(fig, y + 0.046, LINE)
    lines = _wrap(fig, text, 8, X1 - X0, family=MONO)
    # hung from the rule, so a second line grows down into the margin instead
    # of off the bottom edge
    fig.text(X0, y + 0.027, lines, fontfamily=MONO, fontsize=8, color=INK_FAINT,
             va="top", linespacing=1.45)


def _note(fig, text: str, x: float = X0, y: float = 0.045):
    _source(fig, text, y)


# app/static/favicon.svg, point for point: the navy tile, the F in two layers
# (a ghost at 45% offset four units behind it) and the coral dot, the lot
# skewed 11 degrees. The brandbook's rule is that the logo is never redrawn,
# so this is the geometry the site itself serves.
_F_PATH = ((5, 6.5), (18.5, 6.5), (18.5, 11), (9.5, 11), (9.5, 14.4), (16.5, 14.4),
           (16.5, 18.6), (9.5, 18.6), (9.5, 26), (5, 26))
_F_DOT, _F_DOT_R = (19.5, 8), 3.2
_F_SKEW = math.tan(math.radians(11))


def _mark(fig, right: float, y: float, h: float) -> float:
    """Draw the tile with its right edge at ``right``; return its left edge."""
    px_w, px_h = fig.get_size_inches() * fig.dpi
    sq = h * px_h / px_w                      # square on the page, not in the units
    left = right - sq

    def t(p, dx: float = 0.0):
        x = (p[0] + dx) - _F_SKEW * p[1] + 5.05
        return (left + sq * x / 32.0, y + h / 2 - h * p[1] / 32.0)

    fig.patches.append(Rectangle((left, y - h / 2), sq, h, facecolor=NAVY, edgecolor="none",
                                 transform=fig.transFigure, figure=fig, zorder=11))
    for dx, alpha in ((-4.0, 0.45), (0.0, 1.0)):
        fig.patches.append(Polygon([t(p, dx) for p in _F_PATH], closed=True, facecolor="#FFFFFF",
                                   alpha=alpha, edgecolor="none", transform=fig.transFigure,
                                   figure=fig, zorder=12))
    fig.patches.append(Ellipse(t(_F_DOT), 2 * _F_DOT_R * sq / 32, 2 * _F_DOT_R * h / 32,
                               facecolor=CORAL, edgecolor="none", transform=fig.transFigure,
                               figure=fig, zorder=13))
    return left


def _wordmark(fig, x: float = X1, y: float = 0.045, h: float = 0.042):
    """The tile, then the word in Archivo 900 italic. No dot after the word:
    the dot lives in the tile, and the brandbook names a second one as the
    mark said twice."""
    t = fig.text(x, y, "Flapp", fontfamily=BRAND, fontsize=13, color=NAVY,
                 va="center", ha="right")
    box = t.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted())
    _mark(fig, box.x0 - 0.009, y, h)


def _legend_row(fig, items, y: float, x0: float = 0.055, gap: float = 0.022) -> None:
    """A legend drawn in figure coordinates, because matplotlib's own box lands
    on the tick labels or on the source note depending on the axes height.

    Each label is measured after it is drawn, so the next swatch starts clear of
    it whatever the string says. That is what lets the Russian set, whose labels
    run longer, reuse the same call untouched."""
    renderer = fig.canvas.get_renderer()
    x = x0
    for colour, label in items:
        fig.patches.append(Rectangle((x, y - 0.010), 0.011, 0.020, facecolor=colour,
                                     edgecolor="none", transform=fig.transFigure,
                                     figure=fig, zorder=11))
        t = fig.text(x + 0.019, y, label, fontfamily=SANS, fontsize=10.5,
                     color=INK_SOFT, va="center", ha="left")
        box = t.get_window_extent(renderer=renderer).transformed(fig.transFigure.inverted())
        x = box.x1 + gap


def _clean(ax) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5, colors=INK_FAINT)
    for lbl in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lbl.set_fontfamily(MONO)
    ax.set_facecolor("none")


# ---------------------------------------------------------------------------
# 1. cover: the three tests against the air sensor
# ---------------------------------------------------------------------------
def _pct(v: float) -> str:
    return ("+" if v > 0 else "−") + f"{abs(v)}%"


def cover(t: dict, out: Path) -> None:
    """The card and the og:image: three tests, three verdicts, nothing to decode.

    The first version drew three little bar charts and asked the reader to
    work out the scale, the two colours and a noise band before the point
    arrived. A reader meets this one in a feed."""
    n = NUMBERS
    fig, ax = _panel(1600, 900, PAPER)
    top = _exhibit(fig, t["cover_eyebrow"], t["cover_title"], t["cover_deck"],
                   y=0.945, title_pt=20, basis_pt=12, basis_width=1.0) * 90

    rows = (
        (t["cover_cols"][0], n["disc"]["road"], None, _pct(n["disc"]["sensor"]),
         t["cover_gap"].format(gap=round(abs(n["disc"]["sensor"] - n["disc"]["road"]), 1)),
         t["cover_seen"], BLUE),
        (t["cover_cols"][1], n["head_up"]["road"], None, _pct(n["head_up"]["sensor"]),
         t["cover_gap"].format(gap=round(abs(n["head_up"]["sensor"] - n["head_up"]["road"]), 1)),
         t["cover_seen"], BLUE),
        (t["cover_cols"][2], n["helmets"]["a"], t["cover_second"].format(v=_pct(n["helmets"]["b"])),
         t["cover_nosensor"], t["cover_noise"].format(err=n["helmets"]["err"]),
         t["cover_too_close"], INK_FAINT),
    )
    x_name, x_road, x_sensor, x_chip = 8.0, 62.0, 100.0, 151.0

    for x, head in zip((x_road, x_sensor), t["cover_head"]):
        ax.text(x, top - 3.0, head, fontfamily=MONO, fontsize=9, color=INK_FAINT, va="top")

    step = (top - 14.0) / len(rows)
    for i, (name, road, second, sensor, sub, verdict, colour) in enumerate(rows):
        y = top - 11.0 - i * step
        if i:
            _rule(fig, (y + step / 2) / 90, LINE)
        # the name wraps inside its column: the Russian ones are a line and a
        # half of the English ones and used to run under the first number
        wrapped = _wrap(fig, name, 15, (x_road - 3.0 - x_name) / 160, family=SANS_SB)
        ax.text(x_name, y, wrapped, fontfamily=SANS_SB, fontsize=15, color=NAVY,
                va="center", linespacing=1.25)
        ax.text(x_road, y + (1.4 if second else 0), _pct(road), fontfamily=MONO_SB,
                fontsize=26, color=BLUE, va="center")
        if second:
            ax.text(x_road, y - 4.6, second, fontfamily=MONO, fontsize=11,
                    color=INK_FAINT, va="center")
        big = sensor.endswith("%")
        ax.text(x_sensor, y + (1.4 if second else 0), sensor, fontfamily=MONO_SB if big else MONO,
                fontsize=20 if big else 13, color=TEAL if big else INK_FAINT, va="center")
        ax.text(x_sensor, y - 4.6, sub, fontfamily=MONO, fontsize=10, color=INK_FAINT, va="center")

        label = verdict.upper()
        chip = fig.text(0, 0, label, fontfamily=MONO, fontsize=10)
        w = chip.get_window_extent(renderer=fig.canvas.get_renderer()).width / 10
        chip.remove()
        left = x_chip - w - 6.0
        ax.add_patch(FancyBboxPatch((left, y - 3.2), w + 6.0, 6.4,
                                    boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=colour, edgecolor="none", zorder=3))
        ax.text((left + x_chip) / 2, y, label, fontfamily=MONO, fontsize=10, color=PAPER,
                ha="center", va="center", zorder=4)

    _note(fig, t["cover_note"])
    _wordmark(fig)
    fig.savefig(out / "cover.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. laps: how many laps a change of each size needs
# ---------------------------------------------------------------------------
def laps(t: dict, out: Path) -> None:
    n = NUMBERS
    fig = _canvas(1700, 980)
    rule_y = _exhibit(fig, t["laps_eyebrow"], t["laps_title"], t["laps_deck"])
    plot_top = rule_y - 0.060          # the unit caption lives in the gap
    ax = fig.add_axes([0.075, 0.285, 0.895, plot_top - 0.285])
    _clean(ax)
    sizes = [f"{p[0]}%" for p in n["laps"]]
    ys = [p[1] for p in n["laps"]]
    xs = list(range(len(ys)))

    bars = ax.bar(xs, ys, width=0.46, color=BLUE, zorder=3)
    for i in (0, 1):  # 54 and 15 laps: more than one session
        bars[i].set_color(CORAL)
    for x, y in zip(xs, ys):
        ax.text(x, y + 1.4, f"{y}", ha="center", va="bottom", fontfamily=MONO,
                fontsize=13, color=INK)

    # the floor is a threshold, and a threshold is gold, never a data colour
    ax.axhline(NUMBERS["min_laps"], color=GOLD, lw=1.2, ls=(0, (4, 3)), zorder=4)
    ax.text(-1.12, 2.9, t["laps_floor"], ha="left", va="bottom",
            fontfamily=MONO, fontsize=9, color=GOLD)

    ax.set_xticks(xs)
    ax.set_xticklabels(sizes)
    ax.set_ylim(0, 70)
    # the left gutter holds the floor label clear of the first bar, in both
    # languages (the Russian one is the longer of the two)
    ax.set_xlim(-1.18, len(xs) - 0.4)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.grid(axis="y", color=LINE, lw=0.8, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=12, colors=INK)
    for lbl in ax.get_xticklabels():
        lbl.set_fontfamily(MONO)

    fig.text(0.075, rule_y - 0.032, t["laps_axis"], fontfamily=MONO, fontsize=9.5,
             color=INK_FAINT, va="top")

    # a chip takes its bar's colour: colour is never the only channel, and it
    # must not say one thing in the bar and another underneath it
    chips = [
        (0.5, t["laps_chip_unseen"], CORAL_DK),
        (4, t["laps_chip_seen"], BLUE),
    ]
    for x, label, colour in chips:
        # straight off the x axis, so a chip stays under its bar whatever the
        # axis limits are
        cx = fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))[0]
        fig.text(min(cx, 0.90), 0.196, label, fontfamily=SANS, fontsize=10.5,
                 color=colour, ha="center", va="top")

    ax.axhline(0, color=NAVY, lw=1.4, zorder=5)
    _note(fig, t["laps_note"])
    fig.savefig(out / "laps.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. head: frontal area and drag disagree
# ---------------------------------------------------------------------------
def head(t: dict, out: Path) -> None:
    fig = _canvas(1700, 900)
    rule_y = _exhibit(fig, t["head_eyebrow"], t["head_title"], t["head_deck"])
    plot_top = rule_y - 0.085          # the key sits in the gap
    ax = fig.add_axes([0.30, 0.17, 0.60, plot_top - 0.17])
    _clean(ax)
    rows = list(zip(t["head_rows"], NUMBERS["head"]))
    ypos = [1.0, 0.0]
    h = 0.28
    for (label, (area, cda)), y in zip(rows, ypos):
        ax.barh(y + h / 1.7, area, height=h, color=SLATE, zorder=3)
        ax.barh(y - h / 1.7, cda, height=h, color=CORAL if cda > 0 else GREEN, zorder=3)
        ax.text(area - 0.25, y + h / 1.7, f"{area:+.1f}%".replace("-", "\u2212"),
                ha="right", va="center", fontfamily=MONO, fontsize=11, color=INK_SOFT)
        tx_x = cda + 0.25 if cda > 0 else cda - 0.25
        ax.text(tx_x, y - h / 1.7, f"{cda:+.1f}%".replace("-", "\u2212"),
                ha="left" if cda > 0 else "right", va="center",
                fontfamily=MONO, fontsize=11, color=INK_SOFT)
        ax.text(-10.6, y, label, fontfamily=SANS, fontsize=12.5, color=INK,
                ha="right", va="center", clip_on=False)

    # the zero line reaches the data and stops: run full height it grows into
    # the header rule and reads as a stem hanging off it
    ax.plot([0, 0], [-0.52, 1.52], color=NAVY, lw=1.4, zorder=4, solid_capstyle="butt")
    ax.annotate(t["head_annot"], xy=(4.8, 1.0 - h / 1.7),
                xytext=(6.4, 1.52), fontfamily=SANS, fontsize=10.5, color=CORAL,
                ha="center", arrowprops=dict(arrowstyle="-", color=CORAL, lw=1.1,
                                             connectionstyle="arc3,rad=-0.25"))
    ax.set_xlim(-9.6, 9.6)
    ax.set_ylim(-0.62, 1.78)
    ax.set_yticks([])
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_xticklabels(["\u22128%", "\u22124%", "0", "+4%", "+8%"])
    ax.grid(axis="x", color=LINE, lw=0.8, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)

    _legend_row(fig, [
        (SLATE, t["head_legend"][0]),
        (CORAL, t["head_legend"][1]),
        (GREEN, t["head_legend"][2]),
    ], y=rule_y - 0.042)
    _note(fig, t["head_note"], y=0.045)
    fig.savefig(out / "head.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. band: what a single absolute CdA carries
# ---------------------------------------------------------------------------
def band(t: dict, out: Path) -> None:
    fig = _canvas(1700, 820)
    rule_y = _exhibit(fig, t["band_eyebrow"], t["band_title"], t["band_deck"])
    plot_top = rule_y - 0.085
    ax = fig.add_axes([0.335, 0.175, 0.575, plot_top - 0.175])
    _clean(ax)
    rows = list(zip(t["band_rows"], NUMBERS["band"]))
    ys = list(range(len(rows)))[::-1]
    for (_label, (val, shrinks)), y in zip(rows, ys):
        colour = TEAL if shrinks else BLUE
        ax.barh(y, val, height=0.52, color=colour, zorder=3)
        ax.text(val + 0.12, y, f"\u00b1{val}%", va="center", ha="left",
                fontfamily=MONO, fontsize=11.5, color=INK_SOFT)
    ax.set_xlim(0, 5.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0", "1%", "2%", "3%", "4%", "5%"])
    ax.grid(axis="x", color=LINE, lw=0.8, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    # Names go on after the limits are set: the axes transform is only worth
    # asking once it knows its own scale, and asking it early left two of the
    # five labels outside the plot.
    for (label, _), y in zip(rows, ys):
        ly = fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]
        fig.text(0.322, ly, label, fontfamily=SANS, fontsize=12, color=INK,
                 ha="right", va="center")
    # the divide that matters: everything above it is fixed by an assumption,
    # the bar below it is the only one laps can shrink
    ax.axhline(0.5, color=GOLD, lw=1.2, zorder=5)
    ax.plot([0, 0], [-0.55, len(rows) - 0.45], color=NAVY, lw=1.4, zorder=5,
            solid_capstyle="butt")
    _legend_row(fig, [
        (BLUE, t["band_legend"][0]),
        (TEAL, t["band_legend"][1]),
    ], y=rule_y - 0.042)
    _note(fig, t["band_note"], y=0.045)
    fig.savefig(out / "band.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# The house rider, drawn with matplotlib
# ---------------------------------------------------------------------------
# Proportions are the app's own pictogram rider, taken from
# scripts/pictograms/rider_icons.py: a road bike in a 96 box, 700c wheel = 32
# units, trunk 34 degrees. Copied rather than imported, because that script
# builds an SVG sprite for the product and is not a library; if the pictogram
# rider is ever redrawn, these numbers follow it.
R_REAR, R_FRONT, R_BB = (25.0, 72.0), (65.0, 72.0), (42.0, 74.0)
R_WHEEL, R_CRANK = 13.5, 8.0
R_SEAT_TOP, R_HEAD_TOP, R_HEAD_BOT = (34.0, 47.0), (60.0, 48.0), (61.5, 55.0)
R_SADDLE = ((27.5, 43.8), (36.0, 43.8))
R_HOOD, R_HIP = (63.5, 45.0), (31.0, 38.0)
R_TRUNK_DEG, R_TRUNK_LEN = 34.0, 26.0
R_THIGH = R_SHIN = 23.6
R_UPPER = R_FORE = 15.0
R_HEAD_R = 7.0
PALE = "#AEB6C2"  # the far side of the body, as the pictograms fade it


def _pol(c, r: float, deg: float):
    t = math.radians(deg)
    return (c[0] + r * math.cos(t), c[1] + r * math.sin(t))


def _mid_joint(a, b, l1: float, l2: float, bend: int):
    """Middle joint of a two-bone limb a->b; bend=+1 puts it left of a->b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = min(math.hypot(dx, dy), l1 + l2 - 1e-6)
    x = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, l1 * l1 - x * x))
    ux, uy = dx / d, dy / d
    return (a[0] + ux * x + bend * uy * h, a[1] + uy * x - bend * ux * h)


def _capsules(parts):
    """Tapered capsules chained a->b->c: the quad between each pair of circles."""
    quads = []
    for (a, ra), (b, rb) in zip(parts, parts[1:]):
        d = math.hypot(b[0] - a[0], b[1] - a[1])
        if d < 1e-9:
            continue
        th = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
        al = math.degrees(math.acos(max(-1.0, min(1.0, (ra - rb) / d))))
        quads.append([_pol(a, ra, th + al), _pol(b, rb, th + al),
                      _pol(b, rb, th - al), _pol(a, ra, th - al)])
    return quads


def _rider(ax, at, scale: float, theta: float = 35.0) -> dict:
    """Draw the rider with the bottom bracket at ``at``; return what to point at.

    The rider's own coordinates run down the page, the way SVG counts, so y is
    flipped on the way into the axes."""
    def t(p):
        return (at[0] + scale * (p[0] - R_BB[0]), at[1] - scale * (p[1] - R_BB[1]))

    def blob(parts, colour, z):
        for quad in _capsules(parts):
            ax.add_patch(Polygon([t(p) for p in quad], closed=True, facecolor=colour,
                                 edgecolor="none", zorder=z))
        for c, r in parts:
            ax.add_patch(Circle(t(c), r * scale, facecolor=colour, edgecolor="none", zorder=z))

    def line(a, b, colour=INK_SOFT, lw=2.0, z=2):
        (x1, y1), (x2, y2) = t(a), t(b)
        ax.plot([x1, x2], [y1, y2], color=colour, lw=lw, solid_capstyle="round", zorder=z)

    pn, pf = _pol(R_BB, R_CRANK, theta), _pol(R_BB, R_CRANK, theta + 180)
    kn = _mid_joint(R_HIP, pn, R_THIGH, R_SHIN, 1)
    kf = _mid_joint(R_HIP, pf, R_THIGH, R_SHIN, 1)
    sh = _pol(R_HIP, R_TRUNK_LEN, -R_TRUNK_DEG)
    el = _mid_joint(sh, R_HOOD, R_UPPER, R_FORE, -1)
    head = (sh[0] + 10.8, sh[1] - 9.4)
    up = (-math.sin(math.radians(R_TRUNK_DEG)), -math.cos(math.radians(R_TRUNK_DEG)))
    back = (_pol(sh, 7.0, 180 - R_TRUNK_DEG)[0] + 1.4 * up[0],
            _pol(sh, 7.0, 180 - R_TRUNK_DEG)[1] + 1.4 * up[1])

    for c in (R_REAR, R_FRONT):
        ax.add_patch(Circle(t(c), R_WHEEL * scale, facecolor="none", edgecolor=INK_SOFT,
                            lw=1.8, zorder=2))
    for a, b in ((R_REAR, R_BB), (R_BB, R_SEAT_TOP), (R_SEAT_TOP, R_REAR),
                 (R_SEAT_TOP, R_HEAD_TOP), (R_BB, R_HEAD_BOT), (R_HEAD_TOP, R_HEAD_BOT),
                 (R_HEAD_BOT, R_FRONT), (R_HEAD_TOP, R_HOOD), (R_SEAT_TOP, (32.0, 43.8))):
        line(a, b)
    line(R_SADDLE[0], R_SADDLE[1], lw=3.2)
    line(R_BB, pn)

    foot = lambda pd: [(pd, 2.6), ((pd[0] + 5.6, pd[1] + 0.8), 1.9)]  # noqa: E731
    blob([(R_HIP, 4.4), (kf, 3.4), (pf, 2.5)], PALE, 3)
    blob(foot(pf), PALE, 3)
    blob([(R_HIP, 5.6), (back, 6.6)], INK, 5)
    ax.add_patch(Circle(t((sh[0] + 0.4 * up[0], sh[1] + 0.4 * up[1])), 5.4 * scale,
                        facecolor=INK, edgecolor="none", zorder=5))
    blob([(R_HIP, 4.8), (kn, 3.6), (pn, 2.6)], INK, 5)
    blob(foot(pn), INK, 5)
    blob([(sh, 3.3), (el, 2.8), (R_HOOD, 2.5)], INK, 6)
    ax.add_patch(Circle(t(R_HOOD), 3.1 * scale, facecolor=INK, edgecolor="none", zorder=6))
    ax.add_patch(Circle(t(head), R_HEAD_R * scale, facecolor=INK, edgecolor="none", zorder=6))

    saddle_mid = ((R_SADDLE[0][0] + R_SADDLE[1][0]) / 2, R_SADDLE[0][1])
    return {k: t(v) for k, v in {
        "hip": R_HIP, "knee": kn, "elbow": el, "shoulder": sh, "head": head,
        "hood": R_HOOD, "saddle": saddle_mid, "pedal": pn, "bb": R_BB,
        "ground": (42.0, R_FRONT[1] + R_WHEEL), "nose": (head[0] + R_HEAD_R, head[1]),
    }.items()}


def _leader(ax, frm, to, colour: str = LINE) -> None:
    """A hairline from a parked badge to the thing it names."""
    ax.annotate("", xy=to, xytext=frm,
                arrowprops=dict(arrowstyle="-", color=colour, lw=1.3, shrinkA=0, shrinkB=0))


def _badge(ax, p, n: int, colour: str, r: float = 2.3) -> None:
    ax.add_patch(Circle(p, r, facecolor=colour, edgecolor=PAPER, lw=1.4, zorder=12))
    ax.text(p[0], p[1], str(n), color=PAPER, fontfamily=SANS, fontsize=10.5,
            ha="center", va="center", zorder=13)


def _tick(ax, p, colour: str, size: float = 1.5, lw: float = 2.2) -> None:
    """A check mark drawn as two strokes, so no font has to carry the glyph."""
    x, y = p
    ax.plot([x - size, x - size * 0.25, x + size], [y, y - size * 0.8, y + size * 0.9],
            color=colour, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=6)


def _cross(ax, p, colour: str, size: float = 1.3, lw: float = 2.2) -> None:
    x, y = p
    for dx in (size, -size):
        ax.plot([x - dx, x + dx], [y - size, y + size], color=colour, lw=lw,
                solid_capstyle="round", zorder=6)


def _panel(w: int, h: int, paper: str = PAPER):
    """A figure with one invisible axes spanning it, in units of 10 px."""
    fig = _canvas(w, h, paper)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w / 10)
    ax.set_ylim(0, h / 10)
    ax.axis("off")
    ax.set_facecolor("none")
    return fig, ax


# ---------------------------------------------------------------------------
# 5. questions: the four questions, on one rider
# ---------------------------------------------------------------------------
def questions(t: dict, out: Path) -> None:
    """The four questions, marked on a real rider.

    The photograph is Scott Flathouse's, Kona 2026, already published in
    /academy/kona-2026-pro-bike-positions with his permission and with the
    credit printed into the frame. Reusing it HERE needs his yes as well: the
    promise we made was that his pictures run in the Kona study, so the draft's
    checklist carries that line. The green joints and the angle chips on it are
    Flapp's own overlay, which is the answer to question 3 standing there in
    the picture; what we draw on top is only the three we cannot measure.
    """
    fig, ax = _panel(1700, 1000)
    top = _exhibit(fig, t["q_eyebrow"], t["q_title"], t["q_deck"]) * 100
    grey, done = INK_FAINT, GREEN

    photo = MEDIA.parent / "kona-2026" / "position-09.webp"
    img = plt.imread(photo)
    ih, iw = img.shape[0], img.shape[1]
    y1, y0 = top - 3.0, 12.0          # the source block owns everything under 12
    box_w = min(92.0, (y1 - y0) * iw / ih)
    box_h = box_w * ih / iw
    x0 = 6.0
    ax.imshow(img, extent=(x0, x0 + box_w, y1 - box_h, y1), zorder=2,
              interpolation="antialiased")
    ax.add_patch(Rectangle((x0, y1 - box_h), box_w, box_h, facecolor="none",
                           edgecolor=LINE, lw=1.0, zorder=7))

    def at(px: float, py: float):
        """A pixel in the photograph, in the panel's units."""
        return (x0 + box_w * px / iw, y1 - box_h * py / ih)

    # 1. the air nobody measures from a phone, running onto the rider's front
    for py in (300.0, 360.0, 420.0):
        ax.annotate("", xy=at(880, py), xytext=at(1150, py), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=2.0,
                                    shrinkA=0, shrinkB=0))
    _badge(ax, at(1065, 235), 1, grey)

    # 2. the three contact points
    for px, py in ((400, 330), (760, 300), (420, 612)):
        ax.add_patch(Circle(at(px, py), 2.3, facecolor="none", edgecolor="#FFFFFF",
                            lw=2.4, zorder=6))
    _badge(ax, at(300, 395), 2, grey)

    # 3. the joints the camera does measure: the overlay in the frame is ours
    _badge(ax, at(612, 470), 3, grey)

    # 4. the road, and the pair we checked on it
    for a, b in ((230, 450), (950, 730)):
        ax.annotate("", xy=at(b, 742), xytext=at(a, 742), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", color=done, lw=2.4))
    _badge(ax, at(145, 742), 4, done)

    rows = [(1, grey, t["q_open"]), (2, grey, t["q_open"]),
            (3, grey, t["q_open"]), (4, done, t["q_done"])]
    step = (top - 12.0) / len(rows)
    for i, ((label, sub), (n, colour, status)) in enumerate(zip(t["q_items"], rows)):
        y = top - 6.0 - i * step
        _badge(ax, (112.0, y + 1.2), n, colour, r=2.6)
        ax.text(117.5, y + 2.6, label, fontfamily=SANS, fontsize=13, color=INK, va="center")
        ax.text(117.5, y - 1.8, sub, fontfamily=SANS, fontsize=10.5, color=INK_FAINT, va="center")
        ax.text(117.5, y - 6.4, status, fontfamily=MONO, fontsize=9.5, color=colour, va="center")

    # No wordmark here: the photograph carries the app's own badge already.
    _note(fig, t["q_note"])
    fig.savefig(out / "questions.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. protocol: how to ride the test
# ---------------------------------------------------------------------------
def protocol(t: dict, out: Path) -> None:
    fig, ax = _panel(1700, 960)
    top = _exhibit(fig, t["proto_eyebrow"], t["proto_title"], t["proto_deck"]) * 96
    chip_y = top - 11.0     # the run of three hangs under the header rule
    left, right = 10.0, 100.0
    chips = ((BLUE, 0), (TEAL, 1), (BLUE, 2))
    w = (right - left - 4.0) / 3
    for (colour, i), label, sub in zip(chips, t["proto_runs"], t["proto_runs_sub"]):
        x = left + i * (w + 2.0)
        ax.add_patch(FancyBboxPatch((x, chip_y), w, 7.2, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=colour, edgecolor="none", zorder=3))
        ax.text(x + w / 2, chip_y + 3.6, label, fontfamily=SANS, fontsize=13, color=PAPER,
                ha="center", va="center", zorder=4)
        ax.text(x + w / 2, chip_y - 3.6, sub, fontfamily=SANS, fontsize=10.5, color=INK_FAINT,
                ha="center", va="center")

    road_y = chip_y - 20.0
    ax.add_patch(FancyBboxPatch((left, road_y - 2.6), right - left, 5.2,
                                boxstyle="round,pad=0,rounding_size=2.6",
                                facecolor=BAND, edgecolor="none", zorder=1))
    ax.annotate("", xy=(right - 6.0, road_y + 6.6), xytext=(left + 6.0, road_y + 6.6),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2.2))
    ax.annotate("", xy=(left + 6.0, road_y - 6.6), xytext=(right - 6.0, road_y - 6.6),
                arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.2))
    ax.text(left + 7.0, road_y + 9.0, t["proto_out"], fontfamily=SANS, fontsize=11.5,
            color=BLUE, va="bottom")
    ax.text(right - 7.0, road_y - 9.2, t["proto_back"], fontfamily=SANS, fontsize=11.5,
            color=TEAL, va="top", ha="right")
    ax.text(left, road_y - 15.0, t["proto_pair"], fontfamily=SANS,
            fontsize=10.5, color=INK, ha="left", va="center")

    for i, rule in enumerate(t["proto_rules"]):
        y = chip_y - 3.0 - i * 9.0
        _tick(ax, (110.0, y), GREEN)
        ax.text(115.0, y, rule, fontfamily=SANS, fontsize=12, color=INK, va="center")

    _note(fig, t["proto_note"])
    _wordmark(fig)
    fig.savefig(out / "protocol.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. cancels: what a difference drops and an absolute number keeps
# ---------------------------------------------------------------------------
def cancels(t: dict, out: Path) -> None:
    fig, ax = _panel(1700, 980)
    top = _exhibit(fig, t["cancels_eyebrow"], t["cancels_title"], t["cancels_deck"]) * 98
    p_top, p_bot = top - 4.0, 10.0

    cols = (
        (8.0, t["cancels_left"], t["cancels_left_items"], GREEN, _tick, TEAL),
        (88.0, t["cancels_right"], t["cancels_right_items"], CORAL, _cross, CORAL_DK),
    )
    for x0, header, items, mark_colour, mark, head_colour in cols:
        ax.add_patch(FancyBboxPatch((x0, p_bot), 74.0, p_top - p_bot,
                                    boxstyle="round,pad=0,rounding_size=1.6",
                                    facecolor="none", edgecolor=LINE, lw=1.4, zorder=1))
        ax.add_patch(FancyBboxPatch((x0, p_top - 7.4), 74.0, 7.4,
                                    boxstyle="round,pad=0,rounding_size=1.6",
                                    facecolor=head_colour, edgecolor="none", zorder=2))
        ax.text(x0 + 4.0, p_top - 3.7, header, fontfamily=SANS, fontsize=12.5, color=PAPER,
                va="center", zorder=3)
        for i, item in enumerate(items):
            y = p_top - 15.0 - i * 9.0
            mark(ax, (x0 + 6.0, y), mark_colour)
            ax.text(x0 + 11.0, y, item, fontfamily=SANS, fontsize=11.5, color=INK, va="center")

    _note(fig, t["cancels_note"])
    _wordmark(fig)
    fig.savefig(out / "cancels.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


def build(lang: str) -> None:
    t = _fmt(TEXT[lang])
    out = MEDIA if lang == "en" else MEDIA / lang
    out.mkdir(parents=True, exist_ok=True)
    cover(t, out)
    laps(t, out)
    head(t, out)
    band(t, out)
    questions(t, out)
    protocol(t, out)
    cancels(t, out)
    for f in sorted(out.glob("*.webp")):
        print(f"wrote {f.relative_to(MEDIA.parents[3])}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render the road-aero-test figures.")
    ap.add_argument("--lang", choices=[*TEXT, "all"], default="all")
    args = ap.parse_args()
    _fonts()
    for lang in TEXT if args.lang == "all" else [args.lang]:
        build(lang)


if __name__ == "__main__":
    main()
