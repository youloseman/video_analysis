"""Charts for the Academy article ``road-aero-test`` (draft), EN and RU.

Run from ``backend/``::

    python scripts/road_aero_charts.py            # both languages
    python scripts/road_aero_charts.py --lang ru  # one of them

Writes into ``app/static/media/academy/road-aero-test/`` (EN) and into the
``ru/`` folder beside it (RU):

    cover.webp   1600x900, the three tests against the air sensor (card + og:image)
    laps.webp    how many laps a change of each size needs, with the three tests on it
    head.webp    frontal area and drag disagreeing at the head (Barry et al. 2015)
    band.webp    what makes the band on a single absolute CdA

House rules this follows:
* brand tokens only (``app/static/tokens.css``): --chart-1 #2F6DE0, --chart-mean
  #12B3A6, ink #14181F / #3C424C / #5B6470, line #DEDBD4, coral #F1553F, the
  green of --chart-ok-line #2E9E5B;
* in-article figures on **pure white**, which is what the other Academy charts
  use: in the dark theme a figure in the prose is left alone and reads as a lit
  panel (checked in the browser, 2026-12-29). The invert-and-screen filter in
  renderer.py applies to ``.media.contain img``, the hub card and the cover, not
  to figures. The cover keeps the warm paper the other covers use;
* every mark is directly labelled, and the two series differ in shape as well as
  hue, so colour is never the only channel;
* fonts are the brand's (IBM Plex Sans / Mono), loaded from the asset folder, and
  Segoe UI is the fallback if that folder is not on this machine. Both Plex cuts
  carry Cyrillic, so the Russian set uses the same faces.

Numbers come from the article draft (docs/drafts/road-aero-test.md) and are
pinned in NUMBERS below, so a figure cannot drift from the text silently. Every
word a figure prints lives in TEXT, one entry per language, so the two sets
cannot drift from each other either.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

MEDIA = Path(__file__).resolve().parents[1] / "app" / "static" / "media" / "academy" / "road-aero-test"
FONT_DIR = Path("E:/PROJECTS/Tik-tok/tools/flapp_assets/fonts")

# --- brand tokens (light theme), app/static/tokens.css ---------------------
INK = "#14181F"          # --c-ink
INK_SOFT = "#3C424C"     # --c-ink-soft
INK_FAINT = "#5B6470"    # --c-ink-faint
LINE = "#DEDBD4"         # --c-line
PAPER = "#FFFFFF"        # --c-bg, in-article figures
PAPER_WARM = "#FAF9F6"   # covers sit on the warm ground
BLUE = "#2F6DE0"         # --chart-1: our laps
TEAL = "#12B3A6"         # --chart-mean: the air sensor
SLATE = "#5A6B8C"        # --chart-4: frontal area
CORAL = "#F1553F"        # --c-coral: a change that costs
GREEN = "#2E9E5B"        # --chart-ok-line: a change that pays
BAND = "#EFEDE8"         # --chart-band, flattened on white

# --- the article's numbers, in one place -----------------------------------
NUMBERS = {
    "disc": {"road": -9.6, "road_alt": -10.6, "sensor": -10.9},
    "head_up": {"road": 8.5, "road_lo": 8.2, "road_hi": 9.4, "sensor": 8.4},
    "helmets": {"a": -1.9, "b": -1.0, "err": 2.6},
    "laps": [(1, 54), (2, 15), (3, 8), (5, 4), (10, 3)],
    # Barry et al. 2015, Monash tunnel: frontal area against CdA
    "head": [(-1.6, 4.8), (-8.0, -2.1)],
    # Flapp calculation: 85 kg, 40 km/h, rho 1.2, CdA 0.25, Crr 0.005.
    # (value, shrinks with more laps)
    "band": [(4.5, False), (2.7, False), (2.4, False), (0.3, False), (2.6, True)],
}

# --- every word the figures print, one entry per language ------------------
TEXT = {
    "en": {
        "cover_title": "Our laps against an air sensor",
        "cover_deck": "The same rides, measured two ways. CdA change per test",
        "cover_cols": (
            "Disc against alloy wheels",
            "Head up against tucked",
            "Three helmets",
        ),
        "cover_noise": "noise \u00b1{err}%",
        "cover_sensor": "air sensor {value}",
        "cover_too_close": "too close",
        "cover_no_sensor": "no sensor, 2 laps each",
        # Cyrillic runs wider at the same point size, so each language says how
        # big its own column label and verdict may be.
        "cover_label_pt": 12,
        "cover_verdict_pt": 27,
        "cover_note": "CdA change, bars to scale. Road laps in blue, Notio air sensor in teal",
        "laps_title": "How many laps a change needs",
        "laps_deck": (
            "One lap of ours varies by about 2.6% in CdA. A change counts once it clears the 95% band\n"
            "of its own standard error, so the smaller it is, the more laps it takes to prove"
        ),
        "laps_floor": "floor: 2 laps",
        "laps_axis": "laps per setup",
        "laps_chip_unseen": "three helmets, not seen",
        "laps_chip_seen": "disc wheel, head up: seen",
        "laps_legend": ("inside one session", "more laps than anyone rides"),
        "laps_note": "Size of the change in CdA against laps per setup. Our roads, no air sensor",
        "head_title": "Shape and drag part ways at the head",
        "head_deck": (
            "One rider pedalling in the Monash wind tunnel. Frontal area against measured CdA,\n"
            "both as a change from the same baseline position"
        ),
        "head_rows": ("Eyes down, in the drops", "Shrug, head down"),
        "head_annot": "smaller and slower at once",
        "head_legend": ("frontal area", "CdA, worse", "CdA, better"),
        "head_note": "Barry et al. 2015, Proc IMechE P 229(1). Tunnel repeatability 0.5%",
        "band_title": "What the band on one CdA is made of",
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
        "band_note": "Flapp calculation: 85 kg, 40 km/h, air density 1.2, CdA 0.25, Crr 0.005",
    },
    "ru": {
        "cover_title": "Наши круги против датчика воздуха",
        "cover_deck": "Те же заезды, измеренные двумя способами. Изменение CdA по тестам",
        "cover_cols": (
            "Диск против обычных колёс",
            "Голова поднята против посадки",
            "Три шлема",
        ),
        "cover_noise": "шум \u00b1{err}%",
        "cover_sensor": "датчик воздуха {value}",
        "cover_too_close": "не различить",
        "cover_label_pt": 11,
        "cover_verdict_pt": 21,
        "cover_no_sensor": "без датчика, по 2 круга",
        "cover_note": "Изменение CdA, столбики в масштабе. Круги синим, датчик Notio бирюзовым",
        "laps_title": "Сколько кругов нужно изменению",
        "laps_deck": (
            "Один наш круг гуляет примерно на 2.6% по CdA. Изменение засчитано, когда выходит\n"
            "за 95% интервал собственной ошибки: чем оно меньше, тем больше кругов нужно"
        ),
        "laps_floor": "минимум 2 круга",
        "laps_axis": "кругов на связку",
        "laps_chip_unseen": "три шлема, не видно",
        "laps_chip_seen": "диск и голова: видно",
        "laps_legend": ("влезает в одну тренировку", "кругов больше, чем кто-либо катает"),
        "laps_note": "Размер изменения CdA против числа кругов на связку. Наши дороги, без датчика",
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
        "band_title": "Из чего состоит интервал одного CdA",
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
        "band_legend": ("задано вашими допущениями", "уменьшается с числом кругов"),
        "band_note": "Расчёт Flapp: 85 кг, 40 км/ч, плотность воздуха 1.2, CdA 0.25, Crr 0.005",
    },
}

SANS = "IBM Plex Sans"
MONO = "IBM Plex Mono"


def _fonts() -> None:
    if not FONT_DIR.exists():
        print(f"! brand fonts not found at {FONT_DIR}, falling back to Segoe UI", file=sys.stderr)
        globals()["SANS"] = "Segoe UI"
        globals()["MONO"] = "Consolas"
        return
    for name in ("IBMPlexSans.ttf", "IBMPlexMono-Medium.ttf", "IBMPlexMono-SemiBold.ttf"):
        f = FONT_DIR / name
        if f.exists():
            fm.fontManager.addfont(str(f))


def _bold(t, width: float = 1.1):
    """Plex Sans ships here in one weight, so headings are stroked to read semibold."""
    t.set_path_effects([pe.withStroke(linewidth=width, foreground=t.get_color())])
    return t


def _canvas(w: int, h: int, paper: str = PAPER):
    fig = plt.figure(figsize=(w / 200, h / 200), dpi=200)
    fig.patch.set_facecolor(paper)
    frame = FancyBboxPatch(
        (0.004, 0.006), 0.992, 0.988, transform=fig.transFigure,
        boxstyle="round,pad=0,rounding_size=0.012",
        facecolor="none", edgecolor=LINE, linewidth=1.0, zorder=10,
    )
    fig.patches.append(frame)
    return fig


def _title(fig, title: str, deck: str = "", y: float = 0.935, x: float = 0.055):
    _bold(fig.text(x, y, title, fontfamily=SANS, fontsize=16, color=INK, va="top"), 1.3)
    if deck:
        fig.text(x, y - 0.072, deck, fontfamily=SANS, fontsize=10.5, color=INK_FAINT,
                 va="top", linespacing=1.3)


def _note(fig, text: str, x: float = 0.055, y: float = 0.045):
    fig.text(x, y, text, fontfamily=MONO, fontsize=8, color=INK_FAINT, va="center")


def _wordmark(fig, x: float = 0.955, y: float = 0.045):
    """The wordmark reads "Flapp" with the coral dot tucked against the second p."""
    t = fig.text(x, y, "Flapp", fontfamily=SANS, fontsize=12, color=INK,
                 va="center", ha="right", style="italic")
    _bold(t, 1.3)
    fig.text(x + 0.004, y, ".", fontfamily=SANS, fontsize=14, color=CORAL,
             va="center", ha="left")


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
def cover(t: dict, out: Path) -> None:
    n = NUMBERS
    fig = _canvas(1600, 900, PAPER_WARM)
    _bold(fig.text(0.055, 0.88, t["cover_title"],
                   fontfamily=SANS, fontsize=25, color=INK, va="top"), 1.9)
    fig.text(0.055, 0.745, t["cover_deck"],
             fontfamily=SANS, fontsize=12.5, color=INK_FAINT, va="top")

    cols = [
        (t["cover_cols"][0], n["disc"]["road"], n["disc"]["sensor"], None),
        (t["cover_cols"][1], n["head_up"]["road"], n["head_up"]["sensor"], None),
        (t["cover_cols"][2], n["helmets"]["a"], None, n["helmets"]["err"]),
    ]
    scale = 11.0  # % of CdA across the full bar width
    for i, (label, road, sensor, err) in enumerate(cols):
        x0 = 0.055 + i * 0.315
        w = 0.255
        ax = fig.add_axes([x0, 0.30, w, 0.26])
        ax.set_xlim(-scale, scale)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.plot([-scale, scale], [0.92, 0.92], color=LINE, lw=1.4, solid_capstyle="butt")
        ax.plot([0, 0], [0.08, 0.86], color=LINE, lw=1.0)

        if err is not None:
            ax.add_patch(Rectangle((-err, 0.14), 2 * err, 0.72, facecolor=BAND,
                                   edgecolor="none", zorder=1))
            ax.text(-err - 0.4, 0.21, t["cover_noise"].format(err=err), ha="right",
                    va="center", fontfamily=MONO, fontsize=8.5, color=INK_FAINT)
            for j, v in enumerate((n["helmets"]["a"], n["helmets"]["b"])):
                y = 0.63 - j * 0.18
                ax.plot([0, v], [y, y], color=BLUE, lw=7, solid_capstyle="round", zorder=3)
                ax.text(-err - 0.4, y, f"\u2212{abs(v)}%", ha="right", va="center",
                        fontfamily=MONO, fontsize=9.5, color=INK_SOFT)
        else:
            ax.plot([0, road], [0.60, 0.60], color=BLUE, lw=9, solid_capstyle="round", zorder=3)
            ax.plot([0, sensor], [0.33, 0.33], color=TEAL, lw=9, solid_capstyle="round", zorder=3)

        tx = 0.055 + i * 0.315
        if err is None:
            sign = "\u2212" if road < 0 else "+"
            _bold(fig.text(tx, 0.235, f"{sign}{abs(road)}%", fontfamily=MONO, fontsize=30,
                           color=BLUE, va="top"), 0.9)
            ssign = "\u2212" if sensor < 0 else "+"
            fig.text(tx, 0.145, t["cover_sensor"].format(value=f"{ssign}{abs(sensor)}%"),
                     fontfamily=MONO, fontsize=10.5, color=TEAL, va="top")
        else:
            _bold(fig.text(tx, 0.235, t["cover_too_close"], fontfamily=MONO,
                           fontsize=t["cover_verdict_pt"], color=INK_FAINT, va="top"), 0.9)
            fig.text(tx, 0.145, t["cover_no_sensor"], fontfamily=MONO, fontsize=10.5,
                     color=INK_FAINT, va="top")
        fig.text(tx, 0.655, label, fontfamily=SANS, fontsize=t["cover_label_pt"],
                 color=INK, va="top")

    _note(fig, t["cover_note"])
    _wordmark(fig)
    fig.savefig(out / "cover.webp", format="webp", facecolor=PAPER_WARM)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. laps: how many laps a change of each size needs
# ---------------------------------------------------------------------------
def laps(t: dict, out: Path) -> None:
    n = NUMBERS
    fig = _canvas(1700, 980)
    _title(fig, t["laps_title"], t["laps_deck"])
    ax = fig.add_axes([0.075, 0.285, 0.895, 0.415])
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

    ax.axhline(2, color=INK_FAINT, lw=1.1, ls=(0, (4, 3)), zorder=4)
    ax.text(-1.12, 2.9, t["laps_floor"], ha="left", va="bottom",
            fontfamily=MONO, fontsize=9, color=INK_FAINT)

    ax.set_xticks(xs)
    ax.set_xticklabels(sizes)
    ax.set_ylim(0, 62)
    # the left gutter holds the floor label clear of the first bar, in both
    # languages (the Russian one is the longer of the two)
    ax.set_xlim(-1.18, len(xs) - 0.4)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.grid(axis="y", color=LINE, lw=0.8, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=12, colors=INK)
    for lbl in ax.get_xticklabels():
        lbl.set_fontfamily(MONO)

    fig.text(0.075, 0.726, t["laps_axis"], fontfamily=MONO, fontsize=9.5, color=INK_FAINT)

    chips = [
        (1, t["laps_chip_unseen"], CORAL),
        (4, t["laps_chip_seen"], GREEN),
    ]
    for x, label, colour in chips:
        # straight off the x axis, so a chip stays under its bar whatever the
        # axis limits are
        cx = fig.transFigure.inverted().transform(ax.transData.transform((x, 0)))[0]
        fig.text(min(cx, 0.90), 0.196, label, fontfamily=SANS, fontsize=10.5,
                 color=colour, ha="center", va="top")

    _legend_row(fig, [
        (BLUE, t["laps_legend"][0]),
        (CORAL, t["laps_legend"][1]),
    ], y=0.106)
    _note(fig, t["laps_note"])
    fig.savefig(out / "laps.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. head: frontal area and drag disagree
# ---------------------------------------------------------------------------
def head(t: dict, out: Path) -> None:
    fig = _canvas(1700, 900)
    _title(fig, t["head_title"], t["head_deck"])
    ax = fig.add_axes([0.30, 0.17, 0.60, 0.56])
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

    ax.axvline(0, color=INK, lw=1.4, zorder=4)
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
    ], y=0.088)
    _note(fig, t["head_note"], y=0.038)
    fig.savefig(out / "head.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. band: what a single absolute CdA carries
# ---------------------------------------------------------------------------
def band(t: dict, out: Path) -> None:
    fig = _canvas(1700, 820)
    _title(fig, t["band_title"], t["band_deck"])
    ax = fig.add_axes([0.335, 0.20, 0.575, 0.53])
    _clean(ax)
    rows = list(zip(t["band_rows"], NUMBERS["band"]))
    ys = list(range(len(rows)))[::-1]
    for (label, (val, shrinks)), y in zip(rows, ys):
        colour = TEAL if shrinks else BLUE
        ax.barh(y, val, height=0.52, color=colour, zorder=3)
        ax.text(val + 0.12, y, f"\u00b1{val}%", va="center", ha="left",
                fontfamily=MONO, fontsize=11.5, color=INK_SOFT)
        fig.text(0.322, 0.20 + 0.53 * ((y + 0.5) / len(rows)), label, fontfamily=SANS,
                 fontsize=12, color=INK, ha="right", va="center")
    ax.set_xlim(0, 5.6)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0", "1%", "2%", "3%", "4%", "5%"])
    ax.grid(axis="x", color=LINE, lw=0.8, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    _legend_row(fig, [
        (BLUE, t["band_legend"][0]),
        (TEAL, t["band_legend"][1]),
    ], y=0.105)
    _note(fig, t["band_note"], y=0.040)
    fig.savefig(out / "band.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


def build(lang: str) -> None:
    t = TEXT[lang]
    out = MEDIA if lang == "en" else MEDIA / lang
    out.mkdir(parents=True, exist_ok=True)
    cover(t, out)
    laps(t, out)
    head(t, out)
    band(t, out)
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
