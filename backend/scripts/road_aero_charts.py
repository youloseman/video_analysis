"""Charts for the Academy article ``road-aero-test`` (draft).

Run from ``backend/``::

    python scripts/road_aero_charts.py

Writes into ``app/static/media/academy/road-aero-test/``:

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
  Segoe UI is the fallback if that folder is not on this machine.

Numbers come from the article draft (docs/drafts/road-aero-test.md) and are
pinned in NUMBERS below, so a figure cannot drift from the text silently.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "app" / "static" / "media" / "academy" / "road-aero-test"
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
    "head": [
        ("Eyes down, in the drops", -1.6, 4.8),
        ("Shrug, head down", -8.0, -2.1),
    ],
    # Flapp calculation: 85 kg, 40 km/h, rho 1.2, CdA 0.25, Crr 0.005
    "band": [
        ("Rolling resistance, \u00b10.001", 4.5, False),
        ("Air density, weather guessed", 2.7, False),
        ("Power meter, \u00b12%", 2.4, False),
        ("Mass, \u00b11 kg", 0.3, False),
        ("Your laps' own spread", 2.6, True),
    ],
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
    it whatever the string says."""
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
def cover() -> None:
    n = NUMBERS
    fig = _canvas(1600, 900, PAPER_WARM)
    _bold(fig.text(0.055, 0.88, "Our laps against an air sensor",
                   fontfamily=SANS, fontsize=25, color=INK, va="top"), 1.9)
    fig.text(0.055, 0.745, "The same rides, measured two ways. CdA change per test",
             fontfamily=SANS, fontsize=12.5, color=INK_FAINT, va="top")

    cols = [
        ("Disc against alloy wheels", n["disc"]["road"], n["disc"]["sensor"], None),
        ("Head up against tucked", n["head_up"]["road"], n["head_up"]["sensor"], None),
        ("Three helmets", n["helmets"]["a"], None, n["helmets"]["err"]),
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
            ax.text(-err - 0.4, 0.21, f"noise \u00b1{err}%", ha="right", va="center",
                    fontfamily=MONO, fontsize=8.5, color=INK_FAINT)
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
            fig.text(tx, 0.145, f"air sensor {ssign}{abs(sensor)}%", fontfamily=MONO,
                     fontsize=10.5, color=TEAL, va="top")
        else:
            _bold(fig.text(tx, 0.235, "too close", fontfamily=MONO, fontsize=27,
                           color=INK_FAINT, va="top"), 0.9)
            fig.text(tx, 0.145, "no sensor, 2 laps each", fontfamily=MONO, fontsize=10.5,
                     color=INK_FAINT, va="top")
        fig.text(tx, 0.655, label, fontfamily=SANS, fontsize=12, color=INK, va="top")

    _note(fig, "CdA change, bars to scale. Road laps in blue, Notio air sensor in teal")
    _wordmark(fig)
    fig.savefig(OUT / "cover.webp", format="webp", facecolor=PAPER_WARM)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. laps: how many laps a change of each size needs
# ---------------------------------------------------------------------------
def laps() -> None:
    n = NUMBERS
    fig = _canvas(1700, 980)
    _title(fig, "How many laps a change needs",
           "One lap of ours varies by about 2.6% in CdA. A change counts once it clears the 95% band\n"
           "of its own standard error, so the smaller it is, the more laps it takes to prove")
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
    ax.text(-0.56, 2.9, "floor: 2 laps", ha="left", va="bottom",
            fontfamily=MONO, fontsize=9, color=INK_FAINT)

    ax.set_xticks(xs)
    ax.set_xticklabels(sizes)
    ax.set_ylim(0, 62)
    ax.set_xlim(-0.6, len(xs) - 0.4)
    ax.set_yticks([0, 10, 20, 30, 40, 50])
    ax.grid(axis="y", color=LINE, lw=0.8, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=12, colors=INK)
    for lbl in ax.get_xticklabels():
        lbl.set_fontfamily(MONO)

    fig.text(0.075, 0.726, "laps per setup", fontfamily=MONO, fontsize=9.5, color=INK_FAINT)

    chips = [
        (1, "three helmets, not seen", CORAL),
        (4, "disc wheel, head up: seen", GREEN),
    ]
    for x, label, colour in chips:
        cx = min(0.075 + 0.895 * ((x + 0.5) / len(xs)), 0.90)
        fig.text(cx, 0.196, label, fontfamily=SANS, fontsize=10.5, color=colour,
                 ha="center", va="top")

    _legend_row(fig, [
        (BLUE, "inside one session"),
        (CORAL, "more laps than anyone rides"),
    ], y=0.106)
    _note(fig, "Size of the change in CdA against laps per setup. Our roads, no air sensor")
    fig.savefig(OUT / "laps.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. head: frontal area and drag disagree
# ---------------------------------------------------------------------------
def head() -> None:
    fig = _canvas(1700, 900)
    _title(fig, "Shape and drag part ways at the head",
           "One rider pedalling in the Monash wind tunnel. Frontal area against measured CdA,\n"
           "both as a change from the same baseline position")
    ax = fig.add_axes([0.30, 0.17, 0.60, 0.56])
    _clean(ax)
    rows = NUMBERS["head"]
    ypos = [1.0, 0.0]
    h = 0.28
    for (label, area, cda), y in zip(rows, ypos):
        ax.barh(y + h / 1.7, area, height=h, color=SLATE, zorder=3)
        ax.barh(y - h / 1.7, cda, height=h, color=CORAL if cda > 0 else GREEN, zorder=3)
        ax.text(area - 0.25, y + h / 1.7, f"{area:+.1f}%".replace("-", "\u2212"),
                ha="right", va="center", fontfamily=MONO, fontsize=11, color=INK_SOFT)
        tx_x = cda + 0.25 if cda > 0 else cda - 0.25
        ax.text(tx_x, y - h / 1.7, f"{cda:+.1f}%".replace("-", "\u2212"),
                ha="left" if cda > 0 else "right", va="center",
                fontfamily=MONO, fontsize=11, color=INK_SOFT)
        ax.text(-9.9, y, label, fontfamily=SANS, fontsize=12.5, color=INK,
                ha="right", va="center", clip_on=False)

    ax.axvline(0, color=INK, lw=1.4, zorder=4)
    ax.annotate("smaller and slower at once", xy=(4.8, 1.0 - h / 1.7),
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
        (SLATE, "frontal area"),
        (CORAL, "CdA, worse"),
        (GREEN, "CdA, better"),
    ], y=0.088)
    _note(fig, "Barry et al. 2015, Proc IMechE P 229(1). Tunnel repeatability 0.5%", y=0.038)
    fig.savefig(OUT / "head.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. band: what a single absolute CdA carries
# ---------------------------------------------------------------------------
def band() -> None:
    fig = _canvas(1700, 820)
    _title(fig, "What the band on one CdA is made of",
           "A difference between two setups drops most of this. A single absolute number keeps\n"
           "all of it, and only the last bar shrinks when you ride more laps")
    ax = fig.add_axes([0.335, 0.20, 0.575, 0.53])
    _clean(ax)
    rows = NUMBERS["band"]
    ys = list(range(len(rows)))[::-1]
    for (label, val, shrinks), y in zip(rows, ys):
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
        (BLUE, "fixed by what you assumed"),
        (TEAL, "shrinks with more laps"),
    ], y=0.105)
    _note(fig, "Flapp calculation: 85 kg, 40 km/h, air density 1.2, CdA 0.25, Crr 0.005", y=0.040)
    fig.savefig(OUT / "band.webp", format="webp", facecolor=PAPER)
    plt.close(fig)


def main() -> None:
    _fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    cover()
    laps()
    head()
    band()
    for f in sorted(OUT.glob("*.webp")):
        print(f"wrote {f.relative_to(OUT.parents[4])}")


if __name__ == "__main__":
    main()
