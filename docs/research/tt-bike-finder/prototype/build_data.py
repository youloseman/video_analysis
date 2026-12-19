"""Compile models/ + reviews/ into one compact bikes.json for the survey prototype.

Run:  python -I build_data.py   (from anywhere; paths are relative to this file)
Then: python -I build_page.py   (injects bikes.json into the page template)

What is measured vs curated:
- sizes, rider heights, stack/reach, pad ranges, prices: copied from models/<slug>.json
  (heights marked `est` are a regression on stack+reach from the bikes that publish both).
- review scores: computed from reviews/<slug>.json (conflicted and non-owner voices dropped,
  current-generation mentions weight 1.0, older generations 0.35, shrunk toward 0 by K).
- the FLAGS block below is hand-curated from the model files (hydration, travel, cockpit,
  maintenance, UCI, notes). Every flag traces to text in models/<slug>.json.
"""
import json, os, re, sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
K = 4.0          # shrinkage: a parameter needs ~4 net voices to reach half strength
OLD_W = 0.35     # weight of an older-generation opinion
FX = {"EUR": 1.08, "GBP": 1.27, "CAD": 0.72, "AUD": 0.65}  # rough, labelled "≈" on the page

PARAMS = ["comfort", "handling", "fit_adjustability", "cockpit_usability", "hydration_storage",
          "travel_packing", "maintenance", "reliability_quality", "value", "brand_support"]

# slug in reviews/, regex that marks a current-generation mention
CURRENT = {
    "argon18-e119": r"Disc", "bmc-speedmachine": r"Speedmachine", "cadex-tri": r".",
    "canyon-speedmax": r"gen 6", "cervelo-p-series": r"gen 2", "cervelo-p5": r"2024\+",
    "cube-aerium": r"C:68X", "factor-hanzo": r".", "felt-ia": r"IA 2\.0|IAx",
    "giant-trinity": r"SL 2025", "liv-avow": r"SL 2025|general", "orbea-ordu": r"OMX",
    "pinarello-bolide": r"Bolide F|2018 platform", "qr-vpri": r"V-PRi",
    "qr-xpr": r"X-PR|V-PR 20", "scott-plasma": r"Plasma 6|RC", "specialized-shiv": r"Disc",
    "trek-speed-concept": r"SLR", "ventum-one": r"Tempus",
}

# Hand-curated. hyd/travel/cockpit/maint: 0 poor, 1 ok, 2 good.
FLAGS = {
 "canyon-speedmax": dict(name="Canyon Speedmax CF SLX / CFR", gen="Gen 6, July 2026", hyd=2, travel=1, cockpit=0, maint=1,
    uci="Separate Speedmax CFR TT model", price_note="CF 7 Di2 on the older frame from $5,999",
    pros=["Stepless fit adjustment on the new gen 6 (Triathlete, Slowtwitch)", "Direct-sales prices"],
    cons=["Gen 5 CF had a 2024–25 fork/stem stop-ride recall; owners report slow repairs", "Closed proprietary cockpit: no aftermarket bars", "Gen 6 is new: few owner reports yet; no Pad X/Y published"]),
 "cervelo-p5": dict(name="Cervélo P5", gen="2024", hyd=1, travel=2, cockpit=1, maint=1, uci="Yes (raced in UCI time trials)",
    pros=["Owners' favourite to pack: fits a hard case with little disassembly", "Road-bike-like, nimble handling"],
    cons=["No in-frame hydration: a 500 ml bottle and a top-tube bag", "Expensive", "Rider heights and Pad X/Y not published (sizes estimated)"]),
 "cervelo-p-series": dict(name="Cervélo P-Series", gen="Gen 2, 2024", hyd=1, travel=2, cockpit=2, maint=2, uci="Frame drawn to UCI rules",
    pros=["Standard stem: any basebar and extensions fit", "Easy to travel with and to wrench at home", "Lowest price of the established brands"],
    cons=["No built-in hydration", "Owners report small parts breaking (pad holder, bottle arm)", "Rider heights not published (sizes estimated)"]),
 "trek-speed-concept": dict(name="Trek Speed Concept SLR", gen="2022", hyd=1, travel=2, cockpit=1, maint=0, uci="Separate Speed Concept TT frameset",
    pros=["Widest fit range; official Pad X/Y chart", "Stable handling, IsoSpeed comfort", "Base bars off with 3 bolts for travel"],
    cons=["Most frequent complaint: storage and bottles (no tube in the down-tube box, bottle hard to refill)", "Rear wheel binding with 12-speed, seatpost slip, proprietary small parts", "Stock extensions too wide for many"]),
 "specialized-shiv": dict(name="Specialized S-Works Shiv", gen="2018 (tri) / 2019 (TT)", hyd=2, travel=2, cockpit=1, maint=1,
    uci="Shiv TT Disc module only", frameset_only=True, limited=True,
    pros=["1.5 L rear reservoir and down-tube nutrition box", "Designed to travel: two nuts and one Di2 plug", "Stable in crosswinds"],
    cons=["2026: tri frame sold only as an EU frameset; a new Shiv TT has been spotted", "28 mm tyres rub the reservoir (4 owners)", "Knees hit the basebar wings; stock pads poor"]),
 "scott-plasma": dict(name="Scott Plasma RC", gen="Plasma 6, 2020", hyd=2, travel=1, cockpit=0, maint=1, uci="Separate Plasma RC TT",
    pros=["Moulded frame bottle, bar-top garage and repair box", "Comfortable over long course (Triathlete)"],
    cons=["Locked into Scott's cockpit; owners swap extensions, pads and bento", "Few owner reports on the current bike", "Old Plasma 5: base-bar cracks and no spares (used market)"],
    fact="Magnus Ditlev's Challenge Roth world bests (2023, 2024) were set on a Plasma"),
 "bmc-speedmachine": dict(name="BMC Speedmachine 01", gen="2023", hyd=2, travel=1, cockpit=2, maint=1, uci="Yes, with the TT post and bottle",
    pros=["1.2 L tank plus rear storage", "Takes any Profile Design Aeria-standard cockpit (Wattshop, Uniqo…)"],
    cons=["Harsh ride and nervous handling (Triathlete)", "Frame stack/reach not published", "Few owner reports"]),
 "giant-trinity": dict(name="Giant Trinity Advanced SL", gen="Jan 2025", hyd=2, travel=1, cockpit=0, maint=1, uci="Separate TT frameset",
    pros=["Reservoir and bento built in", "Every complete build has a power meter"],
    cons=["Short stock pad reach: owners add a +50 mm adaptor", "No XL; proprietary mono-riser", "TT-low setup means cutting the steerer for good"],
    fact="Blummenfelt rode one at Kona 2026"),
 "liv-avow": dict(name="Liv Avow Advanced SL", gen="Jan 2025", hyd=2, travel=1, cockpit=0, maint=1, uci="TT frameset available",
    pros=["The only women's tri frame; adds an XXS size", "160 mm cranks in small sizes"],
    cons=["Almost no owner reviews", "Same fit system as the Trinity (short stock reach)", "Most women and fitters say small unisex frames fit as well"]),
 "felt-ia": dict(name="Felt IA 2.0", gen="2022", hyd=2, travel=1, cockpit=1, maint=0, uci="Unknown",
    pros=["Comfortable (Triathlete, Cycle News, owners)", "0.9 L top-tube reservoir"],
    cons=["Brand support: parts shortages and slow warranty after ownership changes", "Stock bars too wide", "No Pad X/Y data"]),
 "qr-vpri": dict(name="Quintana Roo V-PRi", gen="2024", hyd=2, travel=2, cockpit=1, maint=1, uci="No (tri only)",
    pros=["Best-rated brand support in the dataset", "Aero bar off with two bolts and one plug", "Comfortable, official Pad X/Y chart"],
    cons=["About $3k more than a Canyon at list (sales narrow it)", "Size chart complaints"]),
 "qr-xpr": dict(name="Quintana Roo X-PR", gen="2022", hyd=1, travel=1, cockpit=2, maint=1, uci="No (tri only)",
    pros=["Lowest price in the list", "Standard cockpit", "Same brand support as the V-PRi"],
    cons=["Older mould, less integration", "Pad X/Y not published"]),
 "cube-aerium": dict(name="Cube Aerium C:68X", gen="2023", hyd=2, travel=1, cockpit=1, maint=1, uci="Separate TT frameset", max_kg=100,
    pros=["Cheapest superbike in the list", "Stable in crosswinds"],
    cons=["Front bottle leaks; above ~40 mm of spacers the bridge blocks it", "Delivery delays and scarce spares", "Rider weight limit 100 kg"]),
 "orbea-ordu": dict(name="Orbea Ordu", gen="2020", hyd=0, travel=0, cockpit=1, maint=0, uci="Unknown",
    pros=["Fit adjustability", "Feels fast"],
    cons=["Monoriser slip or failure reported by 6 of 9 owners found", "No between-arms bottle or top-tube box", "Thin data: Orbea's site blocks automated reads"]),
 "ventum-one": dict(name="Ventum Tempus", gen="March 2025", hyd=0, travel=2, cockpit=2, maint=2, uci="Yes",
    pros=["Standard Profile Design front end", "Ships 98% assembled", "Good value (Triathlete 5/5)"],
    cons=["No integrated storage", "Short reach; stock risers limit pad height", "Only two owner reports so far"]),
 "argon18-e119": dict(name="Argon 18 E-119 Tri+ Disc", gen="2021", hyd=1, travel=1, cockpit=1, maint=1, uci="No (tri only)",
    pros=["Stable handling, owners feel fast", "Bento and toolbox; easy to travel with"],
    cons=["Short reach (8 owners); extenders are the usual fix", "Prices listed in CAD only"]),
 "cadex-tri": dict(name="CADEX Tri", gen="2022", hyd=2, travel=2, cockpit=1, maint=1, uci="No (tri only)", frameset_only=True,
    pros=["Hard travel case included", "Wide fit range"],
    cons=["The bladder is hard to drink from and refill", "Front end called twitchy in crosswinds (Triathlete)", "Frameset only"]),
 "factor-hanzo": dict(name="Factor Hanzo", gen="2021", hyd=0, travel=0, cockpit=1, maint=0, uci="Yes",
    pros=["Very long pad reach range", "Stable at speed"],
    cons=["The riser is cut to your pad height: a used frame can go lower, never higher", "No storage or integrated hydration", "Hard to pack (hydraulic lines in the basebar)"]),
 "pinarello-bolide": dict(name="Pinarello Bolide F TR", gen="New, on sale Jan 2027", hyd=1, travel=1, cockpit=0, maint=0, uci="Bolide F TT version",
    pros=["Feels fast; new tri model announced at Kona 2026"],
    cons=["Proprietary 19 mm extensions on older cockpits", "Long lead times for bikes and parts", "No geometry published yet for the new F TR"],
    fact="Fastest men's bike split at Kona 2026 (Barnaby)"),
}

# which size block / price rows to use per entry
PICK = {
 "canyon-speedmax": dict(src="canyon-speedmax", size_variant=r"gen 6", build=r"\(gen 6\)"),
 "cervelo-p5": dict(src="cervelo-p5", build=r"MY202[567]"),
 "cervelo-p-series": dict(src="cervelo-p-series", build=r"."),
 "trek-speed-concept": dict(src="trek-speed-concept", size_variant=r"SLR", build=r"^Speed Concept SLR (7|9)"),
 "specialized-shiv": dict(src="specialized-shiv", size_variant=r"tri", build=r"Module|LTD Frameset"),
 "scott-plasma": dict(src="scott-plasma", size_variant=r"tri", build=r"2026"),
 "bmc-speedmachine": dict(src="bmc-speedmachine", build=r"\(MY2[67]"),
 "giant-trinity": dict(src="giant-trinity", build=r"SL [012] \(MY2[57]|frameset"),
 "liv-avow": dict(src="giant-trinity", liv=True),
 "felt-ia": dict(src="felt-ia", build=r"."),
 "qr-vpri": dict(src="quintana-roo", size_variant=r"V-PRi", build=r"V-PRi"),
 "qr-xpr": dict(src="quintana-roo", size_variant=r"V-PR / X-PR", build=r"X-PR"),
 "cube-aerium": dict(src="cube-aerium", size_variant=r"TT frameset", build=r"C:68X (Pro|Race|SLX|SLT)"),
 "orbea-ordu": dict(src="orbea-ordu", build=r"."),
 "ventum-one": dict(src="ventum-one", sizes_first=4, build=r"Tempus"),
 "argon18-e119": dict(src="argon18-e119", size_variant=r"^$", build=r"E119"),
 "cadex-tri": dict(src="cadex-tri", build=r"Frameset"),
 "factor-hanzo": dict(src="factor-hanzo", build=r"."),
 "pinarello-bolide": dict(src="pinarello-bolide", size_variant=r"F TR", build=r"New Bolide F TR"),
}
REVIEW_SRC = {"qr-vpri": "quintana-roo", "qr-xpr": "quintana-roo"}

_SHIV_AVAIL = "Only the UCI Shiv TT module is sold here; the tri frameset is EU-only"
_QR_AVAIL = "Ships from the US; owners report thin supply here"
_QR_USED = "Older PR-series bikes: storage-box screws work loose (one locked a rear wheel)."
# Hand-curated from models/ and reviews/: sales channel, platform launch year, what to check on a
# used one, availability notes by region (US/CA/EU/UK).
META = {
 "canyon-speedmax": dict(channel="direct", launched=2026, avail={"US": "Gen 6 deliveries to the US were only starting in Nov 2026"},
    used="Gen 5 Speedmax CF (2017–2024): confirm the 2024–25 fork/stem stop-ride recall was done, and look for cracks in the H30 base bar."),
 "cervelo-p5": dict(channel="dealer", launched=2024, used="Rim-brake P5 (2012–2018) has Magura hydraulic rim brakes that owners find hard to service."),
 "cervelo-p-series": dict(channel="dealer", launched=2024, used="Gen 1 (2019–2023): alloy bars that rotate and a pad holder that breaks are the repeat complaints."),
 "trek-speed-concept": dict(channel="dealer", launched=2021, used="2022 bikes: confirm the base-bar recall was done; IsoSpeed can creak. Pre-2022 bikes are a different frame."),
 "specialized-shiv": dict(channel="dealer", launched=2018, avail={"US": _SHIV_AVAIL, "CA": _SHIV_AVAIL, "UK": _SHIV_AVAIL},
    successor="A new Shiv TT prototype was raced in July 2026",
    used="Rim Shiv (2012–2015): aerobar clamp bolts led to a 2015 stop-sale. Disc Shiv: 28 mm tyres can rub the reservoir."),
 "scott-plasma": dict(channel="dealer", launched=2020, used="Plasma 5: base bars crack or delaminate, and spare bars and bottles are no longer available."),
 "bmc-speedmachine": dict(channel="dealer", launched=2023, used="Its predecessor, the Timemachine, has a proprietary V-cockpit with hard-to-find spares."),
 "giant-trinity": dict(channel="dealer", launched=2025, avail={"US": "US stores were still selling MY25 stock; the SL 1 is not sold in the US"},
    used="Rim-brake Trinity Advanced Pro (2016–2024): the front bottle ejected before the 2018 fix, and the integrated rim brakes are fiddly."),
 "liv-avow": dict(channel="dealer", launched=2025, used="The older Avow XXS mixed a 650c front wheel with a 700c rear."),
 "felt-ia": dict(channel="both", launched=2022, used="Rim-brake IA: integrated brakes and tiny screws that strip. Spare parts have been short since the ownership changes."),
 "qr-vpri": dict(channel="direct", launched=2024, avail={"UK": _QR_AVAIL, "EU": _QR_AVAIL}, used=_QR_USED),
 "qr-xpr": dict(channel="direct", launched=2022, avail={"UK": _QR_AVAIL, "EU": _QR_AVAIL}, used=_QR_USED),
 "cube-aerium": dict(channel="dealer", launched=2023, avail={"US": "Hard to find in the US (owner reports)"},
    used="The pre-2024 Aerium C:68 is a different, rim-brake frame."),
 "orbea-ordu": dict(channel="dealer", launched=2020, used="Check the monoriser clamp: wedge seated, carbon paste, re-torqued. Slipping is the known fault."),
 "ventum-one": dict(channel="direct", launched=2025, avail={"UK": "Sold through a UK distributor", "EU": "Outside the US the stem ships uninstalled", "CA": "Outside the US the stem ships uninstalled"},
    used="Rim-brake Ventum One (2015–2021): two owners report chain-suck."),
 "argon18-e119": dict(channel="dealer", launched=2021, used="2016–2018 rim E-119: a fork replacement programme and a stop-ride notice. Rim brakes are weak."),
 "cadex-tri": dict(channel="dealer", launched=2022, used="Check the bladder, valves and hose: they are the common complaint."),
 "factor-hanzo": dict(channel="both", launched=2021, used="The riser is cut to the first owner's pad height. Measure it: you can go lower, not higher."),
 "pinarello-bolide": dict(channel="dealer", launched=2027, not_yet="On sale from January 2027",
    used="Older Bolide TT/TR: MOST extensions clamp at 19 mm, so few aftermarket options fit."),
}
TIERS = ("Red", "Force", "Rival", "Dura-Ace", "Ultegra", "105")


def build_rec(b):
    name = b.get("name", "")
    my = re.search(r"MY(?:20)?(\d\d)", name)
    short = re.split(r"\s*\(", name)[0].strip()
    if my:
        short += f" MY{my.group(1)}"
    # the bare name first, then the groupset text (never the colour in the brackets: "Neon Red")
    g = short.split(" MY")[0] + " " + (b.get("groupset") or "")
    hits = [(m.start(), t) for t in TIERS for m in [re.search(r"\b" + re.escape(t) + r"\b", g, re.I)] if m]
    tier = min(hits)[1] if hits else None
    fam = None if not tier else "sram" if tier in ("Red", "Force", "Rival") else "shimano"
    p = {}
    if isinstance(b.get("msrp_usd"), (int, float)) and b["msrp_usd"]:
        p["USD"] = round(b["msrp_usd"])
    for c in ("CAD", "EUR", "GBP"):
        v = (b.get("msrp_other") or {}).get(c)
        if isinstance(v, (int, float)) and v:
            p[c] = round(v)
    frameset = bool(re.search(r"frame(set|kit)|module|package", name, re.I))
    return dict(name=short, fam=None if frameset else fam, tier=None if frameset else tier,
                pm=bool(b.get("power_meter")) and not frameset, p=p, frameset=frameset)


def load(p):
    return json.load(open(p, encoding="utf-8"))


def usd(b):
    if b.get("msrp_usd"):
        return float(b["msrp_usd"]), False
    for cur, rate in FX.items():
        v = (b.get("msrp_other") or {}).get(cur)
        if isinstance(v, (int, float)) and v:
            return round(v * rate, -1), True
    return None, False


def review_scores(slug):
    src = REVIEW_SRC.get(slug, slug)
    p = os.path.join(ROOT, "reviews", src + ".json")
    if not os.path.exists(p):
        return {}, 0, 0
    j = load(p)
    cur_re = re.compile(CURRENT.get(slug, "."), re.I)
    agg = defaultdict(lambda: [0.0, 0.0])  # net, weight
    n_cur = n_all = 0
    for m in j.get("mentions", []):
        if m.get("conflict") or m.get("source_type") in ("brand_employee", "prospective_buyer"):
            continue
        prm = m.get("parameter")
        if prm not in PARAMS:
            continue
        gen = m.get("generation") or ""
        is_cur = bool(cur_re.search(gen))
        # brand support is about the company, so every generation counts fully
        w = 1.0 if (is_cur or prm == "brand_support") else OLD_W
        s = {"positive": 1, "negative": -1, "mixed": 0}.get(m.get("sentiment"))
        if s is None:
            continue
        agg[prm][0] += s * w
        agg[prm][1] += w
        n_all += 1
        n_cur += is_cur
    out = {p_: round(net / (wt + K), 3) for p_, (net, wt) in agg.items()}
    return out, n_all, n_cur


def fit_height_model(rows):
    # least squares: mid_height = a + b*stack + c*reach
    import numpy as np
    X = np.array([[1, s, r] for s, r, _ in rows], float)
    y = np.array([h for _, _, h in rows], float)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


models = {os.path.basename(f)[:-5]: load(os.path.join(ROOT, "models", f))
          for f in os.listdir(os.path.join(ROOT, "models")) if f.endswith(".json")}

train = []
for j in models.values():
    for s in j.get("sizes") or []:
        h = s.get("rider_height_range_cm") or [None, None]
        fr = s.get("frame") or {}
        if h[0] and h[1] and fr.get("stack") and fr.get("reach"):
            train.append((fr["stack"], fr["reach"], (h[0] + h[1]) / 2))
coef = fit_height_model(train)
print("height model on", len(train), "sizes:", [round(c, 3) for c in coef])

bikes = []
for slug, f in FLAGS.items():
    pk = PICK[slug]
    j = models[pk["src"]]
    if pk.get("liv"):
        blk = j["liv_equivalent"]
        sizes_raw, builds_raw = blk["sizes"], blk["builds"]
    else:
        sizes_raw = j.get("sizes") or []
        if pk.get("size_variant"):
            rx = re.compile(pk["size_variant"], re.I)
            sizes_raw = [s for s in sizes_raw if rx.search(s.get("variant", "") or "") or
                         (pk["size_variant"] != r"^$" and rx.search(s.get("size", "")))]
        if pk.get("sizes_first"):
            sizes_raw = sizes_raw[:pk["sizes_first"]]
        rxb = re.compile(pk.get("build", "."), re.I)
        builds_raw = [b for b in (j.get("builds") or []) if rxb.search(b.get("name", ""))]
    sizes = []
    for s in sizes_raw:
        fr = s.get("frame") or {}
        h = list(s.get("rider_height_range_cm") or [None, None])
        est = False
        if (h[0] is None and h[1] is None) and fr.get("stack") and fr.get("reach"):
            mid = coef[0] + coef[1] * fr["stack"] + coef[2] * fr["reach"]
            h, est = [round(mid - 5), round(mid + 5)], True
        ref = s.get("pad_reference") or "unspecified"
        px = s.get("pad_x_range")
        # one basis for cross-brand comparison: back of pad (centre sits ~45 mm further forward)
        pxn = [v + (-45 if ref == "pad_center" else 0) for v in px] if px else None
        sizes.append(dict(size=re.sub(r"\s*\(.*?\)", "", s.get("size", "")).strip(), h=h, est=est,
                          stack=fr.get("stack"), reach=fr.get("reach"),
                          padY=s.get("pad_y_range"), padX=px, padXn=pxn, ref=ref))
    prices = []
    for b in builds_raw:
        v, approx = usd(b)
        if v:
            prices.append(dict(name=b["name"], usd=v, approx=approx,
                               frameset=bool(re.search(r"frame(set|kit)|module|package", b["name"], re.I))))
    complete = [p for p in prices if not p["frameset"]]
    frames = [p for p in prices if p["frameset"]]
    rs, n_all, n_cur = review_scores(slug)
    recs, seen = [], set()
    for b in builds_raw:
        r = build_rec(b)
        if r["p"] and r["name"] not in seen:
            seen.add(r["name"])
            recs.append(r)
    mt = META[slug]
    bikes.append(dict(
        builds=recs, channel=mt["channel"], launched=mt["launched"], used=mt["used"], avail=mt.get("avail", {}),
        successor=mt.get("successor"), not_yet=mt.get("not_yet"),
        slug=slug, name=f["name"], gen=f["gen"], hyd=f["hyd"], travel=f["travel"], cockpit=f["cockpit"],
        maint=f["maint"], uci=f["uci"], uci_ok=not re.match(r"(No|Unknown)", f["uci"]),
        frameset_only=f.get("frameset_only", False), limited=f.get("limited", False), max_kg=f.get("max_kg"),
        price_from=min((p["usd"] for p in complete), default=None),
        price_approx=any(p["approx"] for p in complete if p["usd"] == min((q["usd"] for q in complete), default=-1)),
        frameset_from=min((p["usd"] for p in frames), default=None),
        price_note=f.get("price_note"), pros=f["pros"], cons=f["cons"], fact=f.get("fact"),
        sizes=sizes, reviews=rs, n_reviews=n_all, n_current=n_cur,
    ))

# What a bike "typically" offers a rider of a given height: linear trends over every size that
# publishes both a height band and the number. The page compares each size with the trend at the
# rider's own height (Giant's reach ends ~60 mm short of it, Factor's ~45 mm past it).
import numpy as np


def mid_h(h):
    lo = h[0] if h[0] is not None else h[1] - 10
    hi = h[1] if h[1] is not None else h[0] + 10
    return (lo + hi) / 2


def trend(pairs):
    hs = np.array([p[0] for p in pairs], float)
    c, *_ = np.linalg.lstsq(np.c_[np.ones(len(hs)), hs], np.array([p[1] for p in pairs], float), rcond=None)
    return [round(float(c[0]), 2), round(float(c[1]), 4)]


pad_rows = [(mid_h(s["h"]), s) for b in bikes for s in b["sizes"]
            if s["padY"] and s["padXn"] and not s["est"] and (s["h"][0] is not None or s["h"][1] is not None)]
frame_rows = [(mid_h(s["h"]), s) for b in bikes for s in b["sizes"]
              if s["stack"] and s["reach"] and not s["est"] and (s["h"][0] is not None or s["h"][1] is not None)]
T = dict(
    pad=dict(xmin=trend([(h, s["padXn"][0]) for h, s in pad_rows]), xmax=trend([(h, s["padXn"][1]) for h, s in pad_rows]),
             ymin=trend([(h, s["padY"][0]) for h, s in pad_rows]), ymax=trend([(h, s["padY"][1]) for h, s in pad_rows]), n=len(pad_rows)),
    frame=dict(stack=trend([(h, s["stack"]) for h, s in frame_rows]), reach=trend([(h, s["reach"]) for h, s in frame_rows]), n=len(frame_rows)),
)
print("trend:", T)

out = os.path.join(HERE, "bikes.json")
sys.path.insert(0, HERE)
from helmets import HELMETS  # noqa: E402
json.dump(dict(built="2026-11-23", trend=T, bikes=bikes, helmets=HELMETS), open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("helmets:", len(HELMETS))
for b in bikes:
    hs = [s["h"] for s in b["sizes"]]
    print(f"{b['slug']:20} sizes={len(b['sizes'])} est={any(s['est'] for s in b['sizes'])} "
          f"price={b['price_from']} frame={b['frameset_from']} rev={b['n_reviews']}/{b['n_current']} h={hs}")
