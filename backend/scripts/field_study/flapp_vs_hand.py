#!/usr/bin/env python3
"""How far Flapp's own reading is from the hand-checked points.

Takes what ``flapp_auto.py`` saved and the point editor's ``corrections``, and
reads the difference three ways:

* ``app``    -- the angles a user would be shown, against the study's final ones;
* ``points`` -- both sets of points through one formula on the picture's own
  horizontal, so only point placement differs;
* ``level``  -- Flapp's points levelled by the axles Flapp found, against the
  study's final ones.

Point distances are in centimetres with the torso (hip to shoulder) taken as
``--torso-cm``. The hand points started from a model's guess, so a point nobody
moved agrees partly by construction: moved and unmoved are reported apart.

    python scripts/field_study/flapp_vs_hand.py --corrections c.jsonl --auto DIR

Writes ``compare_frames.csv`` and ``compare.json`` into DIR (or ``--out``).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
from pathlib import Path

import numpy as np
from riders import METRICS, axes, measure, points, read_corrections, spread, study_riders

HERE = Path(__file__).resolve().parent
ANGLES = (*METRICS, "knee", "ankle")
POINTS = ("S", "E", "W", "H", "K", "A", "L", "F", "B", "T", "RA", "FA")


def in_hand_frame(rec: dict, entry: dict) -> dict:
    """The saved record with its points in the frame the hand points live in --
    the editor's canvas, which is the file shrunk by the entry's ``scale`` --
    and without the values the app could not read (NaN)."""
    if rec.get("error"):
        return rec
    origin = np.array(entry.get("origin") or (0, 0), float)
    scale = entry.get("scale") or 1.0
    pts = {k: ((np.array(v, float) - origin) * scale).tolist()
           for k, v in rec["points"].items() if np.isfinite(np.array(v, float)).all()}
    angles = {k: v for k, v in (rec.get("angles") or {}).items() if v is not None and math.isfinite(v)}
    return {**rec, "points": pts, "angles": angles}


def app_angles(rec: dict) -> dict:
    a = dict(rec.get("angles") or {})
    if "helmet_above_back" in a:
        a["helmet"] = a.pop("helmet_above_back")
    return a


def hand_final(doc: dict) -> dict:
    """The study's value for one frame: levelled where axles were marked."""
    p = points(doc)
    out = measure(p, bool(doc.get("axles_set")) and {"RA", "FA"} <= set(p))
    out.update({k: v for k, v in doc["angles"].items() if k in METRICS})
    out.update({k: v for k, v in (doc.get("levelled") or {}).items() if k in METRICS})
    return out


def diff_stats(values: list[float]) -> dict | None:
    if not values:
        return None
    v = np.array(values)
    return {"n": int(v.size), "bias": float(np.median(v)), "abs_median": float(np.median(np.abs(v))),
            "abs_p90": float(np.percentile(np.abs(v), 90)),
            "within_3": float(np.mean(np.abs(v) <= 3)), "within_5": float(np.mean(np.abs(v) <= 5))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", default="kona2026")
    ap.add_argument("--corrections", required=True)
    ap.add_argument("--auto", required=True)
    ap.add_argument("--out")
    ap.add_argument("--torso-cm", type=float, default=50.0)
    args = ap.parse_args()
    out = Path(args.out or args.auto)
    out.mkdir(parents=True, exist_ok=True)

    study = json.loads((HERE / f"{args.study}.json").read_text(encoding="utf-8"))
    entries = {e["n"]: e for e in study["entries"]}
    docs = read_corrections(args.corrections)
    auto = {}
    for path in sorted(Path(args.auto).glob("auto_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            auto[rec["n"]] = in_hand_frame(rec, entries.get(rec["n"], {}))
    used = {n: a for n, a in auto.items()
            if "rider" in entries.get(n, {}) and not entries[n].get("drop")}
    read = {n: a for n, a in used.items() if not a.get("error")}

    diffs = {kind: collections.defaultdict(list) for kind in ("app", "points", "level", "clean")}
    dist: dict[tuple[str, str], list] = collections.defaultdict(list)
    rows, gross, lost = [], [], []
    for n, rec in sorted(read.items()):
        doc, skip = docs[n], set(entries[n].get("skip", ()))
        if "helmet_above_back" in skip:
            skip.add("helmet")
        hand, mine = points(doc), {k: np.array(v, float) for k, v in rec["points"].items()}
        final, shown = hand_final(doc), app_angles(rec)
        flat_hand = measure(hand, False)
        flat_auto = measure(mine, False)
        can_level = doc.get("axles_set") and {"RA", "FA", *"SHEW"} <= set(mine)
        levelled = measure(mine, True) if can_level else {}
        row = {"n": n, "rider": entries[n]["rider"]}
        torso = np.linalg.norm(hand["S"] - hand["H"])
        # A frame where a body joint (not a foot or helmet point) is far off.
        astray = any(np.linalg.norm(mine[k] - hand[k]) / torso * args.torso_cm > 12
                     for k in "SEWHKA" if k in mine and k in hand)
        if astray:
            lost.append((n, rec.get("grade"), bool(rec.get("withheld"))))
        for m in ANGLES:
            if m in skip:
                continue
            row[f"{m}_hand"] = round(final[m], 1) if final.get(m) is not None else None
            row[f"{m}_flapp"] = shown.get(m)
            for kind, got, ref in (("app", shown, final), ("points", flat_auto, flat_hand),
                                   ("level", levelled, final)):
                if got.get(m) is not None and ref.get(m) is not None and math.isfinite(got[m] - ref[m]):
                    diffs[kind][m].append(got[m] - ref[m])
        if not astray:
            for m in ANGLES:
                if m not in skip and shown.get(m) is not None and final.get(m) is not None:
                    diffs["clean"][m].append(shown[m] - final[m])
        fwd, up = axes(hand, False)
        worst = 0.0
        for k in POINTS:
            if k not in hand or k not in mine:
                continue
            d = (mine[k] - hand[k]) / torso * args.torso_cm
            moved = math.hypot(*(doc.get("moved") or {}).get(k, (0, 0))) > 0.5
            dist[k, "moved" if moved else "kept"].append((float(np.linalg.norm(d)), float(d @ fwd), float(d @ up)))
            row[f"{k}_cm"] = round(float(np.linalg.norm(d)), 1)
            row[f"{k}_moved"] = int(moved)
            if k not in ("RA", "FA"):
                worst = max(worst, float(np.linalg.norm(d)))
        if worst > 12:
            gross.append((n, entries[n]["rider"], round(worst, 1)))
        rows.append(row)

    def point_stats(key):
        both = dist.get((key, "moved"), []) + dist.get((key, "kept"), [])
        if not both:
            return None
        a = np.array(both)
        moved = [d for d, _, _ in dist.get((key, "moved"), [])]
        kept = [d for d, _, _ in dist.get((key, "kept"), [])]
        return {"n": len(a), "cm_median": float(np.median(a[:, 0])), "cm_p90": float(np.percentile(a[:, 0], 90)),
                "forward_cm": float(np.median(a[:, 1])), "up_cm": float(np.median(a[:, 2])),
                "moved_share": len(moved) / len(a),
                "cm_median_moved": float(np.median(moved)) if moved else None,
                "cm_median_kept": float(np.median(kept)) if kept else None}

    # The study's ranges as they would have come out of Flapp alone.
    def ranges(value_of):
        fake = {n: ({**d, "angles": value_of(n), "levelled": None} if n in read else {**d, "group": "unread"})
                for n, d in docs.items()}
        rows_ = study_riders(study, fake)
        return {m: spread(r[m] for r in rows_.values()) for m in METRICS}

    def auto_levelled(n):
        mine = {k: np.array(v, float) for k, v in read[n]["points"].items()}
        value = app_angles(read[n])
        if docs[n].get("axles_set") and {"RA", "FA", *"SHEW"} <= set(mine):
            value.update({k: v for k, v in measure(mine, True).items() if k in value})
        return value

    by_rider = collections.defaultdict(list)
    for n in used:
        by_rider[entries[n]["rider"]].append(n)
    summary = {
        "frames": len(used), "read": len(read),
        "unread": sorted(n for n in used if n not in read),
        "riders": len(by_rider),
        "riders_unread": sorted(r for r, ns in by_rider.items() if not any(n in read for n in ns)),
        "grades": dict(collections.Counter(str(a.get("grade")) for a in read.values())),
        "withheld": sum(bool(a.get("withheld")) for a in read.values()),
        "helmet_check": sum(bool(a.get("helmet_check")) for a in read.values()),
        "axles_found": sum({"RA", "FA"} <= set(a["points"]) for a in read.values()),
        "angles": {kind: {m: diff_stats(v[m]) for m in ANGLES} for kind, v in diffs.items()},
        "points": {k: point_stats(k) for k in POINTS},
        "gross_misses": sorted(gross, key=lambda g: -g[2]),
        "body_astray": {"frames": [n for n, _, _ in lost],
                        "withheld": sum(w for _, _, w in lost),
                        "graded_anyway": [(n, g) for n, g, w in lost if not w]},
        "ranges": {
            "hand_all": ranges_all(study, docs),
            "hand_same_frames": ranges(lambda n: {k: v for k, v in hand_final(docs[n]).items() if k in METRICS}),
            "flapp": ranges(lambda n: app_angles(read[n])),
            "flapp_levelled": ranges(auto_levelled),
        },
    }
    (out / "compare.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    fields = ["n", "rider", *(f"{m}_{w}" for m in ANGLES for w in ("hand", "flapp")),
              *(f"{k}_{w}" for k in POINTS for w in ("cm", "moved"))]
    with (out / "compare_frames.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"frames {summary['frames']} read {summary['read']}; riders {summary['riders']}, "
          f"none read for {len(summary['riders_unread'])}")
    print("grades", summary["grades"], "withheld", summary["withheld"], "axles found", summary["axles_found"])
    for kind, metrics in summary["angles"].items():
        print(f"-- {kind}: Flapp minus hand, degrees")
        for m, s in metrics.items():
            if s:
                print(f"  {m:13s} n={s['n']:3d} bias {s['bias']:+5.1f}  typical {s['abs_median']:4.1f}  "
                      f"p90 {s['abs_p90']:5.1f}  within 3: {s['within_3']:.0%}  within 5: {s['within_5']:.0%}")
    print("-- points, cm (median, p90, forward, up, share moved by hand, median if moved / kept)")
    for k, s in summary["points"].items():
        if s:
            kept, moved = s["cm_median_kept"], s["cm_median_moved"]
            print(f"  {k:3s} {s['cm_median']:4.1f} {s['cm_p90']:5.1f} {s['forward_cm']:+5.1f} {s['up_cm']:+5.1f} "
                  f"{s['moved_share']:4.0%}  {'-' if moved is None else round(moved, 1)} / "
                  f"{'-' if kept is None else round(kept, 1)}")
    print("-- ranges: median (Q1-Q3), n")
    for name, table in summary["ranges"].items():
        print(f"  {name:17s} " + "  ".join(
            f"{m} {s['median']:.1f} ({s['q1']:.1f}-{s['q3']:.1f}) n={s['n']}" for m, s in table.items()))
    astray = summary["body_astray"]
    print(f"body joints astray on {len(astray['frames'])} frames: {astray['withheld']} withheld, "
          f"graded anyway {astray['graded_anyway']}")
    return 0


def ranges_all(study: dict, docs: dict) -> dict:
    rows = study_riders(study, docs)
    return {m: spread(r[m] for r in rows.values()) for m in METRICS}


if __name__ == "__main__":
    raise SystemExit(main())
