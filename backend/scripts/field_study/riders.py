#!/usr/bin/env python3
"""The study's numbers, one rider at a time, from the hand-checked points.

``field.py rebuild`` measures a photo at a time and needs the photo. This needs
only the point editor's ``corrections`` (one document per line) and the study
file, and counts each rider once:

* one frame per rider and per metric: the frame nearest a dead centre of the
  crank, where the position was checked with the pedal (Artur, 2026-12-29);
* never an average across different frames; the same photograph annotated
  twice (``same_as``) is one instant and is averaged;
* ``drop`` removes an annotation, ``skip`` removes metrics from a frame.

    python scripts/field_study/riders.py --corrections c.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ("trunk", "shoulder", "elbow", "forearm_tilt", "helmet")
SKIP_NAME = {"helmet": "helmet_above_back"}


def read_corrections(path: str) -> dict[int, dict]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "{" in line:
            doc = json.loads(line[line.find("{"):])
            out[int(doc["id"][1:])] = doc["data"]
    return out


def points(doc: dict) -> dict[str, np.ndarray]:
    return {k: np.array(v, float) for k, v in doc["points_photo_px"].items() if v is not None}


def included(a, b, c) -> float:
    x, y = a - b, c - b
    return math.degrees(math.acos(np.clip(x @ y / np.linalg.norm(x) / np.linalg.norm(y), -1, 1)))


def axes(p: dict, level: bool) -> tuple[np.ndarray, np.ndarray]:
    """(forward, up) unit vectors: the bike's axle line, or the picture's."""
    if level:
        u = p["FA"] - p["RA"]
        u = u / np.linalg.norm(u)
    else:
        u = np.array([1.0 if p["S"][0] > p["H"][0] else -1.0, 0.0])
    up = np.array([u[1], -u[0]])
    return u, (-up if up[1] > 0 else up)


def measure(p: dict, level: bool) -> dict[str, float]:
    """The editor's (and the app's) angle definitions, from points."""
    fwd, up = axes(p, level)

    def elevation(v):
        return math.degrees(math.atan2(v @ up, abs(v @ fwd)))

    out = {}
    if all(k in p for k in "SHEW"):
        out.update(trunk=elevation(p["S"] - p["H"]), shoulder=included(p["H"], p["S"], p["E"]),
                   elbow=included(p["S"], p["E"], p["W"]), forearm_tilt=elevation(p["W"] - p["E"]))
    if all(k in p for k in "SHBT"):
        out["helmet"] = float((p["T"] - p["B"]) @ up / np.linalg.norm(p["S"] - p["H"]) * 100)
    if all(k in p for k in "HKALF"):
        out["knee"] = included(p["H"], p["K"], p["A"])
        if "S" in p:
            out["hip"] = included(p["S"], p["H"], p["K"])
        out["ankle"] = included(p["K"], p["A"], p["F"])
        foot = p["F"] - p["L"]
        out["foot_pitch"] = math.degrees(math.atan2(-(foot @ up), abs(foot @ fwd)))
    return out


def crank_angles(docs: dict[int, dict]) -> dict[int, float]:
    """Crank angle per frame (0 = top, 90 = three o'clock), where the axles are
    marked: the pedal (65% along heel to toe) about a circle fitted over all
    frames in wheelbase units."""
    where = {}
    for n, d in docs.items():
        p = points(d)
        if d.get("group") != "excluded" and d.get("axles_set") and all(k in p for k in ("L", "F", "RA", "FA")):
            fwd, up = axes(p, True)
            base = np.linalg.norm(p["FA"] - p["RA"])
            pedal = p["L"] + 0.65 * (p["F"] - p["L"]) - p["RA"]
            where[n] = np.array([pedal @ fwd / base, pedal @ up / base])
    xy = np.array(list(where.values()))
    weight = np.ones(len(xy))
    for _ in range(8):
        a, b = np.c_[2 * xy, np.ones(len(xy))], (xy ** 2).sum(1)
        sol = np.linalg.lstsq(a * weight[:, None], b * weight, rcond=None)[0]
        centre = sol[:2]
        radius = math.sqrt(sol[2] + centre @ centre)
        weight = 1 / np.maximum(np.abs(np.linalg.norm(xy - centre, axis=1) - radius) / 0.012, 1)
    return {n: math.degrees(math.atan2(*(v - centre))) % 360 for n, v in where.items()}


def study_riders(study: dict, docs: dict[int, dict]) -> dict:
    entries = {e["n"]: e for e in study["entries"] if "rider" in e and not e.get("drop")
               and docs.get(e["n"], {}).get("group") == "pro"}
    crank = crank_angles(docs)
    riders: dict[str, list[int]] = {}
    for n in sorted(entries):
        riders.setdefault(entries[n]["rider"], []).append(n)
    twin: dict[int, set[int]] = {}
    for n, e in entries.items():
        other = e.get("same_as")
        if (other in entries and entries[other]["rider"] == e["rider"]
                and docs[n].get("axles_set") == docs[other].get("axles_set")):
            twin.setdefault(n, set()).add(other)
            twin.setdefault(other, set()).add(n)

    def frame(n):
        d = docs[n]
        v = dict(d["angles"])
        v.update({k: x for k, x in (d.get("levelled") or {}).items() if k in METRICS})
        return v

    def value(n, metric):
        got = (frame(m).get(metric) for m in (n, *twin.get(n, ())))
        return float(np.mean([v for v in got if v is not None]))

    def from_dead_centre(n):
        c = crank.get(n)
        return 999.0 if c is None else min(c % 180, 180 - c % 180)

    rows = {}
    for rider, frames in riders.items():
        first = min(frames)
        row = {"category": entries[first].get("category_fix") or docs[first].get("category"), "frames": frames}
        levelled = any(docs[m].get("axles_set") for m in frames)
        for metric in METRICS:
            usable = [n for n in frames
                      if not {metric, SKIP_NAME.get(metric, metric)} & set(entries[n].get("skip", ()))
                      and not (levelled and not docs[n].get("axles_set")
                               and metric in ("trunk", "forearm_tilt", "helmet"))
                      and frame(n).get(metric) is not None]
            best = min(usable, key=from_dead_centre) if usable else None
            row[metric] = value(best, metric) if best is not None else None
            row[f"{metric}_frame"] = best
        rows[rider] = row
    return rows


def spread(values) -> dict:
    v = np.array([x for x in values if x is not None])
    q1, median, q3 = np.percentile(v, [25, 50, 75])
    return {"n": int(v.size), "median": float(median), "q1": float(q1), "q3": float(q3),
            "lo": float(v.min()), "hi": float(v.max())}


def summary(rows: dict) -> dict:
    groups = {g: [r for r in rows.values() if g == "all" or r["category"] == g] for g in ("all", "men", "women")}
    stats = {g: {m: spread(r[m] for r in rs) for m in METRICS} for g, rs in groups.items()}
    have = {m: [r[m] for r in rows.values() if r[m] is not None] for m in METRICS}
    pairs = [(r["forearm_tilt"], r["elbow"]) for r in rows.values() if r["forearm_tilt"] is not None]
    return {
        "riders": len(rows), "men": len(groups["men"]), "women": len(groups["women"]), "stats": stats,
        "counts": {
            "forearm_under_19": sum(x < 19 for x in have["forearm_tilt"]),
            "forearm_under_15": sum(x < 15 for x in have["forearm_tilt"]),
            "forearm_over_25": sum(x > 25 for x in have["forearm_tilt"]),
            "forearm_over_30": sum(x > 30 for x in have["forearm_tilt"]),
            "trunk_under_20": sum(x < 20 for x in have["trunk"]),
            "trunk_under_15": sum(x < 15 for x in have["trunk"]),
            "shoulder_under_80": sum(x < 80 for x in have["shoulder"]),
            "elbow_under_75": sum(x < 75 for x in have["elbow"]),
            "helmet_up_to_23": sum(x <= 23 for x in have["helmet"]),
        },
        "r_elbow_forearm": float(np.corrcoef(np.array(pairs).T)[0, 1]),
    }


def feet(study: dict, docs: dict[int, dict], within: float = 25, keys=("foot_pitch", "knee", "ankle")) -> dict:
    """Foot and leg through the stroke: one frame per rider in each quarter.
    ``within=15, keys=("knee", "hip")`` is the app's KONA_PHASE_FIELD."""
    entries = {e["n"]: e for e in study["entries"] if "rider" in e and not e.get("drop")
               and docs.get(e["n"], {}).get("group") == "pro"}
    crank = crank_angles(docs)
    out = {}
    for name, centre in (("top", 0), ("three", 90), ("bottom", 180), ("nine", 270)):
        best: dict[str, tuple[float, int]] = {}
        for n, e in entries.items():
            if n not in crank:
                continue
            off = abs((crank[n] - centre + 180) % 360 - 180)
            if off <= within and (e["rider"] not in best or off < best[e["rider"]][0]):
                best[e["rider"]] = (off, n)
        got = [measure(points(docs[n]), True) for _, n in best.values()]
        out[name] = {k: spread(g.get(k) for g in got) for k in keys}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", default="kona2026")
    ap.add_argument("--corrections", required=True)
    ap.add_argument("--json")
    args = ap.parse_args()
    study = json.loads((HERE / f"{args.study}.json").read_text(encoding="utf-8"))
    docs = read_corrections(args.corrections)
    rows = study_riders(study, docs)
    out = {**summary(rows), "feet": feet(study, docs),
           "phase": feet(study, docs, 15, ("knee", "hip")), "rows": rows}
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"riders {out['riders']} (men {out['men']}, women {out['women']})")
    for group, metrics in out["stats"].items():
        for m, s in metrics.items():
            print(f"{group:5s} {m:13s} n={s['n']:3d} median {s['median']:.1f}  middle {s['q1']:.1f}-{s['q3']:.1f}"
                  f"  range {s['lo']:.1f}-{s['hi']:.1f}")
    print(out["counts"], "r(elbow, forearm)", round(out["r_elbow_forearm"], 2))
    for sector, m in out["feet"].items():
        print(sector, {k: (v["n"], round(v["median"], 1), round(v["q1"], 1), round(v["q3"], 1), round(v["hi"]))
                       for k, v in m.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
