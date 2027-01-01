#!/usr/bin/env python3
"""Article figures straight from the hand points, for photos whose crop file
in ``upload/`` is gone but whose original is at hand.

``field.py rebuild`` detects the pose again and adds the editor's offsets to
it. This draws the editor's own points (``points_photo_px``, in the crop's
pixels) on the original, so nothing is detected and the picture shows exactly
the numbers ``riders.py`` counts.

    python scripts/field_study/figures.py --corrections c.jsonl --photos DIR
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import field  # noqa: E402
import riders  # noqa: E402

# Editor number -> (original, served name). All Scott Flathouse's.
NEW = {
    42: ("extra_M06_Patrick_Lange.jpg", "pro-patrick-lange"),
    68: ("new_M52_Florian_Angert.jpg", "pro-florian-angert"),
    70: ("new_F09_Sara_Svensk.jpg", "pro-sara-svensk"),
    82: ("new_F29_Rachel_Zilinskas.jpg", "pro-rachel-zilinskas"),
}


def draw(entry: dict, doc: dict, photo: Path) -> tuple[bytes, dict]:
    import cv2
    import numpy as np

    from app.services.video_analysis import photo_analyzer as PA

    img = cv2.imdecode(np.fromfile(str(photo), np.uint8), cv2.IMREAD_COLOR)
    if img.shape[1] > 1600:
        img = cv2.resize(img, (1600, round(1600 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
    w, h = entry["w"], entry["h"]
    p = riders.points(doc)
    side = entry["side"]
    nl = [SimpleNamespace(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(33)]
    for key, i in {**field.NEAR[side], **field.LEGS[side]}.items():
        nl[i] = SimpleNamespace(x=p[key][0] / w, y=p[key][1] / h, z=0.0, visibility=1.0)
    got = riders.measure(p, True)
    angles = {k: got[k] for k in ("trunk", "shoulder", "elbow", "forearm_tilt")}
    helmet = None
    fwd, _ = riders.axes(p, True)
    if "helmet_above_back" not in entry.get("skip", ()):
        end = p["B"] + fwd * ((p["T"] - p["B"]) @ fwd)
        helmet = {"line": ((p["B"][0] / w, p["B"][1] / h), (end[0] / w, end[1] / h)),
                  "back_point": (p["B"][0] / w, p["B"][1] / h), "head_point": (p["T"][0] / w, p["T"][1] / h),
                  "value": round(got["helmet"], 1), "moved": []}
    # A torso flatter than the range and a closed shoulder are amber, never red.
    rows = {k: "acceptable" for k, lo in (("trunk", 20), ("shoulder", 80)) if angles[k] < lo}
    if helmet:
        rows["helmet_above_back"] = "optimal" if got["helmet"] <= 23 else "acceptable"
    ranges = {"trunk": (20, 30), "shoulder": (80, 105), "elbow": (70, 110), "forearm_tilt": (15, 35)}
    jpg = PA._generate_photo_thumbnail(
        cv2, img, nl, angles, {}, side, "bike", PA._build_arc_triplets("bike", side),
        cycling_position="triathlon", optimal_ranges=ranges, row_status=rows, show_header=False, helmet=helmet)
    return jpg, got


def main() -> int:
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--corrections", required=True)
    ap.add_argument("--photos", required=True)
    args = ap.parse_args()
    study = field.load("kona2026")
    docs = riders.read_corrections(args.corrections)
    entries = {e["n"]: e for e in study["entries"]}
    for n, (src, name) in NEW.items():
        jpg, got = draw(entries[n], docs[n], Path(args.photos) / src)
        im = Image.open(io.BytesIO(jpg)).convert("RGB")
        im = im.resize((1200, round(1200 * im.height / im.width)), Image.LANCZOS)
        im = field._credit_band(im, f"Photo: {study['credit']} · {study['credit_link']}")
        im.save(field.ROOT / study["media"] / f"{name}.webp", "WEBP", quality=82, method=6)
        print(name, {k: round(got[k], 1) for k in riders.METRICS})
    rows = riders.study_riders(study, docs).values()
    items = [{"angles": {**r, "helmet_above_back": r["helmet"]}} for r in rows]
    (field.ROOT / study["social"]).mkdir(parents=True, exist_ok=True)
    field._field_chart(study, items, field.ROOT / study["media"], field.ROOT / study["social"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
