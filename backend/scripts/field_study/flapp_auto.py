#!/usr/bin/env python3
"""Run a study's photos through Flapp's own photo analysis, untouched by hand.

The study's numbers come from points a person checked. This keeps, beside them,
what the app reads on the same frames from the same files: the path a user's
upload takes (``analyze_photo`` with RTMPose on, plus the crank and wheel
finder), no correction, no LLM, nothing sent anywhere. ``flapp_vs_hand.py``
compares the two.

    python scripts/field_study/flapp_auto.py --corrections c.jsonl --out DIR \
        [--files map.json] [--shard 0 --of 6]

``--corrections``: the point editor's ``corrections`` collection, one document
per line. Only pro frames are run. ``--files``: {editor number: {"file": path,
"orig_to_file": [k, tx, ty]}} for photos that are no longer where the study
says they were, or that survive only as a resized copy (file = k * original +
t); everything else is read from the study's own path under ``--root``.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]
NEAR = {"right": {"S": 12, "E": 14, "W": 16, "H": 24, "K": 26, "A": 28, "L": 30, "F": 32},
        "left": {"S": 11, "E": 13, "W": 15, "H": 23, "K": 25, "A": 27, "L": 29, "F": 31}}


def read_corrections(path: str) -> dict[int, dict]:
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "{" in line:
            doc = json.loads(line[line.find("{"):])
            out[int(doc["id"][1:])] = doc["data"]
    return out


def original_bytes(path: Path, orig_to_file: list[float] | None) -> bytes:
    """The photo's bytes; a resized copy is brought back to the frame the hand
    points were placed on."""
    if not orig_to_file or (abs(orig_to_file[0] - 1) < 1e-3
                            and abs(orig_to_file[1]) < 1 and abs(orig_to_file[2]) < 1):
        return path.read_bytes()
    from PIL import Image, ImageOps

    k, tx, ty = orig_to_file
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    small = im.resize((round(im.width / k), round(im.height / k)), Image.LANCZOS)
    frame = small.transform((round((im.width - tx) / k), round((im.height - ty) / k)),
                            Image.AFFINE, (1, 0, tx / k, 0, 1, ty / k), Image.BICUBIC)
    buf = io.BytesIO()
    frame.save(buf, "JPEG", quality=95)
    return buf.getvalue()


def run_one(data: bytes) -> tuple[dict, str | None]:
    """(record, thumbnail base64): what the app returns for this upload."""
    from types import SimpleNamespace

    from app.services.video_analysis import photo_analyzer as PA
    from app.services.video_analysis.biomechanics.bb_detect import detect_crank, leg_and_hip

    res = PA.analyze_photo(data, "bike", "triathlon")
    image = PA.decode_photo(data)
    h, w = image.shape[:2]
    pose = res.get("pose") or {}
    side = pose.get("camera_side") or res.get("camera_side") or "right"
    lms = pose.get("landmarks") or []
    points = {}
    if len(lms) >= 33:
        for key, i in NEAR[side].items():
            if lms[i][0] is not None and lms[i][1] is not None:
                points[key] = [round(lms[i][0] * w, 1), round(lms[i][1] * h, 1)]
    helmet = res.get("helmet_points")
    if helmet:
        points["B"] = [round(helmet["back"][0] * w, 1), round(helmet["back"][1] * h, 1)]
        points["T"] = [round(helmet["helmet"][0] * w, 1), round(helmet["helmet"][1] * h, 1)]
    bike = None
    nan = float("nan")
    found = leg_and_hip([SimpleNamespace(x=r[0] if r[0] is not None else nan,
                                         y=r[1] if r[1] is not None else nan) for r in lms],
                        w, h, side) if len(lms) >= 33 else None
    if found:
        hip, leg, facing = found
        bike = detect_crank(image, hip, leg, facing)
    if bike:
        for key in ("RA", "FA"):
            if key in bike:
                points[key] = [round(bike[key][0] * w, 1), round(bike[key][1] * h, 1)]
    score = res.get("score") or {}
    return ({"side": side, "size": [w, h], "points": points, "angles": res.get("angles"),
             "score": score.get("overall_score"), "grade": score.get("letter_grade") or score.get("grade"),
             "withheld": score.get("withheld"), "golden": score.get("golden"),
             "helmet_check": bool(helmet and helmet.get("check")),
             "bike_auto": bike, "warnings": res.get("warnings")},
            res.get("thumbnail_base64"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", default="kona2026")
    ap.add_argument("--root", default=str(BACKEND.parent))
    ap.add_argument("--corrections", required=True)
    ap.add_argument("--files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models")
    ap.add_argument("--drop", default="", help="editor numbers left out, comma separated")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    args = ap.parse_args()
    # Read by app settings at import: the photo path as production runs it.
    os.environ["VA_RTMPOSE_SPORTS"] = "bike,run"
    if args.models:
        os.environ["VA_MODELS_DIR"] = args.models
    sys.path.insert(0, str(BACKEND))

    study = json.loads((HERE / f"{args.study}.json").read_text(encoding="utf-8"))
    entries = {e["n"]: e for e in study["entries"]}
    corr = read_corrections(args.corrections)
    files = {int(k): v for k, v in json.loads(Path(args.files).read_text(encoding="utf-8")).items()} if args.files else {}
    drop = {int(x) for x in args.drop.split(",") if x}
    todo = sorted(n for n, d in corr.items() if d.get("group") == "pro" and n in entries and n not in drop)
    out = Path(args.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    with (out / f"auto_{args.shard}.jsonl").open("w", encoding="utf-8") as fh:
        for n in todo[args.shard::args.of]:
            e, spec = entries[n], files.get(n) or {}
            path = Path(spec.get("file") or Path(args.root) / e["photo"])
            rec = {"n": n, "file": path.as_posix(), "hand_side": e.get("side")}
            try:
                got, thumb = run_one(original_bytes(path, spec.get("orig_to_file")))
                rec.update(got)
                if thumb:
                    (out / "overlays" / f"p{n:03d}.jpg").write_bytes(base64.b64decode(thumb.split(",")[-1]))
            except Exception as ex:  # noqa: BLE001 -- a frame the app cannot read is a result too
                rec["error"] = f"{type(ex).__name__}: {ex}"[:300]
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
