"""Bike and run splits for the Kona article's appendix, shaded fast to slow.

Each field is ranked on its own and cut into fifths; ``{t1}`` (fastest) to
``{t5}`` (slowest) is the cell shade the Academy converter knows. Writes the
tables into the article (men, then women, by race number) and the CSV it
offers; the angles are read back from that CSV.

    python scripts/field_study/splits.py --results <ironman_kona_2026_pro_results.csv>
"""
from __future__ import annotations

import argparse
import csv
import unicodedata
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
ARTICLE = BACKEND / "content/academy/kona-2026-pro-bike-positions.md"
CSV_OUT = BACKEND / "app/static/media/academy/kona-2026/flapp-kona-2026-pro-bike-positions.csv"
# Who finished the bike and stopped on the run: the results file has no splits for
# a DNF. From https://www.trirating.com/ironman-hawaii-2026-analyzing-results/
# (read 2026-12-31; its bike ranks agree with the file's finishers).
DNF_ON_THE_RUN = {
    "Magnus Ditlev": "4:06:47", "Nathan Guerbeur": "4:21:29", "Rudy Von Berg": "4:28:05",
    "Lucy Charles-Barclay": "4:45:12", "Marjolaine Pierré": "4:58:54", "Danielle Fauteux": "5:05:09",
}
# Missing from the results file; the same page has the swim split and a DNF.
DNF_NOT_LISTED = {"Kristian Høgenhaug": "M30"}
ANGLES = ["forearm_tilt_deg", "torso_deg", "shoulder_deg", "elbow_deg", "helmet_above_back_pct_of_torso"]
HEAD = "| Bib | Athlete | Forearm tilt | Torso | Shoulder | Elbow | Helmet above the back | Bike 180 km | Run 42 km |"


def key(name: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", name.lower()) if c.isalpha())


def fifths(times: list[str]) -> dict[str, int]:
    """Split -> 1 (fastest fifth) .. 5 (slowest). Equal times share a shade."""
    s = sorted(times)
    return {t: s.index(t) * 5 // len(s) + 1 for t in s}


def splits(name: str, res: dict[str, dict[str, str]]) -> tuple[str, str]:
    """(bike, run) as the table shows them: a time, DNF where the race ended, or a dash."""
    if name in DNF_ON_THE_RUN:
        return DNF_ON_THE_RUN[name], "DNF"
    r = res.get(key(name)) if name else None
    if name in DNF_NOT_LISTED or (r and r["Rank"] == "DNF"):
        return "DNF", "–"
    return (r["Bike"].lstrip("0"), r["Run"].lstrip("0")) if r else ("–", "–")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    with open(ap.parse_args().results, encoding="utf-8-sig", newline="") as f:
        res = {key(r["Athlete_EN"]): r for r in csv.DictReader(f)}
    with open(CSV_OUT, encoding="utf-8-sig", newline="") as f:
        riders = list(csv.DictReader(f))
    for r in riders:
        name = r["athlete"]
        r["bib"] = DNF_NOT_LISTED.get(name) or (res[key(name)]["Bib"] if name else "")
        r["bike_split"], r["run_split"] = splits(name, res)
    # Men, then women, by race number; the riders we could not name close each table.
    riders.sort(key=lambda r: (r["field"], not r["bib"], int(r["bib"][1:] or 0), int(r["forearm_tilt_deg"] or 99)))
    out = []
    for field in ("Men", "Women"):
        rows = [r for r in riders if r["field"] == field]
        shade = {c: fifths([r[c] for r in rows if ":" in r[c]]) for c in ("bike_split", "run_split")}
        out += [f"### {field}, {len(rows)} riders", "", HEAD, "|" + "---|" * 9]
        for r in rows:
            cells = [r["bib"] or "–", r["athlete"]]
            cells += [r[a] + ("%" if a.startswith("helmet") else "°") if r[a] else "–" for a in ANGLES]
            cells += [f"{{t{s[r[c]]}}}{r[c]}" if r[c] in s else r[c] for c, s in shade.items()]
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    raw = ARTICLE.read_bytes().decode("utf-8")
    eol = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    start = next(text.index(m) for m in ("### Men, ", "| # | Athlete |") if m in text)
    end = text.index("Values in the table are rounded")
    ARTICLE.write_bytes((text[:start] + "\n".join(out) + "\n" + text[end:]).replace("\n", eol).encode("utf-8"))
    with open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, ["bib", "athlete", "field", *ANGLES, "bike_split", "run_split"],
                           extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows({k: v.replace("–", "") for k, v in r.items()} for r in riders)


if __name__ == "__main__":
    main()
