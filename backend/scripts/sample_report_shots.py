#!/usr/bin/env python
"""The landing's sample window: the app's own result screen, dark, per sample.

    python scripts/sample_report_shots.py --base http://127.0.0.1:8771 --db <scratch.db>
    python scripts/sample_report_shots.py ... --only run-treadmill
    python scripts/sample_report_shots.py ... --results <dir>   # full fresh results

With --results, <dir>/<slug>.json is a full run_analysis() result of the sample's
clip (what the server stores, never committed: keyframe and kinogram inline).
Artur 2026-12-02: "make real runs and take it from there" -- the fixtures are
trimmed and older than the report (no Kona field, no What's left).

Artur, 2026-12-02: "the sample report is thin, it is a different thing now; real
reports from the app, in the dark theme". Each content/examples fixture (a real
analysis of real footage, scripts/build_examples.py) goes through the SPA's own
render() -- renderPhoto() for a photo -- exactly as scripts/ui_rig does, read by
a Full-tier account in the dark theme, and the result section is captured at a
desktop and a phone width into app/static/media/examples/app-<slug>-{d,m}.webp.

Why captures and not the app in a frame: the app stores what it renders in the
reader's history and counts the visit, and /app is not framable (DENY). Rerun
this whenever the result screen changes, and commit the images with it.

Needs a local server of THIS checkout on a scratch SQLite DB (never prod): the
script registers sample-shots@example.com there and sets it to Full.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
FIXTURES = BACKEND / "content" / "examples"
MEDIA = BACKEND / "app" / "static" / "media" / "examples"
SAMPLES = ["bike-road", "bike-aero", "run-treadmill"]
EMAIL, PW = "sample-shots@example.com", "Shots-pass-2026!"
# desktop as a common laptop, phone as an iPhone; the name's last letter
VIEWS = ((1440, 900, 1.25, "d"), (390, 844, 2, "m"))

DRAW = """R => {
  R.mode = R.mode || 'video';
  document.documentElement.setAttribute('data-theme','dark'); try{ _tok={}; syncThemeUi(); }catch(e){}
  window.saveToHistory=function(){ return null; };
  if(R.keyframe_url && !R.keyframe_base64) R.keyframe_base64=R.keyframe_url;
  if(R.kinogram_url && !R.kinogram_base64) R.kinogram_base64=R.kinogram_url;
  if(R.mode==='photo'){ R.thumbnail_base64=R.keyframe_url; state.sport=R.sport; renderPhoto(R); return; }
  state.sport=R.sport_type;
  // the annotated keyframe stands as the player's poster: a fixture has no video
  render({result:R, job_id:'sample', overlay_url: R.keyframe_base64 ? '/media/examples/none.mp4' : null}, {});
}"""
# the app's own furniture is not the report: its bars, the feedback strip, "analyze another"
STILL = ("*,*::before,*::after{transition:none!important;animation:none!important}"
         "#fbHost,#pFbHost,.again-row,#ephemNote{display:none!important}"
         # the player is not the report: its still stands, no download, no controls
         "#downloadOverlay,#fpMain .fp-ui{display:none!important}")
UNPIN = """() => { const v=document.getElementById('overlayVideo'); if(v) v.removeAttribute('controls');
  // the still under the player, said as a still (as a saved report says it)
  const cap=document.querySelector('#videoCol .videocap'); if(cap) cap.textContent='Annotated frame · skeleton + joint angles';
  // what the score is built from, open (on a phone it folds behind a button)
  document.querySelectorAll('.bd-toggle[aria-expanded="false"]').forEach(b=>b.click());
  document.querySelectorAll('body *').forEach(el=>{ if(el.closest('#results,#photoResults')) return;
    const p=getComputedStyle(el).position; if(p==='fixed'||p==='sticky') el.style.setProperty('display','none','important'); }); }"""
BOX = """(()=>{ const e=document.querySelector('#results:not(.hidden),#photoResults:not(.hidden)');
  const r=e.getBoundingClientRect(); return {x:r.left+scrollX, y:r.top+scrollY, w:r.width, h:r.height}; })()"""


def token(base: str, db: str) -> str:
    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError:
            return {}
    j = post("/auth/register", {"email": EMAIL, "password": PW, "accept_privacy": True})
    if "token" not in j:
        j = post("/auth/login", {"email": EMAIL, "password": PW})
    if "token" not in j:
        sys.exit("could not sign in on " + base)
    con = sqlite3.connect(db)
    con.execute("update users set tier='full' where email=?", (EMAIL,))
    con.commit()
    con.close()
    return j["token"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--db", required=True, help="the scratch SQLite file that server runs on")
    ap.add_argument("--only", nargs="*", default=SAMPLES)
    ap.add_argument("--results", help="dir of full fresh results, <slug>.json")
    a = ap.parse_args()
    if "prod" in a.db.lower() or not a.base.startswith("http://127.0.0.1"):
        sys.exit("local scratch server only")
    tok = token(a.base, a.db)
    from PIL import Image
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        for w, h, dpr, tag in VIEWS:
            ctx = b.new_context(viewport={"width": w, "height": h}, device_scale_factor=dpr)
            ctx.add_init_script("try{localStorage.setItem('flapp_token',%s);localStorage.setItem('flapp_theme','dark')}catch(e){}"
                                % json.dumps(tok))
            pg = ctx.new_page()
            for slug in a.only:
                src = Path(a.results) / f"{slug}.json" if a.results else FIXTURES / f"{slug}.json"
                r = json.loads(src.read_text(encoding="utf-8"))
                pg.goto("about:blank")   # a fresh document: a hash-only jump keeps the last one
                pg.goto(a.base + "/app#home", wait_until="networkidle")
                pg.wait_for_timeout(1200)
                pg.evaluate(DRAW, r)
                pg.wait_for_timeout(2500)
                pg.evaluate("document.documentElement.setAttribute('data-theme','dark')")
                pg.add_style_tag(content=STILL)
                pg.evaluate(UNPIN)
                pg.wait_for_timeout(500)
                bb = pg.evaluate(BOX)
                pad = 16
                x = max(0, bb["x"] - pad)
                png = MEDIA / f"app-{slug}-{tag}.png"
                pg.screenshot(path=str(png), full_page=True, clip={
                    "x": x, "y": max(0, bb["y"] - 28),
                    "width": min(w - x, bb["w"] + 2 * pad), "height": bb["h"] + 28 + pad})
                out = png.with_suffix(".webp")
                Image.open(png).convert("RGB").save(out, "WEBP", quality=80, method=6)
                png.unlink()
                print(out.name, round(out.stat().st_size / 1024), "KB")
            ctx.close()
        b.close()


if __name__ == "__main__":
    main()
