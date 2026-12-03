#!/usr/bin/env python
"""The landing's sample window: a real run of each sample clip through the app.

    python scripts/sample_report_shots.py --base http://127.0.0.1:8772 --db <scratch.db>
    python scripts/sample_report_shots.py ... --only run-treadmill

Artur, 2026-12-02: "the real report looks different: make a run and put the
identical structure, text and the rest there, screenshots, stitched". So nothing
is drawn from a fixture here. For each sample the script signs in a fresh
Full-tier account, picks the sport and position on the Analyze screen, uploads
the clip through the form, waits for the analysis and for the annotated video,
and captures the result screen whole, dark, at a desktop and a phone width:
app/static/media/examples/app-<slug>-{d,m}.webp. Only the app's own sidebar and
bars are left out; everything inside the report stays as the user gets it.

For the run it also saves the pieces /run's report scene shows (media/v3/rr-*).

Needs a local server of THIS checkout that can analyse (the MediaPipe 1.1.0 venv,
VA_MODELS_DIR set) on a scratch SQLite DB, never prod, and the clips in upload/.
Without GEMINI_API_KEY the report has no AI coach text, and without Stripe keys
the paid extras read "coming soon": say so when showing the result.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
UPLOAD = BACKEND.parent / "upload"
MEDIA = BACKEND / "app" / "static" / "media"
PW = "Shots-pass-2026!"
SAMPLES = {
    "bike-road": {"clip": "IMG_4529.MOV", "what": "bike-video", "pos": "road_hoods"},
    # Artur 2026-12-03: his own TT clip on the trainer (was IMG_4148)
    "bike-aero": {"clip": "doc_2026-12-02_23-25-07.mp4", "what": "bike-video", "pos": "tt_aero"},
    # cropped to the athlete, as build_examples does and the capture guide asks
    "run-treadmill": {"clip": "IMG_4258.MOV", "what": "run-video", "pos": None,
                      "crop": (300, 1440, 60, 2087)},
}
# Dark is admin-only in the app for now: allow it for this reader, then switch the
# way the app's own switch does (the resize makes the player's canvases repaint;
# set after they were drawn, the strip stayed white and the curve navy on black).
DARK = ("try{ themeAllowed=function(){ return true; }; }catch(e){}"
        "document.documentElement.setAttribute('data-theme','dark');"
        "try{ localStorage.setItem('flapp_theme','dark'); }catch(e){}"
        "try{ _tok={}; syncThemeUi(); }catch(e){}"
        "window.dispatchEvent(new Event('resize'));")
# the app's sidebar, top bar and tab bar are not the report
NO_CHROME = """() => { document.querySelectorAll('body *').forEach(el=>{ if(el.closest('#results')) return;
  const p=getComputedStyle(el).position; if(p==='fixed'||p==='sticky') el.style.setProperty('display','none','important'); }); }"""
BOX = """(()=>{ const r=document.getElementById('results').getBoundingClientRect();
  return {x:r.left+scrollX, y:r.top+scrollY, w:r.width, h:r.height}; })()"""
READY = """(()=>{ const v=document.getElementById('overlayVideo');
  return !document.querySelector('#videoCol .video-rendering') && !!v && !!v.currentSrc && v.readyState>=1; })()"""


def _post(base: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError:
        return {}


def _token(base: str, db: str, slug: str) -> str:
    """A fresh account per sample, so no report carries "vs last ride"."""
    email = f"sample-{slug}-{int(time.time())}@example.com"
    j = _post(base, "/auth/register", {"email": email, "password": PW, "accept_privacy": True})
    con = sqlite3.connect(db)
    if "token" not in j:
        # Sign-ups are throttled per address: reuse this sample's last account,
        # its stored analyses cleared so it is as new.
        row = con.execute("select id, email from users where email like ? order by id desc",
                          (f"sample-{slug}-%",)).fetchone()
        if row is None:
            sys.exit("could not register on " + base)
        con.execute("delete from analyses where user_id=?", (row[0],))
        con.commit()
        email = row[1]
        j = _post(base, "/auth/login", {"email": email, "password": PW})
        if "token" not in j:
            sys.exit("could not sign in on " + base)
    con.execute("update users set tier='full' where email=?", (email,))
    con.commit()
    con.close()
    return j["token"]


def _webp(png: Path, out: Path, quality: int = 80, max_w: int | None = None) -> None:
    from PIL import Image
    im = Image.open(png).convert("RGB")
    if max_w and im.width > max_w:      # shot at 2x for the phone; the desktop one is sized down
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(out, "WEBP", quality=quality, method=6)
    png.unlink()
    print(" ", out.name, round(out.stat().st_size / 1024), "KB")


def _whole(pg, out: Path, width: int, max_w: int | None = None) -> None:
    pg.evaluate("scrollTo(0,0)")
    pg.evaluate(NO_CHROME)
    pg.evaluate(DARK)
    pg.wait_for_timeout(1200)
    bb = pg.evaluate(BOX)
    pad = 16
    x = max(0, bb["x"] - pad)
    png = out.with_suffix(".png")
    pg.screenshot(path=str(png), full_page=True, clip={
        "x": x, "y": max(0, bb["y"] - 28), "width": min(width - x, bb["w"] + 2 * pad), "height": bb["h"] + 28 + pad})
    _webp(png, out, max_w=max_w)


def _piece(pg, sel: str, out: Path, top: int | None = None) -> None:
    """One block of the report, for /run's scene; `top` keeps its first CSS pixels."""
    from PIL import Image
    png = out.with_suffix(".png")
    el = pg.query_selector(sel)
    if el is None:
        print("  no", sel)
        return
    el.screenshot(path=str(png))
    if top:
        im = Image.open(png)
        k = im.width / el.bounding_box()["width"]
        im.crop((0, 0, im.width, min(im.height, round(top * k)))).save(png)
    _webp(png, out, 84, max_w=1242)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--db", required=True, help="the scratch SQLite file that server runs on")
    ap.add_argument("--only", nargs="*", default=list(SAMPLES))
    a = ap.parse_args()
    if "prod" in a.db.lower() or not a.base.startswith("http://127.0.0.1"):
        sys.exit("local scratch server only")
    from PIL import Image
    from playwright.sync_api import sync_playwright
    sys.path.insert(0, str(BACKEND / "scripts"))
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        for slug in a.only:
            job = SAMPLES[slug]
            clip = UPLOAD / job["clip"]
            if job.get("crop"):
                import build_examples
                clip = build_examples._crop_to_temp(clip, job["crop"])
            tok = _token(a.base, a.db, slug)
            ctx = b.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
            ctx.add_init_script("try{localStorage.setItem('flapp_token',%s);localStorage.setItem('flapp_theme','dark')}catch(e){}"
                                % json.dumps(tok))
            pg = ctx.new_page()
            pg.goto(a.base + "/app", wait_until="networkidle")
            pg.wait_for_timeout(1500)
            pg.evaluate("document.getElementById('navAnalyze') && document.getElementById('navAnalyze').click()")
            pg.wait_for_timeout(800)
            pg.evaluate(DARK)
            pg.evaluate(f"document.querySelector('#whatSeg [data-what=\"{job['what']}\"]').click()")
            if job["pos"]:
                pg.evaluate(f"document.querySelector('#positionSeg [data-position=\"{job['pos']}\"]').click()")
            pg.set_input_files("#file", str(clip))
            pg.wait_for_timeout(2500)
            pg.evaluate("document.getElementById('analyze').click()")
            t0 = time.time()
            while time.time() - t0 < 480:
                pg.wait_for_timeout(3000)
                if pg.evaluate("document.body.dataset.state==='results' && !document.getElementById('results').classList.contains('hidden')"):
                    break
            else:
                sys.exit(f"{slug}: no result in 8 minutes")
            while time.time() - t0 < 660 and not pg.evaluate(READY):
                pg.wait_for_timeout(3000)       # the annotated video renders behind the report
            pg.wait_for_timeout(4000)
            print(slug, "analysed in", round(time.time() - t0), "s, video ready:", pg.evaluate(READY))
            _whole(pg, MEDIA / "examples" / f"app-{slug}-d.webp", 1440, max_w=1355)
            v3 = MEDIA / "v3"
            if slug == "run-treadmill":
                poster = pg.evaluate("document.getElementById('overlayVideo').getAttribute('poster')||''")
                if poster.startswith("data:"):
                    im = Image.open(io.BytesIO(base64.b64decode(poster.split(",", 1)[1]))).convert("RGB")
                    im.thumbnail((720, 1280))
                    im.save(v3 / "rr-frame.webp", "WEBP", quality=82, method=6)
                # /run shows these in a frame about 620 px wide: taken from the report
                # at 720 px, they sit there near 1:1, the type as the user reads it
                # (Artur 2026-12-03: taken at 1440 the table read as a thumbnail)
                pg.set_viewport_size({"width": 720, "height": 1000})
                pg.wait_for_timeout(1500)
                pg.evaluate(NO_CHROME)
                rail = pg.add_style_tag(content="#reportRail{display:none!important}")
                _piece(pg, "#metricsBlock", v3 / "rr-table.webp")
                _piece(pg, "#whatsLeft", v3 / "rr-left.webp")
                _piece(pg, "#resultTop .sc-main", v3 / "rr-score.webp")
                rail.evaluate("e => e.remove()")
            # the same page as a phone, at a phone's pixel density
            pg.set_viewport_size({"width": 390, "height": 844})
            pg.wait_for_timeout(2000)
            _whole(pg, MEDIA / "examples" / f"app-{slug}-m.webp", 390)
            if slug == "run-treadmill":
                pg.add_style_tag(content="#reportRail{display:none!important}")   # sticky: it lies over a piece
                _piece(pg, "#resultTop .sc-main", v3 / "rr-score-m.webp")
                _piece(pg, "#whatsLeft", v3 / "rr-left-m.webp")
                pg.evaluate("document.querySelectorAll('#metricsBlock > .fold-head').forEach(b=>{ if(!b.closest('.block').classList.contains('is-open')) b.click(); })")
                pg.wait_for_timeout(600)
                _piece(pg, "#metricsBlock .meastable", v3 / "rr-table-m.webp", top=480)
            ctx.close()
        b.close()


if __name__ == "__main__":
    main()
