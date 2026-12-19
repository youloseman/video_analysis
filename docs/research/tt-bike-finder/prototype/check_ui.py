"""Click through the local prototype in headless Chromium (desktop light, phone dark).

    python check_ui.py [bike-finder.html] [out_dir]
"""
import os
import pathlib
import sys

from playwright.sync_api import sync_playwright

src = sys.argv[1] if len(sys.argv) > 1 else "bike-finder.html"
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(src)), "_ui")
os.makedirs(out, exist_ok=True)
page_html = ('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
             '<style>body{margin:0;font:14px system-ui}[hidden]{display:none!important}img{max-width:100%}</style></head><body>'
             + open(src, encoding="utf-8").read() + "</body></html>")
local = os.path.join(out, "page.html")
open(local, "w", encoding="utf-8").write(page_html)
answers = {"region": "CA", "flex": "shins", "exp": "have", "distance": "full", "uci": "no", "travel": "often", "wrench": "me",
           "bars": "yes", "cond": "either", "groupset": "sram", "buy": "any", "maturity": "any", "wantHelmet": "yes"}
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    for name, vp, scheme in (("desktop", {"width": 1100, "height": 900}, "light"), ("phone", {"width": 390, "height": 800}, "dark")):
        ctx = b.new_context(viewport=vp, color_scheme=scheme)
        pg = ctx.new_page()
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.goto(pathlib.Path(local).as_uri())
        pg.wait_for_timeout(500)
        pg.click("#go")
        steps = 0
        while pg.locator("#next").count() and steps < 30:
            if pg.locator("#rng-height").count():
                pg.locator("#rng-height").fill("182")
            elif pg.locator("#num-inseam").count():
                pg.fill("#num-inseam", "89")
            elif pg.locator("#rng-weight").count():
                pg.locator("#rng-weight").fill("75")
            elif pg.locator("#curModel").count():
                pg.select_option("#curModel", "trek-speed-concept")
                pg.select_option("#curSize", "L")
                pg.click('.seg[data-g="feelFront"] button[data-k="low"]')
                pg.fill("#padY", "690")
                pg.fill("#padX", "440")
            elif pg.locator("#rng-head").count():
                pg.locator("#rng-head").fill("58")
                pg.click('.seg[data-g="heat"] button[data-k="hot"]')
                pg.screenshot(path=os.path.join(out, f"{name}-helmet-q.png"), full_page=True)
            elif pg.locator("#rng-budget").count():
                pg.locator("#rng-budget").fill("14000")
            elif pg.locator("#cnt").count():
                for k in ("fit", "reliability"):
                    pg.click(f'.opt[data-k="{k}"]')
            else:
                keys = [o.get_attribute("data-k") for o in pg.locator(".opt").all()]
                title = pg.locator("h2").inner_text()
                pick = "yes" if "helmet" in title else next((v for v in answers.values() if v in keys), keys[0])
                pg.click(f'.opt[data-k="{pick}"]')
            pg.click("#next")
            steps += 1
        pg.wait_for_timeout(300)
        pg.screenshot(path=os.path.join(out, f"{name}-results.png"), full_page=True)
        over = pg.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        racks = pg.locator("article.tag .rack").all_inner_texts()
        print(f"{name}: steps {steps} | h1 {pg.locator('h1').inner_text()!r} | cards {racks} | x-overflow {over}px")
        ctx.close()
    b.close()
print("console errors:", errors or "none")
