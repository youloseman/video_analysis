"""Inject bikes.json into template.html -> bike-finder.html (the published prototype)."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "bikes.json"), encoding="utf-8"))
tpl = open(os.path.join(HERE, "template.html"), encoding="utf-8").read()
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
assert "/*__DATA__*/null" in tpl
open(os.path.join(HERE, "bike-finder.html"), "w", encoding="utf-8").write(tpl.replace("/*__DATA__*/null", blob))
print("bike-finder.html written,", len(blob) // 1024, "KB of data")
