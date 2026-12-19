// Run the page's ranking on sample riders without a browser:  node check_logic.js bike-finder.html
const fs = require("fs");
const html = fs.readFileSync(process.argv[2] || "bike-finder.html", "utf8");
const js = html.split("<script>")[1].split("</script>")[0].replace(/\nrender\(\);\s*$/, "\n");
const el = () => ({ innerHTML: "", addEventListener() {}, querySelector: () => null });
global.document = { querySelector: () => el(), querySelectorAll: () => [], addEventListener() {} };
global.localStorage = { getItem: () => null, setItem() {} };
global.window = { scrollTo() {} };
eval(js + `
const bad = (s, where) => { const t = s.replace(/<svg[\\s\\S]*?<\\/svg>/g, ""); const m = t.match(/.{50}(undefined|NaN|\\[object).{30}/); if (m) throw new Error("bad text in " + where + ": " + m[0]); };
const base = {weight:75, frames:false, prio:[], cur:{}, uci:"no", cond:"new", groupset:"any", buy:"any", maturity:"any"};
const riders = [
  ["A: 182cm long legs, rides Trek L front too low, IM, flies, own bars, CA$14k, SRAM",
   {...base, region:"CA", height:182, inseam:89, flex:"shins", exp:"have", cur:{stack:541,reach:426,feelReach:"ok",feelFront:"low"}, distance:"full", travel:"often", wrench:"me", bars:"yes", budget:14000, groupset:"sram", prio:["fit","reliability"]}],
  ["B: 158cm, first bike, 70.3, US $6k, comfort+value",
   {...base, region:"US", height:158, weight:55, flex:"floor", exp:"first", distance:"half", travel:"never", wrench:"shop", bars:"no", budget:6000, prio:["comfort","value"]}],
  ["C: 196cm 105kg, pads 700/470, UCI TT, EU, dealer, proven",
   {...base, region:"EU", height:196, weight:105, inseam:88, flex:"knees", exp:"have", cur:{padY:700,padX:470,padRef:"back_of_pad",feelReach:"ok",feelFront:"ok"}, distance:"tt", uci:"yes", travel:"some", wrench:"shop", bars:"no", budget:15000, frames:true, buy:"dealer", maturity:"proven", prio:["aero","handling"]}],
  ["D: 175cm UK, used",
   {...base, region:"UK", height:175, flex:"shins", exp:"road", distance:"half", travel:"some", wrench:"shop", bars:"no", cond:"used", prio:["value"]}],
];
for (const [label, a] of riders) {
  const {list, excluded, P} = rank(a);
  console.log("\\n== " + label + "  (front=" + P.front + " reach=" + P.reach + " legs=" + P.legs + ")");
  list.slice(0, 3).forEach((r, i) => console.log(\`  \${i+1}. \${pct(r.s)}% \${r.b.name} | \${r.sz.main.size}\${r.sz.alt ? " then " + r.sz.alt.size : ""} | personal=\${r.d.personal.toFixed(2)}\`));
  console.log("  fit:", list.length, "| out:", excluded.length);
  bad(results(a), label);
}
const hp = [
  ["US IM hot, head moves, 58cm, $550", {region:"US", distance:"full", uci:"no", hel:{head:58, pos:"moves", heat:"hot", budget:"550"}}],
  ["CA 70.3 cool, still head, 56cm, shoulders 35, any", {region:"CA", distance:"half", uci:"no", hel:{head:56, pos:"still", heat:"cool", budget:"any", shoulders:35}}],
  ["EU UCI TT, 61cm, any", {region:"EU", distance:"tt", uci:"yes", hel:{head:61, pos:"down", heat:"mixed", budget:"any"}}],
  ["UK 70.3 mixed 54cm $300 value", {region:"UK", distance:"half", uci:"no", prio:["value"], hel:{head:54, pos:"down", heat:"mixed", budget:"300"}}],
];
for (const [label, a] of hp) {
  a.wantHelmet = "yes"; const R = rankHelmets(a);
  console.log("\\n## helmet: " + label + " -> " + R.primary);
  console.log("   TT:   " + R.tt.slice(0, 3).map(r => r.h.name + " [" + r.sz.label + "] " + r.s.toFixed(2)).join(" | "));
  console.log("   road: " + R.road.slice(0, 3).map(r => r.h.name + " [" + r.sz.label + "] " + r.s.toFixed(2)).join(" | "));
  console.log("   out:  " + R.excluded.map(([h, w]) => h.slug + " (" + w + ")").join(", "));
  bad(helmetBlock(a), label);
}
state.a = { ...riders[0][1], wantHelmet: "yes", hel: hp[0][1].hel };
for (let i = 0; i < visible().length; i++) { state.step = i; bad(question(visible()[i], visible().length), "question " + visible()[i].id); }
console.log("\\nquestions rendered:", visible().length, "| intro ok:", intro().length > 500);
`);
