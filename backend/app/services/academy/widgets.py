"""Interactive widgets embeddable in Academy articles.

An article's Markdown can contain a standalone marker line, e.g.::

    [[widget:aero-calculator]]

The parser turns that into ``<div data-widget="aero-calculator"></div>``; the
renderer looks the name up in :data:`WIDGETS` and swaps in the widget's HTML
(with its own scoped CSS/JS inlined). Widgets are self-contained — no external
JS — so a page stays a single server-rendered document.

Design rule for data-backed widgets: the numbers a widget computes with must be
**traceable to a cited source**, not invented to make the widget look good. The
aero calculator below uses CdA values measured in one study (van Druenen 2023,
so they are mutually comparable) and standard, textbook cycling-power physics;
its on-screen caption says exactly that.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Aero position calculator
# ---------------------------------------------------------------------------
# CdA (m^2) per position — ALL from a single study so they are comparable:
#   van Druenen & Blocken (2023), Computers & Fluids 257, measured at 15 m/s.
#   DP-high = dropped posture, high (more upright) torso  -> 0.266
#   DP-low  = dropped posture, low torso                  -> 0.231
#   TTP     = time-trial posture                          -> 0.213
# The physics (P = ½·rho·CdA·v³ + Crr·m·g·v) is standard; rho/Crr are typical
# flat-road, sea-level constants surfaced in the caption. Rider+bike mass is a
# slider. Validated: our CdA ratios (100/87/80 %) reproduce the study's own
# reported relative-drag figures exactly.
_AERO_CALC = """
<figure class="aero-calc" data-widget-ready="1">
  <figcaption class="wcap">
    <span class="weyebrow">Interactive</span>
    Aero position calculator: how much your torso angle is worth
  </figcaption>

  <div class="wgrid">
    <div class="wcontrols">
      <label class="wctl">
        <span class="wlab">Position <b id="ac-posname">Drops · low torso</b></span>
        <input type="range" id="ac-pos" min="0" max="2" step="1" value="1">
        <span class="wscale"><span>Drops · high</span><span>Drops · low</span><span>Aero tuck</span></span>
      </label>

      <div class="wtabs" role="tablist" aria-label="What to hold fixed">
        <button type="button" id="ac-mode-power" role="tab" aria-selected="true" aria-controls="ac-power-row" tabindex="0">Fix power, see speed</button>
        <button type="button" id="ac-mode-speed" role="tab" aria-selected="false" aria-controls="ac-speed-row" tabindex="-1">Fix speed, see power</button>
      </div>

      <label class="wctl" id="ac-power-row" role="tabpanel" aria-labelledby="ac-mode-power">
        <span class="wlab">Your power <b><span id="ac-power-val">250</span> W</b></span>
        <input type="range" id="ac-power" min="120" max="400" step="5" value="250" aria-label="Your power, watts">
      </label>
      <label class="wctl wcollapsed" id="ac-speed-row" role="tabpanel" aria-labelledby="ac-mode-speed">
        <span class="wlab">Your speed <b><span id="ac-speed-val">36</span> km/h</b></span>
        <input type="range" id="ac-speed" min="24" max="52" step="1" value="36" aria-label="Your speed, km/h">
      </label>

      <label class="wctl">
        <span class="wlab">Rider + bike <b><span id="ac-mass-val">78</span> kg</b></span>
        <input type="range" id="ac-mass" min="55" max="110" step="1" value="78">
      </label>
    </div>

    <div class="wout">
      <div class="wbig"><span id="ac-out-main">—</span><span class="wunit" id="ac-out-unit"></span></div>
      <div class="wsub" id="ac-out-sub">vs the most upright position</div>
      <div class="wcda">CdA <b id="ac-cda">0.231</b> m² · van Druenen 2023</div>
    </div>
  </div>

  <p class="wnote">
    Speed/power from standard cycling physics
    (<code>P = ½·ρ·CdA·v³ + C<sub>rr</sub>·m·g·v</code>), flat road, no wind,
    ρ = 1.225 kg/m³, C<sub>rr</sub> = 0.004. The <b>difference between positions</b>
    comes from measured CdA values in van Druenen &amp; Blocken (2023); absolute
    numbers are an illustrative estimate that shifts with your real rolling
    resistance, air density and drivetrain losses.
  </p>
</figure>
"""

_AERO_CALC_CSS = """
.aero-calc{margin:34px 0;border:1px solid var(--c-line);border-radius:var(--radius);
  background:var(--c-bg);box-shadow:var(--shadow);overflow:hidden}
.aero-calc .wcap{padding:18px 22px 0;font-family:var(--f-display);font-weight:800;
  text-transform:uppercase;font-size:17px;color:var(--c-navy);line-height:1.2}
.aero-calc .weyebrow{display:block;font-family:var(--f-body);font-size:11px;letter-spacing:.2em;
  font-weight:800;text-transform:uppercase;color:var(--c-blue);margin-bottom:6px}
.aero-calc .wgrid{display:grid;grid-template-columns:1fr 260px;gap:22px;padding:20px 22px}
.aero-calc .wctl{display:block;margin-bottom:20px}
.aero-calc .wlab{display:flex;justify-content:space-between;align-items:baseline;
  font-size:13px;font-weight:600;color:var(--c-ink-soft);margin-bottom:8px}
.aero-calc .wlab b{font-weight:800;color:var(--c-navy);font-family:var(--f-mono);font-size:14px}
.aero-calc input[type=range]{width:100%;accent-color:var(--c-blue);cursor:pointer;height:22px}
.aero-calc .wscale{display:flex;justify-content:space-between;font-size:11px;
  color:var(--c-ink-soft);margin-top:4px;font-weight:600}
.aero-calc .wtabs{display:flex;gap:4px;padding:4px;background:var(--c-panel);border-radius:10px;margin-bottom:20px}
.aero-calc .wtabs button{flex:1;font-family:var(--f-body);font-weight:700;font-size:12.5px;min-height:44px;
  color:var(--c-ink-soft);background:transparent;border:none;border-radius:7px;padding:9px 8px;cursor:pointer;transition:.15s}
.aero-calc .wtabs button:hover{color:var(--c-ink)}
.aero-calc .wtabs button:focus-visible{outline:2px solid var(--c-blue);outline-offset:2px}
.aero-calc .wtabs button[aria-selected=true]{background:var(--c-bg);color:var(--c-blue);box-shadow:var(--shadow)}
.aero-calc .wcollapsed{display:none}
.aero-calc .wout{background:linear-gradient(135deg,#14294B,#2F6DE0);color:#fff;border-radius:var(--radius);
  padding:22px 20px;display:flex;flex-direction:column;justify-content:center;text-align:center}
.aero-calc .wbig{font-family:var(--f-display);font-weight:900;font-style:italic;font-size:44px;line-height:1;letter-spacing:-.02em}
.aero-calc .wbig .wunit{font-size:17px;font-style:normal;font-weight:800;margin-left:6px;opacity:.85}
.aero-calc .wsub{font-size:13px;color:rgba(255,255,255,.82);margin-top:10px;font-weight:600}
.aero-calc .wcda{font-family:var(--f-mono);font-size:11px;color:rgba(255,255,255,.85);margin-top:14px;
  padding-top:12px;border-top:1px solid rgba(255,255,255,.22)}
.aero-calc .wcda b{color:#fff}
.aero-calc .wnote{font-size:12px;line-height:1.5;color:var(--c-ink-soft);
  background:var(--c-panel);margin:0;padding:14px 22px;border-top:1px solid var(--c-line)}
.aero-calc .wnote code{font-family:var(--f-mono);font-size:11px;background:var(--c-bg);padding:1px 5px;border-radius:4px;color:var(--c-navy)}
@media(max-width:640px){.aero-calc .wgrid{grid-template-columns:1fr}}
"""

_AERO_CALC_JS = """
(function(){
  var el=document.querySelector('.aero-calc[data-widget-ready]'); if(!el) return;
  // CdA per position — van Druenen & Blocken 2023 (single study, comparable).
  var POS=[{n:'Drops \\u00b7 high torso',cda:0.266},
           {n:'Drops \\u00b7 low torso',cda:0.231},
           {n:'Aero tuck (TT)',cda:0.213}];
  var RHO=1.225, CRR=0.004, G=9.81;
  var q=function(id){return el.querySelector(id);};
  var pos=q('#ac-pos'),power=q('#ac-power'),speed=q('#ac-speed'),mass=q('#ac-mass');
  var mode='power';
  function pForV(cda,v,m){return 0.5*RHO*cda*v*v*v + CRR*m*G*v;}          // watts, v in m/s
  function vForP(cda,P,m){var lo=0.1,hi=25,mid;for(var k=0;k<60;k++){mid=(lo+hi)/2;
    if(pForV(cda,mid,m)<P)lo=mid;else hi=mid;}return (lo+hi)/2;}          // m/s
  function render(){
    var i=+pos.value, m=+mass.value, cda=POS[i].cda, base=POS[0].cda;
    q('#ac-posname').textContent=POS[i].n;
    q('#ac-cda').textContent=cda.toFixed(3);
    q('#ac-mass-val').textContent=m;
    q('#ac-power-val').textContent=power.value;
    q('#ac-speed-val').textContent=speed.value;
    var main,unit,sub;
    if(mode==='power'){
      var P=+power.value;
      var v=vForP(cda,P,m)*3.6, v0=vForP(base,P,m)*3.6;
      main=v.toFixed(1); unit='km/h';
      var d=v-v0; sub=(i===0)?'the reference position':(d>=0?'+':'')+d.toFixed(1)+' km/h vs drops (high torso)';
    }else{
      var v2=(+speed.value)/3.6;
      var P1=pForV(cda,v2,m), P0=pForV(base,v2,m);
      main=Math.round(P1); unit='W';
      var dw=P1-P0, pct=P0?(100*dw/P0):0;
      sub=(i===0)?'the reference position':(dw>=0?'+':'')+Math.round(dw)+' W ('+(dw>=0?'+':'')+pct.toFixed(0)+'%) vs drops (high torso)';
    }
    q('#ac-out-main').textContent=main;
    q('#ac-out-unit').textContent=unit;
    q('#ac-out-sub').textContent=sub;
  }
  function setMode(mp){mode=mp;
    var pw=q('#ac-mode-power'),sp=q('#ac-mode-speed');
    pw.setAttribute('aria-selected',mp==='power'); pw.setAttribute('tabindex',mp==='power'?'0':'-1');
    sp.setAttribute('aria-selected',mp==='speed'); sp.setAttribute('tabindex',mp==='speed'?'0':'-1');
    q('#ac-power-row').classList.toggle('wcollapsed',mp!=='power');
    q('#ac-speed-row').classList.toggle('wcollapsed',mp!=='speed');
    render();}
  [pos,power,speed,mass].forEach(function(s){s.addEventListener('input',render);});
  q('#ac-mode-power').addEventListener('click',function(){setMode('power');});
  q('#ac-mode-speed').addEventListener('click',function(){setMode('speed');});
  render();
})();
"""


# ---------------------------------------------------------------------------
# Crank-swap fit helper
# ---------------------------------------------------------------------------
# Pure geometry, no invented numbers: a shorter crank lowers the pedal's lowest
# point by the length difference, so the saddle should be RAISED by that same
# amount to keep the same leg extension. Reach also opens slightly, which the
# widget flags qualitatively. This directly serves the article's "re-set your
# fit after changing cranks" rule — the most common mistake when switching.
_CRANK_FIT = """
<figure class="crank-fit" data-widget-ready="1">
  <figcaption class="wcap">
    <span class="weyebrow">Interactive</span>
    Crank-swap fit helper: keep your leg extension when you go shorter
  </figcaption>
  <div class="wgrid">
    <div class="wcontrols">
      <label class="wctl">
        <span class="wlab">Current crank <b><span id="cf-old">172.5</span> mm</b></span>
        <input type="range" id="cf-old-r" min="160" max="180" step="2.5" value="172.5">
      </label>
      <label class="wctl">
        <span class="wlab">New crank <b><span id="cf-new">165</span> mm</b></span>
        <input type="range" id="cf-new-r" min="160" max="180" step="2.5" value="165">
      </label>
      <label class="wctl">
        <span class="wlab">Current saddle height <b><span id="cf-sh">730</span> mm</b></span>
        <input type="range" id="cf-sh-r" min="600" max="820" step="1" value="730">
      </label>
    </div>
    <div class="wout">
      <div class="wsmall">New saddle height</div>
      <div class="wbig"><span id="cf-out">737</span><span class="wunit">mm</span></div>
      <div class="wsub" id="cf-delta">raise the saddle 7 mm</div>
    </div>
  </div>
  <p class="wnote">
    Geometry only: a shorter crank lowers the bottom of the pedal stroke, so to
    keep the same leg extension you <b>raise the saddle by the crank difference</b>
    (and vice-versa). Your reach to the bars also opens a touch, so re-check it. This
    is a starting point, not a substitute for a proper bike fit.
  </p>
</figure>
"""

_CRANK_FIT_CSS = """
.crank-fit{margin:34px 0;border:1px solid var(--c-line);border-radius:var(--radius);
  background:var(--c-bg);box-shadow:var(--shadow);overflow:hidden}
.crank-fit .wcap{padding:18px 22px 0;font-family:var(--f-display);font-weight:800;
  text-transform:uppercase;font-size:17px;color:var(--c-navy);line-height:1.2}
.crank-fit .weyebrow{display:block;font-family:var(--f-body);font-size:11px;letter-spacing:.16em;
  color:var(--c-blue);margin-bottom:6px}
.crank-fit .wgrid{display:grid;grid-template-columns:1fr 240px;gap:22px;padding:20px 22px}
.crank-fit .wctl{display:block;margin-bottom:20px}
.crank-fit .wlab{display:flex;justify-content:space-between;align-items:baseline;
  font-size:13px;font-weight:600;color:var(--c-ink-soft);margin-bottom:8px}
.crank-fit .wlab b{font-weight:800;color:var(--c-navy);font-family:var(--f-mono);font-size:14px}
.crank-fit input[type=range]{width:100%;accent-color:var(--c-blue);cursor:pointer;height:22px}
.crank-fit .wout{background:linear-gradient(135deg,#14294B,#2F6DE0);color:#fff;border-radius:var(--radius);
  padding:22px 20px;display:flex;flex-direction:column;justify-content:center;text-align:center}
.crank-fit .wsmall{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:rgba(255,255,255,.72)}
.crank-fit .wbig{font-family:var(--f-display);font-weight:900;font-style:italic;font-size:42px;line-height:1;letter-spacing:-.02em;margin-top:8px}
.crank-fit .wbig .wunit{font-size:16px;font-style:normal;font-weight:800;margin-left:6px;opacity:.85}
.crank-fit .wsub{font-size:13px;color:rgba(255,255,255,.85);margin-top:12px;font-weight:600}
.crank-fit .wnote{font-size:12px;line-height:1.5;color:var(--c-ink-soft);background:var(--c-panel);
  margin:0;padding:14px 22px;border-top:1px solid var(--c-line)}
@media(max-width:640px){.crank-fit .wgrid{grid-template-columns:1fr}}
"""

_CRANK_FIT_JS = """
(function(){
  var el=document.querySelector('.crank-fit[data-widget-ready]'); if(!el) return;
  var q=function(id){return el.querySelector(id);};
  var oldR=q('#cf-old-r'),newR=q('#cf-new-r'),shR=q('#cf-sh-r');
  function render(){
    var o=+oldR.value,n=+newR.value,sh=+shR.value;
    q('#cf-old').textContent=o.toFixed(1).replace('.0','');
    q('#cf-new').textContent=n.toFixed(1).replace('.0','');
    q('#cf-sh').textContent=sh;
    var diff=o-n;                 // shorter new crank (n<o) -> positive -> raise saddle
    var nsh=Math.round(sh+diff);
    q('#cf-out').textContent=nsh;
    var d=Math.round(diff*10)/10;
    var msg;
    if(Math.abs(d)<0.05) msg='no saddle change needed';
    else if(d>0) msg='raise the saddle '+Math.abs(d).toFixed(1).replace('.0','')+' mm';
    else msg='lower the saddle '+Math.abs(d).toFixed(1).replace('.0','')+' mm';
    q('#cf-delta').textContent=msg;
  }
  [oldR,newR,shR].forEach(function(s){s.addEventListener('input',render);});
  render();
})();
"""


# ---------------------------------------------------------------------------
# Cleat fore-aft -> saddle-height helper
# ---------------------------------------------------------------------------
# Pure geometry / bike-fit consensus, no invented numbers: moving the cleat
# BACKWARD (toward the arch) effectively shortens the leg's reach to the pedal,
# so the saddle should be RAISED by ~the same amount (and vice-versa). This is
# the standard fitter rule, stated even by practical guides ("moving cleats
# rearward effectively shortens leg length"). Serves the article's "re-check
# saddle height after a fore-aft cleat change" rule.
_CLEAT_SADDLE = """
<figure class="cleat-fit" data-widget-ready="1">
  <figcaption class="wcap">
    <span class="weyebrow">Interactive</span>
    Cleat shift → saddle-height helper: keep your leg extension
  </figcaption>
  <div class="wgrid">
    <div class="wcontrols">
      <label class="wctl">
        <span class="wlab">Move cleat <b id="cs-dir">4 mm back</b></span>
        <input type="range" id="cs-shift-r" min="-8" max="8" step="1" value="4">
        <span class="wscale"><span>8 mm forward</span><span>0</span><span>8 mm back</span></span>
      </label>
      <label class="wctl">
        <span class="wlab">Current saddle height <b><span id="cs-sh">730</span> mm</b></span>
        <input type="range" id="cs-sh-r" min="600" max="820" step="1" value="730">
      </label>
    </div>
    <div class="wout">
      <div class="wsmall">New saddle height</div>
      <div class="wbig"><span id="cs-out">734</span><span class="wunit">mm</span></div>
      <div class="wsub" id="cs-delta">raise the saddle 4 mm</div>
    </div>
  </div>
  <p class="wnote">
    Geometry / fit consensus: moving the cleat <b>back</b> shortens your reach to
    the pedal, so <b>raise the saddle</b> by about the same amount (moving it
    forward → lower the saddle). A first-approximation starting point, not a
    substitute for a proper bike fit. Re-check knee comfort over a few rides.
  </p>
</figure>
"""

_CLEAT_SADDLE_CSS = """
.cleat-fit{margin:34px 0;border:1px solid var(--c-line);border-radius:var(--radius);
  background:var(--c-bg);box-shadow:var(--shadow);overflow:hidden}
.cleat-fit .wcap{padding:18px 22px 0;font-family:var(--f-display);font-weight:800;
  text-transform:uppercase;font-size:17px;color:var(--c-navy);line-height:1.2}
.cleat-fit .weyebrow{display:block;font-family:var(--f-body);font-size:11px;letter-spacing:.16em;
  color:var(--c-blue);margin-bottom:6px}
.cleat-fit .wgrid{display:grid;grid-template-columns:1fr 240px;gap:22px;padding:20px 22px}
.cleat-fit .wctl{display:block;margin-bottom:20px}
.cleat-fit .wlab{display:flex;justify-content:space-between;align-items:baseline;
  font-size:13px;font-weight:600;color:var(--c-ink-soft);margin-bottom:8px}
.cleat-fit .wlab b{font-weight:800;color:var(--c-navy);font-family:var(--f-mono);font-size:14px}
.cleat-fit input[type=range]{width:100%;accent-color:var(--c-blue);cursor:pointer;height:22px}
.cleat-fit .wscale{display:flex;justify-content:space-between;font-size:11px;
  color:var(--c-ink-soft);margin-top:4px;font-weight:600}
.cleat-fit .wout{background:linear-gradient(135deg,#14294B,#2F6DE0);color:#fff;border-radius:var(--radius);
  padding:22px 20px;display:flex;flex-direction:column;justify-content:center;text-align:center}
.cleat-fit .wsmall{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:rgba(255,255,255,.72)}
.cleat-fit .wbig{font-family:var(--f-display);font-weight:900;font-style:italic;font-size:42px;line-height:1;letter-spacing:-.02em;margin-top:8px}
.cleat-fit .wbig .wunit{font-size:16px;font-style:normal;font-weight:800;margin-left:6px;opacity:.85}
.cleat-fit .wsub{font-size:13px;color:rgba(255,255,255,.85);margin-top:12px;font-weight:600}
.cleat-fit .wnote{font-size:12px;line-height:1.5;color:var(--c-ink-soft);background:var(--c-panel);
  margin:0;padding:14px 22px;border-top:1px solid var(--c-line)}
@media(max-width:640px){.cleat-fit .wgrid{grid-template-columns:1fr}}
"""

_CLEAT_SADDLE_JS = """
(function(){
  var el=document.querySelector('.cleat-fit[data-widget-ready]'); if(!el) return;
  var q=function(id){return el.querySelector(id);};
  var shift=q('#cs-shift-r'),shR=q('#cs-sh-r');
  function render(){
    var s=+shift.value,sh=+shR.value;   // s>0 = cleat moved BACK -> raise saddle
    q('#cs-sh').textContent=sh;
    q('#cs-dir').textContent = s===0 ? 'no shift' :
      (Math.abs(s)+' mm '+(s>0?'back':'forward'));
    var nsh=Math.round(sh+s);            // raise by the backward shift
    q('#cs-out').textContent=nsh;
    var msg;
    if(s===0) msg='no saddle change needed';
    else if(s>0) msg='raise the saddle '+s+' mm';
    else msg='lower the saddle '+Math.abs(s)+' mm';
    q('#cs-delta').textContent=msg;
  }
  [shift,shR].forEach(function(x){x.addEventListener('input',render);});
  render();
})();
"""


# ---------------------------------------------------------------------------
# Shorter cranks -> hip calculator (crank-length-test article)
# ---------------------------------------------------------------------------
# Coefficients from a 2D side-on leg model (thigh 46, shin 45, ankle 11 cm behind
# the pedal, seat tube 78°, saddle set to knee 140° at the bottom), solved over the
# whole pedal circle. Linear to within 0.05°/mm from 7.5 to 30 mm of crank change;
# trunk, seat-tube angle and leg length move them by about 0.01°/mm. The model
# matched the article's 23 clips (hip +1.6 vs +1.5 same saddle, +2.4 vs +2.0 with
# the saddle 1 cm up) and Cal Poly 2018 (hip range 0.2°/mm, model 0.25).
#   hip at its most closed: +0.125°/mm same saddle, +0.21°/mm saddle raised
#   knee at the top:        +0.16°/mm same saddle,  +0.32°/mm saddle raised
#   knee at the bottom:     -0.35°/mm same saddle,   0 saddle raised by the difference
_CRANK_HIP = """
<figure class="crank-hip" data-widget-ready="1">
  <figcaption class="wcap">
    <span class="weyebrow">Interactive</span>
    Shorter cranks: how much your hip opens
  </figcaption>
  <div class="wgrid">
    <div class="wcontrols">
      <label class="wctl">
        <span class="wlab">Your cranks <b><span id="ch-old">172.5</span> mm</b></span>
        <input type="range" id="ch-old-r" min="150" max="180" step="2.5" value="172.5" aria-label="Your crank length, mm">
      </label>
      <label class="wctl">
        <span class="wlab">New cranks <b><span id="ch-new">165</span> mm</b></span>
        <input type="range" id="ch-new-r" min="145" max="180" step="2.5" value="165" aria-label="New crank length, mm">
      </label>
      <div class="wtabs" role="tablist" aria-label="Saddle">
        <button type="button" id="ch-raise" role="tab" aria-selected="true" tabindex="0">Raise the saddle</button>
        <button type="button" id="ch-keep" role="tab" aria-selected="false" tabindex="-1">Keep the saddle</button>
      </div>
    </div>
    <div class="wout">
      <div class="wsmall" id="ch-head">Your hip opens at the top</div>
      <div class="wbig"><span id="ch-out">+1.6</span><span class="wunit">°</span></div>
      <div class="wsub" id="ch-sub">Small but real: enough to lower the front about as much</div>
      <ul class="wlines">
        <li id="ch-saddle">Raise the saddle 7.5 mm</li>
        <li id="ch-knee">Knee comes up 1.5 cm less toward your chest</li>
        <li id="ch-aero">Use it to lower the front 1.6°: about 1% less drag, 1.5 W, 25 s per 90 km at 35 km/h</li>
        <li id="ch-lev">The cost: 5% more force per stroke in the same gear, or spin 85 → 89 rpm in an easier one</li>
      </ul>
    </div>
  </div>
  <p class="wnote">
    <b>Why not the shortest crank?</b> The degrees only pay while your hip is closed at the top. Once it
    reads about 55° there, more opening buys nothing, but every millimetre shorter still costs leverage:
    the same power takes more force per stroke or a faster cadence, and a front lowered several degrees
    still has to suit your neck, breathing and the power you can hold. Pick the crank that opens your hip
    enough, not the shortest one. Film yourself side-on in Flapp: the report shows your hip at the top of
    the stroke. Under about 50° there's the most to gain, at 55° or more little.
  </p>
  <p class="wnote">
    From a side-on leg model that matched our 23 clips within half a degree: about 0.13° per mm of shorter
    crank at the same saddle, 0.2° per mm with the saddle raised by the difference (Cal Poly measured 0.2°
    per mm on 18 elite riders). Our own 172.5 to 160 read 2°, not 2.6°: the saddle went up 1 cm, not
    12.5 mm, and the pads stayed. One clip varies by about 1.5°, so film each setup two or three times.
  </p>
</figure>
"""

_CRANK_HIP_CSS = """
.crank-hip{margin:34px 0;border:1px solid var(--c-line);border-radius:var(--radius);
  background:var(--c-bg);box-shadow:var(--shadow);overflow:hidden}
.crank-hip .wcap{padding:18px 22px 0;font-family:var(--f-display);font-weight:800;
  text-transform:uppercase;font-size:17px;color:var(--c-navy);line-height:1.2}
.crank-hip .weyebrow{display:block;font-family:var(--f-body);font-size:11px;letter-spacing:.2em;
  font-weight:800;text-transform:uppercase;color:var(--c-blue);margin-bottom:6px}
.crank-hip .wgrid{display:grid;grid-template-columns:1fr 260px;gap:22px;padding:20px 22px}
.crank-hip .wctl{display:block;margin-bottom:20px}
.crank-hip .wlab{display:flex;justify-content:space-between;align-items:baseline;
  font-size:13px;font-weight:600;color:var(--c-ink-soft);margin-bottom:8px}
.crank-hip .wlab b{font-weight:800;color:var(--c-navy);font-family:var(--f-mono);font-size:14px}
.crank-hip input[type=range]{width:100%;accent-color:var(--c-blue);cursor:pointer;height:22px}
.crank-hip .wscale{display:flex;justify-content:space-between;font-size:11px;
  color:var(--c-ink-soft);margin-top:4px;font-weight:600}
.crank-hip .wtabs{display:flex;gap:4px;padding:4px;background:var(--c-panel);border-radius:10px;margin-bottom:20px}
.crank-hip .wtabs button{flex:1;font-family:var(--f-body);font-weight:700;font-size:12.5px;min-height:44px;
  color:var(--c-ink-soft);background:transparent;border:none;border-radius:7px;padding:9px 8px;cursor:pointer;transition:.15s}
.crank-hip .wtabs button:hover{color:var(--c-ink)}
.crank-hip .wtabs button:focus-visible{outline:2px solid var(--c-blue);outline-offset:2px}
.crank-hip .wtabs button[aria-selected=true]{background:var(--c-bg);color:var(--c-blue);box-shadow:var(--shadow)}
.crank-hip .wout{background:linear-gradient(135deg,#14294B,#2F6DE0);color:#fff;border-radius:var(--radius);
  padding:22px 20px;display:flex;flex-direction:column;justify-content:center;text-align:center}
.crank-hip .wsmall{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:rgba(255,255,255,.72)}
.crank-hip .wbig{font-family:var(--f-display);font-weight:900;font-style:italic;font-size:44px;line-height:1;letter-spacing:-.02em;margin-top:8px}
.crank-hip .wbig .wunit{font-size:20px;font-style:normal;font-weight:800;margin-left:2px;opacity:.85}
.crank-hip .wsub{font-family:var(--f-body);font-size:14px;line-height:1.4;color:rgba(255,255,255,.9);margin-top:10px;font-weight:600}
.crank-hip .wlines{list-style:none;margin:14px 0 0;padding:12px 0 0;border-top:1px solid rgba(255,255,255,.22);
  font-size:13px;line-height:1.45;color:rgba(255,255,255,.9);font-weight:600;text-align:left}
.crank-hip .wlines li{margin:0 0 6px}
.crank-hip .wnote{font-size:12px;line-height:1.5;color:var(--c-ink-soft);background:var(--c-panel);
  margin:0;padding:14px 22px;border-top:1px solid var(--c-line)}
@media(max-width:640px){.crank-hip .wgrid{grid-template-columns:1fr}}
"""

_CRANK_HIP_JS = """
(function(){
  var el=document.querySelector('.crank-hip[data-widget-ready]'); if(!el) return;
  var q=function(id){return el.querySelector(id);};
  var oldR=q('#ch-old-r'),newR=q('#ch-new-r');
  // degrees per mm of SHORTER crank, from the leg model (see widgets.py)
  var K={raise:{hip:0.21,ktdc:0.32,kbdc:0},keep:{hip:0.125,ktdc:0.16,kbdc:-0.35}};
  // Flapp's aero model, linear over a few degrees of trunk: per degree lower,
  // 0.65% less drag, about 1 W and 15 s over 90 km at 35 km/h (article: 2° = 1.3%, 2 W, 30 s)
  var mode='raise';
  function mm(x){return (Math.round(x*10)/10).toFixed(1).replace('.0','');}
  function deg(x){return (Math.round(x*10)/10).toFixed(1).replace('.0','');}
  function sgn(x){return (x>0?'+':x<0?'\\u2212':'')+deg(Math.abs(x));}
  function len(x){return x>=10?mm(x/10)+' cm':mm(x)+' mm';}
  function render(){
    var o=+oldR.value,n=+newR.value,d=o-n,k=K[mode];
    q('#ch-old').textContent=mm(o); q('#ch-new').textContent=mm(n);
    var r1=function(x){return Math.round(x*10)/10;};
    var dh=r1(k.hip*d), db=r1(k.kbdc*d), a=Math.abs(dh);
    q('#ch-out').textContent=sgn(dh);
    q('#ch-head').textContent=d<0?'Your hip closes at the top':'Your hip opens at the top';
    var sub;
    if(d===0) sub='Same cranks, nothing changes';
    else if(d<0) sub='Longer cranks close the hip at the top';
    else if(a<1) sub='Small: within clip-to-clip noise, hard to see or feel';
    else if(a<2) sub='Small but real: enough to lower the front about as much';
    else if(d>=20) sub='Big gain, big cost: worth it only if your hip is closed now';
    else sub='Clear: shows on a side-on clip, room to lower the front';
    q('#ch-sub').textContent=sub;
    var saddle;
    if(d===0) saddle='Saddle stays where it is';
    else if(mode==='raise') saddle=(d>0?'Raise':'Lower')+' the saddle '+mm(Math.abs(d))+' mm';
    else saddle='Knee at the bottom '+sgn(db)+'\\u00b0'+(d>0?': more bent, the saddle wants to go up':': straighter, the saddle wants to come down');
    q('#ch-saddle').textContent=saddle;
    var up=Math.abs(d)*(mode==='raise'?2:1);
    q('#ch-knee').textContent= d===0 ? 'Knee moves the same' :
      'Knee comes up '+len(up)+(d>0?' less':' more')+' toward your chest';
    q('#ch-aero').textContent= dh>0.05 ?
      'Use it to lower the front '+deg(dh)+'\\u00b0: about '+deg(0.65*dh)+'% less drag, '+deg(Math.max(0.5,Math.round(dh*2)/2))+' W, '+Math.max(5,Math.round(3*dh)*5)+' s per 90 km at 35 km/h'
      : (dh<-0.05 ? 'To keep the same hip the front would need to come up about '+deg(-dh)+'\\u00b0' : 'No room gained for the front');
    q('#ch-lev').textContent= d===0 ? 'Same leverage' :
      // same power: force x crank x cadence, so at the same force the cadence goes up by o/n
      (d>0 ? 'The cost: '+Math.round(100*(o/n-1))+'% more force per stroke in the same gear, or spin '+
             '85 \\u2192 '+Math.round(85*o/n)+' rpm in an easier one'
           : Math.round(-100*d/o)+'% more leverage');
  }
  function setMode(m){mode=m;
    var r=q('#ch-raise'),kp=q('#ch-keep');
    r.setAttribute('aria-selected',m==='raise'); r.setAttribute('tabindex',m==='raise'?'0':'-1');
    kp.setAttribute('aria-selected',m==='keep'); kp.setAttribute('tabindex',m==='keep'?'0':'-1');
    render();}
  [oldR,newR].forEach(function(s){s.addEventListener('input',render);});
  q('#ch-raise').addEventListener('click',function(){setMode('raise');});
  q('#ch-keep').addEventListener('click',function(){setMode('keep');});
  render();
})();
"""


# name -> {html, css, js}. The renderer inlines css/js once per page if the
# widget appears in the article body.
# ---------------------------------------------------------------------------
# How many laps a road test needs (road-aero-test article)
# ---------------------------------------------------------------------------
# This is the app's own test, not a second opinion about it: the condition is
# the one in services/road_cda/analysis.py::laps_needed -- the smallest n per
# setup where t(0.975, 2n-2) * sd% * sqrt(2/n) <= the change, floored at
# MIN_LAPS = 2 and given up past 200. The Student-t quantile is tabulated to
# df 30 and continued with the standard Cornish-Fisher expansion above it,
# which agrees with scipy to 1e-4 over the whole range the sliders reach.
#
# v2 (2027-01-02, Artur: too complex as two abstract sliders). Readers don't
# know their CdA change in percent or their own lap-to-lap spread before
# riding, so both asked for a number nobody has yet. Replaced the first
# slider with four taps straight off the article's own table (10/5/3/2%);
# the 1%-is-out-of-reach row stays a note, not a tappable option, since
# nobody would pick it to go test something the article says won't work.
# The spread slider is now a collapsed "I've already tested mine" toggle:
# closed, the widget assumes our own measured 2.6% and needs no second
# number at all.
_ROAD_LAPS = """
<figure class="road-laps" data-widget-ready="1">
  <figcaption class="wcap">
    <span class="weyebrow">Interactive</span>
    How many laps your own test needs
  </figcaption>

  <div class="wgrid">
    <div class="wcontrols">
      <div class="wlab">What are you testing?</div>
      <div class="wtabs wtabs-wrap" role="tablist" aria-label="What you're testing">
        <button type="button" class="wtab" data-d="10" role="tab" aria-selected="true" tabindex="0">Wheels, or head position</button>
        <button type="button" class="wtab" data-d="5" role="tab" aria-selected="false" tabindex="-1">A big position change</button>
        <button type="button" class="wtab" data-d="3" role="tab" aria-selected="false" tabindex="-1">A good helmet</button>
        <button type="button" class="wtab" data-d="2" role="tab" aria-selected="false" tabindex="-1">Most helmets</button>
      </div>

      <button type="button" id="rl-adv-toggle" class="wtoggle" aria-expanded="false">Already rode the repeat of A? Use my own spread</button>
      <label class="wctl wctl-advanced" id="rl-adv" hidden>
        <span class="wlab">Your lap-to-lap spread <b><span id="rl-s">2.6</span>%</b></span>
        <input type="range" id="rl-s-r" min="1" max="6" step="0.1" value="2.6"
               aria-label="Your lap-to-lap spread in CdA, percent">
        <span class="wscale"><span>1%</span><span>6%</span></span>
      </label>
    </div>
    <div class="wout">
      <div class="wsmall">Laps per setup</div>
      <div class="wbig"><span id="rl-out">3</span></div>
      <div class="wsub" id="rl-verdict">Fits inside one session</div>
      <ul class="wlines">
        <li id="rl-total">6 laps in all, with both setups counted</li>
      </ul>
    </div>
  </div>

  <p class="wnote">Assumes our own measured spread, 2.6% lap to lap, until you say yours. Smaller things
  like socks or shoe covers need around 50 laps: past what a road test without an air sensor can reach.</p>
</figure>
"""

_ROAD_LAPS_CSS = """
.road-laps{margin:34px 0;border:1px solid var(--c-line);border-radius:var(--radius);
  background:var(--c-bg);box-shadow:var(--shadow);overflow:hidden}
.road-laps .wcap{padding:18px 22px 0;font-family:var(--f-display);font-weight:800;
  text-transform:uppercase;font-size:17px;color:var(--c-navy);line-height:1.2}
.road-laps .weyebrow{display:block;font-family:var(--f-body);font-size:11px;letter-spacing:.2em;
  font-weight:800;text-transform:uppercase;color:var(--c-blue);margin-bottom:6px}
.road-laps .wgrid{display:grid;grid-template-columns:1fr 260px;gap:22px;padding:20px 22px}
.road-laps .wctl{display:block;margin-bottom:0}
.road-laps .wctl[hidden]{display:none}
.road-laps .wlab{display:flex;justify-content:space-between;align-items:baseline;
  font-size:13px;font-weight:600;color:var(--c-ink-soft);margin-bottom:8px}
.road-laps .wlab b{font-weight:800;color:var(--c-navy);font-family:var(--f-mono);font-size:14px}
.road-laps input[type=range]{width:100%;accent-color:var(--c-blue);cursor:pointer;height:22px}
.road-laps .wscale{display:flex;justify-content:space-between;font-size:11px;
  color:var(--c-ink-soft);margin-top:4px;font-weight:600}
.road-laps .wtabs{display:flex;gap:4px;padding:4px;background:var(--c-panel);border-radius:10px;margin-bottom:16px}
.road-laps .wtabs.wtabs-wrap{flex-wrap:wrap}
.road-laps .wtabs button{flex:1;min-width:120px;font-family:var(--f-body);font-weight:700;font-size:12.5px;
  min-height:44px;color:var(--c-ink-soft);background:transparent;border:none;border-radius:7px;
  padding:9px 8px;cursor:pointer;transition:.15s}
.road-laps .wtabs button:hover{color:var(--c-ink)}
.road-laps .wtabs button:focus-visible{outline:2px solid var(--c-blue);outline-offset:2px}
.road-laps .wtabs button[aria-selected=true]{background:var(--c-bg);color:var(--c-blue);box-shadow:var(--shadow)}
.road-laps .wtoggle{display:block;width:100%;text-align:left;font-family:var(--f-body);font-size:12.5px;
  font-weight:700;color:var(--c-blue);background:transparent;border:none;padding:8px 2px;cursor:pointer}
.road-laps .wtoggle:hover{text-decoration:underline}
.road-laps .wctl-advanced{margin-top:6px;padding-top:14px;border-top:1px solid var(--c-line)}
.road-laps .wout{background:linear-gradient(135deg,#14294B,#2F6DE0);color:#fff;
  border-radius:var(--radius);padding:22px 20px;display:flex;flex-direction:column;
  justify-content:center;text-align:center}
.road-laps .wsmall{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  color:rgba(255,255,255,.72)}
.road-laps .wbig{font-family:var(--f-display);font-weight:900;font-style:italic;font-size:44px;
  line-height:1;letter-spacing:-.02em;margin-top:8px}
.road-laps .wsub{font-family:var(--f-body);font-size:14px;line-height:1.4;
  color:rgba(255,255,255,.9);margin-top:10px;font-weight:600}
.road-laps .wlines{list-style:none;margin:14px 0 0;padding:12px 0 0;
  border-top:1px solid rgba(255,255,255,.22);font-size:13px;line-height:1.45;
  color:rgba(255,255,255,.9);font-weight:600;text-align:left}
.road-laps .wlines li{margin:0 0 6px}
.road-laps .wnote{font-size:12px;line-height:1.5;color:var(--c-ink-soft);background:var(--c-panel);
  margin:0;padding:14px 22px;border-top:1px solid var(--c-line)}
@media(max-width:640px){.road-laps .wgrid{grid-template-columns:1fr}}
"""

_ROAD_LAPS_JS = """
(function(){
  var el=document.querySelector('.road-laps[data-widget-ready]'); if(!el) return;
  var q=function(id){return el.querySelector(id);};
  var tabs=el.querySelectorAll('.wtab'), sR=q('#rl-s-r');
  var advToggle=q('#rl-adv-toggle'), advBox=q('#rl-adv');
  var d=10, useOwn=false;
  // two-sided 95% Student t. Table to df 30, Cornish-Fisher above it.
  var T={1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,
         11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,16:2.120,17:2.110,18:2.101,19:2.093,
         20:2.086,21:2.080,22:2.074,23:2.069,24:2.064,25:2.060,26:2.056,27:2.052,28:2.048,
         29:2.045,30:2.042};
  function tcrit(df){
    if(T[df]) return T[df];
    var z=1.959964, z3=z*z*z, z5=z3*z*z, z7=z5*z*z, d=df;
    return z + (z3+z)/(4*d) + (5*z5+16*z3+3*z)/(96*d*d) + (3*z7+19*z5+17*z3-15*z)/(384*d*d*d);
  }
  function laps(sd,delta){
    for(var n=2;n<=200;n++){ if(tcrit(2*n-2)*sd*Math.sqrt(2/n)<=delta) return n; }
    return null;
  }
  function render(){
    var s=useOwn?parseFloat(sR.value):2.6;
    q('#rl-s').textContent=s.toFixed(1);
    var n=laps(s,d);
    q('#rl-out').textContent = n===null ? '200+' : n;
    var v;
    if(n===null) v='Out of reach without an air sensor';
    else if(n<=4) v='Fits inside one session';
    else if(n<=15) v='More than one morning';
    else if(n<=60) v='More laps than most riders will ride';
    else v='Out of reach without an air sensor';
    q('#rl-verdict').textContent=v;
    q('#rl-total').textContent = n===null
      ? 'More laps than a morning on the road can hold'
      : (2*n)+' laps in all, with both setups counted';
  }
  tabs.forEach(function(b){
    b.addEventListener('click',function(){
      tabs.forEach(function(x){x.setAttribute('aria-selected',String(x===b));x.setAttribute('tabindex',x===b?'0':'-1');});
      d=parseFloat(b.dataset.d);
      render();
    });
  });
  advToggle.addEventListener('click',function(){
    useOwn=!useOwn;
    advBox.hidden=!useOwn;
    advToggle.setAttribute('aria-expanded',String(useOwn));
    advToggle.textContent = useOwn ? 'Use our own number instead (2.6%)' : 'Already rode the repeat of A? Use my own spread';
    render();
  });
  sR.addEventListener('input',render);
  render();
})();
"""


WIDGETS: dict[str, dict[str, str]] = {
    "road-laps": {
        "html": _ROAD_LAPS,
        "css": _ROAD_LAPS_CSS,
        "js": _ROAD_LAPS_JS,
    },
    "aero-calculator": {
        "html": _AERO_CALC,
        "css": _AERO_CALC_CSS,
        "js": _AERO_CALC_JS,
    },
    "crank-fit": {
        "html": _CRANK_FIT,
        "css": _CRANK_FIT_CSS,
        "js": _CRANK_FIT_JS,
    },
    "cleat-saddle": {
        "html": _CLEAT_SADDLE,
        "css": _CLEAT_SADDLE_CSS,
        "js": _CLEAT_SADDLE_JS,
    },
    "crank-hip": {
        "html": _CRANK_HIP,
        "css": _CRANK_HIP_CSS,
        "js": _CRANK_HIP_JS,
    },
}


def render_widgets(body_html: str) -> tuple[str, str, str]:
    """Replace ``<div data-widget="NAME"></div>`` placeholders with widget HTML.

    Returns ``(html, css, js)`` where css/js are the concatenated assets for
    every widget actually used (each included at most once).
    """
    used: list[str] = []
    for name in WIDGETS:
        needle = f'<div data-widget="{name}"></div>'
        if needle in body_html:
            body_html = body_html.replace(needle, WIDGETS[name]["html"])
            used.append(name)
    css = "".join(WIDGETS[n]["css"] for n in used)
    js = "".join(WIDGETS[n]["js"] for n in used)
    return body_html, css, js
