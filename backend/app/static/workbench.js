/* Flapp Workbench - the board (docs/WORKBENCH_PLAN_RU.md, stages W0-W3)

   A separate file, loaded only when a board is opened, because the app's own
   script is already 527 KB that every athlete downloads to read one report and
   none of this belongs on their phone.

   W0 was the frame: a free canvas over the clip with the measured skeleton on
   it, zoom and pan, frame-by-frame scrubbing, layers, and an inspector reading
   the angles the analysis measured. W1 is what makes it a tool rather than a
   window: the fitter's OWN measurement objects -- points, rulers, angles,
   plumb and level guides -- and the scale that turns them into millimetres.
   W2 is the Joints tool: dragging a point the model got wrong, on a canvas
   that zooms, and asking the server to measure the clip again. W3 is the
   readings: the evidence behind every Flapp band, the readings nobody has
   measured shown as exactly that, and the fitter's OWN ranges -- kept beside
   Flapp's, never instead of them.

   Decisions worth not re-deriving:

   * The board draws its own canvas instead of mounting FlappPlayer. The player
     owns its DOM and draws at the video's own scale; zoom and pan are the whole
     point of a board, and two canvases over one video is a puzzle. What the
     board reuses is the player's DATA contract (result.timeline) and the app's
     bone table and colours, handed over in window.FLAPP_WB -- so the skeleton
     here and the skeleton in the editor stay one drawing.
   * Time is frames, exactly as in the player and the joint editor: seek to
     (i + 0.5) / fps, read back floor(t * fps). Holds because the stored frames,
     the overlay render and the proxy are all frame-for-frame at source fps.
   * A measurement is an OBJECT, never a number: what it is anchored to is
     stored, and the number is recomputed on every frame. That is the whole
     difference between a board and a screenshot with lines drawn on it.
   * Everything measured lives in "u-space": x is multiplied by the picture's
     aspect ratio, y is left alone, so one unit is the picture's HEIGHT in both
     directions. Normalized coordinates on their own would make an angle wrong
     (x and y carry different scales) and would make a length change when the
     source swaps between the 720p proxy and the stored 1080p clip.
*/
(function () {
  'use strict';

  var WB = window.FLAPP_WB;
  if (!WB) { console.error('[workbench] no host API'); return; }
  var $ = WB.$;

  /* Which build this is, stamped by the server (main.workbench_js) with the
     same hash the shell carries in <meta name="flapp-workbench">.
     The board is the one piece of the app fetched LATE: its markup is in
     index.html, loaded when the tab was opened, and its code is fetched the
     first time a board is asked for -- which can be days and several deploys
     later. A tab left open since before this shipped drew the new board into
     the old document and the tool rail simply was not there. The app compares
     these two before opening anything (openWorkbench). */
  var BUILD = '__WB_V__';

  /* The transform between the picture and the canvas. Normalized landmark
     coords go through the same transform, which is what keeps the skeleton on
     the athlete at any zoom. */
  var view = { k: 1, x: 0, y: 0 };       // scale, then translate, in CSS px
  var MIN_K = 0.2, MAX_K = 12;

  // A click lands on a joint if it falls this close to one, in SCREEN px --
  // the same feel as the joint editor, and independent of the zoom.
  var SNAP_PX = 14;
  var HANDLE_PX = 4.5, HIT_PX = 10;
  var UNDO_MAX = 50;

  var B = {
    open: false, tl: null, res: null, entry: null, jobId: null,
    idx: [], fps: 30, side: 'right', cur: 0, curRec: 0,
    layer: 'clip',       // clip | overlay
    skeleton: true, wantSkeleton: true,
    grid: true, wantGrid: true,
    playing: false, speed: 1, rvfc: 0,
    urls: {}, srcKind: '', dragging: null, spaceDown: false,
    metric: null, events: [],
    // W1: the fitter's own layer.
    tool: 'select',      // select | point | ruler | angle | plumb | level | scale | joints
    objs: [], sel: null, pend: null, seq: 1,
    undo: [], redo: [],
    // W2: moving a joint the model placed wrong. ``pending`` is what this
    // session has dragged and not yet sent; ``existing`` is what the server
    // already measures with. Both are constant offsets in normalized picture
    // coordinates, applied to EVERY frame -- a joint does not move on one
    // frame only, and the athlete's editor has worked this way since August.
    jed: {
      loaded: false, draggable: [], existing: {}, pending: {},
      rounds: null, busy: false, drag: -1, from: null, poll: 0,
    },
    // W3: the fitter's own reference ranges, {position: {reading: [lo, hi]}},
    // and which row has its detail open.
    bands: {}, bandsLoaded: false, bandAuthor: '', openRow: null, evHtml: {},
    // The last thing status() was told, so the Annotated layer can say its
    // piece and hand the line back when it is left.
    msg: '', msgWarn: false, clipTool: 'select',
  };

  // How far the annotated render may drift from the clip while both play
  // before it is pulled back. A seek on a playing video stutters, so this is
  // loose enough to leave an honest picture alone and tight enough that the
  // numbers never describe a frame that is not on screen.
  var OVERLAY_DRIFT_S = 0.12;

  function el(id) { return $('#' + id); }
  function vid() { return el('wbVideo'); }

  /* Figma's grid, on a board whose whole question is usually whether
     something is level, plumb or square. It is kept per fitter rather than
     per clip -- it is a way of working, not part of what was drawn on this
     ride -- and it is on until it is turned off. */
  var GRID_KEY = 'flapp_wb_grid';
  function gridPref() {
    try { return localStorage.getItem(GRID_KEY) !== '0'; } catch (e) { return true; }
  }
  function setGridPref(on) {
    try { localStorage.setItem(GRID_KEY, on ? '1' : '0'); } catch (e) { /* private mode */ }
  }
  function setGrid(on) {
    B.grid = B.wantGrid = !!on;
    setGridPref(B.grid);
    var g = el('wbGrid'); if (g) g.checked = B.grid;
    paint();
  }

  /* ---------------------------------------------------------------- data */

  function nearestRec(frameIdx) {
    var a = B.idx, lo = 0, hi = a.length - 1;
    if (!a.length) return 0;
    while (lo < hi) { var m = (lo + hi) >> 1; if (a[m] < frameIdx) lo = m + 1; else hi = m; }
    if (lo > 0 && Math.abs(a[lo - 1] - frameIdx) <= Math.abs(a[lo] - frameIdx)) lo -= 1;
    return lo;
  }

  /* The near-side skeleton for one analyzed frame, as {landmarkIndex: [x, y]}.
     ``timeline.points`` is keyed by landmark index, each a per-frame array of
     [x, y, visibility] or null, normalized against the decoded frame -- the
     same coordinates the overlay and the joint editor draw in. The 0.3
     visibility floor is the editor's. */
  function pointsAt(rec) {
    var pts = (B.tl && B.tl.points) || {}, out = {};
    var pend = B.jed.pending;
    Object.keys(pts).forEach(function (k) {
      var p = pts[k] && pts[k][rec];
      if (p && p[0] != null && p[1] != null && (p[2] == null || p[2] >= 0.3)) {
        // The timeline already carries the corrections the server measures
        // with; a drag that has not been sent yet is added on top, so the
        // skeleton, the fitter's own rulers and the angles all move together
        // with the point being dragged.
        var d = pend[k];
        out[+k] = d ? [p[0] + d.dx, p[1] + d.dy] : [p[0], p[1]];
      }
    });
    return out;
  }

  /* The analyzed frame positions of the bottom and top of the pedal stroke
     (run: foot strikes and toe-offs), as the analysis found them. A bike band
     is a statement ABOUT these instants, so they are where a value may be
     graded and where a fitter wants to land. */
  var EVENT_WORD = { bdc: 'bottom', tdc: 'top', contact: 'contact', toe_off: 'toe-off' };

  function eventAt(rec) {
    for (var i = 0; i < B.events.length; i++) if (B.events[i].k === rec) return B.events[i].kind;
    return null;
  }

  function jumpEvent(dir) {
    if (!B.events.length) return;
    pause();
    var best = null;
    for (var i = 0; i < B.events.length; i++) {
      var k = B.events[i].k;
      if (dir > 0 ? k > B.curRec : k < B.curRec) {
        if (best === null || (dir > 0 ? k < best : k > best)) best = k;
      }
    }
    if (best !== null) show(best);
  }

  function seriesAt(key, rec) {
    var s = B.tl && B.tl.series && B.tl.series[key];
    if (!s) return null;
    var v = s[rec];
    return (typeof v === 'number') ? v : null;
  }

  /* ------------------------------------------------- geometry and objects */

  function aspect() {
    var v = vid();
    return (v && v.videoHeight) ? (v.videoWidth / v.videoHeight) : (16 / 9);
  }

  /* An anchor is either a joint ({j: landmarkIndex}) or a point fixed in the
     picture ({x, y} normalized). A joint anchor rides with the athlete, which
     is what makes a measurement worth storing at all; a fixed point is for the
     parts of a bike the pose model does not see. */
  function anchorXY(a, rec) {
    if (!a) return null;
    if (a.j != null) {
      var p = pointsAt(rec)[a.j];
      return p ? [p[0], p[1]] : null;
    }
    return [a.x, a.y];
  }

  // Normalized picture coords -> the square units every measurement uses.
  function toU(p) { return p ? [p[0] * aspect(), p[1]] : null; }

  // Normalized picture coords -> canvas CSS px.
  function toScreen(p) {
    var v = vid();
    if (!p || !v || !v.videoWidth) return null;
    return [view.x + p[0] * v.videoWidth * view.k, view.y + p[1] * v.videoHeight * view.k];
  }

  // Canvas CSS px -> normalized picture coords.
  function toPicture(sx, sy) {
    var v = vid();
    if (!v || !v.videoWidth) return null;
    return [(sx - view.x) / (v.videoWidth * view.k), (sy - view.y) / (v.videoHeight * view.k)];
  }

  function jointNear(sx, sy, rec) {
    var pts = pointsAt(rec), best = null, bd = SNAP_PX;
    Object.keys(pts).forEach(function (k) {
      var s = toScreen(pts[+k]); if (!s) return;
      var d = Math.hypot(s[0] - sx, s[1] - sy);
      if (d <= bd) { bd = d; best = +k; }
    });
    return best;
  }

  /* How many anchors each kind of object takes, and what it is called. */
  var NEEDS = { point: 1, ruler: 2, angle: 3, plumb: 1, level: 1, scale: 2 };
  var KIND_NAME = {
    point: 'Point', ruler: 'Distance', angle: 'Angle',
    plumb: 'Plumb', level: 'Level', scale: 'Scale',
  };

  function jointLabel(a) {
    if (!a || a.j == null) return 'free';
    return (WB.NAMES && WB.NAMES[a.j]) || ('joint ' + a.j);
  }

  function objName(o) {
    if (o.kind === 'angle') {
      return 'Angle at ' + jointLabel(o.pts[1]);
    }
    if (o.kind === 'ruler') {
      var axis = o.axis === 'h' ? ' (horizontal)' : o.axis === 'v' ? ' (vertical)' : '';
      return jointLabel(o.pts[0]) + ' → ' + jointLabel(o.pts[1]) + axis;
    }
    if (o.kind === 'point') return 'Point on ' + jointLabel(o.pts[0]);
    if (o.kind === 'scale') return 'Scale line';
    return KIND_NAME[o.kind] + ' at ' + jointLabel(o.pts[0]);
  }

  function scaleObj() {
    for (var i = 0; i < B.objs.length; i++) if (B.objs[i].kind === 'scale') return B.objs[i];
    return null;
  }

  /* Millimetres per u-unit, from the scale object on the frame it was drawn
     on, or null. The scale's own handles are deliberately NOT allowed to ride
     a joint: a scale that moved with the athlete would make every length on
     the board breathe with the pedal stroke. */
  function mmPerU() {
    var s = scaleObj();
    if (!s || !s.mm) return null;
    var a = toU(anchorXY(s.pts[0], s.rec || 0)), b = toU(anchorXY(s.pts[1], s.rec || 0));
    if (!a || !b) return null;
    var len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return len > 1e-6 ? (s.mm / len) : null;
  }

  /* The value of one object on one analyzed frame.
     {n, unit} with unit 'mm' | 'deg' | 'u', or null when the frame does not
     carry every joint the object is anchored to. 'u' means a length with no
     scale set: a real number, but not one anybody can read, so the inspector
     shows a dash and asks for a scale instead of inventing millimetres. */
  function objValue(o, rec) {
    var P = o.pts.map(function (a) { return toU(anchorXY(a, rec)); });
    if (P.some(function (p) { return !p; })) return null;
    if (o.kind === 'ruler' || o.kind === 'scale') {
      var dx = P[1][0] - P[0][0], dy = P[1][1] - P[0][1];
      var len = o.axis === 'h' ? Math.abs(dx) : o.axis === 'v' ? Math.abs(dy) : Math.hypot(dx, dy);
      var k = mmPerU();
      return k ? { n: len * k, unit: 'mm' } : { n: len, unit: 'u' };
    }
    if (o.kind === 'angle') {
      var ax = P[0][0] - P[1][0], ay = P[0][1] - P[1][1];
      var bx = P[2][0] - P[1][0], by = P[2][1] - P[1][1];
      var na = Math.hypot(ax, ay), nb = Math.hypot(bx, by);
      if (na < 1e-9 || nb < 1e-9) return null;
      var cos = Math.max(-1, Math.min(1, (ax * bx + ay * by) / (na * nb)));
      return { n: Math.acos(cos) * 180 / Math.PI, unit: 'deg' };
    }
    return null;   // point, plumb and level are marks and guides, not numbers
  }

  function fmtValue(val) {
    if (!val || val.n == null) return '—';
    if (val.unit === 'deg') return Math.round(val.n) + '°';
    if (val.unit === 'mm') return (val.n < 100 ? val.n.toFixed(1) : Math.round(val.n)) + ' mm';
    return '—';
  }

  /* The object's value across the whole clip. A measurement between two fixed
     points is the same on every frame, and saying "min = max = mean" about it
     would be noise, so ``varies`` says whether the spread is worth printing.
     The spread itself is the answer to detector jitter: the board shows the
     range over the strokes rather than one confident number (the same choice
     the knee band's steadiness made). */
  function objStats(o) {
    var vals = [], unit = null, i;
    for (i = 0; i < B.idx.length; i++) {
      var v = objValue(o, i);
      if (v && v.n != null) { vals.push(v.n); unit = v.unit; }
    }
    if (!vals.length) return null;
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    var sum = 0; for (i = 0; i < vals.length; i++) sum += vals[i];
    var anchored = o.pts.some(function (a) { return a && a.j != null; });
    return {
      unit: unit, min: lo, max: hi, mean: sum / vals.length, n: vals.length,
      varies: anchored && (hi - lo) > (unit === 'deg' ? 0.5 : 1e-4),
    };
  }

  /* ------------------------------------------------------- the undo stack */

  function snapshot() {
    return JSON.stringify({ objs: B.objs, seq: B.seq });
  }

  function restore(json) {
    var st = JSON.parse(json);
    B.objs = st.objs; B.seq = st.seq;
    if (B.sel && !B.objs.some(function (o) { return o.id === B.sel; })) B.sel = null;
  }

  /* Call BEFORE a change. Every operation on the board is a whole-state
     replacement, which is what makes undo a stack of snapshots rather than a
     pile of inverse operations. */
  function mark() {
    B.undo.push(snapshot());
    if (B.undo.length > UNDO_MAX) B.undo.shift();
    B.redo.length = 0;
  }

  function undo() {
    if (!B.undo.length) return;
    B.redo.push(snapshot());
    restore(B.undo.pop());
    afterChange();
  }

  function redo() {
    if (!B.redo.length) return;
    B.undo.push(snapshot());
    restore(B.redo.pop());
    afterChange();
  }

  function syncUndoButtons() {
    var u = el('wbUndo'), r = el('wbRedo');
    if (u) u.disabled = !B.undo.length;
    if (r) r.disabled = !B.redo.length;
  }

  function afterChange() {
    save();
    renderOwn(true);
    drawCurve();
    paint();
    syncUndoButtons();
  }

  /* --------------------------------------------------------- persistence */

  /* A draft in this browser, until W4 gives the board a saved session on the
     server. Per analysis, so two clips do not share a ruler. */
  function storeKey() {
    return B.entry && B.entry.id ? ('flapp_wb_' + B.entry.id) : null;
  }

  function save() {
    var k = storeKey(); if (!k) return;
    try {
      if (B.objs.length) localStorage.setItem(k, JSON.stringify({ v: 1, objs: B.objs, seq: B.seq }));
      else localStorage.removeItem(k);
    } catch (e) { /* private mode: the board still works, it just forgets */ }
  }

  function load() {
    var k = storeKey(); if (!k) return;
    try {
      var raw = localStorage.getItem(k);
      if (!raw) return;
      var st = JSON.parse(raw);
      if (st && st.v === 1 && Array.isArray(st.objs)) {
        B.objs = st.objs;
        B.seq = st.seq || (B.objs.length + 1);
      }
    } catch (e) { /* a draft that will not parse is no reason to refuse a board */ }
  }

  /* ------------------------------------------------------------- drawing */

  function fit() {
    var v = vid(), c = el('wbCanvas'), wrap = el('wbStage');
    if (!v || !c || !wrap) return;
    var rect = wrap.getBoundingClientRect();
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = Math.round(rect.width * dpr);
    c.height = Math.round(rect.height * dpr);
    c.style.width = rect.width + 'px';
    c.style.height = rect.height + 'px';
    c._dpr = dpr;
    if (!v.videoWidth) return;
    // Fit the picture inside the stage, centred. The video lays out at its
    // intrinsic size and is moved by a transform, so the width and height are
    // pinned here rather than left to whatever stylesheet rule finds a <video>
    // first.
    v.style.width = v.videoWidth + 'px';
    v.style.height = v.videoHeight + 'px';
    var ov = el('wbOverlayVideo');
    if (ov && ov.videoWidth) {
      ov.style.width = ov.videoWidth + 'px';
      ov.style.height = ov.videoHeight + 'px';
    }
    var k = Math.min(rect.width / v.videoWidth, rect.height / v.videoHeight);
    view.k = k;
    view.x = (rect.width - v.videoWidth * k) / 2;
    view.y = (rect.height - v.videoHeight * k) / 2;
    // applyTransform, not paint: the canvas and the video are moved by the
    // SAME numbers, and a fit that only repainted the canvas left the skeleton
    // scaled to a stage the picture was not in.
    applyTransform();
  }

  function applyTransform() {
    var v = vid(), o = el('wbOverlayVideo');
    if (v) {
      v.style.transformOrigin = '0 0';
      v.style.transform = 'translate(' + view.x + 'px,' + view.y + 'px) scale(' + view.k + ')';
    }
    // The annotated render is encoded at its own size (~1280 long edge, and
    // narrower still when the renderer follows the athlete with a window), so
    // it gets its own scale into the box the clip occupies. Handing it the
    // clip's scale drew it at two thirds the size, pinned to the corner.
    if (o && v && o.videoWidth && v.videoWidth) {
      var bw = v.videoWidth * view.k, bh = v.videoHeight * view.k;
      var ko = Math.min(bw / o.videoWidth, bh / o.videoHeight);
      o.style.transformOrigin = '0 0';
      o.style.transform = 'translate(' + (view.x + (bw - o.videoWidth * ko) / 2) + 'px,'
        + (view.y + (bh - o.videoHeight * ko) / 2) + 'px) scale(' + ko + ')';
    }
    var z = el('wbZoom'); if (z) z.textContent = Math.round(view.k * 100) + '%';
    paint();
  }

  function zoomAt(cx, cy, factor) {
    var k2 = Math.max(MIN_K, Math.min(MAX_K, view.k * factor));
    if (k2 === view.k) return;
    // Keep the point under the cursor still.
    view.x = cx - (cx - view.x) * (k2 / view.k);
    view.y = cy - (cy - view.y) * (k2 / view.k);
    view.k = k2;
    applyTransform();
  }

  function paint() {
    var c = el('wbCanvas'), v = vid();
    if (!c || !v) return;
    var ctx = c.getContext('2d'), dpr = c._dpr || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, c.width / dpr, c.height / dpr);
    if (!v.videoWidth) return;
    // Nothing is drawn over the Annotated layer. That picture is Flapp's own
    // render, and it is not the frame these coordinates belong to: the
    // renderer may follow the athlete with a moving window (video_visualizer
    // ._plan_display_crop), so a ruler drawn in the clip's coordinates would
    // sit somewhere else on it and still look deliberate. The measurements
    // stay in the list on the right; the Clip layer is where they are drawn.
    if (B.layer === 'overlay') return;
    if (B.grid) paintGrid(ctx);
    if (B.skeleton) paintSkeleton(ctx);
    paintObjects(ctx, c.width / dpr, c.height / dpr);
    if (B.tool === 'joints') jedDrawGrips(ctx);
  }

  /* Drawn on the picture and clipped to it, so the grid zooms and pans with
     the clip the way Figma's does with the canvas: a cell covers the same part
     of the rider at any zoom. The step halves or doubles to keep a cell
     between 28 and 110 screen px, so it never becomes wallpaper at 6x or a
     single line at 0.3x. Glow then ink, as everything else here: a hairline
     that reads over a white wall and over a black skinsuit alike. */
  function paintGrid(ctx) {
    var v = vid();
    if (!v || !v.videoWidth) return;
    var w = v.videoWidth * view.k, h = v.videoHeight * view.k;
    var step = w / 16;
    while (step > 110) step /= 2;
    while (step < 28) step *= 2;
    ctx.save();
    ctx.beginPath(); ctx.rect(view.x, view.y, w, h); ctx.clip();
    [[2.2, 'rgba(0,0,0,.18)'], [1, 'rgba(255,255,255,.26)']].forEach(function (pair) {
      ctx.lineWidth = pair[0]; ctx.strokeStyle = pair[1];
      ctx.beginPath();
      for (var x = view.x; x <= view.x + w + 0.5; x += step) {
        ctx.moveTo(x, view.y); ctx.lineTo(x, view.y + h);
      }
      for (var y = view.y; y <= view.y + h + 0.5; y += step) {
        ctx.moveTo(view.x, y); ctx.lineTo(view.x + w, y);
      }
      ctx.stroke();
    });
    ctx.restore();
  }

  function paintSkeleton(ctx) {
    var pts = pointsAt(B.curRec);
    var P = function (i) { return toScreen(pts[i]); };
    // The timeline carries the near side's bone list; the host's table is the
    // same drawing, and this way the board cannot disagree with the server
    // about which side was filmed.
    var bones = (B.tl && B.tl.bones) || WB.BONES[B.side] || [];
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    // Drawn at a constant SCREEN size, not scaled with the zoom. Scaling it
    // was the first thing tried and it defeats the purpose of zooming: at 6x
    // the bones are 16 px wide and cover the joint you zoomed in to look at.
    // Every drawing tool keeps its annotations at screen size for this reason.
    // Two passes, glow then ink, the same as the overlay and the joint editor.
    [[6, WB.OV.glow], [2.2, WB.OV.skel]].forEach(function (pair) {
      ctx.lineWidth = pair[0]; ctx.strokeStyle = pair[1];
      ctx.beginPath();
      bones.forEach(function (b) {
        var A = P(b[0]), Bp = P(b[1]);
        if (A && Bp) { ctx.moveTo(A[0], A[1]); ctx.lineTo(Bp[0], Bp[1]); }
      });
      ctx.stroke();
    });
    Object.keys(pts).forEach(function (i) {
      var p = P(+i); if (!p) return;
      ctx.beginPath(); ctx.arc(p[0], p[1], 3.4, 0, Math.PI * 2);
      ctx.fillStyle = WB.OV.skel; ctx.fill();
      ctx.lineWidth = 1.2; ctx.strokeStyle = WB.OV.ink; ctx.stroke();
    });
  }

  /* The fitter's layer, drawn at constant screen size for the same reason the
     skeleton is: these are annotations on a picture, not parts of it. */
  function paintObjects(ctx, W, H) {
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.font = '12px ' + (WB.ST.mono || 'ui-monospace, monospace');
    ctx.textBaseline = 'middle';

    B.objs.forEach(function (o) { drawObject(ctx, o, W, H, o.id === B.sel); });

    // The object being placed, with the vertices already down and a rubber
    // line to the cursor.
    if (B.pend) {
      var ghost = { kind: B.pend.kind, pts: B.pend.pts.slice(), axis: B.pend.axis, mm: 0, id: 0 };
      if (B.pend.at) ghost.pts.push({ x: B.pend.at[0], y: B.pend.at[1] });
      drawObject(ctx, ghost, W, H, true, true);
    }
  }

  function drawObject(ctx, o, W, H, selected, ghost) {
    var S = o.pts.map(function (a) { return toScreen(anchorXY(a, B.curRec)); });
    if (S.some(function (p) { return !p; })) return;   // a joint this frame lost
    var ink = selected ? WB.OV.accent : (WB.OV.label || WB.OV.ink);
    var wide = selected ? 2.4 : 1.8;

    function line(a, b, dash) {
      ctx.save();
      if (dash) ctx.setLineDash(dash);
      ctx.lineWidth = 5; ctx.strokeStyle = WB.OV.glow;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      ctx.lineWidth = wide; ctx.strokeStyle = ink;
      ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      ctx.restore();
    }

    if (o.kind === 'plumb') line([S[0][0], 0], [S[0][0], H], [6, 5]);
    if (o.kind === 'level') line([0, S[0][1]], [W, S[0][1]], [6, 5]);

    if ((o.kind === 'ruler' || o.kind === 'scale') && S.length === 2) {
      var a = S[0], b = S[1];
      // An axis-locked ruler measures one component, so it draws the part it
      // measures solid and the rest as a thin leg: the picture says which
      // number you are reading.
      if (o.axis === 'h') {
        line(a, [b[0], a[1]]);
        line([b[0], a[1]], b, [3, 4]);
      } else if (o.axis === 'v') {
        line(a, [a[0], b[1]]);
        line([a[0], b[1]], b, [3, 4]);
      } else {
        line(a, b, o.kind === 'scale' ? [8, 4] : null);
      }
    }

    if (o.kind === 'angle' && S.length === 3) {
      line(S[1], S[0]); line(S[1], S[2]);
      var r = 26;
      var a1 = Math.atan2(S[0][1] - S[1][1], S[0][0] - S[1][0]);
      var a2 = Math.atan2(S[2][1] - S[1][1], S[2][0] - S[1][0]);
      var d = a2 - a1;
      while (d > Math.PI) d -= 2 * Math.PI;
      while (d < -Math.PI) d += 2 * Math.PI;
      ctx.save();
      ctx.lineWidth = 1.4; ctx.strokeStyle = ink;
      ctx.beginPath(); ctx.arc(S[1][0], S[1][1], r, a1, a1 + d, d < 0); ctx.stroke();
      ctx.restore();
    }

    // Handles. A ring means the handle is anchored to a joint and rides with
    // the athlete; a plain dot means it stays where it was put.
    S.forEach(function (p, i) {
      var anchored = o.pts[i] && o.pts[i].j != null;
      ctx.beginPath(); ctx.arc(p[0], p[1], HANDLE_PX, 0, Math.PI * 2);
      ctx.fillStyle = ink; ctx.fill();
      ctx.lineWidth = 1.4; ctx.strokeStyle = WB.OV.ink; ctx.stroke();
      if (anchored) {
        ctx.beginPath(); ctx.arc(p[0], p[1], HANDLE_PX + 3.5, 0, Math.PI * 2);
        ctx.lineWidth = 1.4; ctx.strokeStyle = ink; ctx.stroke();
      }
    });

    if (ghost) return;
    var val = objValue(o, B.curRec);
    if (val && val.n != null && val.unit !== 'u') {
      var at = o.kind === 'angle' ? S[1] : [(S[0][0] + S[S.length - 1][0]) / 2, (S[0][1] + S[S.length - 1][1]) / 2];
      label(ctx, fmtValue(val), at[0] + 10, at[1] - 12, ink);
    } else if (o.kind === 'scale' && !o.mm) {
      label(ctx, 'set its length →', S[1][0] + 10, S[1][1] - 12, ink);
    }
  }

  function label(ctx, text, x, y, ink) {
    var w = ctx.measureText(text).width;
    ctx.save();
    // A plate, not the band halo: halo is a light wash for a chart and would
    // leave this unreadable over a bright jersey.
    ctx.fillStyle = 'rgba(0,0,0,.55)';
    ctx.fillRect(x - 4, y - 9, w + 8, 18);
    ctx.fillStyle = ink;
    ctx.fillText(text, x, y);
    ctx.restore();
  }

  /* ------------------------------------------------------------ playback */

  function show(rec, opts) {
    opts = opts || {};
    if (!B.idx.length) return;
    B.curRec = Math.max(0, Math.min(B.idx.length - 1, rec));
    B.cur = B.idx[B.curRec];
    var v = vid();
    if (!opts.fromVideo) v.currentTime = (B.cur + 0.5) / B.fps;
    syncOverlay();
    var sc = el('wbScrub'); if (sc) sc.value = String(B.curRec);
    var fr = el('wbFrame');
    if (fr) {
      var ev = eventAt(B.curRec);
      fr.textContent = 'frame ' + B.cur + ' · ' + (B.cur / B.fps).toFixed(2) + ' s'
        + (ev ? ' · ' + (EVENT_WORD[ev] || ev) : '');
      fr.classList.toggle('is-event', !!ev);
    }
    renderInspector();
    renderOwn();
    drawCurve();
    paint();
  }

  function step(d) { pause(); show(B.curRec + d); }

  function pause() {
    var v = vid(); B.playing = false;
    if (!v.paused) v.pause();
    var b = el('wbPlay'); if (b) b.textContent = 'Play';
    syncOverlay();
  }

  function togglePlay() {
    var v = vid();
    if (v.paused) {
      v.playbackRate = B.speed; B.playing = true;
      v.play().catch(function () {});
      el('wbPlay').textContent = 'Pause';
      syncOverlay();
    } else pause();
  }

  /* The Annotated layer is a SECOND video — Flapp's render, laid over the
     clip, which is hidden under it. It has no clock of its own: the measured
     clip is the clock and this puts the render on the same moment.
     Without it the picture froze the instant Play was pressed while the frame
     counter, the curve and every reading went on running underneath, so the
     board sat there measuring a frame nobody could see. */
  function syncOverlay() {
    var v = vid(), o = el('wbOverlayVideo');
    if (!o || !o.src || B.layer !== 'overlay' || !v) return;
    if (v.paused) {
      if (!o.paused) o.pause();
      // Stopped is where a fitter reads numbers off the picture, so the two
      // are put on the same frame exactly rather than near enough.
      if (Math.abs(o.currentTime - v.currentTime) > 0.004) {
        try { o.currentTime = v.currentTime; } catch (e) { /* not seekable yet */ }
      }
      return;
    }
    o.playbackRate = v.playbackRate;
    if (o.paused) {
      try { o.currentTime = v.currentTime; } catch (e) { /* not seekable yet */ }
      o.play().catch(function () {});
    } else if (Math.abs(o.currentTime - v.currentTime) > OVERLAY_DRIFT_S) {
      try { o.currentTime = v.currentTime; } catch (e) { /* not seekable yet */ }
    }
  }

  /* The video tells us which frame is on screen; everything else follows it. */
  function syncFromVideo() {
    var v = vid();
    if (!B.idx.length) return;
    var f = Math.floor(v.currentTime * B.fps);
    var rec = nearestRec(f);
    if (rec !== B.curRec) show(rec, { fromVideo: true });
  }

  function loopRvfc() {
    var v = vid();
    if (!v.requestVideoFrameCallback) return;
    B.rvfc = v.requestVideoFrameCallback(function () {
      if (!B.open) return;
      syncFromVideo();
      loopRvfc();
    });
  }


  /* ------------------------------------------------------ W3: the readings */

  function position() {
    return (B.entry && B.entry.position) || (B.tl && B.tl.position) || 'road_hoods';
  }

  /* The fitter's own ranges live on their profile, not on the clip: a fitter
     reads every client against the same numbers, and a range retyped per clip
     is a range that drifts. */
  async function bandsLoad() {
    if (B.bandsLoaded) return;
    try {
      var r = await fetch(WB.api() + '/me/coach/bands', { headers: WB.authHeaders() });
      if (r.ok) {
        var j = await r.json();
        B.bands = j.bands || {};
        B.bandAuthor = j.author || '';
      }
    } catch (e) { /* the board works on Flapp's bands alone */ }
    B.bandsLoaded = true;
  }

  async function bandsSave() {
    try {
      var r = await fetch(WB.api() + '/me/coach/bands', {
        method: 'PUT',
        headers: WB.authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ bands: B.bands }),
      });
      if (!r.ok) {
        var j = await r.json().catch(function () { return {}; });
        WB.toast && WB.toast(j.detail || 'Your range could not be saved.');
        return false;
      }
      return true;
    } catch (e) {
      WB.toast && WB.toast('Your range could not be saved: no connection.');
      return false;
    }
  }

  /* The fitter's band for a reading on this position, or null. */
  function mine(m) {
    if (!m || !m.field) return null;
    var byPos = B.bands[position()];
    var b = byPos && byPos[m.field];
    return (b && b.length === 2) ? b : null;
  }

  // What the board grades against: the fitter's range when they have set one.
  function effBand(m) { return mine(m) || m.band || null; }

  function setMine(m, lo, hi) {
    var pos = position();
    if (!m.field) return;
    if (!B.bands[pos]) B.bands[pos] = {};
    if (lo == null) delete B.bands[pos][m.field];
    else B.bands[pos][m.field] = [lo, hi];
    if (!Object.keys(B.bands[pos]).length) delete B.bands[pos];
    bandsSave().then(function (ok) {
      if (ok) {
        WB.track('workbench_band_set', { reading: m.field, position: pos, cleared: lo == null });
      }
    });
    renderInspector(); drawCurve(); paint();
  }

  /* ---------------------------------------------------------- inspector */

  /* Whether a per-frame value may be coloured against its band at all.

     ``at`` says where the band applies: the bike knee band is a statement
     about the BOTTOM of the stroke and the hip band about the TOP, and a
     whole-curve grade against a BDC band reads red all stroke (the player
     learned this on 2026-09-18). "mean" bands are about the whole clip. In all
     three cases the frame value is shown and NOT graded, and the table says
     where the band belongs instead. */
  function bandStatus(m, val, rec) {
    var band = effBand(m);
    if (val == null || !band || band.length !== 2) return '';
    // A "mean" band is about the whole clip and is never a verdict on one
    // frame. A "bdc"/"tdc" band is a verdict on exactly those frames -- so it
    // grades there and nowhere else, which is also where the fitter is
    // looking.
    if (m.at === 'mean') return 'shown';
    if (m.at && eventAt(rec) !== m.at) return 'shown';
    return (val >= band[0] && val <= band[1]) ? 'in' : 'out';
  }

  var AT_LABEL = { bdc: 'at the bottom', tdc: 'at the top', mean: 'on the mean' };

  function esc(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function bandText(b) {
    return b && b.length === 2 ? (fmtDeg(b[0]) + '\u2013' + fmtDeg(b[1]) + '\u00b0') : '\u2014';
  }

  function fmtDeg(v) { return (Math.round(v * 10) / 10).toString(); }

  /* One row of the readings table. ``m`` is a timeline metric (with a band)
     or an ungraded reading (without one); both can carry the fitter's. */
  function readingRow(m, graded) {
    var v = seriesAt(m.key, B.curRec);
    var own = mine(m);
    var st = bandStatus(m, v, B.curRec);
    var band;
    if (own) {
      // The fitter's range is the one being graded against, so it reads
      // first -- and Flapp's stays underneath, because a range that quietly
      // replaced the standard would be indistinguishable from the standard.
      band = '<b>' + bandText(own) + '</b> <span class="wb-mine">yours</span>';
    } else if (graded) {
      band = bandText(m.band);
    } else {
      band = '<span class="wb-ungraded">not graded</span>';
    }
    if (m.at && AT_LABEL[m.at] && (own || graded)) {
      band += ' <span class="wb-at">' + AT_LABEL[m.at] + '</span>';
    }
    if (own && graded) {
      band += ' <span class="wb-at">Flapp ' + bandText(m.band) + '</span>';
    }
    var sel = (B.metric === m.key) ? ' is-sel' : '';
    var open = (B.openRow === m.key);
    return '<tr class="wb-row' + sel + '" data-key="' + m.key + '">' +
      '<td class="wb-nm">' + esc(m.name || m.key) + '</td>' +
      '<td class="wb-val" data-st="' + st + '">' + (v == null ? '\u2014' : Math.round(v) + '\u00b0') + '</td>' +
      '<td class="wb-band">' + band +
        ' <button type="button" class="wb-what" data-det="' + m.key + '" aria-expanded="'
        + (open ? 'true' : 'false') + '" aria-label="Where this range comes from">?</button>' +
      '</td></tr>' +
      (open ? detailRow(m, graded) : '');
  }

  /* Under an opened row: where Flapp's range comes from, and the fitter's own
     range for this reading on this position. */
  function detailRow(m, graded) {
    var own = mine(m);
    var ev = B.evHtml[m.key];
    var why;
    if (!graded) {
      why = '<p class="wb-why wb-why-t">No study has measured this angle in this position, '
        + 'so Flapp shows the reading and does not grade it. Your own range grades it.</p>';
    } else if (ev === undefined) {
      why = '<p class="wb-why wb-why-t">Looking up the studies\u2026</p>';
    } else if (ev === null) {
      why = '<p class="wb-why wb-why-t">Flapp\u2019s range for this reading: ' + bandText(m.band)
        + '. No study we can link sets it.</p>';
    } else {
      why = ev;
    }
    var lo = own ? own[0] : '', hi = own ? own[1] : '';
    // The fitter's own range first, the studies under it. The other way
    // round, a reading with five citations pushed the two input boxes off
    // the bottom of the screen -- the one thing they opened the panel to do.
    return '<tr class="wb-det"><td colspan="3"><div class="wb-detbox">' +
      '<div class="wb-ownband">' +
        '<span class="wb-ownlab">Your range</span>' +
        '<input type="number" class="wb-bin" data-lo="' + m.key + '" value="' + lo + '" step="0.5" min="0" max="200" inputmode="decimal">' +
        '<span>\u2013</span>' +
        '<input type="number" class="wb-bin" data-hi="' + m.key + '" value="' + hi + '" step="0.5" min="0" max="200" inputmode="decimal">' +
        '<span>\u00b0</span>' +
        '<button type="button" class="btn btn-sm" data-setband="' + m.key + '">Set</button>' +
        (own ? '<button type="button" class="btn btn-ghost btn-sm" data-clearband="' + m.key + '">Clear</button>' : '') +
      '</div>' +
      '<p class="wb-hint">Yours, on every ' + esc(POSITION_WORD[position()] || position())
        + ' clip you open. The athlete\u2019s report keeps Flapp\u2019s range beside it, under your name.</p>' +
      why +
      '</div></td></tr>';
  }

  var POSITION_WORD = {
    road_hoods: 'road (hoods)', road_drops: 'road (drops)',
    tt_aero: 'time trial', triathlon: 'triathlon', casual: 'casual',
  };

  /* All the readings of this analysis: the ones Flapp grades, then the ones
     it measures and does not. */
  function allReadings() {
    var g = ((B.tl && B.tl.metrics) || []).map(function (m) { return { m: m, graded: true }; });
    var u = ((B.tl && B.tl.ungraded) || []).map(function (m) { return { m: m, graded: false }; });
    return g.concat(u);
  }

  function findReading(key) {
    var all = allReadings();
    for (var i = 0; i < all.length; i++) if (all[i].m.key === key) return all[i];
    return null;
  }

  function renderInspector() {
    var host = el('wbMetrics'); if (!host) return;
    var all = allReadings();
    if (!all.length) {
      host.innerHTML = '<p class="wb-empty">This analysis carries no per-frame series.</p>';
      return;
    }
    host.innerHTML = '<table class="wb-tbl"><thead><tr><th>Joint</th><th>At this frame</th><th>Range</th></tr></thead><tbody>'
      + all.map(function (r) { return readingRow(r.m, r.graded); }).join('')
      + '</tbody></table>';

    host.querySelectorAll('.wb-row').forEach(function (tr) {
      tr.addEventListener('click', function (e) {
        if (e.target && (e.target.dataset.det || e.target.classList.contains('wb-bin'))) return;
        B.metric = tr.dataset.key; B.sel = null;
        renderInspector(); renderOwn(true); drawCurve(); paint();
      });
    });
    host.querySelectorAll('[data-det]').forEach(function (b) {
      b.addEventListener('click', function (e) {
        e.stopPropagation();
        var key = b.dataset.det;
        B.openRow = (B.openRow === key) ? null : key;
        renderInspector();
        if (B.openRow) loadEvidence(key);
      });
    });
    host.querySelectorAll('[data-setband]').forEach(function (b) {
      b.addEventListener('click', function (e) {
        e.stopPropagation();
        var key = b.dataset.setband, r = findReading(key); if (!r) return;
        var lo = parseFloat((host.querySelector('[data-lo="' + key + '"]') || {}).value);
        var hi = parseFloat((host.querySelector('[data-hi="' + key + '"]') || {}).value);
        if (!isFinite(lo) || !isFinite(hi) || hi - lo < 1) {
          WB.toast && WB.toast('A range needs a low and a high, at least a degree apart.');
          return;
        }
        setMine(r.m, lo, hi);
      });
    });
    host.querySelectorAll('[data-clearband]').forEach(function (b) {
      b.addEventListener('click', function (e) {
        e.stopPropagation();
        var r = findReading(b.dataset.clearband);
        if (r) setMine(r.m, null, null);
      });
    });
  }

  /* The studies behind Flapp's range, from the app's own catalogue. Fetched
     once per reading and kept, because the table redraws on every frame. */
  async function loadEvidence(key) {
    if (B.evHtml[key] !== undefined) return;
    var r = findReading(key);
    if (!r || !r.graded || !r.m.field || !WB.evidence) { B.evHtml[key] = null; renderInspector(); return; }
    var ev = null;
    try {
      ev = await WB.evidence('bike', position(), r.m.field, r.m.band[0], r.m.band[1]);
    } catch (e) { ev = null; }
    // evRow draws a <tr>; here it goes inside one, so the cell is unwrapped.
    if (ev && WB.evRow) {
      var html = WB.evRow(ev, 'wbev_' + key, 3);
      var inner = html.indexOf('<div class="ev">');
      B.evHtml[key] = inner < 0 ? null : html.slice(inner, html.lastIndexOf('</div></td></tr>') + 6);
    } else {
      B.evHtml[key] = null;
    }
    renderInspector();
  }

  /* The fitter's own list: what each object reads here, and what it did over
     the whole clip.

     Every frame change calls this, so the table is REBUILT only when the
     objects changed: the spread column walks all 570 frames per object, and
     doing that (plus an innerHTML) sixty times a second is exactly how a board
     starts to feel heavy. Otherwise only the per-frame cells are patched. */
  function ownSig() {
    return JSON.stringify(B.objs.map(function (o) {
      return [o.id, o.kind, o.axis, o.mm, o.pts];
    })) + '|' + B.sel + '|' + aspect();
  }

  function patchOwn(host) {
    host.querySelectorAll('.wb-row').forEach(function (tr) {
      var o = findObj(+tr.dataset.id); if (!o) return;
      var cell = tr.querySelector('.wb-val');
      if (cell) cell.textContent = (o.kind === 'scale') ? '—' : fmtValue(objValue(o, B.curRec));
    });
  }

  function renderOwn(force) {
    var host = el('wbOwn'); if (!host) return;
    var sig = ownSig();
    if (!force && sig === B._ownSig && host.querySelector('.wb-row')) { patchOwn(host); return; }
    B._ownSig = sig;
    var row = el('wbScaleRow'), sc = scaleObj();
    if (row) row.classList.toggle('hidden', !sc);
    var mmIn = el('wbScaleMm');
    if (mmIn && sc && document.activeElement !== mmIn) mmIn.value = sc.mm ? String(sc.mm) : '';

    if (!B.objs.length) {
      host.innerHTML = '<p class="wb-empty">Nothing measured yet. Pick a tool on the left and click the picture: '
        + 'a click on a joint rides with it, a click anywhere else stays put.</p>';
      return;
    }
    var needScale = !mmPerU() && B.objs.some(function (o) { return o.kind === 'ruler'; });
    var rows = B.objs.map(function (o) {
      var val = objValue(o, B.curRec);
      var st = objStats(o);
      var spread = '—';
      if (o.kind === 'scale') spread = o.mm ? (o.mm + ' mm') : 'set its length';
      else if (st && st.varies) {
        spread = fmtValue({ n: st.min, unit: st.unit }) + '–' + fmtValue({ n: st.max, unit: st.unit });
      } else if (st && val && val.unit !== 'u') spread = 'steady';
      return '<tr class="wb-row' + (B.sel === o.id ? ' is-sel' : '') + '" data-id="' + o.id + '">' +
        '<td class="wb-nm">' + esc(objName(o)) + '</td>' +
        '<td class="wb-val">' + (o.kind === 'scale' ? '—' : fmtValue(val)) + '</td>' +
        '<td class="wb-band">' + spread + '</td>' +
        '<td class="wb-del"><button type="button" class="wb-x" data-del="' + o.id + '" aria-label="Delete">×</button></td></tr>';
    }).join('');
    host.innerHTML = '<table class="wb-tbl"><thead><tr><th>Measurement</th><th>Here</th><th>Over the clip</th><th></th></tr></thead><tbody>'
      + rows + '</tbody></table>'
      + (needScale ? '<p class="wb-hint">Distances read in millimetres once the Scale tool has a line with a known length.</p>' : '');
    host.querySelectorAll('.wb-row').forEach(function (tr) {
      tr.addEventListener('click', function (e) {
        if (e.target && e.target.dataset.del) return;
        B.sel = +tr.dataset.id; B.metric = null;
        renderInspector(); renderOwn(true); drawCurve(); paint();
      });
    });
    host.querySelectorAll('.wb-x').forEach(function (b) {
      b.addEventListener('click', function (e) { e.stopPropagation(); remove(+b.dataset.del); });
    });
  }

  function remove(id) {
    mark();
    B.objs = B.objs.filter(function (o) { return o.id !== id; });
    if (B.sel === id) B.sel = null;
    afterChange();
  }

  /* What the curve under the video is showing: the selected measurement of the
     fitter's own, else the selected analysis metric. */
  function curveSource() {
    if (B.sel) {
      var o = null;
      for (var i = 0; i < B.objs.length; i++) if (B.objs[i].id === B.sel) o = B.objs[i];
      if (o && (o.kind === 'angle' || o.kind === 'ruler')) {
        var vals = [], any = false;
        for (var k = 0; k < B.idx.length; k++) {
          var v = objValue(o, k);
          var n = v ? v.n : null;
          if (n != null) any = true;
          vals.push(n);
        }
        // A ruler with no scale still has a shape worth seeing, and the label
        // says the number is not readable yet.
        if (any) {
          var unscaled = o.kind === 'ruler' && !mmPerU();
          return {
            vals: vals, band: null, at: null,
            name: objName(o) + (unscaled ? ' · set a scale for millimetres' : ''),
          };
        }
      }
      // Nothing to plot for this one (the scale line, a point, a guide): the
      // analysis metric keeps the graph honest rather than empty.
    }
    var key = B.metric || ((B.tl && B.tl.metrics && B.tl.metrics[0]) || {}).key;
    var s = key && B.tl && B.tl.series && B.tl.series[key];
    if (!s || !s.length) return null;
    var r = findReading(key);
    var m = r ? r.m : {};
    // The shaded band is the one being graded against, so a fitter sees their
    // own range under the curve rather than ours.
    var own = mine(m);
    return {
      vals: s, band: effBand(m), at: m.at,
      name: (m.name || key) + (own ? ' · your range' : ''),
    };
  }

  /* The selected measurement over time, under the video. For an analysis
     metric this is the same series the report's player draws, so the curve
     here and the number there are one signal. */
  function drawCurve() {
    var c = el('wbCurve'); if (!c) return;
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var rect = c.getBoundingClientRect();
    c.width = Math.round(rect.width * dpr); c.height = Math.round(rect.height * dpr);
    var ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);
    var lab = el('wbCurveLabel');
    var src = curveSource();
    if (lab) lab.textContent = src ? src.name : '';
    if (!src) return;
    var s = src.vals, m = { band: src.band, at: src.at };
    var vals = s.filter(function (v) { return typeof v === 'number'; });
    if (!vals.length) return;
    var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    if (m.band && m.band.length === 2) { lo = Math.min(lo, m.band[0]); hi = Math.max(hi, m.band[1]); }
    var pad = Math.max(2, (hi - lo) * 0.1); lo -= pad; hi += pad;
    var X = function (i) { return (i / Math.max(1, s.length - 1)) * (W - 8) + 4; };
    var Y = function (v) { return H - 6 - ((v - lo) / Math.max(1e-6, hi - lo)) * (H - 12); };
    if (m.band && m.band.length === 2) {
      ctx.fillStyle = WB.OV.halo || 'rgba(120,160,255,.14)';
      ctx.fillRect(4, Y(m.band[1]), W - 8, Math.max(1, Y(m.band[0]) - Y(m.band[1])));
    }
    ctx.strokeStyle = B.sel ? WB.OV.accent : WB.OV.skel; ctx.lineWidth = 1.6; ctx.beginPath();
    var started = false;
    for (var i = 0; i < s.length; i++) {
      var v = s[i];
      if (typeof v !== 'number') { started = false; continue; }
      if (!started) { ctx.moveTo(X(i), Y(v)); started = true; } else ctx.lineTo(X(i), Y(v));
    }
    ctx.stroke();
    // The events, and -- for a band that applies at one of them -- the graded
    // dot there. Same drawing as the report's player: ink for the curve, a
    // verdict only where there is one to give.
    B.events.forEach(function (e) {
      var x = X(e.k);
      ctx.strokeStyle = WB.OV.inkFaint || WB.OV.ink; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x, H - 4); ctx.lineTo(x, H - 10); ctx.stroke();
      if (m.at && e.kind === m.at) {
        var val = s[e.k];
        if (typeof val !== 'number') return;
        var ok = m.band && val >= m.band[0] && val <= m.band[1];
        ctx.beginPath(); ctx.arc(x, Y(val), 3, 0, Math.PI * 2);
        ctx.fillStyle = ok ? (WB.ST.good || WB.OV.skel) : (WB.ST.bad || WB.OV.accent);
        ctx.fill();
      }
    });
    // where we are
    ctx.strokeStyle = WB.OV.accent; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(X(B.curRec), 2); ctx.lineTo(X(B.curRec), H - 2); ctx.stroke();
  }

  /* --------------------------------------------------------------- tools */

  /* Photoshop's hover card. The rail has room for one word, and one word is
     not the tool: "Plumb" and "Level" mean nothing until someone says what
     they leave on the picture. Shown on hover and on keyboard focus; where
     there is no hover at all, picking a tool shows its card for a moment
     instead, which is the only way a touch screen can be told. */
  var COARSE = !!(window.matchMedia && window.matchMedia('(hover: none)').matches);
  var tipTimer = 0;

  function showTip(b) {
    var t = el('wbTip');
    if (!t || !b || !b.dataset.tip) return;
    t.querySelector('.wb-tip-h').textContent = b.dataset.tipTitle || (b.textContent || '').trim();
    t.querySelector('.wb-tip-b').textContent = b.dataset.tip;
    t.hidden = false;
    // Measured once it is on the screen, so a card that would hang off the
    // right edge goes to the left of the rail instead.
    var r = b.getBoundingClientRect(), tr = t.getBoundingClientRect();
    var left = r.right + 10, top = r.top;
    if (left + tr.width > window.innerWidth - 8) left = Math.max(8, r.left - tr.width - 10);
    if (top + tr.height > window.innerHeight - 8) top = Math.max(8, window.innerHeight - tr.height - 8);
    t.style.left = left + 'px'; t.style.top = top + 'px';
  }

  function hideTip() {
    clearTimeout(tipTimer); tipTimer = 0;
    var t = el('wbTip'); if (t) t.hidden = true;
  }

  function setTool(name) {
    B.tool = name;
    B.pend = null;
    var rail = el('wbTools');
    if (rail) {
      rail.querySelectorAll('.wb-tool').forEach(function (b) {
        b.classList.toggle('is-on', b.dataset.tool === name);
      });
    }
    var stage = el('wbStage');
    if (stage) stage.classList.toggle('is-drawing', name !== 'select' && name !== 'joints');
    if (stage) stage.classList.toggle('is-jointing', name === 'joints');
    jedStatus();
    if (name === 'joints') jedLoad();
    if (COARSE) {
      var b = rail && rail.querySelector('.wb-tool[data-tool="' + name + '"]');
      if (b) { showTip(b); clearTimeout(tipTimer); tipTimer = setTimeout(hideTip, 4500); }
    }
    paint();
  }

  /* An anchor from a click: the joint under it if there is one, otherwise the
     picture point itself. */
  function anchorAt(sx, sy, allowJoint) {
    var j = allowJoint ? jointNear(sx, sy, B.curRec) : null;
    if (j != null) return { j: j };
    var p = toPicture(sx, sy);
    return p ? { x: +p[0].toFixed(4), y: +p[1].toFixed(4) } : null;
  }

  function placeVertex(sx, sy, lock) {
    var kind = B.tool;
    // The scale's handles never ride a joint: see mmPerU.
    var a = anchorAt(sx, sy, kind !== 'scale');
    if (!a) return;
    if (!B.pend || B.pend.kind !== kind) B.pend = { kind: kind, pts: [], axis: null, at: null };
    // A held key on the second point measures one component only: Shift the
    // horizontal (knee over pedal), Alt the vertical (saddle to bar drop).
    // Deliberately NOT inferred from which delta is bigger -- the number a
    // fitter locks an axis for is usually the small one, so guessing picks
    // the wrong axis exactly when it matters.
    if (kind === 'ruler' && B.pend.pts.length === 1) {
      if (lock === 'h' || lock === 'v') B.pend.axis = lock;
    }
    B.pend.pts.push(a);
    if (B.pend.pts.length >= NEEDS[kind]) {
      mark();
      var o = { id: B.seq++, kind: kind, pts: B.pend.pts, axis: B.pend.axis, rec: B.curRec };
      if (kind === 'scale') {
        // One scale per board: a second one would make "millimetres" mean two
        // different things on the same picture.
        B.objs = B.objs.filter(function (x) { return x.kind !== 'scale'; });
        o.mm = 0;
      }
      B.objs.push(o);
      B.sel = o.id; B.metric = null;
      B.pend = null;
      afterChange();
      renderInspector();
      if (kind === 'scale') { var mi = el('wbScaleMm'); if (mi) { mi.focus(); mi.select && mi.select(); } }
      WB.track('workbench_measure', { kind: kind, anchored: o.pts.some(function (x) { return x.j != null; }) });
    } else {
      paint();
    }
  }

  /* The handle under the cursor, as {id, i}, or null. */
  function handleAt(sx, sy) {
    for (var n = B.objs.length - 1; n >= 0; n--) {
      var o = B.objs[n];
      for (var i = 0; i < o.pts.length; i++) {
        var s = toScreen(anchorXY(o.pts[i], B.curRec));
        if (s && Math.hypot(s[0] - sx, s[1] - sy) <= HIT_PX) return { id: o.id, i: i };
      }
    }
    return null;
  }

  function objAt(sx, sy) {
    for (var n = B.objs.length - 1; n >= 0; n--) {
      var o = B.objs[n];
      var S = o.pts.map(function (a) { return toScreen(anchorXY(a, B.curRec)); });
      if (S.some(function (p) { return !p; })) continue;
      if (o.kind === 'plumb' && Math.abs(sx - S[0][0]) <= HIT_PX) return o;
      if (o.kind === 'level' && Math.abs(sy - S[0][1]) <= HIT_PX) return o;
      for (var i = 0; i + 1 < S.length; i++) {
        if (segDist(sx, sy, S[i], S[i + 1]) <= HIT_PX) return o;
      }
      if (S.length === 1 && Math.hypot(sx - S[0][0], sy - S[0][1]) <= HIT_PX) return o;
    }
    return null;
  }

  function segDist(px, py, a, b) {
    var vx = b[0] - a[0], vy = b[1] - a[1];
    var len2 = vx * vx + vy * vy;
    var t = len2 ? Math.max(0, Math.min(1, ((px - a[0]) * vx + (py - a[1]) * vy) / len2)) : 0;
    return Math.hypot(px - (a[0] + t * vx), py - (a[1] + t * vy));
  }

  function findObj(id) {
    for (var i = 0; i < B.objs.length; i++) if (B.objs[i].id === id) return B.objs[i];
    return null;
  }


  /* ------------------------------------------------- W2: moving a joint */

  /* Which joints may be moved is the SERVER's list (corrections.py
     DRAGGABLE_LANDMARKS: the near side only, because the far side is not what
     the report reads), and so is how many rounds are left. Both arrive with
     /jobs/{id}/landmarks, the same call the athlete's editor makes -- the
     board is a second way in, not a second rulebook. */
  async function jedLoad() {
    var J = B.jed;
    if (J.loaded || !B.jobId) return;
    try {
      var r = await fetch(WB.jobUrl(B.jobId, 'landmarks'), { headers: WB.authHeaders() });
      var j = await r.json().catch(function () { return {}; });
      if (!r.ok) { jedStatus(j.detail || ('Could not load the points (HTTP ' + r.status + ').'), true); return; }
      J.draggable = j.draggable || [];
      J.rounds = j.rounds_left;
      J.existing = {};
      (j.corrections || []).forEach(function (c) { J.existing[c.landmark] = { dx: c.dx, dy: c.dy }; });
      J.loaded = true;
      jedStatus();
      paint();
    } catch (e) {
      jedStatus('Network error while loading the points.', true);
    }
  }

  function jedMovedNames() {
    return Object.keys(B.jed.pending).map(function (L) {
      return (WB.NAMES && WB.NAMES[L]) || ('joint ' + L);
    });
  }

  function jedStatus(msg, warn) {
    var J = B.jed, box = el('wbJoints');
    if (box) box.classList.toggle('hidden', B.tool !== 'joints');
    var moved = jedMovedNames();
    var st = el('wbJStatus');
    if (st) {
      st.textContent = msg || (moved.length
        ? moved.length + ' joint' + (moved.length > 1 ? 's' : '') + ' moved: ' + moved.join(', ')
          + '. Applies to every frame.'
        : (J.loaded ? 'Drag a joint to where it really is. Zoom in first.'
                    : 'Loading the measured points\u2026'));
      st.classList.toggle('warn', !!warn);
    }
    var ap = el('wbJApply');
    if (ap) ap.setAttribute('aria-disabled', String(!moved.length || J.busy));
    var rs = el('wbJReset');
    if (rs) rs.disabled = !moved.length || J.busy;
    var srv = el('wbJResetSrv');
    if (srv) srv.classList.toggle('hidden', !Object.keys(J.existing).length);
    var hint = el('wbJHint');
    if (hint) {
      hint.textContent = J.rounds == null ? ''
        : (J.rounds + ' round' + (J.rounds === 1 ? '' : 's') + ' of adjustment left on this clip. '
           + 'Only the filmed side counts. Ctrl+Z undoes your measurements, not these.');
    }
  }

  /* The nearest draggable joint to a point on the canvas, or -1. The grips
     are drawn bigger than a skeleton dot, so they catch from further out. */
  function jedNear(sx, sy) {
    var best = -1, bd = HIT_PX * 1.8, pts = pointsAt(B.curRec);
    B.jed.draggable.forEach(function (L) {
      var p = toScreen(pts[L]); if (!p) return;
      var d = Math.hypot(p[0] - sx, p[1] - sy);
      if (d < bd) { bd = d; best = L; }
    });
    return best;
  }

  function jedDrawGrips(ctx) {
    var J = B.jed, pts = pointsAt(B.curRec);
    J.draggable.forEach(function (L) {
      var p = toScreen(pts[L]); if (!p) return;
      var moved = !!(J.pending[L] || J.existing[L]);
      var r = J.drag === L ? 9 : 7;
      ctx.beginPath(); ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
      ctx.lineWidth = 2; ctx.strokeStyle = WB.OV.ink; ctx.stroke();
      ctx.beginPath(); ctx.arc(p[0], p[1], r * 0.5, 0, Math.PI * 2);
      ctx.fillStyle = moved ? WB.OV.accent : WB.OV.skel; ctx.fill();
      if (moved) {
        ctx.beginPath(); ctx.arc(p[0], p[1], r * 1.7, 0, Math.PI * 2);
        ctx.lineWidth = 1.5; ctx.strokeStyle = WB.OV.accent; ctx.stroke();
      }
    });
  }

  function jedClearPending() {
    B.jed.pending = {};
    jedStatus();
    renderOwn(true); drawCurve(); paint();
  }

  /* Everything the board shows is measured from the clip, so a re-measure
     reloads the board's own data rather than patching numbers in place. */
  async function jedReload() {
    try {
      var r = await fetch(WB.meUrl(B.entry, 'timeline'), { headers: WB.authHeaders() });
      var j = await r.json().catch(function () { return {}; });
      if (!r.ok || !j.timeline) return false;
      var ms = (j.timeline.metrics || []).slice().sort(function (a, b) {
        return (b.callout ? 1 : 0) - (a.callout ? 1 : 0);
      });
      j.timeline.metrics = ms;
      B.tl = j.timeline;
      B.events = (B.tl.events || []).filter(function (e) { return typeof e.k === 'number'; })
        .sort(function (a, b) { return a.k - b.k; });
      if (!B.metric && !B.sel) B.metric = (ms[0] || {}).key || null;
      return true;
    } catch (e) { return false; }
  }

  function jedPoll(t0, kind) {
    var J = B.jed;
    clearInterval(J.poll);
    J.poll = setInterval(async function () {
      try {
        var r = await fetch(WB.jobUrl(B.jobId), { headers: WB.authHeaders() });
        if (!r.ok) {
          if (r.status === 404 || r.status === 410) {
            clearInterval(J.poll); J.busy = false;
            jedStatus('We lost track of this analysis (the server may have restarted).', true);
          }
          return;
        }
        var j = await r.json();
        if (j.status === 'processing' || j.status === 'queued') {
          if (j.stage) jedStatus(j.stage);
          return;
        }
        clearInterval(J.poll); J.busy = false;
        if (j.recompute_error) { jedStatus(j.recompute_error, true); return; }
        J.existing = {};
        (j.corrections || []).forEach(function (c) { J.existing[c.landmark] = { dx: c.dx, dy: c.dy }; });
        J.pending = {};
        // The saved analysis has to take the new result BEFORE the timeline
        // is asked for: /me/analyses/{id}/timeline is built from the stored
        // row, so reading it first serves the measurement from before the
        // correction and the board quietly shows the old angles.
        if (WB.applyResult && B.entry && j.result) {
          var fresh = await WB.applyResult(B.entry, j.result);
          if (fresh) B.entry = fresh;
        }
        await jedReload();
        J.loaded = false;
        await jedLoad();
        jedStatus();
        renderInspector(); renderOwn(true); drawCurve(); paint();
        WB.track(kind === 'reset' ? 'joint_adjust_reset' : 'joint_adjust_applied',
                 { mode: 'workbench', n: (j.corrections || []).length,
                   seconds: Math.round((Date.now() - t0) / 1000) });
        WB.toast && WB.toast(kind === 'reset'
          ? 'Back to the automatic measurement.'
          : 'Clip re-measured with your adjustments.');
      } catch (e) { /* transient; keep polling */ }
    }, 2500);
  }

  async function jedApply() {
    var J = B.jed;
    if (J.busy) return;
    var fresh = Object.keys(J.pending).map(function (L) {
      return {
        landmark: +L,
        dx: Math.round(J.pending[L].dx * 1e6) / 1e6,
        dy: Math.round(J.pending[L].dy * 1e6) / 1e6,
        frame_idx: B.cur,
      };
    }).filter(function (c) { return c.dx || c.dy; });
    if (!fresh.length) return;
    J.busy = true;
    jedStatus('Measuring the clip again (about half a minute)\u2026');
    var t0 = Date.now();
    try {
      var r = await fetch(WB.jobUrl(B.jobId, 'corrections'), {
        method: 'POST',
        headers: WB.authHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ corrections: fresh }),
      });
      var j = await r.json().catch(function () { return {}; });
      if (!r.ok) {
        J.busy = false;
        jedStatus(j.detail || ('Re-measurement failed (HTTP ' + r.status + ').'), true);
        return;
      }
      var pw = j.plausibility_warnings || [];
      if (pw.length) jedStatus('Re-measuring\u2026 note: ' + pw[0].message, true);
      jedPoll(t0, 'apply');
    } catch (e) {
      J.busy = false;
      jedStatus('Network error. Check your connection and try again.', true);
    }
  }

  async function jedResetServer() {
    var J = B.jed;
    if (J.busy) return;
    J.busy = true;
    jedStatus('Restoring the automatic measurement\u2026');
    var t0 = Date.now();
    try {
      var r = await fetch(WB.jobUrl(B.jobId, 'corrections'), {
        method: 'DELETE', headers: WB.authHeaders(),
      });
      if (!r.ok) {
        var j = await r.json().catch(function () { return {}; });
        J.busy = false;
        jedStatus(j.detail || ('Could not restore it (HTTP ' + r.status + ').'), true);
        return;
      }
      J.pending = {};
      jedPoll(t0, 'reset');
    } catch (e) {
      J.busy = false;
      jedStatus('Network error. Check your connection and try again.', true);
    }
  }

  /* --------------------------------------------------------------- input */

  var TOOL_KEYS = {
    v: 'select', p: 'point', r: 'ruler', a: 'angle',
    l: 'plumb', h: 'level', c: 'scale', j: 'joints',
  };

  var bound = false;
  function bind() {
    if (bound) return; bound = true;
    var stage = el('wbStage'), v = vid();

    stage.addEventListener('wheel', function (e) {
      e.preventDefault();
      var r = stage.getBoundingClientRect();
      // Trackpad pinch arrives as ctrlKey + wheel; a plain wheel zooms too,
      // because this is a board and not a page.
      var f = Math.pow(0.998, e.deltaY * (e.ctrlKey ? 3 : 1));
      zoomAt(e.clientX - r.left, e.clientY - r.top, f);
    }, { passive: false });

    stage.addEventListener('pointerdown', function (e) {
      var r = stage.getBoundingClientRect();
      var sx = e.clientX - r.left, sy = e.clientY - r.top;
      // Pan: middle button, or space held. Those always pan, whatever tool is
      // up, so the fitter never has to put a tool down to move the picture.
      if (e.button === 1 || B.spaceDown) { startPan(e, stage); return; }
      if (e.button !== 0) return;
      if (B.tool === 'joints') {
        var L = jedNear(sx, sy);
        if (L < 0 || B.jed.busy) { startPan(e, stage); return; }
        pause();
        B.jed.drag = L;
        B.jed.from = { x: sx, y: sy, d: {
          dx: (B.jed.pending[L] || {}).dx || 0,
          dy: (B.jed.pending[L] || {}).dy || 0,
        } };
        stage.setPointerCapture(e.pointerId);
        paint();
        return;
      }
      if (B.tool !== 'select') {
        placeVertex(sx, sy, e.shiftKey ? 'h' : (e.altKey ? 'v' : null));
        return;
      }
      var h = handleAt(sx, sy);
      if (h) {
        mark();
        B.dragging = { kind: 'handle', id: h.id, i: h.i };
        B.sel = h.id; B.metric = null;
        stage.setPointerCapture(e.pointerId);
        renderInspector(); renderOwn(true); paint();
        return;
      }
      var o = objAt(sx, sy);
      if (o) {
        B.sel = o.id; B.metric = null;
        renderInspector(); renderOwn(true); drawCurve(); paint();
        return;
      }
      if (B.sel !== null) { B.sel = null; renderOwn(true); drawCurve(); paint(); }
      startPan(e, stage);
    });

    stage.addEventListener('pointermove', function (e) {
      var r = stage.getBoundingClientRect();
      var sx = e.clientX - r.left, sy = e.clientY - r.top;
      if (B.jed.drag >= 0) {
        // The offset is in normalized picture units, so it means the same
        // thing at any zoom and the server reads it the same as the
        // athlete's editor does.
        var vv = vid(), f = B.jed.from;
        B.jed.pending[B.jed.drag] = {
          dx: f.d.dx + (sx - f.x) / (vv.videoWidth * view.k),
          dy: f.d.dy + (sy - f.y) / (vv.videoHeight * view.k),
        };
        renderOwn(true); drawCurve(); paint();
        return;
      }
      if (B.pend) { B.pend.at = toPicture(sx, sy); paint(); }
      if (!B.dragging) return;
      if (B.dragging.kind === 'pan') {
        view.x = B.dragging.vx + (e.clientX - B.dragging.x);
        view.y = B.dragging.vy + (e.clientY - B.dragging.y);
        applyTransform();
        return;
      }
      var o = findObj(B.dragging.id); if (!o) return;
      // Dropped on a joint, a handle takes to riding that joint; dropped
      // anywhere else it stays where it was put. Not for a scale handle.
      o.pts[B.dragging.i] = anchorAt(sx, sy, o.kind !== 'scale');
      renderOwn(true); drawCurve(); paint();
    });

    ['pointerup', 'pointercancel'].forEach(function (ev) {
      stage.addEventListener(ev, function () {
        if (B.jed.drag >= 0) {
          var L = B.jed.drag, d = B.jed.pending[L];
          B.jed.drag = -1;
          // A grab that moved nothing is not a correction.
          if (d && Math.abs(d.dx) < 1e-6 && Math.abs(d.dy) < 1e-6) delete B.jed.pending[L];
          jedStatus(); paint();
          return;
        }
        var wasHandle = B.dragging && B.dragging.kind === 'handle';
        B.dragging = null;
        stage.classList.remove('is-panning');
        if (wasHandle) afterChange();
      });
    });

    el('wbScrub').addEventListener('input', function (e) { pause(); show(+e.target.value); });
    el('wbPrevEv').addEventListener('click', function () { jumpEvent(-1); });
    el('wbNextEv').addEventListener('click', function () { jumpEvent(1); });
    el('wbPrev').addEventListener('click', function () { step(-1); });
    el('wbNext').addEventListener('click', function () { step(1); });
    el('wbPlay').addEventListener('click', togglePlay);
    el('wbFitBtn').addEventListener('click', fit);
    el('wbUndo').addEventListener('click', undo);
    el('wbRedo').addEventListener('click', redo);
    el('wbJApply').addEventListener('click', function () {
      if (el('wbJApply').getAttribute('aria-disabled') === 'true') return;
      jedApply();
    });
    el('wbJReset').addEventListener('click', jedClearPending);
    el('wbJResetSrv').addEventListener('click', jedResetServer);
    el('wbTools').querySelectorAll('.wb-tool').forEach(function (b) {
      if (b.dataset.tool) b.addEventListener('click', function () { setTool(b.dataset.tool); });
      b.addEventListener('mouseenter', function () { if (!COARSE) showTip(b); });
      b.addEventListener('focus', function () { showTip(b); });
      b.addEventListener('mouseleave', hideTip);
      b.addEventListener('blur', hideTip);
    });
    el('wbScaleMm').addEventListener('focus', function () { B.mmSnap = snapshot(); });
    el('wbScaleMm').addEventListener('input', function (e) {
      var s = scaleObj(); if (!s) return;
      var mm = parseFloat(e.target.value);
      s.mm = (isFinite(mm) && mm > 0) ? mm : 0;
      save(); renderOwn(true); drawCurve(); paint();
    });
    el('wbScaleMm').addEventListener('change', function () {
      // The stack gets the state as it was when the field was entered: one
      // undo steps over the whole typed number, not over each keystroke.
      if (B.mmSnap && B.mmSnap !== snapshot()) {
        B.undo.push(B.mmSnap);
        if (B.undo.length > UNDO_MAX) B.undo.shift();
        B.redo.length = 0;
      }
      B.mmSnap = null;
      afterChange();
    });
    el('wbSpeed').addEventListener('change', function (e) {
      B.speed = +e.target.value; vid().playbackRate = B.speed; syncOverlay();
    });
    el('wbSkel').addEventListener('change', function (e) {
      B.skeleton = B.wantSkeleton = e.target.checked; paint();
    });
    el('wbGrid').addEventListener('change', function (e) { setGrid(e.target.checked); });
    el('wbLayer').addEventListener('change', function (e) { setLayer(e.target.value); });
    el('wbClose').addEventListener('click', close);

    v.addEventListener('loadedmetadata', function () { fit(); show(B.curRec); drawCurve(); });
    v.addEventListener('seeked', syncFromVideo);
    v.addEventListener('play', loopRvfc);
    v.addEventListener('pause', function () { paint(); });
    // The render is fetched on the first switch to Annotated, so the frame it
    // should be sitting on is only reachable once it has one.
    var ov = el('wbOverlayVideo');
    if (ov) ov.addEventListener('loadedmetadata', function () { fit(); syncOverlay(); });

    window.addEventListener('resize', function () { if (B.open) { fit(); drawCurve(); } });

    document.addEventListener('keydown', function (e) {
      if (!B.open) return;
      var t = e.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
      var mod = e.ctrlKey || e.metaKey;
      if (mod && (e.key === 'z' || e.key === 'Z')) { e.preventDefault(); if (e.shiftKey) redo(); else undo(); return; }
      if (mod && (e.key === 'y' || e.key === 'Y')) { e.preventDefault(); redo(); return; }
      if (mod) return;
      var tool = TOOL_KEYS[(e.key || '').toLowerCase()];
      if (tool) { e.preventDefault(); setTool(tool); return; }
      if (e.key === 'g' || e.key === 'G') { if (!el('wbGrid').disabled) setGrid(!B.grid); }
      else if (e.code === 'Space') { e.preventDefault(); B.spaceDown = true; togglePlay(); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
      else if (e.key === '0') { fit(); }
      else if (e.key === '+' || e.key === '=') { var r = el('wbStage').getBoundingClientRect(); zoomAt(r.width / 2, r.height / 2, 1.25); }
      else if (e.key === '-') { var r2 = el('wbStage').getBoundingClientRect(); zoomAt(r2.width / 2, r2.height / 2, 0.8); }
      else if (e.key === 'Delete' || e.key === 'Backspace') { if (B.sel) { e.preventDefault(); remove(B.sel); } }
      else if (e.key === 'Escape') {
        // Back out one step at a time: the half-drawn object, then the
        // selection, then the board.
        if (B.pend) { B.pend = null; paint(); }
        else if (B.sel) { B.sel = null; renderOwn(true); drawCurve(); paint(); }
        else close();
      }
    });
    document.addEventListener('keyup', function (e) { if (e.code === 'Space') B.spaceDown = false; });
  }

  function startPan(e, stage) {
    B.dragging = { kind: 'pan', x: e.clientX, y: e.clientY, vx: view.x, vy: view.y };
    stage.setPointerCapture(e.pointerId);
    stage.classList.add('is-panning');
  }

  function setLayer(name) {
    B.layer = name;
    var v = vid(), o = el('wbOverlayVideo');
    var useOverlay = (name === 'overlay') && !!B.urls.overlay;
    if (o) o.classList.toggle('hidden', !useOverlay);
    if (v) v.classList.toggle('wb-under', useOverlay);
    if (useOverlay && o && !o.src) { o.src = B.urls.overlay; }
    // The overlay render has the skeleton burned in; two skeletons on one
    // picture is a puzzle (the same reason the photo editor draws on the
    // original).
    var sk = el('wbSkel');
    if (sk) {
      sk.disabled = useOverlay;
      if (useOverlay) { sk.checked = false; B.skeleton = false; }
      else { sk.checked = B.wantSkeleton; B.skeleton = B.wantSkeleton; }
    }
    // The grid is drawn on the clip's own frame, so on the Annotated render
    // it would be a ruled sheet over a picture it does not describe (see
    // paint()). Put away with the tools, and handed back on the way out.
    var gr = el('wbGrid');
    if (gr) {
      gr.disabled = useOverlay;
      if (useOverlay) { gr.checked = false; B.grid = false; }
      else { gr.checked = B.wantGrid; B.grid = B.wantGrid; }
    }
    if (!useOverlay && o && !o.paused) o.pause();
    // The board's tools draw in the clip's coordinates, so they are put away
    // here rather than left pointing at the wrong picture (see paint()).
    var rail = el('wbTools');
    if (rail) {
      rail.querySelectorAll('.wb-tool').forEach(function (b) {
        if (b.dataset.tool) b.disabled = useOverlay;   // Undo and Redo are not tools
      });
    }
    if (useOverlay) {
      if (B.tool !== 'select') B.clipTool = B.tool;
      setTool('select');
      paintStatus(WHY_NO_TOOLS, false);
    } else {
      paintStatus(B.msg, B.msgWarn);
      if (B.clipTool && B.clipTool !== 'select') { setTool(B.clipTool); B.clipTool = 'select'; }
    }
    syncOverlay();
    paint();
  }

  /* The line under the header. What the board has to say about the CLIP is
     remembered, so the Annotated layer can borrow the line and give it back
     rather than wipe a warning the fitter needs (a missing scrubbing copy). */
  function status(msg, warn) {
    B.msg = msg || ''; B.msgWarn = !!warn;
    paintStatus(B.msg, B.msgWarn);
  }

  function paintStatus(msg, warn) {
    var s = el('wbStatus'); if (!s) return;
    s.textContent = msg || '';
    s.classList.toggle('warn', !!warn);
  }

  var WHY_NO_TOOLS = 'Annotated is Flapp’s own render of this clip. '
    + 'Switch to Clip to measure on the picture the numbers were measured on.';

  /* ----------------------------------------------------------- lifecycle */

  /* `quiet`: the page is already on its way somewhere else (the browser's
     Back), so only tidy up. Bound to a click too, hence the strict test. */
  function close(quiet) {
    if (!B.open) return;
    pause();
    save();
    clearInterval(B.jed.poll); B.jed.poll = 0;
    var v = vid(), o = el('wbOverlayVideo');
    if (B.rvfc && v.cancelVideoFrameCallback) { try { v.cancelVideoFrameCallback(B.rvfc); } catch (e) {} }
    B.rvfc = 0; B.open = false;
    hideTip();
    if (v) { v.removeAttribute('src'); v.load(); }
    if (o) { o.removeAttribute('src'); o.classList.add('hidden'); }
    if (quiet !== true) WB.back();
  }

  /* ctx: {entry} - a saved history entry (needs jobId and a full-access
     report). Everything else is fetched here. */
  async function open(ctx) {
    var entry = ctx && ctx.entry;
    if (!entry || !entry.jobId) { WB.toast && WB.toast('This analysis has no stored clip.'); return; }
    B.entry = entry; B.jobId = entry.jobId; B.open = true;
    B.objs = []; B.sel = null; B.pend = null; B.seq = 1;
    B.undo.length = 0; B.redo.length = 0;
    clearInterval(B.jed.poll);
    B.jed = { loaded: false, draggable: [], existing: {}, pending: {},
              rounds: null, busy: false, drag: -1, from: null, poll: 0 };
    B.openRow = null; B.evHtml = {};
    B.grid = B.wantGrid = gridPref();
    var gchk = el('wbGrid'); if (gchk) { gchk.checked = B.grid; gchk.disabled = false; }
    hideTip();
    WB.show();
    bind();
    setTool('select');
    status('Loading the measured frames…');
    el('wbTitle').textContent = WB.entryTitle(entry);
    try {
      var r = await fetch(WB.meUrl(entry, 'timeline'), { headers: WB.authHeaders() });
      var j = await r.json().catch(function () { return {}; });
      if (!r.ok || !j.timeline) {
        status(j.detail || 'The per-frame record is not available for this analysis.', true);
        return;
      }
      B.tl = j.timeline;
      B.idx = (B.tl.frames || []).slice();
      B.fps = B.tl.fps || 30;
      B.side = B.tl.camera_side || 'right';
      B.events = (B.tl.events || []).filter(function (e) {
        return typeof e.k === 'number';
      }).sort(function (a, b) { return a.k - b.k; });
      // Callouts first, like the player: the curve opens on the knee.
      var ms = (B.tl.metrics || []).slice().sort(function (a, b) {
        return (b.callout ? 1 : 0) - (a.callout ? 1 : 0);
      });
      B.tl.metrics = ms;
      B.metric = (ms[0] || {}).key || null;

      var ro = await fetch(WB.meUrl(entry, 'overlays'), { headers: WB.authHeaders() });
      var jo = ro.ok ? await ro.json() : {};
      var api = WB.api();
      B.urls = {
        proxy: jo.proxy ? api + jo.proxy : null,
        source: jo.source ? api + jo.source : null,
        overlay: (jo.overlays && (jo.overlays.single || jo.overlays[B.side])) ? api + (jo.overlays.single || jo.overlays[B.side]) : null,
      };
      el('wbLayerOverlay').disabled = !B.urls.overlay;

      // The proxy is built on first ask and is what makes a frame step land in
      // single-digit milliseconds; the stored clip is the fallback, correct but
      // ten times slower to seek.
      var v = vid();
      B.srcKind = '';
      if (B.urls.proxy) {
        var ok = await fetch(B.urls.proxy, { method: 'GET', headers: { Range: 'bytes=0-1' } })
          .then(function (res) { return res.ok || res.status === 206; })
          .catch(function () { return false; });
        if (ok) { v.src = B.urls.proxy; B.srcKind = 'proxy'; }
      }
      if (!B.srcKind && B.urls.source) { v.src = B.urls.source; B.srcKind = 'source'; }
      if (!B.srcKind) { status('The clip is no longer stored, so there is nothing to draw on.', true); return; }
      status(B.srcKind === 'proxy' ? '' : 'Scrubbing copy unavailable: stepping through this clip will be slower.',
             B.srcKind !== 'proxy');
      B.curRec = 0;
      el('wbScrub').max = String(Math.max(0, B.idx.length - 1));
      var hasEv = B.events.length > 0;
      el('wbPrevEv').classList.toggle('hidden', !hasEv);
      el('wbNextEv').classList.toggle('hidden', !hasEv);
      setLayer('clip');
      load();
      await bandsLoad();
      renderInspector();
      renderOwn(true);
      syncUndoButtons();
      WB.track('workbench_opened', {
        sport: entry.sport || null, frames: B.idx.length, src: B.srcKind,
        objects: B.objs.length,
      });
    } catch (e) {
      status('Network error while loading the board.', true);
    }
  }

  window.FlappWorkbench = { open: open, close: close, state: B, build: BUILD };
})();
