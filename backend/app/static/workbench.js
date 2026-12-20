/* Flapp Workbench - the board (docs/WORKBENCH_PLAN_RU.md, stage W0)

   A separate file, loaded only when a board is opened, because the app's own
   script is already 527 KB that every athlete downloads to read one report and
   none of this belongs on their phone.

   What stage W0 is: the frame. A free canvas over the clip with the measured
   skeleton on it, zoom and pan, frame-by-frame scrubbing, layers, and an
   inspector that reads the angles at the frame on screen. Every number here is
   one the server already measured and put in ``result.timeline`` -- the board
   computes nothing of its own yet. Measurement objects (ruler, free angle,
   plumb) are W1, and they are the reason the canvas has a transform at all.

   Two decisions worth not re-deriving:

   * The board draws its own canvas instead of mounting FlappPlayer. The player
     owns its DOM and draws at the video's own scale; zoom and pan are the whole
     point of a board, and two canvases over one video is a puzzle. What the
     board reuses is the player's DATA contract (result.timeline) and the app's
     bone table and colours, handed over in window.FLAPP_WB -- so the skeleton
     here and the skeleton in the editor stay one drawing.
   * Time is frames, exactly as in the player and the joint editor: seek to
     (i + 0.5) / fps, read back floor(t * fps). Holds because the stored frames,
     the overlay render and the proxy are all frame-for-frame at source fps.
*/
(function () {
  'use strict';

  var WB = window.FLAPP_WB;
  if (!WB) { console.error('[workbench] no host API'); return; }
  var $ = WB.$;

  /* The transform between the picture and the canvas. Normalized landmark
     coords go through the same transform, which is what keeps the skeleton on
     the athlete at any zoom. */
  var view = { k: 1, x: 0, y: 0 };       // scale, then translate, in CSS px
  var MIN_K = 0.2, MAX_K = 12;

  var B = {
    open: false, tl: null, res: null, entry: null, jobId: null,
    idx: [], fps: 30, side: 'right', cur: 0, curRec: 0,
    layer: 'clip',       // clip | overlay
    skeleton: true, wantSkeleton: true,
    playing: false, speed: 1, rvfc: 0,
    urls: {}, srcKind: '', dragging: null, spaceDown: false,
    metric: null, events: [],
  };

  function el(id) { return $('#' + id); }
  function vid() { return el('wbVideo'); }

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
    Object.keys(pts).forEach(function (k) {
      var p = pts[k] && pts[k][rec];
      if (p && p[0] != null && p[1] != null && (p[2] == null || p[2] >= 0.3)) {
        out[+k] = [p[0], p[1]];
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
    var t = 'translate(' + view.x + 'px,' + view.y + 'px) scale(' + view.k + ')';
    [v, o].forEach(function (n) { if (n) { n.style.transformOrigin = '0 0'; n.style.transform = t; } });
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
    if (!B.skeleton || !v.videoWidth) return;
    var pts = pointsAt(B.curRec);
    var W = v.videoWidth, H = v.videoHeight;
    var P = function (i) {
      var p = pts[i];
      return p ? [view.x + p[0] * W * view.k, view.y + p[1] * H * view.k] : null;
    };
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

  /* ------------------------------------------------------------ playback */

  function show(rec, opts) {
    opts = opts || {};
    if (!B.idx.length) return;
    B.curRec = Math.max(0, Math.min(B.idx.length - 1, rec));
    B.cur = B.idx[B.curRec];
    var v = vid();
    if (!opts.fromVideo) v.currentTime = (B.cur + 0.5) / B.fps;
    var sc = el('wbScrub'); if (sc) sc.value = String(B.curRec);
    var fr = el('wbFrame');
    if (fr) {
      var ev = eventAt(B.curRec);
      fr.textContent = 'frame ' + B.cur + ' · ' + (B.cur / B.fps).toFixed(2) + ' s'
        + (ev ? ' · ' + (EVENT_WORD[ev] || ev) : '');
      fr.classList.toggle('is-event', !!ev);
    }
    renderInspector();
    drawCurve();
    paint();
  }

  function step(d) { pause(); show(B.curRec + d); }

  function pause() {
    var v = vid(); B.playing = false;
    if (!v.paused) v.pause();
    var b = el('wbPlay'); if (b) b.textContent = 'Play';
  }

  function togglePlay() {
    var v = vid();
    if (v.paused) {
      v.playbackRate = B.speed; B.playing = true;
      v.play().catch(function () {});
      el('wbPlay').textContent = 'Pause';
    } else pause();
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

  /* ---------------------------------------------------------- inspector */

  /* Whether a per-frame value may be coloured against its band at all.

     ``at`` says where the band applies: the bike knee band is a statement
     about the BOTTOM of the stroke and the hip band about the TOP, and a
     whole-curve grade against a BDC band reads red all stroke (the player
     learned this on 2026-09-18). "mean" bands are about the whole clip. In all
     three cases the frame value is shown and NOT graded, and the table says
     where the band belongs instead. */
  function bandStatus(m, val, rec) {
    if (val == null || !m.band || m.band.length !== 2) return '';
    // A "mean" band is about the whole clip and is never a verdict on one
    // frame. A "bdc"/"tdc" band is a verdict on exactly those frames -- so it
    // grades there and nowhere else, which is also where the fitter is
    // looking.
    if (m.at === 'mean') return 'shown';
    if (m.at && eventAt(rec) !== m.at) return 'shown';
    return (val >= m.band[0] && val <= m.band[1]) ? 'in' : 'out';
  }

  var AT_LABEL = { bdc: 'at the bottom', tdc: 'at the top', mean: 'on the mean' };

  function renderInspector() {
    var host = el('wbMetrics'); if (!host) return;
    var ms = (B.tl && B.tl.metrics) || [];
    if (!ms.length) { host.innerHTML = '<p class="wb-empty">This analysis carries no per-frame series.</p>'; return; }
    var rows = ms.map(function (m) {
      var v = seriesAt(m.key, B.curRec);
      var st = bandStatus(m, v, B.curRec);
      var band = (m.band && m.band.length === 2) ? (m.band[0] + '–' + m.band[1] + '°') : '—';
      if (m.at && AT_LABEL[m.at]) band += ' <span class="wb-at">' + AT_LABEL[m.at] + '</span>';
      return '<tr class="wb-row' + (B.metric === m.key ? ' is-sel' : '') + '" data-key="' + m.key + '">' +
        '<td class="wb-nm">' + (m.name || m.key) + '</td>' +
        '<td class="wb-val" data-st="' + st + '">' + (v == null ? '—' : Math.round(v) + '°') + '</td>' +
        '<td class="wb-band">' + band + '</td></tr>';
    }).join('');
    host.innerHTML = '<table class="wb-tbl"><thead><tr><th>Joint</th><th>At this frame</th><th>Band</th></tr></thead><tbody>' + rows + '</tbody></table>';
    host.querySelectorAll('.wb-row').forEach(function (tr) {
      tr.addEventListener('click', function () { B.metric = tr.dataset.key; renderInspector(); drawCurve(); });
    });
  }

  /* The selected angle over time, under the video. Same series the report's
     player draws, so the curve here and the number there are one signal. */
  function drawCurve() {
    var c = el('wbCurve'); if (!c) return;
    var dpr = Math.min(2, window.devicePixelRatio || 1);
    var rect = c.getBoundingClientRect();
    c.width = Math.round(rect.width * dpr); c.height = Math.round(rect.height * dpr);
    var ctx = c.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var W = rect.width, H = rect.height;
    ctx.clearRect(0, 0, W, H);
    var key = B.metric || ((B.tl && B.tl.metrics && B.tl.metrics[0]) || {}).key;
    var s = key && B.tl.series && B.tl.series[key];
    if (!s || !s.length) return;
    var m = (B.tl.metrics || []).filter(function (x) { return x.key === key; })[0] || {};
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
    ctx.strokeStyle = WB.OV.skel; ctx.lineWidth = 1.6; ctx.beginPath();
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
    var lab = el('wbCurveLabel');
    if (lab) lab.textContent = (m.name || key || '');
  }

  /* --------------------------------------------------------------- input */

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
      // Pan: middle button, or space held, or the hand tool. W1 gives the left
      // button to the tools.
      if (e.button === 1 || B.spaceDown || e.button === 0) {
        B.dragging = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y };
        stage.setPointerCapture(e.pointerId);
        stage.classList.add('is-panning');
      }
    });
    stage.addEventListener('pointermove', function (e) {
      if (!B.dragging) return;
      view.x = B.dragging.vx + (e.clientX - B.dragging.x);
      view.y = B.dragging.vy + (e.clientY - B.dragging.y);
      applyTransform();
    });
    ['pointerup', 'pointercancel'].forEach(function (ev) {
      stage.addEventListener(ev, function () { B.dragging = null; stage.classList.remove('is-panning'); });
    });

    el('wbScrub').addEventListener('input', function (e) { pause(); show(+e.target.value); });
    el('wbPrevEv').addEventListener('click', function () { jumpEvent(-1); });
    el('wbNextEv').addEventListener('click', function () { jumpEvent(1); });
    el('wbPrev').addEventListener('click', function () { step(-1); });
    el('wbNext').addEventListener('click', function () { step(1); });
    el('wbPlay').addEventListener('click', togglePlay);
    el('wbFitBtn').addEventListener('click', fit);
    el('wbSpeed').addEventListener('change', function (e) {
      B.speed = +e.target.value; vid().playbackRate = B.speed;
    });
    el('wbSkel').addEventListener('change', function (e) {
      B.skeleton = B.wantSkeleton = e.target.checked; paint();
    });
    el('wbLayer').addEventListener('change', function (e) { setLayer(e.target.value); });
    el('wbClose').addEventListener('click', close);

    v.addEventListener('loadedmetadata', function () { fit(); show(B.curRec); drawCurve(); });
    v.addEventListener('seeked', syncFromVideo);
    v.addEventListener('play', loopRvfc);
    v.addEventListener('pause', function () { paint(); });

    window.addEventListener('resize', function () { if (B.open) { fit(); drawCurve(); } });

    document.addEventListener('keydown', function (e) {
      if (!B.open) return;
      var t = e.target;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
      if (e.code === 'Space') { e.preventDefault(); B.spaceDown = true; togglePlay(); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
      else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
      else if (e.key === '0') { fit(); }
      else if (e.key === '+' || e.key === '=') { var r = el('wbStage').getBoundingClientRect(); zoomAt(r.width / 2, r.height / 2, 1.25); }
      else if (e.key === '-') { var r2 = el('wbStage').getBoundingClientRect(); zoomAt(r2.width / 2, r2.height / 2, 0.8); }
      else if (e.key === 'Escape') { close(); }
    });
    document.addEventListener('keyup', function (e) { if (e.code === 'Space') B.spaceDown = false; });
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
    if (useOverlay && o) { o.currentTime = v.currentTime; }
    paint();
  }

  function status(msg, warn) {
    var s = el('wbStatus'); if (!s) return;
    s.textContent = msg || '';
    s.classList.toggle('warn', !!warn);
  }

  /* ----------------------------------------------------------- lifecycle */

  function close() {
    if (!B.open) return;
    pause();
    var v = vid(), o = el('wbOverlayVideo');
    if (B.rvfc && v.cancelVideoFrameCallback) { try { v.cancelVideoFrameCallback(B.rvfc); } catch (e) {} }
    B.rvfc = 0; B.open = false;
    if (v) { v.removeAttribute('src'); v.load(); }
    if (o) { o.removeAttribute('src'); o.classList.add('hidden'); }
    WB.back();
  }

  /* ctx: {entry} - a saved history entry (needs jobId and a full-access
     report). Everything else is fetched here. */
  async function open(ctx) {
    var entry = ctx && ctx.entry;
    if (!entry || !entry.jobId) { WB.toast && WB.toast('This analysis has no stored clip.'); return; }
    B.entry = entry; B.jobId = entry.jobId; B.open = true;
    WB.show();
    bind();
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
      renderInspector();
      WB.track('workbench_opened', { sport: entry.sport || null, frames: B.idx.length, src: B.srcKind });
    } catch (e) {
      status('Network error while loading the board.', true);
    }
  }

  window.FlappWorkbench = { open: open, close: close, state: B };
})();
