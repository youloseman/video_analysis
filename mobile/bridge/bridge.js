/* Flapp mobile platform bridge.
 *
 * Injected into the BUNDLED index.html only (by scripts/sync-www.mjs) — the
 * web build never loads this file, so nothing here can regress the website.
 *
 * Responsibilities:
 *   1. Point every server call at the real API origin. The SPA uses
 *      server-relative URLs ('/auth/...', '/analyze', ...) everywhere; inside
 *      the app it runs on a capacitor:// origin, so we transparently prefix
 *      fetch() and XMLHttpRequest URLs with the API base. Media URLs go
 *      through withJobToken() in the SPA, which reads FLAPP_API_BASE itself.
 *   2. Persist the auth token in native storage (Capacitor Preferences) —
 *      WebView localStorage can be evicted by the OS. We mirror writes and
 *      restore on boot; the SPA awaits FLAPP_BRIDGE.ready before checkAuth().
 *   3. Open site pages (/academy, /privacy, ...) in the system browser
 *      instead of navigating the WebView away from the app.
 *   4. Hide every purchase path. Store rules (Apple 3.1.1 / Play Billing)
 *      forbid selling digital subscriptions outside IAP; until the RevenueCat
 *      phase the app must show NO buy buttons and NO "purchase on the web"
 *      steering. Free tier + sign-in for existing subscribers is allowed.
 *   5. Fit the phone: the notch and home bar on iOS, the forced edge-to-edge
 *      window on Android 15.
 *   6. Android's hardware Back button, which Capacitor leaves as "close the
 *      app" -- see the section for the policy.
 *   7. Saving what the SPA builds (the result card into Photos, the PDF
 *      through the share sheet): FLAPP_BRIDGE.saveFile / shareFile.
 *   8. Analytics: every event from the app says which store app sent it.
 */
(function () {
  'use strict';

  var cfg = window.FLAPP_MOBILE_CONFIG || {};
  var BASE = (cfg.apiBase || '').replace(/\/+$/, '');
  var WEB = (cfg.webOrigin || BASE).replace(/\/+$/, '');
  var TOKEN_KEY = 'flapp_token';

  // No API base configured -> behave like the plain web app (used in dev).
  if (!BASE) { window.FLAPP_BRIDGE = { ready: Promise.resolve(), native: false }; return; }

  window.FLAPP_API_BASE = BASE;   // read by withJobToken() in the SPA
  document.documentElement.classList.add('flapp-native');

  var cap = window.Capacitor || null;
  var plugins = (cap && cap.Plugins) || {};

  /* -- 1. Route server-relative URLs to the API origin -------------------- */
  // Only strings starting with a single '/' are rewritten; absolute URLs,
  // data:/blob: URIs and protocol-relative '//' are left untouched, so a URL
  // already prefixed (e.g. by withJobToken) is never double-prefixed.
  function absolutize(u) {
    return (typeof u === 'string' && u.charCodeAt(0) === 47 && u.charCodeAt(1) !== 47)
      ? BASE + u : u;
  }
  var origFetch = window.fetch.bind(window);
  window.fetch = function (input, init) {
    if (typeof input === 'string') input = absolutize(input);
    else if (input && input.url) input = new Request(absolutize(input.url), input);
    return origFetch(input, init);
  };
  var origOpen = XMLHttpRequest.prototype.open;
  XMLHttpRequest.prototype.open = function (method, url) {
    var args = Array.prototype.slice.call(arguments);
    args[1] = absolutize(url);
    return origOpen.apply(this, args);
  };

  /* -- 2. Durable auth token --------------------------------------------- */
  var ready = Promise.resolve();
  var prefs = plugins.Preferences;
  if (prefs) {
    var oSet = Storage.prototype.setItem, oRem = Storage.prototype.removeItem;
    Storage.prototype.setItem = function (k, v) {
      oSet.call(this, k, v);
      if (this === window.localStorage && k === TOKEN_KEY) {
        try { prefs.set({ key: k, value: v }); } catch (e) {}
      }
    };
    Storage.prototype.removeItem = function (k) {
      oRem.call(this, k);
      if (this === window.localStorage && k === TOKEN_KEY) {
        try { prefs.remove({ key: k }); } catch (e) {}
      }
    };
    // Restore: native storage wins only when the WebView lost its copy.
    ready = prefs.get({ key: TOKEN_KEY }).then(function (r) {
      if (r && r.value && !window.localStorage.getItem(TOKEN_KEY)) {
        oSet.call(window.localStorage, TOKEN_KEY, r.value);
      }
    }).catch(function () {});
  }

  /* -- 3. Site links open in the system browser --------------------------- */
  document.addEventListener('click', function (e) {
    var a = e.target && e.target.closest && e.target.closest('a[href]');
    if (!a) return;
    var h = a.getAttribute('href');
    if (!h || h.charCodeAt(0) !== 47 || h.charCodeAt(1) === 47) return; // only '/...'
    e.preventDefault();
    if (h === '/') return;               // wordmark: the SPA's own handler resets the app
    var url = WEB + h;
    if (plugins.Browser) plugins.Browser.open({ url: url });
    else window.open(url, '_blank');
  }, true);

  /* -- 4. No purchase paths in the store build ---------------------------- */
  // Every selector here is a place the web app sells something. The list
  // has to grow with the product: the Coach Notes card (.no-card, $12) was
  // added to the report after this list was written and shipped a buy
  // button into the native bundle for two days. When a new offer lands in
  // the SPA, its container goes here in the same commit.
  // The list is pinned by backend/tests/test_native_purchase_paths.py, in
  // both directions: a surface the SPA sells must be here, and a selector
  // here must still exist in the SPA. It drifted both ways once -- #botPricing
  // and #ctaExpert were gone, and .addon-strip had become the ORDERS box, so
  // the store build hid a subscriber's delivered reviews instead of a price.
  //
  // Two lists since the app sells the plans itself (store.js):
  //   * ALWAYS hidden: anything that prints a web price, or sells what the
  //     store does not -- the $4 unlock, the coach's reviews, the season pass;
  //   * hidden UNTIL THE STORE IS ON: bare ways to the plans, with no price on
  //     them. With .flapp-store on <html> they open the store's own sheet.
  var st = document.createElement('style');
  st.textContent = [
    // The whole pricing screen, not only its buttons: a price list for
    // digital goods with no way to buy them in-app is the same 3.1.1
    // rejection as a button.
    '.flapp-native #pricing',
    // The report's teaser card (Upgrade to unlock / $4), whole. The store's
    // own card stands after it (storeCardHtml in the SPA).
    '.flapp-native .upsell', '.flapp-native .btn-unlock',
    // "Open your last report for US$4", on the uploader.
    '.flapp-native .pf-last',
    // The Coach Notes / Expert Review card at the foot of the report, in
    // every state: offer, booked, and delivered (which pitches the Expert
    // Review). Delivered notes themselves render in #coachNoteBlock / .cnote,
    // which stays; a booked order shows in #ordersBox, which stays.
    '.flapp-native .notes-offer',
    // The re-check (the review again at a lower price, offered after delivered
    // notes or a review) -- a purchase, so it goes the way of the card above.
    '.flapp-native .recheck-offer',
    // The season pass a team or club code opens: one payment, then a plan.
    '.flapp-native .season-offer',
    // The swim review is the same coach's paid review, so its entry points
    // go: the tile on the analyze form (it printed "from $12" once the API
    // answered the Android origin) and the dashboard announcement. A
    // delivered swim review opens from History and stays.
    '.flapp-native #whatSwim', '.flapp-native #dashSwim',
    // The web's price beside the plan's name on Account: the store bills in
    // the buyer's own currency.
    '.flapp-native #acctPlanPrice',
    // Anything else wired inline to the checkout.
    '.flapp-native [onclick*="startCheckout"]',
    // Until the store is on.
    '.flapp-native:not(.flapp-store) #navPricing',
    '.flapp-native:not(.flapp-store) a[href="#pricing"]', '.flapp-native:not(.flapp-store) .plans-link',
    '.flapp-native:not(.flapp-store) [onclick*="openPricing"]',
    '.flapp-native:not(.flapp-store) [onclick*="openUpgrade"]'
  ].join(',') + '{display:none!important}';
  document.head.appendChild(st);

  // Belt and braces: whatever the CSS misses, the web's purchase functions
  // themselves never run natively. Function declarations at script scope are
  // writable window properties and every call site resolves the name at click
  // time (inline onclick=, closures, the hash router), so reassigning once the
  // SPA has loaded covers them all. The ways to a plan go to the store's sheet
  // when the store is on; everything else, and everything when it is off, is a
  // toast. The toast steers nowhere -- it must not.
  var NOT_HERE = 'Plans and purchases are not available in this version of the app.';
  var NOT_SOLD = 'This isn\u2019t available in the app.';
  var web = {};                          // the originals, for what is already paid for
  window.addEventListener('DOMContentLoaded', function () {
    function shop() { return window.flappStore && window.flappStore.on() ? window.flappStore : null; }
    function refuse() { if (typeof window.toast === 'function') window.toast(shop() ? NOT_SOLD : NOT_HERE); }
    var native = {
      'openPricing': function () { var s = shop(); if (s) s.open({ from: 'plans' }); else refuse(); },
      'openUpgrade': function () { var s = shop(); if (s) s.open({ from: 'upgrade' }); else refuse(); },
      'startCheckout': function (plan) {
        var s = shop();
        if (s && s.sells(plan)) s.open({ from: 'checkout', period: /_yearly$/.test(plan) ? 'yearly' : 'monthly' });
        else refuse();
      },
      'openPortal': function () { var s = shop(); if (!s || !s.manage()) refuse(); },
      'openSwim': refuse
    };
    Object.keys(native).forEach(function (name) { web[name] = window[name]; window[name] = native[name]; });
  });

  /* -- 5. Fit the phone: notch, home bar, native feel ---------------------- */
  // The bundle's viewport is viewport-fit=cover (sync-www.mjs), so the page
  // starts at the very top of the screen and env(safe-area-inset-*) carries
  // the notch / home-bar sizes; on the website both are zero and app.css
  // already handles the bottom bar. Everything sticky or fixed at the top
  // moves down by the inset; the header paints that strip white so scrolled
  // content never shows through the status bar.
  var fit = document.createElement('style');
  fit.textContent = [
    'html.flapp-native{background:#fff}',                     // rubber-band shows white, not grey
    '.flapp-native body{-webkit-tap-highlight-color:transparent;-webkit-touch-callout:none}',
    // 16px is the size below which iOS zooms into a focused field.
    '.flapp-native input:not([type=range]):not([type=checkbox]):not([type=radio]):not([type=file]),' +
      '.flapp-native select,.flapp-native textarea{font-size:16px}',
    '@media(max-width:900px){',
    '  .flapp-native .topbar{height:calc(56px + env(safe-area-inset-top,0px));padding-top:env(safe-area-inset-top,0px)}',
    '  .flapp-native .sidebar{padding-top:calc(22px + env(safe-area-inset-top,0px))}',
    '  .flapp-native .rrail{top:calc(56px + env(safe-area-inset-top,0px))}',
    '  .flapp-native .modal{padding-top:calc(20px + env(safe-area-inset-top,0px));' +
        'padding-bottom:calc(20px + env(safe-area-inset-bottom,0px))}',
    // above the bottom tab bar (56px) instead of underneath it
    '  .flapp-native .toast{bottom:calc(76px + env(safe-area-inset-bottom,0px))}',
    '}'
  ].join('\n');
  document.head.appendChild(fit);

  /* -- 6. Android: the hardware Back button -------------------------------- */
  // Capacitor's BridgeActivity does not override onBackPressed, so without a
  // listener here Back is the plain Activity default: finish() -- the app
  // closes, from whatever screen, with an open dialog, mid-analysis. Android
  // users read that as a crash.
  //
  // Registering any 'backButton' listener suppresses that default (see
  // native-bridge.js), after which this is the whole Back policy:
  //
  //   a dialog or the menu is open  ->  close it
  //   a view was navigated to       ->  go back one view
  //   any other screen              ->  the start tab (Squad / Analyze)
  //   the start tab                 ->  background the app (NOT exit): the
  //                                     task stays warm, so coming back lands
  //                                     on the same report rather than a
  //                                     cold start of the analyze form.
  //
  // The SPA already pushes a history entry per view and restores on popstate,
  // so going back is history.back(). What it cannot tell us is whether there
  // IS an entry to go back to -- in the app the SPA takes over the launch
  // entry with replaceState, so history.length counts the pre-app entries of
  // the WebView too and history.back() at the root is a silent no-op that
  // looks like Back is broken. Hence the depth counter: the pushes we have
  // seen since launch, which is exactly how many times Back may go back.
  var App = plugins.App;
  if (App) {
    var depth = 0;
    var pushState = history.pushState.bind(history);
    history.pushState = function () {
      var r = pushState.apply(null, arguments);
      depth++;
      return r;
    };
    window.addEventListener('popstate', function () { if (depth > 0) depth--; });

    App.addListener('backButton', function () {
      // Escape is what every dialog already closes on (the SPA's shared focus
      // containment calls the modal's own close routine, which stops the
      // camera recorder, releases the stream, restores focus). The close
      // button is the fallback for a dialog that opened without registering.
      var modal = null, all = document.querySelectorAll('.modal:not(.hidden)');
      for (var i = all.length - 1; i >= 0; i--) {
        if (all[i].offsetParent !== null || all[i].offsetHeight > 0) { modal = all[i]; break; }
      }
      if (modal) {
        try {
          document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        } catch (e) {}
        if (!modal.classList.contains('hidden')) {
          var x = modal.querySelector('.modal-close');
          if (x) x.click(); else modal.classList.add('hidden');
        }
        return;
      }
      if (document.body.classList.contains('nav-open')) {
        try {
          document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
        } catch (e) {}
        return;
      }
      if (depth > 0) { history.back(); return; }
      // Nothing to go back to is not the same as being on the first screen.
      // The screen the app opens on is never recorded (body[data-state]
      // starts at "upload" without a setState), so a guest who taps History
      // from it lands there with no entry behind it, and Back used to
      // background the app from History. Back first returns to the start tab
      // -- the screen the app opens on: the Squad for a coach, Analyze for
      // everyone else (2026-12-05) -- as Android's own bottom-navigation
      // apps do, and only the start tab backgrounds the app. A running
      // analysis is left alone: the Analyze tab resets the form and would
      // stop polling the job.
      var coach = typeof window.hasCoachPlan === 'function' && window.hasCoachPlan();
      var start = document.querySelector(coach ? '#botHome' : '#botAnalyze');
      var startState = coach ? 'dashboard' : 'upload';
      var here = document.body.dataset.state;
      if (start && here !== startState && here !== 'progress') {
        start.click();
        // The click pushes an entry; from the start tab Back must still leave.
        depth = 0;
        return;
      }
      App.minimizeApp();
    });
  }

  /* -- 7. Saving a file the SPA built (the result card, the PDF report) ----
   * A WebView ignores <a download> on a blob, so the card's "Download image"
   * and the report's PDF did nothing in the app. Here:
   *   - an image on iOS goes straight into Photos (Media plugin, add-only
   *     permission from NSPhotoLibraryAddUsageDescription) -> 'photos';
   *   - anything else, or an image where that fails (Android needs an album),
   *     is written to the cache and handed to the system share sheet, whose
   *     "Save Image" / "Save to Files" finishes the job -> 'shared'.
   * Resolves 'cancelled' when the sheet is dismissed; throws on a real error. */
  function blobToBase64(blob) {
    return new Promise(function (res, rej) {
      var r = new FileReader();
      r.onload = function () { res(String(r.result)); };
      r.onerror = function () { rej(r.error); };
      r.readAsDataURL(blob);
    });
  }
  function shareViaFile(dataUrl, name, title) {
    var fs = plugins.Filesystem, sh = plugins.Share;
    if (!fs || !sh) return Promise.reject(new Error('share unavailable'));
    var b64 = dataUrl.slice(dataUrl.indexOf(',') + 1);
    var safe = String(name || 'flapp').replace(/[^\w.\- ]+/g, '_');
    return fs.writeFile({ path: safe, data: b64, directory: 'CACHE' }).then(function (w) {
      return sh.share({ title: title || safe, files: [w.uri] });
    }).then(function () { return 'shared'; }, function (e) {
      if (e && /cancel/i.test(String(e.message || e))) return 'cancelled';
      throw e;
    });
  }
  function saveFile(blob, name, kind, title) {
    return blobToBase64(blob).then(function (dataUrl) {
      var ios = cap && cap.getPlatform && cap.getPlatform() === 'ios';
      if (kind === 'image' && ios && plugins.Media && plugins.Media.savePhoto) {
        return plugins.Media.savePhoto({ path: dataUrl }).then(function () { return 'photos'; },
          function () { return shareViaFile(dataUrl, name, title); });
      }
      return shareViaFile(dataUrl, name, title);
    });
  }
  function shareFile(blob, name, title) {
    return blobToBase64(blob).then(function (dataUrl) { return shareViaFile(dataUrl, name, title); });
  }

  /* -- 8. Analytics: tag the app's events --------------------------------- */
  // The PostHog loader (injected by sync-www.mjs ahead of this file) defines
  // window.flappAnalytics; these properties ride on every event after it, so
  // a funnel can be read per store app against the website. A bundle built
  // without analytics has no flappAnalytics, and this is a no-op.
  try {
    if (window.flappAnalytics) {
      window.flappAnalytics.register({
        platform: (cap && cap.getPlatform && cap.getPlatform()) || 'web',
        app_shell: 'native'
      });
    }
  } catch (e) { /* analytics must never break the app */ }

  window.FLAPP_BRIDGE = {
    ready: ready,
    native: !!(cap && cap.isNativePlatform && cap.isNativePlatform()) || !!cfg.forceNative,
    base: BASE,
    saveFile: saveFile,
    shareFile: shareFile,
    web: web
  };
})();
