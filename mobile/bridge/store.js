/* Plans inside the store app: the sheet, the purchase, Restore Purchases.
 *
 * Loaded after bridge.js. The store takes the money through RevenueCat's
 * plugin; which plan the account then has is the server's answer
 * (POST /billing/store/sync), never this file's.
 *
 * Nothing here shows until the server says the account is offered plans
 * (GET /billing/store). Then <html> gets .flapp-store, which is also what
 * bridge.js waits for before it lets a "See plans" through. Until then, and on
 * a platform without a RevenueCat key, the app is as it was: no purchases.
 *
 * Prices are printed exactly as the store returns them, in the buyer's own
 * currency. No price of ours, and no mention of buying anywhere else. */
(function () {
  'use strict';

  var cfg = window.FLAPP_MOBILE_CONFIG || {};
  var cap = window.Capacitor || null;
  var platform = (cap && cap.getPlatform && cap.getPlatform()) || 'web';
  var key = (cfg.rcKeys || {})[platform];
  var RC = cap && cap.Plugins && cap.Plugins.Purchases;
  if (!key || !RC) return;

  var ACCOUNT = platform === 'android' ? 'Google Play account' : 'Apple Account';
  var MANAGE = platform === 'android'
    ? 'https://play.google.com/store/account/subscriptions'
    : 'https://apps.apple.com/account/subscriptions';
  // The server names who bills the account: 'stripe', 'app_store', 'play_store',
  // 'test_store' or ''. Only this phone's own store can change a plan from here.
  var HERE = [platform === 'android' ? 'play_store' : 'app_store', 'test_store'];
  var TIERS = ['enthusiast', 'full'];
  var RANK = { starter: 0, enthusiast: 1, full: 2, coach: 3, admin: 4 };

  var me = null;          // the signed-in account, as /auth/me returned it
  var store = null;       // GET /billing/store for that account
  var packs = {};         // plan key -> the package the store sells it as
  var active = [];        // product ids live on this store account
  var cards = null;       // the plan copy, from the same catalogue as the web
  var period = 'monthly';
  var busy = null;        // the plan being bought, or 'restore'
  var failed = false;     // the store did not return its products
  var reportId = null;    // the locked report the sheet was opened from
  var sheet = null;

  function track(name, props) { if (typeof window.track === 'function') window.track(name, props || {}); }
  function say(msg, ms) { if (typeof window.toast === 'function') window.toast(msg, { duration: ms || 5000 }); }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }
  function api(path, method) {
    var head = typeof window.authHeaders === 'function' ? window.authHeaders() : {};
    return fetch(path, { method: method || 'GET', headers: head }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (r.ok) return j;
        throw new Error(typeof j.detail === 'string' ? j.detail : '');
      });
    });
  }
  function wait(ms) { return new Promise(function (res) { setTimeout(res, ms); }); }
  function on() { return !!(store && store.enabled); }
  function billedHere() { return !!store && HERE.indexOf(store.billed_by) >= 0; }

  /* -- Who is asking ------------------------------------------------------- */
  // Called by the SPA's renderAuth(), which runs often: only a change of
  // account, or of what it pays for, does any work.
  function authChanged(auth) {
    var was = me ? me.email : null;
    me = auth || null;
    if (!me) {
      store = null;
      document.documentElement.classList.remove('flapp-store');
      close();
      return;
    }
    if (me.email !== was) load(me.email);
    else if (sheet) draw();
  }

  function load(email) {
    store = null;
    document.documentElement.classList.remove('flapp-store');
    return api('/billing/store').then(function (s) {
      if (!me || me.email !== email || !s.enabled) return;
      return identify(s.customer_id).then(function () {
        if (!me || me.email !== email) return;
        store = s;
        document.documentElement.classList.add('flapp-store');
        if (typeof window.renderAccount === 'function') window.renderAccount();
        return products();
      });
    }).catch(function () { /* offline, or the store is not there: no plans shown */ });
  }

  // The plugin outlives the web page (logging out reloads it), so it can
  // already be configured for whoever was here before.
  function identify(id) {
    return RC.isConfigured().then(function (r) {
      return r && r.isConfigured
        ? RC.logIn({ appUserID: id })
        : RC.configure({ apiKey: key, appUserID: id });
    });
  }

  function products() {
    failed = false;
    var plans = cards ? Promise.resolve() : api('/billing/plans').then(function (j) { cards = j.cards || []; });
    return Promise.all([RC.getOfferings(), RC.getCustomerInfo(), plans]).then(function (r) {
      packs = {};
      ((r[0].current && r[0].current.availablePackages) || []).forEach(function (p) {
        packs[p.identifier] = p;
      });
      active = (r[1].customerInfo && r[1].customerInfo.activeSubscriptions) || [];
      failed = !Object.keys(packs).length;
    }).catch(function () { failed = true; }).then(function () { draw(); });
  }

  /* -- The sheet ----------------------------------------------------------- */
  function planOf(tier, per) { return tier + '_' + (per || period); }
  function productId(plan) { return String(((packs[plan] || {}).product || {}).identifier || ''); }
  function isActive(plan) {
    var id = productId(plan);
    return !!id && active.some(function (a) { return a === id || a.split(':')[0] === id.split(':')[0]; });
  }
  function saving() {
    var cut = TIERS.map(function (t) {
      var m = packs[planOf(t, 'monthly')], y = packs[planOf(t, 'yearly')];
      return m && y && m.product.price > 0 ? 1 - y.product.price / (12 * m.product.price) : 0;
    });
    return Math.floor(Math.min.apply(null, cut) * 100);
  }

  function features(card) {
    return (card.features || []).filter(function (f) {
      // Priced add-ons are not sold here, and the included review comes with
      // the yearly plan only.
      if (!f.on || /\$/.test(f.text)) return false;
      return period === 'yearly' || !/Expert Review/.test(f.text);
    }).map(function (f) { return '<li><span>' + f.text + '</span></li>'; }).join('');
  }

  function planHtml(tier) {
    var plan = planOf(tier), p = packs[plan];
    var card = (cards || []).filter(function (c) { return c.tier === tier; })[0];
    if (!p || !card) return '';
    var yearly = period === 'yearly', perMonth = yearly && p.product.pricePerMonthString;
    var switching = billedHere();
    var foot = isActive(plan) && switching
      ? '<p class="store-now">Your current plan</p>'
      : '<button class="btn ' + (card.badge ? 'btn-primary' : 'btn-ghost') + '" type="button" data-buy="' + plan + '"' +
        (busy ? ' disabled' : '') + '>' +
        (busy === plan ? 'One moment' : (switching ? 'Switch to ' : 'Start ') + esc(card.name)) + '</button>';
    return '<div class="store-plan' + (card.badge ? ' is-pick' : '') + '">' +
      '<div class="store-h"><div><b>' + esc(card.name) + '</b>' +
      (card.badge ? '<span class="store-tag">' + esc(card.badge) + '</span>' : '') + '</div>' +
      '<div class="store-price">' + esc(p.product.priceString) +
      '<small>' + (yearly ? 'a year' : 'a month') + '</small>' +
      (perMonth ? '<small>' + esc(perMonth) + ' a month</small>' : '') + '</div></div>' +
      '<ul>' + features(card) + '</ul>' + foot + '</div>';
  }

  // Someone who already has a plan from elsewhere must not pay for it twice.
  function ownedNote() {
    if (billedHere() || !me) return null;
    if (store.billed_by) return 'Your plan is already active. It isn’t billed through your ' + ACCOUNT + ', so it can’t be changed here';
    if (RANK[me.tier] >= RANK.coach) return 'Your account already includes everything in these plans';
    return null;
  }

  function draw() {
    if (!sheet) return;
    var body = sheet.querySelector('[data-body]'), owned = ownedNote(), html;
    if (owned) {
      html = '<p class="store-note">' + esc(owned) + '</p>';
    } else if (failed) {
      html = '<p class="store-note">The plans didn’t load. Check your connection and try again</p>' +
        '<div class="store-links"><button type="button" data-retry>Try again</button></div>';
    } else if (!Object.keys(packs).length || !cards) {
      html = '<p class="store-note">Loading the plans</p>';
    } else {
      var cut = saving();
      html = '<div class="store-tog" role="group" aria-label="Billing period">' +
        '<button type="button" data-per="monthly" aria-pressed="' + (period === 'monthly') + '">Monthly</button>' +
        '<button type="button" data-per="yearly" aria-pressed="' + (period === 'yearly') + '">Yearly' +
        (cut > 0 ? ' · save ' + cut + '%' : '') + '</button></div>' +
        TIERS.map(planHtml).join('') +
        '<p class="store-fine">The plan is charged to your ' + ACCOUNT + ' and renews automatically until ' +
        'you cancel. Cancel at least 24 hours before the period ends, in your ' + ACCOUNT + ' settings</p>';
    }
    body.innerHTML = html + '<div class="store-links">' +
      '<button type="button" data-restore' + (busy ? ' disabled' : '') + '>' +
      (busy === 'restore' ? 'Restoring' : 'Restore Purchases') + '</button>' +
      (billedHere() ? '<button type="button" data-manage>Manage subscription</button>' : '') +
      '<a href="/terms">Terms</a><a href="/privacy">Privacy</a></div>';
  }

  function open(opts) {
    opts = opts || {};
    if (!on()) return false;
    reportId = opts.report || null;
    if (opts.period) period = opts.period;
    else if (billedHere()) period = TIERS.some(function (t) { return isActive(planOf(t, 'yearly')); }) ? 'yearly' : 'monthly';
    if (!sheet) {
      sheet = document.createElement('div');
      sheet.className = 'modal modal-store';
      sheet.id = 'storeModal';
      sheet.setAttribute('role', 'dialog');
      sheet.setAttribute('aria-modal', 'true');
      sheet.setAttribute('aria-labelledby', 'storeTitle');
      sheet.innerHTML = '<div class="modal-card">' +
        '<button class="modal-close" type="button" aria-label="Close"><svg aria-hidden="true"><use href="#i-x"/></svg></button>' +
        '<h2 id="storeTitle" class="modal-title" tabindex="-1">Choose a plan</h2>' +
        '<p class="store-sub">Know what to change first, by how much, and check it on the next clip</p>' +
        '<div data-body aria-live="polite"></div></div>';
      sheet.addEventListener('click', clicked);
      document.body.appendChild(sheet);
      if (typeof window.modalOpened === 'function') window.modalOpened(sheet, close);
      sheet.querySelector('#storeTitle').focus();
    }
    draw();
    track('store_paywall_shown', { from: opts.from || null, tier: me && me.tier, products: Object.keys(packs).length });
    if (failed || !Object.keys(packs).length) products();
    return true;
  }

  function close() {
    if (!sheet || busy) return;      // the store's own sheet is on top: wait for its answer
    var el = sheet;
    sheet = null;
    el.remove();
    if (typeof window.modalClosed === 'function') window.modalClosed(el);
  }

  function clicked(e) {
    var b = e.target.closest('button');
    if (!b) return;
    if (b.classList.contains('modal-close')) close();
    else if (b.dataset.per) { period = b.dataset.per; draw(); }
    else if (b.dataset.buy) buy(b.dataset.buy);
    else if ('restore' in b.dataset) restore();
    else if ('manage' in b.dataset) manage();
    else if ('retry' in b.dataset) { failed = false; draw(); products(); }
  }

  /* -- Buying -------------------------------------------------------------- */
  // RevenueCat's error codes, the ones a buyer can do something about.
  var ERRORS = {
    '3': 'Purchases are turned off on this device. Check Screen Time or parental controls.',
    '6': 'You already have this plan. Tap Restore Purchases to open it.',
    '7': 'This subscription belongs to another Flapp account.',
    '10': 'No connection to the store. Check your internet and try again.',
    '13': 'This subscription belongs to another Flapp account.',
    '20': 'The purchase is waiting for approval. Your plan opens as soon as it is approved.',
    '35': 'No connection to the store. Check your internet and try again.'
  };
  function cancelled(e) {
    return !!e && (String(e.code) === '1' || e.userCancelled === true || !!(e.data && e.data.userCancelled));
  }

  function buy(plan) {
    var p = packs[plan];
    if (busy || !p || ownedNote()) return;
    busy = plan;
    draw();
    var was = { plan: plan, tier: me && me.tier }, switching = billedHere();
    track('store_purchase_started', was);
    RC.purchasePackage({ aPackage: p }).then(function (r) {
      active = (r && r.customerInfo && r.customerInfo.activeSubscriptions) || active;
      track('store_purchase_done', was);
      // A step down, or monthly to yearly, starts with the next period: the
      // store keeps the old plan running until then.
      if (switching && !isActive(plan)) {
        return finish('Done. The new plan starts when the current period ends.');
      }
      return settle('You’re on ', 'Your purchase went through. The plan opens in a few minutes.');
    }, function (e) {
      busy = null;
      draw();
      track(cancelled(e) ? 'store_purchase_cancelled' : 'store_purchase_failed',
        { plan: plan, code: e && e.code != null ? String(e.code) : null });
      if (!cancelled(e)) say(ERRORS[String(e && e.code)] || 'The purchase didn’t go through. You were not charged.', 7000);
    });
  }

  function restore() {
    if (busy) return;
    busy = 'restore';
    draw();
    track('store_restore', {});
    RC.restorePurchases().then(function (r) {
      active = (r && r.customerInfo && r.customerInfo.activeSubscriptions) || [];
      if (active.length) return settle('Restored. You’re on ', 'Your purchase was found. The plan opens in a few minutes.');
      busy = null;
      draw();
      say('No active subscription on this ' + ACCOUNT + '.', 6000);
    }).catch(function (e) {
      busy = null;
      draw();
      if (!cancelled(e)) say(ERRORS[String(e && e.code)] || 'Couldn’t reach the store. Try again in a minute.', 6000);
    });
  }

  // The store has answered; now the account. The server reads RevenueCat
  // itself, which can be a moment behind the phone, so it is asked more than
  // once before the buyer is told to wait for the webhook.
  function settle(good, late) {
    var tries = 0;
    function ask() {
      tries++;
      return api('/billing/store/sync', 'POST').then(function (r) {
        if (HERE.indexOf(r.billed_by) >= 0) return r;
        throw new Error('not yet');
      }).catch(function (e) {
        if (tries >= 4) throw e;
        return wait(tries * 1200).then(ask);
      });
    }
    return ask().then(function (r) {
      store.billed_by = r.billed_by;
      return Promise.resolve(typeof window.refreshAuth === 'function' && window.refreshAuth()).then(function () {
        var card = (cards || []).filter(function (c) { return c.tier === r.tier; })[0];
        finish(good + (card ? card.name : 'your plan') + '.');
        return reopen();
      });
    }, function () { finish(late); });
  }
  function finish(msg) { busy = null; close(); say(msg, 6000); }

  // The web comes back from its checkout on a fresh page; here the page is the
  // one drawn for the old plan. Load again what a plan changes, then the report
  // that led here, which is open now.
  function reopen() {
    var id = reportId;
    reportId = null;
    return Promise.all(['loadProfiles', 'refreshCloud'].map(function (f) {
      return Promise.resolve(typeof window[f] === 'function' && window[f]()).catch(function () {});
    })).then(function () {
      if (id && typeof window.openHistory === 'function') window.openHistory(id);
      else if (typeof window.reRenderData === 'function') window.reRenderData();
    });
  }

  function manage() {
    if (!billedHere()) return false;
    RC.getCustomerInfo().then(function (r) { return r.customerInfo && r.customerInfo.managementURL; })
      .catch(function () { return null; })
      .then(function (url) { window.open(url || MANAGE, '_blank'); });
    return true;
  }

  /* -- What the SPA places ------------------------------------------------- */
  // Where the web shows its priced offer (hidden here), the app shows this.
  // Always in the markup, shown by .flapp-store: the report can be drawn
  // before the store has answered.
  function card(id) {
    return '<div class="store-card"><h3>The full report comes with a plan</h3>' +
      '<p>Every angle against its range, what to change first and by how much, and the drills for it</p>' +
      '<button class="btn btn-primary" type="button" data-store-open' +
      (id ? ' data-report="' + esc(id) + '"' : '') + '>See plans</button></div>';
  }
  // The Account screen's plan card: the review a yearly Full includes, used
  // from here because the web's card for it is a price list natively.
  function account(el) {
    if (!el) return;
    var n = on() && me ? (me.expert_credits || 0) : 0;
    el.innerHTML = n > 0
      ? '<div class="acct-body"><p class="acct-p">Your plan includes ' + (n === 1 ? '1 Expert Review' : n + ' Expert Reviews') +
        ': a coach reads one of your reports</p><button class="btn btn-ghost btn-sm" type="button" data-store-review>Choose a report</button></div>'
      : '';
  }
  function useReview() {
    var web = (window.FLAPP_BRIDGE || {}).web || {};
    // Fresh count first: with none left the web's checkout would ask for money.
    Promise.resolve(typeof window.refreshAuth === 'function' && window.refreshAuth()).then(function () {
      if (me && me.expert_credits > 0 && web.startCheckout) web.startCheckout('expert');
      else say('There is no included Expert Review left on this account.');
    });
  }
  document.addEventListener('click', function (e) {
    var b = e.target.closest && e.target.closest('[data-store-open],[data-store-review]');
    if (!b) return;
    if ('storeOpen' in b.dataset) open({ from: b.dataset.report ? 'report' : 'teaser', report: b.dataset.report });
    else useReview();
  });

  window.flappStore = {
    on: on, open: open, manage: manage, authChanged: authChanged, card: card, account: account,
    sells: function (plan) { return on() && !!store.plans && store.plans.indexOf(plan) >= 0; }
  };
})();
