// Build the Capacitor web bundle (www/) from the production SPA.
//
// Copies backend/app/static assets and injects the mobile config + platform
// bridge into <head>. The web build is never touched — this is a one-way copy.
//
//   node scripts/sync-www.mjs                        -> apiBase https://getflapp.com
//   node scripts/sync-www.mjs --api-base http://127.0.0.1:8099   (local testing)
//   node scripts/sync-www.mjs --rc-test-key test_...             (debug builds only:
//       RevenueCat's Test Store. It crashes a release build by design.)
import { cpSync, mkdirSync, readFileSync, readdirSync, writeFileSync, existsSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const mobileDir = resolve(here, '..');
const staticDir = resolve(mobileDir, '..', 'backend', 'app', 'static');
const wwwDir = join(mobileDir, 'www');

const arg = (name) => { const i = process.argv.indexOf(name); return i > -1 ? process.argv[i + 1] : null; };
const apiBase = arg('--api-base') || 'https://getflapp.com';

// RevenueCat's public SDK keys: they identify the app and read nothing but the
// signed-in customer's own purchases, so they ship in the bundle. No key for a
// platform -> that app sells nothing (bridge/store.js). Android gets one when
// Play sells the plans.
const testKey = arg('--rc-test-key');
if (testKey && !testKey.startsWith('test_')) throw new Error('--rc-test-key takes a Test Store key (test_...)');
const rcKeys = testKey ? { ios: testKey, android: testKey } : { ios: 'appl_dTdYTxmLXGxGWfHLieHyhuOLDGU' };

// On Windows a local preview server (or an editor) can hold a handle on www/,
// and a plain rm then dies with EPERM mid-build. Retry, then fall back to
// emptying the directory in place -- the rebuild overwrites everything anyway.
try {
  rmSync(wwwDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 120 });
} catch (err) {
  if (err.code !== 'EPERM' && err.code !== 'EBUSY') throw err;
  for (const entry of readdirSync(wwwDir)) {
    try { rmSync(join(wwwDir, entry), { recursive: true, force: true, maxRetries: 3, retryDelay: 120 }); }
    catch { /* a locked leftover is fine: it is about to be overwritten */ }
  }
}
mkdirSync(wwwDir, { recursive: true });

// 0. Product analytics. On the web the server injects the PostHog loader into
// every page it serves (backend/app/services/analytics.py); the bundle is a
// copy of index.html off disk, so it never had one and the store apps sent
// nothing. Take the loader the live server serves, and ship PostHog's library
// inside the app instead of fetching code at run time. No network or no key
// -> the bundle builds without analytics, as before: every call site in the
// SPA already no-ops when window.flappAnalytics is absent.
const VENDOR_JS = 'vendor/posthog-array.js';
async function analyticsLoader() {
  try {
    const page = await (await fetch(apiBase.replace(/\/+$/, '') + '/app')).text();
    const m = page.match(/<script>\(function\(w,d\)\{\s*var KEY=[\s\S]*?<\/script>/);
    if (!m) return null;
    const assets = (m[0].match(/ASSETS=("[^"]+")/) || [])[1];
    if (!assets) return null;
    const lib = await fetch(JSON.parse(assets) + '/static/array.js');
    if (!lib.ok) return null;
    const script = m[0].replace("ASSETS+'/static/array.js'", JSON.stringify(VENDOR_JS));
    if (script === m[0]) return null;   // the loader changed shape: build without it
    return { script, lib: await lib.text() };
  } catch (err) {
    console.warn('analytics loader not fetched, building without it:', err.message);
    return null;
  }
}
const analytics = await analyticsLoader();

// 1. index.html with the injected config + bridge (before </head>).
let html = readFileSync(join(staticDir, 'index.html'), 'utf8');
const inject = [
  '<script>window.FLAPP_MOBILE_CONFIG=' + JSON.stringify({ apiBase, webOrigin: 'https://getflapp.com', rcKeys }) + ';</script>',
  // Before the bridge, which registers the platform on window.flappAnalytics.
  ...(analytics ? [analytics.script] : []),
  '<script src="bridge.js"></script>',
  // After the bridge: the plans, sold by the store.
  '<link rel="stylesheet" href="store.css">',
  '<script src="store.js"></script>',
].join('\n');
if (!html.includes('</head>')) throw new Error('index.html has no </head> to inject into');
html = html.replace('</head>', inject + '\n</head>');
// The app draws under the status bar (viewport-fit=cover) so the header can
// own that strip -- bridge.js pads it by env(safe-area-inset-top). Pinch zoom
// is off: iOS zooms into any focused field under 16px and never zooms back,
// which left the first TestFlight build pannable sideways after login.
const viewportRe = /<meta name="viewport" content="[^"]*">/;
if (!viewportRe.test(html)) throw new Error('index.html has no viewport meta to replace');
html = html.replace(viewportRe,
  '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover, maximum-scale=1, user-scalable=no">');
writeFileSync(join(wwwDir, 'index.html'), html);

// 2. Bridge + static assets the SPA references by absolute path.
for (const f of ['bridge.js', 'store.js', 'store.css']) cpSync(join(mobileDir, 'bridge', f), join(wwwDir, f));
if (analytics) {
  mkdirSync(join(wwwDir, 'vendor'), { recursive: true });
  writeFileSync(join(wwwDir, VENDOR_JS), analytics.lib);
}
for (const asset of ['app.css', 'tokens.css', 'favicon.svg', 'apple-touch-icon.png']) {
  const src = join(staticDir, asset);
  if (existsSync(src)) cpSync(src, join(wwwDir, asset));
}
if (existsSync(join(staticDir, 'media'))) {
  cpSync(join(staticDir, 'media'), join(wwwDir, 'media'), { recursive: true });
}
// Deliberately NOT copied: sw.js + manifest (service workers don't run on the
// capacitor:// scheme; registration in the SPA fails silently by design).

console.log(`www/ built (apiBase=${apiBase}, analytics ${analytics ? 'on' : 'OFF'}${testKey ? ', TEST STORE' : ''})`);
