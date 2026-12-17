// Maruti service worker: caches the app shell so it opens instantly (data is always fetched live).
const SHELL = "maruti-shell-v1";
const ASSETS = ["/maruti", "/static/maruti/icon-192.png", "/static/maruti/icon-512.png"];
self.addEventListener("install", e => { e.waitUntil(caches.open(SHELL).then(c => c.addAll(ASSETS)).then(() => self.skipWaiting())); });
self.addEventListener("activate", e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== SHELL).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener("fetch", e => {
  const u = new URL(e.request.url);
  if (e.request.method !== "GET" || u.pathname.startsWith("/maruti/api")) return;   // never cache data
  if (u.pathname === "/maruti" || u.pathname === "/maruti/") {
    e.respondWith(fetch(e.request).then(r => { const c = r.clone(); caches.open(SHELL).then(s => s.put("/maruti", c)); return r; })
      .catch(() => caches.match("/maruti")));
  }
});
