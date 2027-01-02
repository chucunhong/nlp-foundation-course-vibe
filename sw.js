// Giữ khóa học trong máy để học khi không có mạng. Lúc đăng lên GitHub Pages, pages.yml thay 'dev' bằng mã commit,
// nên mỗi lần có nội dung mới trình duyệt tải trọn một bộ tệp cùng phiên bản rồi mới đổi. Bản 'dev' luôn ưu tiên mạng.
const VERSION = 'dev', CACHE = 'nlpf-' + VERSION, PY = 'nlpf-py';
const KATEX = ['AMS-Regular', 'Caligraphic-Bold', 'Caligraphic-Regular', 'Fraktur-Bold', 'Fraktur-Regular', 'Main-Bold', 'Main-BoldItalic', 'Main-Italic', 'Main-Regular', 'Math-BoldItalic', 'Math-Italic', 'SansSerif-Bold', 'SansSerif-Italic', 'SansSerif-Regular', 'Script-Regular', 'Size1-Regular', 'Size2-Regular', 'Size3-Regular', 'Size4-Regular', 'Typewriter-Regular'];
const FILES = ['index.html', 'manifest.webmanifest', 'site/style.css', 'site/data.js', 'site/playgrounds.js', 'site/figures.js', 'site/fig-lessons.js', 'site/notes.js', 'site/mobile.js', 'site/app.js', 'site/vendor/katex.min.css', 'site/vendor/katex.min.js', 'site/vendor/marked.js', 'site/icons/192.png', 'site/icons/512.png', 'site/icons/mask.png', 'site/icons/apple.png',
  ...KATEX.map(f => `site/vendor/fonts/KaTeX_${f}.woff2`)];
self.addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(FILES.map(f => new Request(f, { cache: 'no-cache' }))))));
self.addEventListener('activate', e => e.waitUntil((async () => { for (const k of await caches.keys()) if (k.startsWith('nlpf-') && k !== CACHE && k !== PY) await caches.delete(k); await self.clients.claim(); })()));
self.addEventListener('message', () => self.skipWaiting());
self.addEventListener('fetch', e => {
  const r = e.request, u = new URL(r.url); if (r.method !== 'GET') return;
  if (u.origin === 'https://cdn.jsdelivr.net' && u.pathname.startsWith('/pyodide/')) e.respondWith((async () => {      // Python: tải một lần, địa chỉ có số phiên bản nên không bao giờ cũ
    const c = await caches.open(PY), hit = await c.match(u.href); if (hit) return hit;
    const res = await fetch(r); if (res.ok) e.waitUntil(c.put(u.href, res.clone()).catch(() => { /* hết chỗ */ })); return res;
  })());
  else if (u.origin === location.origin) e.respondWith((async () => {
    const c = await caches.open(CACHE), hit = () => c.match(r.mode === 'navigate' ? 'index.html' : r, { ignoreSearch: true });
    if (VERSION === 'dev') try { return await fetch(r); } catch { return await hit() || Response.error(); }
    return await hit() || fetch(r);
  })());
});
