// Giao diện điện thoại và phần cài như ứng dụng. Nạp trước app.js; app.js gọi mobileRoute() sau mỗi lần đổi trang.
const small = matchMedia('(max-width:960px)'), touch = matchMedia('(pointer:coarse)');
const icon = d => h('span', { class: 'ic', html: `<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${d}"/></svg>` });
const [topBar, tabBar, shade, lineEl] = [['header', 'top'], ['nav', 'tabs'], ['div', 'shade'], ['i', '']].map(([t, id]) => { const e = document.createElement(t); if (id) { e.id = id; document.body.append(e); } return e; });      // h() nằm ở app.js, lúc này chưa có
shade.onclick = () => drawer(false);

function drawer(on) {
  document.querySelector('#side').classList.toggle('open', on); document.body.classList.toggle('lock', on);
  document.querySelector('#tabs button')?.setAttribute('aria-expanded', String(on));
  if (on) document.querySelector('#side .it.on')?.scrollIntoView({ block: 'center' });
}
addEventListener('keydown', e => { if (e.key === 'Escape') drawer(false); });
small.addEventListener('change', () => drawer(false));

// ---------- Nhớ chỗ đang đọc ----------
history.scrollRestoration = 'manual';
const scrollMax = () => Math.max(1, document.documentElement.scrollHeight - innerHeight);
let posTimer;
addEventListener('scroll', () => {
  lineEl.style.width = 100 * Math.min(1, scrollY / scrollMax()) + '%';
  clearTimeout(posTimer); const id = notePage()?.dataset.id; if (id) posTimer = setTimeout(() => { if (notePage()?.dataset.id === id) store.set('pos', { id, r: +(scrollY / scrollMax()).toFixed(4) }); }, 300);
}, { passive: true });
function backToPlace(quiet) {                                   // mở lại đúng bài đang đọc dở thì về chỗ cũ
  const p = store.get('pos', null), id = notePage()?.dataset.id;
  if (!id || p?.id !== id || !(p.r > .04 && p.r < .96)) return;
  scrollTo(0, p.r * scrollMax());
  if (!quiet) toast(T('Đã về chỗ bạn đọc dở.', 'Back to where you stopped.'), T('Về đầu bài', 'Go to the top'), () => scrollTo(0, 0));
  document.querySelector('#toast')?.classList.add('place');
}

let lastPage = null;
function mobileRoute(jump) {
  drawer(false); document.querySelector('#zoom')?.close(); document.querySelector('#toast.place')?.remove();
  const cur = location.hash.split('/')[1] || '', home = !cur;
  topBar.replaceChildren(home ? h('span') : h('button', { 'aria-label': T('Quay lại', 'Back'), onclick: () => history.length > 1 ? history.back() : (location.hash = '#/') }, icon('M15 5l-7 7 7 7')), h('b', {}, home ? 'NLP Foundation' : document.querySelector('#main h1, #main .pg > h3')?.textContent || ''), lineEl);
  const tab = (p, t, d) => h('a', { href: '#/' + p, class: cur === p ? 'on' : '', 'aria-current': cur === p ? 'page' : null }, icon(d), t);
  tabBar.replaceChildren(h('button', { 'aria-expanded': 'false', onclick: () => drawer(!document.querySelector('#side').classList.contains('open')) }, icon('M4 6h16M4 12h16M4 18h10'), T('Mục lục', 'Contents')), tab('', T('Lộ trình', 'Path'), 'M4 11l8-7 8 7v9h-5v-6H9v6H4z'), tab('on-tap', T('Ôn tập', 'Review'), 'M20 12a8 8 0 1 1-2.5-5.8M20 3v4h-4'), tab('ghi-chu', T('Ghi chú', 'Notes'), 'M6 3h12v18l-6-4.5L6 21z'), tab('playground', T('Thử', 'Play'), 'M5 7h8M17 7h2M5 17h2M11 17h8M15 4.5v5M9 14.5v5'));
  lineEl.style.width = 0;
  if (!jump) backToPlace(lastPage === location.hash);
  lastPage = location.hash;
}

// ---------- Xem hình toàn màn hình, tự xoay ngang khi máy đang dọc ----------
function zoomFig(svg) {
  const [, , w, ht] = svg.getAttribute('viewBox').split(' ').map(Number), pic = svg.cloneNode(true);
  const fit = () => { const W = innerWidth - 16, H = innerHeight - 16, turn = H > W && w > ht, k = turn ? Math.min(H / w, W / ht) : Math.min(W / w, H / ht); pic.style.cssText = `width:${w * k}px;height:${ht * k}px;max-width:none;transform:translate(-50%,-50%)${turn ? ' rotate(90deg)' : ''}`; };
  const box = h('dialog', { id: 'zoom', 'aria-label': svg.getAttribute('aria-label'), onclick: () => box.close(), onclose: () => { removeEventListener('resize', fit); box.remove(); } }, pic, h('button', { autofocus: true }, T('Đóng', 'Close')));
  document.body.append(box); addEventListener('resize', fit); fit(); box.showModal();
}

// ---------- Cài vào điện thoại, học khi không có mạng ----------
let askInstall = null;
const installed = () => matchMedia('(display-mode:standalone)').matches || navigator.standalone === true;
addEventListener('beforeinstallprompt', e => { e.preventDefault(); askInstall = e; if (!location.hash.split('/')[1]) document.querySelector('.inst')?.replaceWith(installHint()); });
function installHint() {                                        // hiện ở trang chủ trên điện thoại, khi chưa cài
  if (!/^http/.test(location.protocol) || !small.matches || installed()) return null;
  return h('section', { class: 'bridge inst' }, h('p', {}, h('b', {}, T('Học như một ứng dụng, kể cả khi mất mạng', 'Study it like an app, even offline'))),
    askInstall ? h('p', {}, h('button', { class: 'pri', onclick: async () => { const a = askInstall; askInstall = null; a.prompt(); await a.userChoice; route(); } }, T('Cài vào máy', 'Install')))
      : h('p', {}, /iPhone|iPad/.test(navigator.userAgent) ? T('Trong Safari: bấm nút Chia sẻ, rồi “Thêm vào MH chính”. Hãy cài trước khi bắt đầu học, vì tiến độ trong Safari không tự chuyển sang ứng dụng.', 'In Safari: tap Share, then “Add to Home Screen”. Do this before you start, because progress made in Safari does not move to the app.') : T('Mở menu ⋮ của trình duyệt, chọn “Cài đặt ứng dụng” hoặc “Thêm vào màn hình chính”.', 'Open the browser menu ⋮ and choose “Install app” or “Add to Home screen”.')));
}
if ('serviceWorker' in navigator && /^http/.test(location.protocol)) addEventListener('load', async () => {
  let go = false; navigator.serviceWorker.addEventListener('controllerchange', () => { if (go) location.reload(); });
  try {
    const reg = await navigator.serviceWorker.register('sw.js');
    const ready = w => toast(T('Có bản mới của khóa học.', 'A new edition is ready.'), T('Tải lại', 'Reload'), () => { go = true; w.postMessage('dùng bản mới'); });
    if (reg.waiting && navigator.serviceWorker.controller) ready(reg.waiting);
    reg.addEventListener('updatefound', () => { const w = reg.installing; w.addEventListener('statechange', () => { if (w.state === 'installed' && navigator.serviceWorker.controller) ready(w); }); });
  } catch { /* trình duyệt chặn: trang vẫn chạy khi có mạng */ }
  navigator.storage?.persist?.();                               // xin trình duyệt đừng tự dọn ghi chú và tiến độ
});
