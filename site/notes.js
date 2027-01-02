// Ghi chú và phần cần xem lại. Lưu trong localStorage 'nlpf:notes'; nạp trước app.js, dùng chung h, T, tr, tex, store…
// Một ghi chú: { id, lesson, lang, key, at, q, hi, hd, text, ok, t, up }
//   key, at: chữ gốc và vị trí để tìm lại đoạn trong bài;  q: chữ để hiển thị (công thức nằm giữa hai ký tự \u0002)
//   hi, hd: số thứ tự và tên mục chứa đoạn đó;  ok: đã nắm;  t, up: lúc tạo, lúc sửa.   Ghi chú cho cả bài thì không có key.
const NOTE_SKIP = '.katex-mathml,.mynotes,.pg,button,svg,.ed .bar,.ed .out', NOTE_HEAD = 'article h2,article h3';
const notes = () => { const a = store.get('notes', []); return Array.isArray(a) ? a : []; };
const notePage = () => document.querySelector('#main .les');
let noteGo = null;                                              // ghi chú cần cuộn tới sau khi mở bài

function toast(msg, act, fn) {
  document.querySelector('#toast')?.remove();
  const el = h('div', { id: 'toast', role: 'status' }, h('span', {}, msg), act ? h('button', { onclick: () => { el.remove(); fn(); } }, act) : null);
  document.body.append(el); setTimeout(() => el.remove(), act ? 8000 : 4500);
}
function saveNotes(list) {                                      // khác store.set: lưu hỏng thì phải báo
  try { localStorage.setItem('nlpf:notes', JSON.stringify(list)); }
  catch { toast(T('Trình duyệt không cho lưu (hết chỗ hoặc đang ở chế độ riêng tư). Ghi chú này chưa được lưu.', 'The browser refused to save (storage full or private mode). This note was not saved.')); return false; }
  noteCount(); return true;
}
const putNote = n => { n.up = Date.now(); const a = notes(), i = a.findIndex(x => x.id === n.id); if (i < 0) a.push(n); else a[i] = n; return saveNotes(a); };
function dropNote(n, redraw) {
  if (!saveNotes(notes().filter(x => x.id !== n.id))) return;
  redraw(); toast(T('Đã xóa ghi chú.', 'Note deleted.'), T('Hoàn tác', 'Undo'), () => { putNote(n); noteRefresh(); });
}
const newNote = o => ({ id: Date.now().toString(36) + Math.random().toString(36).slice(2, 7), lang: LANG, text: '', ok: false, t: Date.now(), ...o });
function noteCount() { const e = document.querySelector('#nc'), n = notes().filter(x => !x.ok).length; if (e) e.textContent = n ? ` (${n})` : ''; }

// ---------- Tìm lại đoạn đã lưu ----------
function flatText(root) {
  const w = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, e => e.nodeType === 3 ? NodeFilter.FILTER_ACCEPT : e.matches(NOTE_SKIP) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_SKIP), nodes = [];
  let s = ''; while (w.nextNode()) { nodes.push([w.currentNode, s.length]); s += w.currentNode.data; }
  return { s, nodes };
}
function locate(F, n) {                                         // đoạn trùng chữ thì lấy chỗ gần vị trí cũ nhất
  if (!n.key || n.lang !== LANG) return null;
  let best = -1; for (let i = F.s.indexOf(n.key); i >= 0; i = F.s.indexOf(n.key, i + 1)) if (best < 0 || Math.abs(i - n.at) < Math.abs(best - n.at)) best = i;
  if (best < 0) return null;
  const end = best + n.key.length, a = F.nodes.find(([x, o]) => o + x.length > best), b = F.nodes.find(([x, o]) => o + x.length >= end), r = document.createRange();
  r.setStart(a[0], best - a[1]); r.setEnd(b[0], end - b[1]); return r;
}
function cleanText(frag) {
  frag.querySelectorAll('.katex').forEach(k => k.replaceWith(`\u0002${k.querySelector('annotation')?.textContent || k.textContent}\u0002`));
  frag.querySelectorAll(NOTE_SKIP).forEach(e => e.remove());
  frag.querySelectorAll('p,li,h1,h2,h3,tr,summary,pre,div').forEach(e => e.append('\n')); frag.querySelectorAll('td,th').forEach(e => e.append('  '));
  return frag.textContent.replace(/[ \t]*\n\s*\n/g, '\n').trim();
}
const headText = e => { const f = document.createDocumentFragment(); f.append(e.cloneNode(true)); return cleanText(f); };
const heads = root => [...root.querySelectorAll(NOTE_HEAD)].filter(e => !e.closest('.pg'));
function grab(root, sel) {                                      // vùng đang bôi đen -> dữ liệu ghi chú
  if (!root || !sel.rangeCount || sel.isCollapsed) return null;
  const r = sel.getRangeAt(0).cloneRange(); if (!root.contains(r.commonAncestorContainer)) return null;
  const math = x => { const e = x.nodeType === 3 ? x.parentElement : x; return e.closest('.katex-display') || e.closest('.katex'); };      // không cắt đôi công thức
  const m1 = math(r.startContainer), m2 = math(r.endContainer); if (m1) r.setStartBefore(m1); if (m2) r.setEndAfter(m2);
  let key = '', at = -1;
  for (const [x, o] of flatText(root).nodes) if (r.intersectsNode(x)) {
    const a = x === r.startContainer ? r.startOffset : 0, b = x === r.endContainer ? r.endOffset : x.length;
    if (b > a) { if (at < 0) at = o + a; key += x.data.slice(a, b); }
  }
  const q = cleanText(r.cloneContents()); if (key.trim().length < 2 || !q) return null;
  const H = heads(root), hi = H.findLastIndex(e => r.comparePoint(e, 0) <= 0);
  return { key, at, q, hi, hd: hi < 0 ? '' : headText(H[hi]), rect: [...sel.getRangeAt(0).getClientRects()].at(-1) || r.getBoundingClientRect() };
}
const quoteEl = q => h('div', { class: 'nq' }, q.split('\u0002').map((s, i) => i % 2 ? h('span', { html: tex(s, false) }) : s));

// ---------- Tô màu trong bài ----------
let painted = [];
function paintNotes() {
  const root = notePage(); painted = [];
  if (root) { const F = flatText(root); for (const n of notes()) if (n.lesson === root.dataset.id) { const r = locate(F, n); if (r) painted.push([n.id, r]); } }
  if (window.Highlight) CSS.highlights.set('note', new Highlight(...painted.map(x => x[1])));      // trình duyệt cũ: không tô màu, ghi chú vẫn dùng được
  if (root) heads(root).forEach(e => { const b = e.querySelector('.nb'); if (b) { const on = notes().some(n => n.lesson === root.dataset.id && n.sec && n.hi === +b.dataset.i); b.textContent = on ? T('★ Đã lưu', '★ Saved') : T('☆ Lưu', '☆ Save'); b.classList.toggle('on', on); } });
}
function noteRefresh() {
  const root = notePage(); if (root) { paintNotes(); root.querySelector('.mynotes').replaceWith(lessonNotes(root.dataset.id)); } else if (location.hash === '#/ghi-chu') route();
}
function gotoNote(n) {
  const root = notePage(), r = locate(flatText(root), n), el = r ? r.startContainer.parentElement : heads(root)[n.hi];
  if (!n.key) return root.querySelector('.mynotes').scrollIntoView();
  for (let d = el; d && d !== root; d = d.parentElement) if (d.tagName === 'DETAILS') d.open = true;
  (el || root).scrollIntoView({ block: r ? 'center' : 'start' });
  if (!r) toast(n.lang !== LANG ? T('Đoạn này được lưu ở bản tiếng Anh. Đây là mục tương ứng.', 'This passage was saved in the Vietnamese version. This is the matching section.') : T('Nội dung đoạn này đã đổi từ lúc bạn lưu. Đây là mục chứa nó.', 'This passage has changed since you saved it. This is the section it was in.'));
  else if (window.Highlight) { CSS.highlights.set('note-now', new Highlight(r)); setTimeout(() => CSS.highlights.delete('note-now'), 2500); }
}
function openNote(n) { if (notePage()?.dataset.id === n.lesson) gotoNote(n); else { noteGo = n; location.hash = '#/b/' + n.lesson; } }

// ---------- Ô ghi chú nổi ----------
let pop = null;
const closePop = () => { pop?.remove(); pop = null; };
function floatAt(el, rect) {
  closePop(); pop = el; document.body.append(el);
  if (small.matches && el.classList.contains('npop') || touch.matches && el.classList.contains('nsave')) return;      // điện thoại: vị trí cố định trong CSS, tránh bàn phím và menu chọn chữ
  el.style.left = Math.max(8, Math.min(rect.left, document.documentElement.clientWidth - el.offsetWidth - 8)) + 'px';
  el.style.top = Math.max(8, rect.bottom + el.offsetHeight + 10 > innerHeight ? rect.top - el.offsetHeight - 8 : rect.bottom + 8) + 'px';
}
const noteBox = n => {
  const a = h('textarea', { rows: 3, 'aria-label': T('Nội dung ghi chú', 'Note text'), placeholder: T('Viết ghi chú (không bắt buộc)…', 'Write a note (optional)…') }); a.value = n.text;
  a.addEventListener('input', () => { n.text = a.value; putNote(n); }); return a;
};
function editPop(n, rect) {
  const a = noteBox(n), el = h('div', { class: 'npop', role: 'dialog', 'aria-label': T('Ghi chú', 'Note') }, h('b', {}, T('Đã lưu để xem lại', 'Saved for later')), a,
    h('div', { class: 'row' }, h('button', { class: 'pri', onclick: () => { closePop(); noteRefresh(); } }, T('Xong', 'Done')), h('button', { onclick: () => { closePop(); dropNote(n, noteRefresh); } }, T('Xóa', 'Delete')), h('a', { href: '#/ghi-chu' }, T('Xem tất cả', 'See all'))));
  floatAt(el, rect); a.focus({ preventScroll: true });
}
function keep(g, rect) {
  const lesson = notePage().dataset.id, old = notes().find(n => n.lesson === lesson && n.lang === LANG && n.key === g.key && (g.sec ? n.sec : n.at === g.at));
  const { rect: _, ...data } = g, n = old || newNote({ lesson, ...data }); if (!old && !putNote(n)) return;
  getSelection().removeAllRanges(); noteRefresh(); editPop(n, rect);
}
function headButtons(root) {
  heads(root).forEach((e, i) => e.append(h('button', { class: 'nb', 'data-i': i, title: T('Lưu mục này để xem lại', 'Save this section for later'), onclick: ev => {
    const n = notes().find(x => x.lesson === root.dataset.id && x.sec && x.hi === i), rect = ev.currentTarget.getBoundingClientRect(); if (n) return editPop(n, rect);
    const F = flatText(root), t = flatText(e).s; keep({ key: t, at: F.nodes.find(([x]) => e.contains(x))[1], q: headText(e), hi: i, hd: headText(e), sec: true }, rect);
  } })));
}
let selTimer;
document.addEventListener('selectionchange', () => { clearTimeout(selTimer); selTimer = setTimeout(() => {
  if (pop?.classList.contains('npop')) return;
  const g = grab(notePage(), getSelection()); if (!g) return closePop();
  floatAt(h('button', { class: 'nsave pri', onmousedown: e => e.preventDefault(), onclick: () => keep(g, g.rect) }, T('★ Lưu để xem lại', '★ Save for later')), g.rect);
}, 250); });
document.addEventListener('click', e => {                       // bấm vào chữ đã tô màu thì mở ghi chú
  if (pop?.contains(e.target) || e.target.closest?.('a,button,summary,input,textarea,.ed') || !getSelection().isCollapsed) return;
  if (pop?.classList.contains('npop')) { closePop(); noteRefresh(); return; }
  const hit = painted.find(([, r]) => [...r.getClientRects()].some(b => e.clientX >= b.left && e.clientX <= b.right && e.clientY >= b.top && e.clientY <= b.bottom)), n = hit && notes().find(x => x.id === hit[0]);
  if (n) editPop(n, { left: e.clientX, top: e.clientY - 10, bottom: e.clientY + 10 });
});
document.addEventListener('keydown', e => { if (e.key === 'Escape' && pop) { const edit = pop.classList.contains('npop'); closePop(); if (edit) noteRefresh(); } });
document.addEventListener('focusout', e => { if (e.target.closest?.('.ed')) setTimeout(paintNotes); });      // ô code tô màu lại cú pháp khi rời khỏi
addEventListener('scroll', () => { if (!touch.matches && pop?.classList.contains('nsave')) closePop(); }, { passive: true });

// ---------- Danh sách ----------
function noteCard(n, redraw) {
  const okBtn = h('button', { onclick: () => { n.ok = !n.ok; if (putNote(n)) redraw(); } }, n.ok ? T('Cần xem lại', 'Review again') : T('✓ Đã nắm', '✓ Got it'));
  return h('div', { class: 'note' + (n.ok ? ' ok1' : '') }, n.key ? quoteEl(n.q) : null, h('div', { class: 's' }, [n.sec ? T('Cả mục', 'Whole section') : n.key ? n.hd && T('Mục: ', 'Section: ') + n.hd.replaceAll('\u0002', '') : T('Ghi chú cho cả bài', 'Note on the whole lesson'), new Date(n.t).toLocaleDateString(LANG)].filter(Boolean).join(' · ')), noteBox(n),
    h('div', { class: 'row' }, lessonById[n.lesson] && n.key ? h('button', { onclick: () => openNote(n) }, T('Mở trong bài', 'Open in lesson')) : null, okBtn, h('button', { onclick: () => dropNote(n, redraw) }, T('Xóa', 'Delete'))));
}
function lessonNotes(id) {                                      // khối ở cuối mỗi bài
  const a = notes().filter(n => n.lesson === id).sort((x, y) => (x.at ?? 1e9) - (y.at ?? 1e9));
  return h('section', { class: 'mynotes' }, h('h2', {}, T('Ghi chú của bạn', 'Your notes')), a.length ? a.map(n => noteCard(n, noteRefresh)) : h('p', { class: 'meta' }, T('Bôi đen một đoạn trong bài, hoặc bấm “☆ Lưu” cạnh tên mục, để giữ lại xem sau.', 'Select any passage, or press “☆ Save” next to a heading, to keep it for later.')),
    h('button', { onclick: () => { if (putNote(newNote({ lesson: id }))) { noteRefresh(); [...document.querySelectorAll('.mynotes textarea')].at(-1).focus(); } } }, T('Thêm ghi chú cho cả bài', 'Add a note on the whole lesson')));
}
const saveFile = (name, type, s) => { const u = URL.createObjectURL(new Blob([s], { type })); h('a', { href: u, download: name }).click(); setTimeout(() => URL.revokeObjectURL(u), 1000); };
const noteTitle = id => lessonById[id] ? tr(lessonById[id].title) : id;
function notesMd(list) {
  let last = '', out = `# ${T('Ghi chú NLP Foundation', 'NLP Foundation notes')}\n`;
  for (const n of list) { if (n.lesson !== last) out += `\n## ${noteTitle(last = n.lesson)}\n`; out += '\n' + (n.key ? n.q.replaceAll('\u0002', '$').split('\n').map(s => '> ' + s).join('\n') + '\n\n' : '') + (n.text ? n.text + '\n\n' : '') + `- [${n.ok ? 'x' : ' '}] ${T('Đã nắm', 'Got it')}\n`; }
  return out;
}
function importNotes(s) {                                       // gộp theo id, bản sửa sau cùng thắng; chỉ nhận đúng các trường đã biết
  const file = JSON.parse(s), src = file.notes; if (!Array.isArray(src)) throw new Error('notes');
  const all = new Map(notes().map(n => [n.id, n])), str = x => typeof x === 'string' ? x : '', num = x => Number.isFinite(x) ? x : 0; let c = 0;
  for (const x of src) {
    if (!x || !str(x.id) || !str(x.lesson)) continue;
    const n = { id: x.id, lesson: x.lesson, lang: x.lang === 'en' ? 'en' : 'vi', text: str(x.text), ok: !!x.ok, t: num(x.t), up: num(x.up) };
    if (str(x.key)) Object.assign(n, { key: x.key, at: num(x.at), q: str(x.q) || x.key, hi: num(x.hi), hd: str(x.hd) }, x.sec ? { sec: true } : {});
    if (!all.has(n.id) || all.get(n.id).up < n.up) { all.set(n.id, n); c++; }
  }
  if (!saveNotes([...all.values()])) return -1;
  const done = store.get('done', {}), srs = store.get('srs', {});      // tiến độ: bài đã học thì giữ, thẻ ôn lấy lịch muộn hơn
  for (const [k, v] of Object.entries(file.done || {})) if (v === true && lessonById[k]) done[k] = true;
  for (const [k, v] of Object.entries(file.srs || {})) if (Number.isInteger(v?.b) && v.b >= 0 && v.b <= 5 && Number.isInteger(v.due) && lessonById[k.split(':')[0]] && !(srs[k]?.due >= v.due)) srs[k] = { b: v.b, due: v.due };
  store.set('done', done); store.set('srs', srs); return c;
}
let noteShow = 'todo', noteQuery = '';
function pageNotes() {
  const list = h('div'), order = Object.fromEntries(D.lessons.map((l, i) => [l.id, i])), day = new Date().toLocaleDateString('sv');
  const sorted = () => notes().sort((a, b) => (order[a.lesson] ?? 999) - (order[b.lesson] ?? 999) || (a.at ?? 1e9) - (b.at ?? 1e9));
  const sel = h('select', { 'aria-label': T('Lọc ghi chú', 'Filter notes') }, [['todo', T('Cần xem lại', 'To review')], ['ok', T('Đã nắm', 'Got it')], ['all', T('Tất cả', 'All')]].map(([v, t]) => h('option', { value: v, selected: v === noteShow }, t)));
  const box = h('input', { type: 'search', value: noteQuery, placeholder: T('Tìm trong ghi chú…', 'Search notes…'), 'aria-label': T('Tìm trong ghi chú', 'Search notes') });
  const draw = () => {
    const all = sorted(), q = fold(noteQuery.trim()), a = all.filter(n => (noteShow === 'all' || !!n.ok === (noteShow === 'ok')) && fold(`${n.q || ''} ${n.text} ${n.hd || ''} ${noteTitle(n.lesson)}`).includes(q)); let last = null;
    list.replaceChildren(...(a.length ? a.flatMap(n => [n.lesson !== last ? h('h2', {}, lessonById[last = n.lesson] ? h('a', { href: '#/b/' + n.lesson }, noteTitle(n.lesson)) : noteTitle(n.lesson)) : null, noteCard(n, draw)]).filter(Boolean)
      : [h('p', {}, all.length ? T('Không có ghi chú nào khớp bộ lọc.', 'No notes match this filter.') : T('Chưa có ghi chú nào. Mở một bài, bôi đen đoạn muốn xem lại rồi bấm “★ Lưu để xem lại”.', 'No notes yet. Open a lesson, select a passage and press “★ Save for later”.'))]));
  };
  sel.addEventListener('input', () => { noteShow = sel.value; draw(); }); box.addEventListener('input', () => { noteQuery = box.value; draw(); }); draw();
  const file = h('input', { type: 'file', accept: '.json,application/json', hidden: true, onchange: async () => {
    try { const c = importNotes(await file.files[0].text()); if (c >= 0) { draw(); side(); noteCount(); toast(T(`Đã nhập ${c} ghi chú mới hoặc mới hơn, cùng tiến độ học.`, `Imported ${c} new or newer notes, plus your progress.`)); } } catch { toast(T('Không đọc được file này. Hãy chọn file sao lưu .json tải từ trang này.', 'Could not read this file. Choose a .json backup downloaded from this page.')); }
    file.value = '';
  } });
  return h('article', {}, h('h1', {}, T('Ghi chú và phần cần xem lại', 'Notes and saved passages')), h('p', { class: 'meta' }, T('Ghi chú nằm trong trình duyệt này, không gửi đi đâu. Xóa dữ liệu duyệt web là mất, nên thỉnh thoảng hãy tải bản sao lưu. File đó gồm ghi chú, bài đã học và lịch ôn; nhập nó trên máy khác để học tiếp, ví dụ từ máy tính sang điện thoại.', 'Notes stay in this browser and are never sent anywhere. Clearing browsing data erases them, so download a backup now and then. The file holds your notes, learned lessons and review schedule; import it on another device to carry on there, for example from computer to phone.')),
    h('div', { class: 'row' }, sel, box), h('div', { class: 'row' }, h('button', { onclick: () => saveFile(`nlp-notes-${day}.json`, 'application/json', JSON.stringify({ app: 'nlp-foundation', notes: notes(), done: store.get('done', {}), srs: store.get('srs', {}) }, null, 1)) }, T('Tải bản sao lưu', 'Download backup')), h('button', { onclick: () => file.click() }, T('Nhập bản sao lưu', 'Import backup')), h('button', { onclick: () => saveFile(`nlp-notes-${day}.md`, 'text/markdown', notesMd(sorted())) }, T('Xuất Markdown', 'Export Markdown')), file), list);
}
