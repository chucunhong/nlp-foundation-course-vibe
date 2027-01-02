// Trình hiển thị khóa học. Dữ liệu nằm trong site/data.js (sinh bởi tools/build.py).
const D = window.COURSE, $ = (s, r = document) => r.querySelector(s);
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'html') e.innerHTML = v;
    else if (v === true) e.setAttribute(k, '');
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter(x => x != null && x !== false));
  return e;
};
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem('nlpf:' + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('nlpf:' + k, JSON.stringify(v)); } catch { /* chế độ riêng tư */ } },
};
let LANG = store.get('lang', 'vi');
const T = (vi, en) => LANG === 'en' ? en : vi;                 // chọn chuỗi theo ngôn ngữ
const tr = o => (o && typeof o === 'object') ? (o[LANG] || o.vi) : o;   // dữ liệu {vi, en}
const lessonById = Object.fromEntries(D.lessons.map(l => [l.id, l]));
const fold = s => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd');

// ---------- Markdown + công thức ----------
const tex = (s, display) => katex.renderToString(s, { displayMode: display, throwOnError: false });
function renderMd(src) {
  const hold = [];
  const keep = html => `\u0001${hold.push(html) - 1}\u0001`;
  const fences = [];
  src = src.replace(/^```(\w*)\n([\s\S]*?)^```$/gm, (_, lang, body) => `\n<div data-f="${fences.push({ lang, body: body.replace(/\n$/, '') }) - 1}"></div>\n`);
  src = src.replace(/`[^`\n]+`/g, m => keep(`<code>${esc(m.slice(1, -1))}</code>`));
  src = src.replace(/\$\$([\s\S]+?)\$\$/g, (_, t) => keep(tex(t, true)));
  src = src.replace(/\$([^$\n]+?)\$/g, (_, t) => keep(tex(t, false)));
  src = src.replace(/\[\[([\w-]+)\]\]/g, (_, id) => `[${tr(lessonById[id].title)}](#/b/${id})`);
  src = src.replace(/^::fig ([\w-]+)::$/gm, '\n<div data-fig="$1"></div>\n');
  src = src.replace(/^::play ([\w-]+)::$/gm, '\n<div data-play="$1"></div>\n');
  src = src.replace(/^::more (.+)::$/gm, (_, t) => `<details class="more"><summary><b>${T('Đọc thêm', 'Read more')}</b> ${marked.parseInline(t)}</summary>\n`).replace(/^::end::$/gm, '\n</details>\n');
  src = src.replace(/^::math::$/gm, () => `\n<div class="math"><b class="t">${T('Hiểu công thức', 'Understanding the formula')}</b>\n`).replace(/^::endmath::$/gm, '\n</div>\n');
  const html = marked.parse(src).replace(/\u0001(\d+)\u0001/g, (_, i) => hold[i]);
  return { html, fences };
}
const inline = s => renderMd(s).html.replace(/^<p>|<\/p>\s*$/g, '');

// ---------- Trình sửa code ----------
function hl(src) {
  const re = /("""[\s\S]*?"""|'''[\s\S]*?'''|[rf]?"(?:\\.|[^"\\\n])*"|[rf]?'(?:\\.|[^'\\\n])*')|(#[^\n]*)|\b(def|class|return|for|in|if|else|elif|while|import|from|as|with|lambda|not|and|or|is|None|True|False|yield|assert|break|continue|pass|raise|try|except|global)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b|\b([A-Za-z_]\w*)(?=\()/g;
  let out = '', last = 0, m;
  while ((m = re.exec(src))) {
    const c = m[1] ? 'st' : m[2] ? 'cm' : m[3] ? 'kw' : m[4] ? 'nu' : 'fn';
    out += esc(src.slice(last, m.index)) + `<span class="${c}">${esc(m[0])}</span>`; last = re.lastIndex;
  }
  return out + esc(src.slice(last));
}
let pyReady = null;
function loadPy(say) {
  return pyReady ??= (async () => {
    say(T('Đang tải Python cho trình duyệt (lần đầu khoảng 15 MB, cần mạng)…', 'Loading Python for the browser (about 15 MB the first time, needs a connection)…'));
    await new Promise((ok, no) => document.head.append(h('script', { src: PYODIDE + 'pyodide.js', crossorigin: 'anonymous', onload: ok, onerror: () => no(new Error(T('Không tải được Pyodide. Hãy kiểm tra mạng, hoặc chạy đoạn code này bằng Python trên máy.', 'Could not load Pyodide. Check your connection, or run this snippet with Python on your machine.'))) })));
    const py = await loadPyodide({ indexURL: PYODIDE });
    await py.loadPackage('numpy');
    return py;
  })().catch(e => { pyReady = null; throw e; });
}
const spaces = {};           // mỗi bài học có một không gian biến riêng
function editor(lessonId, idx, code, eds) {
  const key = `code:${lessonId}:${idx}`, saved = store.get(key, null);
  const box = h('code', { contenteditable: touch.matches ? 'false' : 'plaintext-only', spellcheck: 'false', autocapitalize: 'off', autocorrect: 'off', 'aria-label': T('Đoạn code có thể sửa', 'Editable code') });
  const out = h('div', { class: 'out', hidden: true }), note = h('span', {}, saved && saved !== code ? T('Bản bạn đã sửa', 'Your edited version') : '');
  const show = s => { box.innerHTML = hl(s) + '\n'; }, text = () => box.textContent.replace(/\n$/, '');
  show(saved ?? code);
  box.addEventListener('blur', () => { if (touch.matches) { box.contentEditable = 'false'; me.el.classList.remove('editing'); } const t = text(); store.set(key, t === code ? null : t); note.textContent = t === code ? '' : T('Bản bạn đã sửa', 'Your edited version'); show(t); });
  box.addEventListener('input', () => { me.ran = false; });
  box.addEventListener('keydown', e => {
    if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); document.execCommand('insertText', false, '    '); }
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); }
    if (e.key === 'Escape') box.blur();
  });
  const say = (s, err) => { out.hidden = false; out.className = 'out' + (err ? ' err' : ''); out.textContent = s; };
  const me = {
    ran: false, exec(py) {
      const ns = spaces[lessonId] ??= py.runPython('{"__name__":"__main__"}'); let buf = '';
      py.setStdout({ batched: s => { buf += s + '\n'; } });
      try { py.runPython(text(), { globals: ns }); me.ran = true; say(buf.trimEnd() || T('Chạy xong, không in gì.', 'Finished, nothing printed.')); return true; }
      catch (e) { say(buf + String(e.message).split('\n').filter(l => !l.includes('_pyodide')).slice(-7).join('\n'), true); return false; }
    },
  };
  async function run() {
    btn.disabled = true;
    try { const py = await loadPy(say); for (const e of eds.slice(0, idx)) if (!e.ran && !e.exec(py)) { say(T('Một đoạn code phía trên bị lỗi. Sửa đoạn đó trước.', 'A snippet above this one fails. Fix that first.'), true); return; } me.exec(py); }
    catch (e) { say(e.message, true); } finally { btn.disabled = false; }
  }
  const btn = h('button', { class: 'pri', onclick: run }, T('Chạy', 'Run'));
  eds[idx] = me;
  // màn hình cảm ứng: chạm vào code để cuộn hay bôi đen không bật bàn phím; muốn sửa thì bấm nút
  const edit = touch.matches && [h('button', { class: 'ce', onclick: () => { box.contentEditable = 'plaintext-only'; me.el.classList.add('editing'); box.focus(); } }, T('Sửa code', 'Edit code')),
    h('button', { class: 'ct', onmousedown: e => e.preventDefault(), onclick: () => document.execCommand('insertText', false, '    ') }, T('Thụt lề', 'Indent'))];
  me.el = h('div', { class: 'ed' }, h('pre', {}, box), h('div', { class: 'bar' }, btn, edit,
    h('button', { onclick: () => { show(code); store.set(key, null); note.textContent = ''; me.ran = false; } }, T('Khôi phục', 'Reset')), note, touch.matches ? null : h('span', {}, T('Ctrl+Enter để chạy', 'Ctrl+Enter to run'))), out);
  return me.el;
}
const parseQuiz = body => body.split(/^Q:\s*/m).slice(1).map(x => { const [q, ...a] = x.split(/^A:\s*/m); return { q: q.trim(), a: a.join('').trim() }; });
const rawFence = f => h('pre', {}, h('code', { html: f.lang === 'py' ? hl(f.body) : esc(f.body) }));

// ---------- Chữ viết tắt ----------
const gloss = new Map(D.glossary.map(g => [g.k, g])), glossRe = new RegExp(`(?<![\\w-])(${D.glossary.map(g => g.k).join('|')})(?=s?(?!\\w))`, 'g');
const tip = h('div', { id: 'tip', role: 'tooltip', hidden: true });
function showTip(e) {
  const g = gloss.get(e.target.textContent), r = e.target.getBoundingClientRect();
  tip.replaceChildren(h('b', {}, g.full), h('div', {}, tr(g.mean))); tip.hidden = false; document.body.append(tip);
  tip.style.left = Math.max(8, Math.min(r.left, innerWidth - tip.offsetWidth - 8)) + 'px';
  tip.style.top = (r.bottom + tip.offsetHeight + 8 > innerHeight ? r.top - tip.offsetHeight - 6 : r.bottom + 6) + 'px';
}
const hideTip = () => { tip.hidden = true; };
addEventListener('scroll', hideTip, { passive: true }); addEventListener('hashchange', hideTip);
function markGloss(root) {                                      // chỉ đánh dấu lần xuất hiện đầu tiên trong bài
  const seen = new Set(), w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), nodes = [];
  while (w.nextNode()) if (!w.currentNode.parentElement.closest('pre,code,a,h1,h2,h3,summary,.katex,.quiz')) nodes.push(w.currentNode);
  for (const n of nodes) {
    const parts = []; let last = 0;
    for (const m of n.data.matchAll(glossRe)) {
      if (seen.has(m[0])) continue; seen.add(m[0]);
      parts.push(n.data.slice(last, m.index), h('abbr', { tabindex: 0, 'aria-describedby': 'tip', onmouseenter: showTip, onfocus: showTip, onmouseleave: hideTip, onblur: hideTip }, m[0])); last = m.index + m[0].length;
    }
    if (parts.length) n.replaceWith(...parts, n.data.slice(last));
  }
}
function pageGloss() {
  const list = h('div'), box = h('input', { placeholder: T('Tìm: GRPO, KV…', 'Search: GRPO, KV…'), 'aria-label': T('Tìm chữ viết tắt', 'Search abbreviations') });
  const draw = () => { const s = fold(box.value.trim()); list.replaceChildren(...D.glossary.filter(g => fold(`${g.k} ${g.full} ${g.mean.vi} ${g.mean.en}`).includes(s)).sort((a, b) => a.k.localeCompare(b.k)).map(g => h('div', { class: 'tech' }, h('span', { class: 't' }, g.k), h('span', { class: 's' }, ' ' + g.full), h('div', {}, tr(g.mean)), h('div', { class: 's' }, h('a', { href: '#/b/' + g.lesson }, tr(lessonById[g.lesson].title)))))); };
  box.addEventListener('input', draw); draw();
  return h('article', {}, h('h1', {}, T('Chữ viết tắt', 'Abbreviations')), h('p', {}, T('Trong bài học, rê chuột hoặc chạm vào chữ có gạch chấm để xem nghĩa.', 'In a lesson, hover over or tap a dotted abbreviation to see what it means.')), h('div', { class: 'row' }, box), list);
}

// ---------- Nối bài trước với bài sau ----------
const corePath = D.lessons.filter(l => l.core);
const to = l => h('a', { href: '#/b/' + l.id }, tr(l.title));
function bridgeIn(l, G) {
  const i = corePath.indexOf(l), prev = i < 0 ? lessonById[l.prereq[0]] : corePath[i - 1], out = h('section', { class: 'bridge' }, h('p', { class: 'ask' }, h('small', {}, i < 0 ? T('Bài đọc thêm này trả lời câu hỏi', 'This optional lesson answers') : T(`Bài ${i + 1}/${corePath.length} trả lời câu hỏi`, `Lesson ${i + 1} of ${corePath.length} answers`)), G.q));
  if (!prev) return out;
  out.append(h('p', {}, h('b', {}, i < 0 ? T('Rẽ ra từ đâu. ', 'Where it branches off. ') : T('Nối từ bài trước. ', 'From the previous lesson. ')), h('span', { html: inline(G.link) })));
  const back = l.prereq.map(p => lessonById[p]).filter(p => (i < 0 || p !== prev) && p.guide).slice(0, 3);
  if (back.length) out.append(h('p', {}, h('b', {}, T('Dùng lại:', 'You will reuse:'))), h('ul', {}, back.map(p => h('li', {}, to(p), ': ', h('span', { html: inline(tr(p.guide).keep[0]) })))));
  if (i < 0) return out;
  const P = tr(prev.guide);                                // nhớ lại đúng câu hỏi chính của bài trước, đáp án là ba điều cần nhớ
  out.append(h('details', {}, h('summary', {}, h('b', {}, T('Tự trả lời lại câu của bài trước: ', 'Answer the previous lesson’s question again: ')), P.q), h('ul', {}, P.keep.map(k => h('li', { html: inline(k) }))), h('p', { class: 's' }, T('Chưa nhớ? Xem lại ', 'Not sure? Go back to '), to(prev), '.')));
  return out;
}
function bridgeOut(l, G) {
  const next = corePath[corePath.indexOf(l) + 1], later = corePath.filter(x => x !== next && x.prereq.includes(l.id));
  return h('section', { class: 'bridge' }, next ? [h('p', {}, h('b', {}, T('Bài sau: ', 'Next: ')), to(next)), h('p', { html: inline(G.next) })] : h('p', { html: inline(G.next) }),
    later.length ? h('p', { class: 's' }, T('Bạn sẽ gặp lại ý của bài này ở: ', 'This idea returns in: '), later.flatMap((x, j) => [j ? ', ' : '', to(x)]), '.') : null);
}

// Cuối bài đọc thêm: ý này dùng ở đâu, và quay về bài cốt lõi nào.
function branchOut(l, G) {
  const at = D.lessons.indexOf(l), next = corePath.find(x => D.lessons.indexOf(x) > at);
  return h('section', { class: 'bridge' }, h('p', { html: inline(G.next) }), next ? [h('p', {}, h('b', {}, T('Quay về lộ trình chính: ', 'Back to the main path: ')), to(next)), h('p', {}, tr(next.guide).q)] : null);
}

// ---------- Trang bài học ----------
function pageLesson(id) {
  const l = lessonById[id]; if (!l) return h('p', {}, T('Không có bài này.', 'No such lesson.'));
  const G = l.guide && tr(l.guide), src = tr(l.body), cut = src.search(/^## /m), quizAt = src.search(/^```quiz/m);
  const full = !G ? src : `${src.slice(0, cut)}\n\n## ${T('Hiểu bằng lời thường', 'In plain words')}\n\n${G.plain}\n\n${src.slice(cut, quizAt)}\n\n## ${T('Cần nhớ', 'Remember')}\n\n${G.keep.map(k => '- ' + k).join('\n')}\n\n${src.slice(quizAt)}`;
  const { html, fences } = renderMd(full), art = h('article', { html }), eds = []; let n = 0;
  art.querySelectorAll('[data-f]').forEach(el => {
    const f = fences[el.dataset.f];
    if (f.lang === 'python') el.replaceWith(editor(id, n++, f.body, eds));
    else if (f.lang === 'quiz') el.replaceWith(h('div', { class: 'quiz' }, h('h2', {}, T('Tự kiểm tra', 'Check yourself')), h('p', { class: 'meta' }, T('Tự trả lời trước rồi mới mở đáp án. Các câu này cũng nằm trong mục Ôn tập.', 'Answer first, then open the solution. These questions also appear under Review.')),
      parseQuiz(f.body).map(c => h('details', {}, h('summary', { html: inline(c.q) }), h('div', { html: renderMd(c.a).html })))));
    else el.replaceWith(rawFence(f));
  });
  markGloss(art);
  art.querySelectorAll('[data-fig]').forEach(el => el.replaceWith(figure(el.dataset.fig)));
  art.querySelectorAll('[data-play]').forEach(el => el.replaceWith(playground(el.dataset.play)));
  art.querySelectorAll('blockquote').forEach(b => { if (/^\s*(Bẫy|Pitfall)/.test(b.textContent)) b.classList.add('trap'); });
  art.querySelectorAll('a[href^="http"]').forEach(a => { a.target = '_blank'; a.rel = 'noopener'; });
  const done = store.get('done', {}), i = D.lessons.indexOf(l), prev = D.lessons.slice(0, Math.max(i, 0)).findLast(x => x.core || !l.core), next = D.lessons.slice(i + 1).find(x => x.core || !l.core);      // bài cốt lõi dẫn tới bài cốt lõi kế tiếp
  const tech = D.techniques.filter(t => t.lesson === id), news = [...(D.radar.posts || []).filter(p => p.lesson === id).slice(0, 4), ...(D.radar.items || []).filter(p => p.lesson === id).slice(0, 6)];
  const mark = h('button', { class: 'pri', onclick: () => { done[id] = !done[id]; store.set('done', done); mark.textContent = done[id] ? T('✓ Đã học (bấm để bỏ)', '✓ Learned (click to undo)') : T('Đánh dấu đã học', 'Mark as learned'); side(); noteCount(); } }, done[id] ? T('✓ Đã học (bấm để bỏ)', '✓ Learned (click to undo)') : T('Đánh dấu đã học', 'Mark as learned'));
  return h('div', { class: 'les', 'data-id': id }, h('h1', {}, tr(l.title)), h('p', { class: 'meta' }, T(`${l.core ? 'Cốt lõi' : 'Đọc thêm'}. Phần ${l.part}: ${tr(D.parts[l.part].name)}. Mức ${['', 'cơ bản', 'trung cấp', 'nâng cao'][l.level]}, khoảng ${l.minutes} phút.`, `${l.core ? 'Core' : 'Optional'}. Part ${l.part}: ${tr(D.parts[l.part].name)}. ${['', 'Beginner', 'Intermediate', 'Advanced'][l.level]}, about ${l.minutes} minutes.`),
    l.prereq.length ? h('span', { html: T(' Nên học trước: ', ' Read first: ') + l.prereq.map(p => `<a href="#/b/${p}">${esc(tr(lessonById[p].title))}</a>`).join(', ') + '.' }) : ''), G ? bridgeIn(l, G) : null, art,
    tech.length ? h('section', {}, h('h2', {}, T('Kỹ thuật cần nhớ', 'Techniques to remember')), techGroup(tech)) : null,
    news.length ? h('details', { class: 'more' }, h('summary', {}, h('b', {}, T('Đọc thêm', 'Read more')), T(` ${news.length} bài mới liên quan`, ` ${news.length} recent related posts and papers`)), news.map(paperRow)) : null,
    lessonNotes(id), h('p', { style: 'margin-top:32px' }, mark), !G ? null : l.core ? bridgeOut(l, G) : branchOut(l, G),
    h('div', { class: 'pn' }, prev ? h('a', { href: '#/b/' + prev.id }, '← ' + tr(prev.title)) : h('span'), next ? h('a', { href: '#/b/' + next.id }, tr(next.title) + ' →') : h('span')));
}
const refUrl = r => /^\d{4}\.\d{4,5}$/.test(r) ? 'https://arxiv.org/abs/' + r : r;
const techRow = t => h('div', { class: 'tech' }, h('span', { class: 't' }, t.name), h('span', { class: 's' }, ` ${t.year}${t.from ? T(', phát triển từ ', ', grew out of ') + t.from : ''}`), h('div', { html: inline(tr(t.idea)) }),
  h('div', { class: 's' }, lessonById[t.lesson] ? h('a', { href: '#/b/' + t.lesson }, tr(lessonById[t.lesson].title)) : '', t.ref ? ' · ' : '', t.ref ? h('a', { href: refUrl(t.ref), target: '_blank', rel: 'noopener' }, T('Bài gốc', 'Original paper')) : ''));
// Kỹ thuật cốt lõi hiện ra; phần còn lại gập trong "Đọc thêm" để không phải nhớ hết.
const byYear = (a, b) => a.year - b.year;
function techGroup(ts) {
  const top = ts.filter(t => t.core).sort(byYear), rest = ts.filter(t => !t.core).sort(byYear);
  return [...top.map(techRow), rest.length ? h('details', { class: 'more' }, h('summary', {}, h('b', {}, T('Đọc thêm', 'Read more')), T(` ${rest.length} kỹ thuật khác`, ` ${rest.length} other techniques`)), rest.map(techRow)) : null].filter(Boolean);
}
const paperRow = p => h('div', { class: 'tech' }, h('a', { class: 't', href: refUrl(p.id), target: '_blank', rel: 'noopener' }, p.title), h('div', { class: 's' }, `${p.site ? p.site + ', ' : ''}${p.seen ? T('thấy lần đầu ', 'first seen ') : ''}${p.date}${p.votes ? `, ${p.votes} ${T('lượt bình chọn trên Hugging Face', 'upvotes on Hugging Face')}` : ''}`), h('div', { class: 's' }, p.abstract));

// ---------- Các trang khác ----------
function pageHome() {
  const done = store.get('done', {}), C = D.lessons.filter(l => l.core), n = C.filter(l => done[l.id]).length, next = C.find(l => !done[l.id]) || D.lessons.find(l => !done[l.id]), hours = Math.round(C.reduce((s, l) => s + l.minutes, 0) / 60);
  const reading = lessonById[store.get('pos', null)?.id];
  const links = ls => ls.flatMap((l, j) => [j ? ' · ' : '', h('a', { href: '#/b/' + l.id }, (done[l.id] ? '✓ ' : '') + tr(l.title))]);
  return h('article', {}, h('h1', {}, T('NLP từ nền tảng đến LLM hiện đại', 'NLP from foundations to modern LLMs')),
    h('p', {}, T(`Lộ trình cốt lõi có ${C.length} bài, khoảng ${hours} giờ. Chỉ cần học phần này là nắm được nền tảng; ${D.lessons.length - C.length} bài còn lại là nhánh tùy chọn, mở khi cần.`, `The core path has ${C.length} lessons, about ${hours} hours, and is enough for a solid foundation. The other ${D.lessons.length - C.length} lessons are optional branches to open when you need them.`)),
    h('p', { class: 'meta' }, T(`Tổng cộng: ${D.lessons.length} bài học, ${D.techniques.length} kỹ thuật và ${D.models.length} model được phân loại, ${Object.keys(PLAY).length} playground. Bản kiến thức: ${D.built}.`, `In total: ${D.lessons.length} lessons, ${D.techniques.length} techniques and ${D.models.length} models classified, ${Object.keys(PLAY).length} playgrounds. Edition: ${D.built}.`)),
    h('progress', { max: C.length, value: n, 'aria-label': T('Tiến độ', 'Progress') }), h('p', { class: 'meta' }, T(`Bạn đã học ${n}/${C.length} bài cốt lõi.`, `You have learned ${n} of ${C.length} core lessons.`)),
    next ? h('p', {}, h('a', { href: '#/b/' + next.id }, h('button', { class: 'pri' }, (n ? T('Học tiếp: ', 'Continue: ') : T('Bắt đầu: ', 'Start: ')) + tr(next.title)))) : null,
    reading && reading !== next && !done[reading.id] ? h('p', {}, h('a', { href: '#/b/' + reading.id }, h('button', {}, T('Đọc dở: ', 'Unfinished: ') + tr(reading.title)))) : null, installHint(),
    h('h2', {}, T('Lộ trình', 'Roadmap')), h('p', {}, T('Mỗi bài trả lời một câu hỏi, và câu trả lời mở ra câu hỏi của bài sau. Một câu ví dụ về con mèo theo bạn từ phần 0 đến phần 5; từ phần 7 là câu chuyện một trợ lý trả lời nội quy công ty.', 'Each lesson answers one question, and the answer raises the question of the next lesson. One example sentence about a cat follows you from part 0 to part 5; from part 7 it is the story of an assistant that answers questions about company policy.')), h('div', { class: 'path' }, D.parts.flatMap((p, i) => [h('div', { class: 'n' }, String(i)), h('div', {}, h('h3', {}, tr(p.name)), h('p', {}, tr(p.why)), h('ol', { class: 'qs', start: corePath.findIndex(l => l.part === i) + 1 }, C.filter(l => l.part === i).map(l => h('li', {}, h('a', { href: '#/b/' + l.id }, (done[l.id] ? '✓ ' : '') + tr(l.title)), h('span', {}, tr(l.guide).q)))), D.lessons.some(l => l.part === i && !l.core) ? h('details', { class: 'more' }, h('summary', {}, h('b', {}, T('Đọc thêm', 'Read more')), T(` ${D.lessons.filter(l => l.part === i && !l.core).length} bài`, ` ${D.lessons.filter(l => l.part === i && !l.core).length} lessons`)), h('p', {}, links(D.lessons.filter(l => l.part === i && !l.core)))) : '')])),
    h('h2', {}, T('Cách học mỗi bài', 'How to study a lesson')), h('ol', { html: T('<li>Trả lời câu nhớ lại ở đầu bài, rồi đọc “Hiểu bằng lời thường” cùng hình trước khi vào công thức.</li><li>Tự tính lại ví dụ số ra giấy.</li><li>Nghịch playground: đoán kết quả trước khi kéo thanh trượt.</li><li>Sửa code trong bài rồi bấm Chạy. Hãy thử phá nó và giải thích vì sao hỏng.</li><li>Trả lời phần Tự kiểm tra, rồi quay lại mục Ôn tập theo lịch.</li>', '<li>Answer the recall question at the top, then read “In plain words” and its picture before the formulas.</li><li>Redo the worked numbers on paper.</li><li>Use the playground: predict the outcome before moving a slider.</li><li>Edit the code and press Run. Break it on purpose and explain why it broke.</li><li>Answer the self-check, then come back to Review on schedule.</li>') }));
}
function pageTech() {
  const q = h('input', { type: 'search', placeholder: T('Tìm: RoPE, GRPO, nDCG…', 'Search: RoPE, GRPO, nDCG…'), 'aria-label': T('Tìm kỹ thuật', 'Search techniques') }), partOf = t => lessonById[t.lesson].part;
  const g = h('select', { 'aria-label': T('Nhóm', 'Group') }, h('option', { value: '' }, T('Mọi phần', 'All parts')), D.parts.map((p, i) => h('option', { value: String(i) }, `${i}. ${tr(p.name)}`)));
  const y = h('select', { 'aria-label': T('Giai đoạn', 'Period') }, [['', T('Mọi giai đoạn', 'All periods')], ['0-2012', T('Trước 2013', 'Before 2013')], ['2013-2016', '2013–2016'], ['2017-2021', '2017–2021'], ['2022-2024', '2022–2024'], ['2025-2099', T('2025 đến nay', '2025 to now')]].map(([v, t]) => h('option', { value: v }, t)));
  const list = h('div'), cnt = h('p', { class: 'meta' });
  const draw = () => {
    const s = fold(q.value), [a, b] = (y.value || '0-9999').split('-').map(Number);
    const r = D.techniques.filter(t => (!g.value || partOf(t) === +g.value) && t.year >= a && t.year <= b && (!s || fold(`${t.name} ${t.idea.vi} ${t.idea.en} ${t.from} ${t.sub.vi} ${t.sub.en}`).includes(s)));
    const n = r.filter(t => t.core && lessonById[t.lesson].core).length; cnt.textContent = s ? T(`${r.length} kỹ thuật`, `${r.length} techniques`) : T(`${n} kỹ thuật cốt lõi; ${r.length - n} kỹ thuật khác nằm trong “Đọc thêm”`, `${n} core techniques; ${r.length - n} others under “Read more”`); list.replaceChildren();
    if (s) return list.append(...r.sort((a, b) => b.core - a.core).map(techRow));       // đang tìm: hiện hết
    D.parts.forEach((p, i) => { const mine = D.lessons.filter(l => l.part === i && r.some(t => t.lesson === l.id)); if (!mine.length) return;
      const show = l => [h('h3', {}, h('a', { href: '#/b/' + l.id }, tr(l.title))), ...techGroup(r.filter(t => t.lesson === l.id))], opt = mine.filter(l => !l.core);
      list.append(h('h2', {}, `${i}. ${tr(p.name)}`), ...mine.filter(l => l.core).flatMap(show), ...(opt.length ? [h('details', { class: 'more' }, h('summary', {}, h('b', {}, T('Đọc thêm', 'Read more')), T(` ${opt.length} chủ đề tùy chọn: `, ` ${opt.length} optional topics: `) + opt.map(l => tr(l.title).split(':')[0]).join(', ')), opt.flatMap(show))] : [])); });
  };
  [q, g, y].forEach(e => e.addEventListener('input', draw)); draw();
  return h('article', {}, h('h1', {}, T('Bản đồ kỹ thuật', 'Technique map')), h('p', {}, T('Chỉ cần nhớ những kỹ thuật hiện sẵn. Phần “Đọc thêm” để tra khi gặp tên lạ, không cần đọc hết.', 'Only the techniques shown up front need remembering. “Read more” is for looking up a name you run into; there is no need to read it all.')), h('div', { class: 'row' }, q, g, y), cnt, list);
}
function pageModels() {
  const q = h('input', { type: 'search', placeholder: T('Tên, hãng, cơ chế…', 'Name, lab, mechanism…'), 'aria-label': T('Tìm model', 'Search models') }), fams = [...new Set(D.models.map(m => m.type))].sort();
  const f = h('select', { 'aria-label': T('Loại', 'Type') }, h('option', { value: '' }, T('Mọi loại', 'All types')), fams.map(x => h('option', {}, x)));
  const w = h('select', { 'aria-label': T('Phạm vi', 'Scope') }, h('option', { value: 'core' }, T('Model tiêu biểu', 'Landmark models')), h('option', { value: '' }, T(`Tất cả ${D.models.length} model`, `All ${D.models.length} models`)));
  const body = h('tbody'), cnt = h('p', { class: 'meta' });
  const draw = () => {
    const s = fold(q.value), r = D.models.filter(m => (m.core || !w.value || s || f.value) && (!f.value || m.type === f.value) && (!s || fold(JSON.stringify(m)).includes(s)));
    cnt.textContent = T(`${r.length} model, mới nhất ở trên`, `${r.length} models, newest first`);
    body.replaceChildren(...r.map(m => h('tr', {}, h('td', {}, h('b', {}, m.name), h('br'), m.org), h('td', { 'data-l': T('Ra mắt', 'Released') }, m.date), h('td', { 'data-l': T('Quy mô', 'Scale') }, m.scale), h('td', { 'data-l': T('Loại', 'Type') }, m.type), h('td', { 'data-l': T('Cơ chế chính', 'Main mechanisms') }, m.attention, m.note ? h('div', { class: 's' }, tr(m.note)) : ''))));
  };
  [q, w, f].forEach(e => e.addEventListener('input', draw)); draw();
  return h('div', {}, h('h1', {}, T('Danh mục model', 'Model catalog')), h('p', { html: T('Số liệu model năm 2026 lấy từ <a href="https://sebastianraschka.com/llm-architecture-gallery/" target="_blank" rel="noopener">LLM Architecture Gallery</a> của Sebastian Raschka (bản 26/12/2026). Đọc bài <a href="#/b/doc-kien-truc">Đọc một kiến trúc LLM</a> để hiểu các cột.', 'Figures for 2026 models come from Sebastian Raschka’s <a href="https://sebastianraschka.com/llm-architecture-gallery/" target="_blank" rel="noopener">LLM Architecture Gallery</a> (26 Dec 2026 edition). The lesson <a href="#/b/doc-kien-truc">Reading an LLM architecture</a> explains the columns.') }), h('div', { class: 'row' }, q, w, f), cnt,
    h('table', { class: 'cards' }, h('thead', {}, h('tr', {}, ['Model', T('Ra mắt', 'Released'), T('Quy mô', 'Scale'), T('Loại', 'Type'), T('Cơ chế chính', 'Main mechanisms')].map(x => h('th', {}, x)))), body));
}
function pagePlay(id) {
  if (id) return h('div', {}, h('p', {}, h('a', { href: '#/playground' }, T('← Mọi playground', '← All playgrounds'))), playground(id));
  return h('article', {}, h('h1', {}, 'Playground'), h('p', {}, T('Tất cả chạy ngay trong trình duyệt, không cần cài đặt.', 'Everything runs in your browser. Nothing to install.')), Object.entries(PLAY).map(([k, p]) => h('div', { class: 'tech' }, h('a', { class: 't', href: '#/playground/' + k }, tr(p.title)), h('div', { class: 's' }, tr(p.hint)))));
}
function pageReview() {       // lặp lại ngắt quãng kiểu Leitner
  const GAP = [0, 1, 3, 7, 16, 35], today = Math.floor(Date.now() / 864e5), st = store.get('srs', {}), done = store.get('done', {});
  const cards = D.lessons.filter(l => done[l.id]).flatMap(l => [...tr(l.body).matchAll(/^```quiz\n([\s\S]*?)^```$/gm)].flatMap(m => parseQuiz(m[1]).map((c, i) => ({ ...c, k: l.id + ':' + i, l }))));
  const due = cards.filter(c => (st[c.k]?.due ?? 0) <= today).sort(() => Math.random() - .5), root = h('div');
  const draw = () => {
    const c = due[0];
    if (!cards.length) return root.replaceChildren(h('p', {}, T('Chưa có thẻ nào. Đánh dấu “đã học” ở cuối một bài thì câu hỏi của bài đó sẽ vào đây.', 'No cards yet. Mark a lesson as learned and its questions will show up here.')));
    if (!c) return root.replaceChildren(h('p', {}, T(`Hôm nay hết thẻ cần ôn. Bạn đang có ${cards.length} thẻ.`, `No cards due today. You have ${cards.length} cards.`)));
    const ans = h('div', { hidden: true, html: '<hr>' + renderMd(c.a).html }), acts = h('div', { class: 'row' });
    const rate = ok => { const b = ok ? Math.min((st[c.k]?.b ?? 0) + 1, 5) : 0; st[c.k] = { b, due: today + GAP[b] }; store.set('srs', st); due.shift(); if (!ok) due.push(c); draw(); };
    acts.append(h('button', { class: 'pri', onclick: () => { ans.hidden = false; acts.replaceChildren(h('button', { onclick: () => rate(false) }, T('Chưa nhớ', 'Forgot')), h('button', { class: 'pri', onclick: () => rate(true) }, T('Đã nhớ', 'Remembered'))); } }, T('Xem đáp án', 'Show answer')));
    root.replaceChildren(h('p', { class: 'meta' }, T(`Còn ${due.length} thẻ hôm nay`, `${due.length} cards left today`)), h('div', { class: 'card' }, h('div', { html: renderMd(c.q).html }), ans), acts, h('p', { class: 'meta' }, T('Từ bài ', 'From '), h('a', { href: '#/b/' + c.l.id }, tr(c.l.title))));
  };
  draw(); return h('article', {}, h('h1', {}, T('Ôn tập', 'Review')), h('p', {}, T('Thẻ bạn nhớ được sẽ quay lại sau 1, 3, 7, 16 rồi 35 ngày. Thẻ quên sẽ quay lại ngay.', 'Cards you remember return after 1, 3, 7, 16, then 35 days. Forgotten cards return right away.')), root);
}
function pageRadar() {
  const R = D.radar, items = R.items || [], posts = R.posts || [], both = [...posts, ...items], sel = h('select', { 'aria-label': T('Lọc theo bài', 'Filter by lesson') }, h('option', { value: '' }, T('Mọi chủ đề', 'All topics')), D.lessons.filter(l => both.some(p => p.lesson === l.id)).map(l => h('option', { value: l.id }, tr(l.title))));
  const list = h('div'), blog = h('div'), draw = () => { const f = (a, n) => a.filter(p => !sel.value || p.lesson === sel.value).slice(0, n).map(paperRow), b = f(posts, sel.value ? 80 : 40), none = () => h('p', { class: 'meta' }, T('Không có mục nào.', 'Nothing here.')); blog.replaceChildren(...(b.length ? b : [none()])); const a = f(items, 80); list.replaceChildren(...(a.length ? a : [none()])); };
  sel.addEventListener('input', draw); draw();
  return h('article', {}, h('h1', {}, T('Mới cập nhật', 'What is new')), h('p', {}, R.updated ? T(`Quét arXiv, Hugging Face và các blog kỹ thuật lần cuối: ${R.updated}. Bài được xếp vào bài học theo từ khóa, chưa qua thẩm định; hãy coi đây là danh sách để đọc.`, `Last scan of arXiv, Hugging Face and engineering blogs: ${R.updated}. Entries are sorted into lessons by keyword and are not vetted; treat this as a reading list.`) : T('Chưa quét lần nào. Chạy: python tools/update.py', 'Never scanned. Run: python tools/update.py')),
    (R.emerging || []).length ? h('div', {}, h('h2', {}, T('Tên mới chưa có trong bản đồ', 'New names not on the map yet')), h('p', { class: 'meta' }, T('Được nhiều bài báo gần đây nhắc tới nhưng khóa học chưa phân loại.', 'Mentioned by several recent papers but not classified in this course yet.')), h('p', {}, R.emerging.map(e => h('span', { class: 'tok', title: e.example }, `${e.name} (${e.count})`)))) : null,
    (R.models || []).length ? h('details', {}, h('summary', {}, T(`${R.models.length} model lên OpenRouter trong 90 ngày qua`, `${R.models.length} models listed on OpenRouter in the last 90 days`)), h('table', {}, h('tr', {}, ['Model', T('Ngày', 'Date'), T('Ngữ cảnh', 'Context'), T('Giá vào / ra (USD mỗi triệu token)', 'Price in / out (USD per million tokens)')].map(x => h('th', {}, x))), R.models.map(m => h('tr', {}, h('td', {}, m.id), h('td', {}, m.date), h('td', {}, m.context.toLocaleString(LANG)), h('td', {}, `${m.input} / ${m.output}`))))) : null,
    h('div', { class: 'row' }, sel), h('h2', {}, T('Blog và tài liệu kỹ thuật', 'Engineering blogs and docs')), blog, h('h2', {}, T('Bài báo', 'Papers')), list);
}

// ---------- Khung ----------
let query = '';
function side() {
  const cur = location.hash, done = store.get('done', {}), root = $('#side');
  const link = (href, t, ck = '') => h('a', { class: 'it' + (cur === href ? ' on' : ''), href }, h('span', { class: 'ck' }, ck), h('span', {}, t));
  const it = l => link('#/b/' + l.id, tr(l.title), done[l.id] ? '✓' : '');
  const box = h('div'), s = h('input', { type: 'search', placeholder: T('Tìm bài, khái niệm…', 'Find a lesson or concept…'), value: query, 'aria-label': T('Tìm trong khóa học', 'Search the course') });
  const draw = () => {
    const q = fold(query);
    if (q.length > 1) {
      const ls = D.lessons.filter(l => fold(tr(l.title) + ' ' + tr(l.body)).includes(q)).sort((a, b) => fold(tr(b.title)).includes(q) - fold(tr(a.title)).includes(q)), ts = D.techniques.filter(t => fold(t.name).includes(q)).slice(0, 12);
      box.replaceChildren(h('b', {}, T('Bài học', 'Lessons')), ...ls.map(l => link('#/b/' + l.id, tr(l.title))), h('b', {}, T('Kỹ thuật', 'Techniques')), ...ts.map(t => link('#/b/' + t.lesson, t.name)));
    } else box.replaceChildren(...D.parts.map((p, i) => { const ls = D.lessons.filter(l => l.part === i); return h('details', { open: ls.some(l => cur === '#/b/' + l.id) || (cur.length < 3 && i < 2) }, h('summary', {}, `${i}. ${tr(p.name)}`), ls.filter(l => l.core).map(it), ls.some(l => !l.core) ? h('details', { class: 'opt', open: ls.some(l => !l.core && cur === '#/b/' + l.id) }, h('summary', {}, T(`Đọc thêm (${ls.filter(l => !l.core).length})`, `Read more (${ls.filter(l => !l.core).length})`)), ls.filter(l => !l.core).map(it)) : null); }));
  };
  s.addEventListener('input', () => { query = s.value; draw(); }); draw();
  root.replaceChildren(h('h1', {}, h('a', { href: '#/' }, 'NLP Foundation')), h('button', { style: 'margin:0 6px 10px', onclick: () => { LANG = T('en', 'vi'); store.set('lang', LANG); document.documentElement.lang = LANG; route(); } }, T('English', 'Tiếng Việt')), h('nav', {}, link('#/ky-thuat', T('Bản đồ kỹ thuật', 'Technique map')), link('#/model', T('Danh mục model', 'Model catalog')), link('#/playground', 'Playground'), link('#/on-tap', T('Ôn tập', 'Review')), link('#/ghi-chu', [T('Ghi chú, xem lại', 'Notes and saved'), h('span', { id: 'nc' })]), link('#/viet-tat', T('Chữ viết tắt', 'Abbreviations')), link('#/moi', T('Mới cập nhật', 'What is new'))), s, box);
}
function route() {
  const [, p, id] = location.hash.split('/');
  const pages = { b: pageLesson, 'ky-thuat': pageTech, model: pageModels, playground: pagePlay, 'on-tap': pageReview, moi: pageRadar, 'viet-tat': pageGloss, 'ghi-chu': pageNotes };
  closePop();
  $('#main').replaceChildren((pages[p] || pageHome)(id && decodeURIComponent(id)));
  side(); noteCount(); scrollTo(0, 0);
  if (notePage()) { headButtons(notePage()); paintNotes(); }
  mobileRoute(!!noteGo);
  if (noteGo) { const n = noteGo; noteGo = null; if (notePage()) gotoNote(n); }
  document.title = ($('#main h1')?.textContent || 'NLP Foundation') + ' | NLP Foundation';
}
document.documentElement.lang = LANG;
addEventListener('hashchange', route); route();
