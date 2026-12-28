// Thử trang web trong Chrome/Edge thật, không cần cài thêm gì (Node 22+).
//   node tools/test_site.mjs                       mở mọi trang, hai ngôn ngữ, vặn mọi thanh trượt, tìm lỗi
//   node tools/test_site.mjs 1/3                   chỉ phần 1 trong 3 của việc trên; chạy cả ba phần cùng lúc thì đủ mọi trang
//   node tools/test_site.mjs shot '#/b/rag' a.png [rộng] [vi|en] [dark] [cuộn tới bộ chọn CSS]
//   node tools/test_site.mjs py [id bài | 1/4]     chạy code trong bài bằng Pyodide (cần mạng); 1/4 = phần 1 trong 4, chạy các phần cùng lúc cho nhanh
//   node tools/test_site.mjs fig [mẫu tên] [a.png] [vi|en] [dark]   soi mọi hình: chữ tràn khung, đè nhau, bị đường kẻ cắt; có a.png thì chụp lại
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const exe = ['C:/Program Files/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe', 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', '/usr/bin/google-chrome', '/usr/bin/chromium', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find(existsSync);
if (!exe) throw new Error('Không tìm thấy Chrome hoặc Edge');
const dir = mkdtempSync(join(tmpdir(), 'nlpf-')), index = pathToFileURL(resolve(import.meta.dirname, '../index.html')).href;
const cache = join(tmpdir(), 'nlpf-cache-' + process.argv.slice(2, 4).join('-').replace(/\W+/g, '-'));      // giữ Pyodide giữa các lần chạy; mỗi phần một thư mục nên không giẫm nhau
const chrome = spawn(exe, ['--headless=new', '--disk-cache-dir=' + cache, '--remote-debugging-port=0', '--user-data-dir=' + dir, '--no-first-run', '--disable-gpu', 'about:blank'], { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function tab() {
  let port; for (let i = 0; i < 300 && !port; i++) { try { port = readFileSync(join(dir, 'DevToolsActivePort'), 'utf8').split('\n')[0]; } catch { await sleep(100); } }
  const t = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json(), ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise(r => { ws.onopen = r; });
  let id = 0; const wait = new Map(), errors = [];
  ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { wait.get(m.id)(m); wait.delete(m.id); } else if (m.method === 'Runtime.exceptionThrown') errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text); };
  const send = (method, params = {}) => new Promise(r => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const js = async s => { const r = await send('Runtime.evaluate', { expression: s, awaitPromise: true, returnByValue: true }); if (r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description); return r.result.result.value; };
  await send('Runtime.enable'); await send('Page.enable');
  const open = async (hash = '') => { await send('Page.navigate', { url: index + hash }); for (let i = 0; i < 100 && !await js('!!document.querySelector("#main h1, #main .pg")').catch(() => false); i++) await sleep(50); };
  const reload = async () => {                                  // đợi trang MỚI sẵn sàng, không đoán bằng số giây
    await js('window.stale = 1'); await send('Page.reload');
    for (let i = 0; i < 300 && !await js('!window.stale && typeof D !== "undefined" && !!document.querySelector("#main h1, #main .pg")').catch(() => false); i++) await sleep(50); };
  return { send, js, open, reload, errors };
}
const bad = `(() => { if ([...document.querySelectorAll('.bars > i')].some(e => !e.style.width)) return 'thanh không có độ rộng'; const t = document.querySelector('#main').innerText.replace(/NaN(?= (detector|loss))/g, ''); const m = t.match(/.{0,40}(undefined|NaN|\\[object|::play|::code|\\$\\$).{0,40}/); const k = document.querySelector('#main .katex-error'); return m ? m[0] : k ? 'KaTeX: ' + k.title : ''; })()`;
async function all(lang, part) {
  const t = await tab(), out = []; await t.open(); await t.js(`localStorage.setItem('nlpf:lang', '"${lang}"')`); await t.reload();
  const mine = a => part ? a.filter((_, i) => i % part[2] === part[1] - 1) : a, pages = mine(await t.js(`['', '#/ky-thuat', '#/model', '#/playground', '#/on-tap', '#/moi', '#/viet-tat', ...D.lessons.map(l => '#/b/' + l.id)]`)), plays = mine(await t.js('Object.keys(PLAY)'));
  for (const w of [1280, 390]) {
    await t.send('Emulation.setDeviceMetricsOverride', { width: w, height: 900, deviceScaleFactor: 1, mobile: w < 500 });
    for (const p of [...pages, ...plays.map(x => '#/playground/' + x)]) {
      try {
        await t.js(`location.hash = ${JSON.stringify(p)}; route(); document.querySelectorAll('#main details').forEach(d => { d.open = true; }); 0`); const b = await t.js(bad); if (b) out.push(`${lang} ${p}: ${b}`);
        const over = await t.js(`document.documentElement.scrollWidth - innerWidth`); if (over > 1) out.push(`${lang} ${p}: tràn ngang ${over}px ở bề rộng ${w}`);
      } catch (e) { out.push(`${lang} ${p}: ${e.message}`); }
    }
  }
  for (const p of plays) try {
    const r = await t.js(`(() => { const out = []; location.hash = '#/playground/${p}'; route(); const chk = w => { const b = ${bad}; if (b) out.push(w + ': ' + b); };
      const E = () => [...document.querySelectorAll('.pg > .row input, .pg > .row select')];
      E().forEach((e, i) => { const old = e.value, fire = v => { e.value = v; e.dispatchEvent(new Event('input', { bubbles: true })); chk(i + '=' + v); };
        if (e.type === 'range') { fire(e.min); fire(e.max); fire(old); } else if (e.type === 'checkbox') { e.click(); chk('check ' + i); e.click(); } else if (e.tagName === 'SELECT') { [...e.options].forEach(o => fire(o.value)); fire(old); } else { fire(''); fire('a'); fire(old); } });
      E().filter(e => e.type === 'range').forEach(e => { e.value = e.max; e.dispatchEvent(new Event('input', { bubbles: true })); }); chk('all max'); E().filter(e => e.type === 'range').forEach(e => { e.value = e.min; e.dispatchEvent(new Event('input', { bubbles: true })); }); chk('all min');
      document.querySelectorAll('.pg button').forEach((b, i) => { document.querySelectorAll('.pg button')[i]?.click(); chk('button ' + i); }); return out; })()`);
    out.push(...r.map(x => `${lang} playground ${p} ${x}`));
  } catch (e) { out.push(`${lang} playground ${p}: ${e.message}`); }
  return [pages.length, plays.length, [...new Set([...out, ...t.errors.map(e => `${lang} ngoại lệ: ${e}`)])]];
}
const figLint = `(() => { const out = []; for (const f of document.querySelectorAll('[data-figure]')) {
  const g = f.querySelector('svg'), [, , W, H] = g.getAttribute('viewBox').split(' ').map(Number), name = f.dataset.figure, say = m => out.push(name + ': ' + m);
  const T = [...g.querySelectorAll('text')].filter(e => e.textContent.trim().length > 1).map(e => { const b = e.getBBox(), k = b.height * .18; return { s: e.textContent, x0: b.x, x1: b.x + b.width, y0: b.y + k, y1: b.y + b.height - k }; });
  const R = [...g.querySelectorAll('rect.bx')].map(e => { const b = e.getBBox(); return { x0: b.x, x1: b.x + b.width, y0: b.y, y1: b.y + b.height, a: b.width * b.height }; });
  if (/undefined|NaN/.test(g.outerHTML)) say('có undefined hoặc NaN');
  for (const r of R) if (r.x0 < 0 || r.y0 < 0 || r.x1 > W || r.y1 > H) say('khung ra ngoài hình');
  T.forEach((t, i) => { if (t.x0 < 0 || t.y0 < 0 || t.x1 > W || t.y1 > H) say('chữ ra ngoài hình: ' + t.s);
    T.slice(i + 1).forEach(u => { if (Math.min(t.x1, u.x1) - Math.max(t.x0, u.x0) > 1 && Math.min(t.y1, u.y1) - Math.max(t.y0, u.y0) > 1) say('chữ đè nhau: ' + t.s + ' / ' + u.s); });
    const cx = (t.x0 + t.x1) / 2, cy = (t.y0 + t.y1) / 2, r = R.filter(r => cx > r.x0 && cx < r.x1 && cy > r.y0 && cy < r.y1).sort((a, b) => a.a - b.a)[0];
    if (r && (t.x0 < r.x0 + 1 || t.x1 > r.x1 - 1 || t.y0 < r.y0 || t.y1 > r.y1)) say('chữ tràn khung: ' + t.s);
    if (!r) for (const q of R) if (Math.min(t.x1, q.x1) - Math.max(t.x0, q.x0) > 2 && Math.min(t.y1, q.y1) - Math.max(t.y0, q.y0) > 2) { say('chữ chạm khung khác: ' + t.s); break; }
    for (const e of g.querySelectorAll('line,polyline,path')) { const n = e.getTotalLength(); let hit = 0; for (let d = 0; d <= n; d += 2) { const p = e.getPointAtLength(d); if (p.x > t.x0 + 1 && p.x < t.x1 - 1 && p.y > t.y0 + 1 && p.y < t.y1 - 1) hit++; } if (hit > 1) { say('đường kẻ cắt chữ: ' + t.s); break; } } });
} return out; })()`;
let code = 0;
try {
  const [cmd, a, b, w = 1280, lang = 'vi', mode, sel] = process.argv.slice(2);
  if (cmd === 'shot') {
    const t = await tab(); await t.send('Emulation.setDeviceMetricsOverride', { width: +w, height: 1000, deviceScaleFactor: 1, mobile: +w < 500 });
    if (mode === 'dark') await t.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'dark' }] });
    await t.open(); await t.js(`localStorage.setItem('nlpf:lang', '"${lang}"')`); await t.open(a); await t.reload(); await sleep(300);
    if (sel) await t.js(`document.querySelector(${JSON.stringify(sel)})?.scrollIntoView(); 0`); await sleep(200);
    writeFileSync(b, Buffer.from((await t.send('Page.captureScreenshot', { format: 'png' })).result.data, 'base64')); console.log('đã lưu', b, t.errors);
  } else if (cmd === 'fig') {
    const t = await tab(), png = /png$/.test(b || ''), [lg, md] = png ? [process.argv[5] || 'vi', process.argv[6]] : [];
    if (md === 'dark') await t.send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: 'dark' }] });
    await t.send('Emulation.setDeviceMetricsOverride', { width: 1480, height: 900, deviceScaleFactor: 1, mobile: false }); await t.open();
    for (const l of png ? [lg] : ['vi', 'en']) {
      const r = await t.js(`(() => { LANG = '${l}'; const ids = Object.keys(FIG).filter(k => new RegExp(${JSON.stringify(a || '.')}).test(k)); document.body.replaceChildren(h('div', { style: 'display:grid;grid-template-columns:1fr 1fr;gap:4px 16px;padding:12px;align-items:start' }, ids.map(figure))); return [ids.length, ${figLint}]; })()`);
      console.log(l, r[0], 'hình,', r[1].length, 'lỗi'); r[1].forEach(x => console.log('LỖI', l, x)); if (r[1].length) code = 1;
    }
    if (png) { const H = await t.js('document.documentElement.scrollHeight'); await t.send('Emulation.setDeviceMetricsOverride', { width: 1480, height: Math.min(H, 4000), deviceScaleFactor: 1, mobile: false }); await sleep(200); writeFileSync(b, Buffer.from((await t.send('Page.captureScreenshot', { format: 'png' })).result.data, 'base64')); }
  } else if (cmd === 'py') {
    const first = await tab(); await first.open(); const every = await first.js(`D.lessons.filter(l => l.body.vi.includes('\`\`\`python')).map(l => l.id)`), part = /^(\d+)\/(\d+)$/.exec(a || '');
    const ids = part ? every.filter((_, i) => i % part[2] === part[1] - 1) : a ? [a] : every, tabs = part ? 1 : 4;
    const late = ms => new Promise((_, no) => setTimeout(() => no(new Error('quá ' + ms / 1000 + ' giây')), ms).unref());
    const work = async t => { for (let id; (id = ids.shift());) {
      let r; const t0 = Date.now(), go = ms => Promise.race([late(ms), t.js(`(async () => { location.hash = '#/b/${id}'; route(); const B = [...document.querySelectorAll('.ed .pri')]; for (const x of B) { x.click(); await new Promise(r => setTimeout(r, 30)); while (x.disabled) await new Promise(r => setTimeout(r, 50)); } return [B.length, [...document.querySelectorAll('.out.err')].map(e => e.textContent)]; })()`)]);
      try { r = await go(25000); } catch (e) {                       // tải Pyodide qua mạng có lúc kẹt: thử lại một lần ở tab mới, và nói ra
        console.log('thử lại', id, '-', e.message); t = await tab(); await t.open(); try { r = await go(60000); } catch (e2) { r = [0, [e2.message]]; } }
      console.log(r[1].length ? 'LỖI' : 'ok', id, r[0], 'đoạn', ((Date.now() - t0) / 1000).toFixed(1) + 's', r[1].join('\n')); if (r[1].length) code = 1; } };
    const more = await Promise.all(Array.from({ length: Math.min(tabs - 1, ids.length - 1) }, async () => { const t = await tab(); await t.open(); return t; }));      // tối đa 4 tab, 1 tab nếu chạy theo phần vì các tab có thể chung một luồng
    await Promise.all([first, ...more].map(work));
  } else {
    // ::fig và bố cục từng hình: chạy riêng bằng lệnh fig
    const r = await Promise.all(['vi', 'en'].map(l => all(l, /^(\d+)\/(\d+)$/.exec(cmd || '')))); const e = r.flatMap(x => x[2]); console.log(`${r[0][0]} trang + ${r[0][1]} playground, 2 ngôn ngữ, 2 bề rộng: ${e.length} lỗi`); e.slice(0, 60).forEach(x => console.log('LỖI', x)); code = e.length ? 1 : 0;
  }
} catch (e) { console.error(e); code = 1; }
chrome.kill(); await sleep(500); try { rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); } catch { /* Chrome chưa nhả tệp */ }
process.exit(code);
