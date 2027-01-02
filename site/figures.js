// Hình minh họa. Mỗi hình: FIG['id'] = [rộng, cao, {vi, en} chú thích, hàm vẽ]. Gọi trong bài bằng dòng ::fig id::
// Chữ trong hình viết bằng L('tiếng Việt', 'English'); màu lấy từ biến CSS nên tự hợp nền sáng và nền tối.
const FIG = {};
const FG = (() => {
  const NS = 'http://www.w3.org/2000/svg'; let g;
  const el = (t, a = {}) => { const e = document.createElementNS(NS, t); for (const [k, v] of Object.entries(a)) if (v != null) e.setAttribute(k, v); g.append(e); return e; };
  const COL = ['var(--dim)', 'var(--acc)', 'var(--s2)', 'var(--s1)'];            // 0 trung tính, 1 chính, 2 cảnh báo/đối lập, 3 phụ
  const tint = (c, p = 16) => c ? `color-mix(in srgb,${COL[c]} ${p}%,var(--bg))` : 'var(--panel)';
  // chữ: nhiều dòng bằng \n, căn giữa theo chiều dọc quanh y
  const S = (x, y, s, { a = 'middle', z = 14, b, c, m } = {}) => {
    const ls = String(s).split('\n'), lh = z * 1.28;
    ls.forEach((l, i) => { const t = el('text', { x, y: y + (i - (ls.length - 1) / 2) * lh + z * .35, 'text-anchor': a, 'font-size': z, 'font-weight': b ? 650 : null, 'font-family': m ? 'Consolas,monospace' : null, fill: c == null ? 'var(--ink)' : c === 0 ? 'var(--dim)' : COL[c] }); t.textContent = l; });
  };
  const B = (x, y, w, h, s = '', c = 0, o = {}) => { el('rect', { x, y, width: w, height: h, rx: o.r ?? 7, fill: o.fill ?? tint(c, o.p), stroke: o.line === false ? 'none' : COL[c], 'stroke-width': c ? 1.5 : 1, 'stroke-dasharray': o.dash ? '5 4' : null, class: 'bx' }); if (s !== '') S(x + w / 2, y + h / 2, s, { z: o.z, b: o.b, m: o.m }); };
  const head = (x, y, ang, c) => { const k = 8, p = d => `${x - k * Math.cos(ang + d)},${y - k * Math.sin(ang + d)}`; el('polygon', { points: `${x},${y} ${p(.42)} ${p(-.42)}`, fill: COL[c] }); };
  const N = (x1, y1, x2, y2, c = 0, o = {}) => el('line', { x1, y1, x2, y2, stroke: COL[c], 'stroke-width': o.w ?? 1.6, 'stroke-dasharray': o.dash ? '5 4' : null, 'stroke-opacity': o.op });
  const A = (x1, y1, x2, y2, c = 0, o = {}) => { const t = Math.atan2(y2 - y1, x2 - x1), k = 6; N(x1, y1, x2 - k * Math.cos(t), y2 - k * Math.sin(t), c, o); head(x2, y2, t, c); };
  // cung nối hai điểm, cong lên (h > 0) hoặc cong xuống (h < 0)
  const Q = (x1, y1, x2, y2, h, c = 0, o = {}) => { const mx = (x1 + x2) / 2, my = (y1 + y2) / 2 - 2 * h; el('path', { d: `M${x1},${y1} Q${mx},${my} ${x2},${y2}`, fill: 'none', stroke: COL[c], 'stroke-width': o.w ?? 1.6, 'stroke-dasharray': o.dash ? '5 4' : null, 'stroke-opacity': o.op }); if (o.tip !== false) head(x2, y2, Math.atan2(y2 - my, x2 - mx), c); };
  const C = (x, y, r, s = '', c = 0, o = {}) => { el('circle', { cx: x, cy: y, r, fill: o.solid ? COL[c] : tint(c), stroke: COL[c], 'stroke-width': c ? 1.5 : 1 }); if (s !== '') S(x, y, s, { z: o.z, b: o.b }); };
  const W = (pts, c = 1, o = {}) => el('polyline', { points: pts.map(p => p.join(',')).join(' '), fill: 'none', stroke: COL[c], 'stroke-width': o.w ?? 2.2, 'stroke-dasharray': o.dash ? '5 4' : null, 'stroke-linejoin': 'round' });
  const bar = (x, y, w, h, c = 1, o = {}) => el('rect', { x, y, width: w, height: h, rx: 2, fill: COL[c], 'fill-opacity': o.op ?? .8 });
  return { S, B, N, A, Q, C, W, bar, start: svg => { g = svg; }, NS };
})();
function figure(id) {
  const [w, ht, cap, draw] = FIG[id], svg = document.createElementNS(FG.NS, 'svg');
  svg.setAttribute('viewBox', `0 0 ${w} ${ht}`); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', tr(cap)); svg.style.width = w + 'px';
  FG.start(svg); draw(FG);
  return h('figure', { 'data-figure': id }, h('div', { class: 'fg' }, svg), h('figcaption', {}, tr(cap), ' ', h('button', { class: 'fz', onclick: () => zoomFig(svg) }, T('Xem cả hình', 'See the whole figure'))));
}
