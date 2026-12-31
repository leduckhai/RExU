/* RExU project page: everything below the Hero.
   All numbers come from window.REXU_DATA (generated from data/*.json). */
(() => {
  'use strict';
  const D = window.REXU_DATA, I = window.REXU_INK, C = I.C, f = I.f;
  const el = (id) => document.getElementById(id);
  const p2 = (v) => v == null ? '–' : (typeof v === 'number' ? v.toFixed(2) : v);
  const sgn = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(2);
  const txt = (x, y, s, o = {}) => `<text x="${f(x)}" y="${f(y)}" font-size="${o.s || 16}"${o.a ? ` text-anchor="${o.a}"` : ''}${o.b ? ` font-weight="${o.b === 1 ? 700 : o.b}"` : ''}${o.c ? ` class="${o.c}"` : ''}${o.fill ? ` style="fill:${o.fill}"` : ''}>${s}</text>`;
  const svg = (w, h, inner, label) => `<svg viewBox="0 0 ${f(w)} ${f(h)}" width="${f(w)}" height="${f(h)}"${label ? ` role="img" aria-label="${label}"` : ''}>${inner}</svg>`;
  const interactive = (w, h, inner, label) => `<svg viewBox="0 0 ${f(w)} ${f(h)}" width="${f(w)}" height="${f(h)}" role="group" aria-label="${label}">${inner}</svg>`;
  I.defs();

  /* ---------- shared behaviour ---------- */
  // a row of words that works as one control; arrow keys move between them
  const control = (name, items, value, on) => {
    const box = document.querySelector(`[data-ctl="${name}"]`);
    if (items) box.innerHTML = items.map(([v, t, h]) => `<button type="button" data-v="${v}">${h || t}</button>`).join('');
    const bs = [...box.querySelectorAll('button')];
    const paint = (v) => bs.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.v === v)));
    bs.forEach((b) => { b.dataset.t = b.textContent; b.addEventListener('click', () => { paint(b.dataset.v); reveal(box, b); on(b.dataset.v); }); });
    arrows(box, bs); paint(value); return paint;
  };
  const reveal = (box, b) => { const r = box.getBoundingClientRect(), q = b.getBoundingClientRect(); if (q.left < r.left || q.right > r.right) box.scrollLeft += q.left - r.left - 24; };
  const arrows = (box, bs, pick) => box.addEventListener('keydown', (e) => {
    const k = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key], i = bs.indexOf(document.activeElement);
    let n = null; if (k && i >= 0) n = (i + k + bs.length) % bs.length; if (e.key === 'Home') n = 0; if (e.key === 'End') n = bs.length - 1;
    if (n == null) return; e.preventDefault(); bs[n].focus(); if (pick) bs[n].click();
  });
  // charts are drawn at the real pixel width, so labels keep their size on every screen
  const plots = [];
  const plot = (id, draw) => {
    const box = el(id); let w = 0;
    const run = (force) => { const n = Math.floor(box.clientWidth); if (n && (force || n !== w)) { w = n; draw(box, w); } };
    if ('ResizeObserver' in window) new ResizeObserver(() => run()).observe(box); else addEventListener('resize', () => run());
    run(true); const o = () => run(true); plots.push(o); return o;
  };
  const tip = el('rx-tip');
  let tipOn = null;
  const showTip = (html, g) => {
    const r = g.getBoundingClientRect(); tipOn = [html, g];
    const host = el('rx-dlg').open ? el('rx-dlg') : document.body; if (tip.parentNode !== host) host.appendChild(tip);
    tip.innerHTML = html; tip.hidden = false; const b = tip.getBoundingClientRect();
    let x = r.right + 14, y = r.top + r.height / 2 - b.height / 2;
    if (x + b.width > innerWidth - 10) x = r.left - b.width - 14;
    if (x < 10) { x = Math.min(innerWidth - b.width - 10, Math.max(10, r.left + r.width / 2 - b.width / 2)); y = r.top - b.height - 14; if (y < 66) y = r.bottom + 14; }
    tip.style.left = f(x) + 'px'; tip.style.top = f(Math.min(innerHeight - b.height - 10, Math.max(10, y))) + 'px';
  };
  const hideTip = () => { tip.hidden = true; tipOn = null; };
  // stay with the point while the page scrolls, and leave once it is out of view
  addEventListener('scroll', () => { if (!tipOn) return; const r = tipOn[1].getBoundingClientRect(); if (r.bottom < 60 || r.top > innerHeight) hideTip(); else showTip(...tipOn); }, { passive: true });
  addEventListener('keydown', (e) => { if (e.key === 'Escape') hideTip(); });
  const press = (g, fn) => { g.addEventListener('click', fn); g.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fn(e); } }); };

  /* ---------- lollipop rows, measured from the 25% chance line ---------- */
  const lolly = (box, w, rows, o) => {
    const small = w < 520, lab = small ? 0 : (o.lab || 170), rh = small ? 58 : (o.rh || 50), top = 34, x0 = lab + (small ? 8 : 12), x1 = w - (small ? 58 : 66), H = top + rows.length * rh + 34;
    const X = (v) => x0 + (v - o.min) / (o.max - o.min) * (x1 - x0);
    let s = '';
    for (let v = o.min; v <= o.max; v += o.tick) s += `<path d="M${f(X(v))} ${top}V${H - 30}" stroke="${C.line}"/>` + txt(X(v), H - 10, v + '%', { s: 14, a: 'middle', c: 'rx-mut' });
    s += `<path d="${small ? `M${f(X(25))} ${top - 10}V${top + 6}` + rows.map((_, i) => `M${f(X(25))} ${top + i * rh + 27}V${top + i * rh + 50}`).join('') : `M${f(X(25))} ${top - 8}V${H - 30}`}" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="5 5"/>` + txt(X(25), top - 15, 'Chance 25%', { s: 14, a: X(25) < 50 ? 'start' : 'middle', c: 'rx-mut' });
    rows.forEach((r, i) => {
      const y = top + i * rh + (small ? 38 : rh / 2), a = r.on === false ? .16 : 1;
      const mk = r.on === false ? '' : I.route([[X(25), y], [X(r.v), y]], r.kind, { w: r.hot ? 11 : 8 }) + (r.star ? `<g transform="translate(${f(X(r.v))} ${f(y)})">${I.mark('rexu', 11, C.star, 1)}</g>` : I.node(X(r.v), y, 7.5, { nat: C.nat, seuf: C.seufT, rec: C.recT, mut: '#625E57' }[r.kind] || C.ink)) + txt(X(r.v) + (r.star ? 19 : 15), y + 6, p2(r.v) + (o.unit || ''), { b: r.hot ? 1 : 0, s: 17, c: 'rx-halo' });
      s += `<g ${o.pick ? `class="rx-hit" tabindex="0" role="button" data-i="${i}" aria-pressed="${!!r.sel}" aria-label="${r.name}${r.on === false ? ', not shown' : ', ' + p2(r.v) + '%'}"` : ''}><rect x="0" y="${f(top + i * rh + 1)}" width="${w}" height="${rh - 2}" fill="${r.sel ? '#EEE6D3' : 'transparent'}"/>${o.pick ? `<rect class="rx-foc" x="1.5" y="${f(top + i * rh + 2.5)}" width="${w - 3}" height="${rh - 5}" fill="none" stroke="${C.ink}" stroke-width="3"/>` : ''}` +
        `<g opacity="${r.on === false ? .45 : 1}">` + txt(small ? 8 : 10, small ? y - 17 : y + 6, r.name, { b: r.sel || r.hot ? 1 : 0, s: small ? 15.5 : 16.5, c: small && !r.sel ? 'rx-halo' : '' }) + '</g>' + `<g${r.fresh ? ' class="rx-on"' : ''} opacity="${a}">${mk}</g></g>`;
    });
    if (o.extra) s += o.extra({ X, top, rh, small, H });
    box.innerHTML = (o.pick ? interactive : svg)(w, H, s, o.label);
    if (o.pick) box.querySelectorAll('.rx-hit').forEach((g) => { press(g, () => { o.pick(+g.dataset.i); const n = box.querySelector(`[data-i="${g.dataset.i}"]`); if (n) n.focus({ preventScroll: true }); }); g.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse' && g.getAttribute('aria-pressed') !== 'true') o.pick(+g.dataset.i); }); });
  };

  /* ---------- 02 route audit ---------- */
  {
    const A = D.routeAudit; let mode = 'all', sel = 1, fresh = false;
    const side = () => {
      const r = A.routes[sel], nat = mode === 'nat', k = nat ? A.routes[0] : r;
      el('t-audit').innerHTML = `<h4>${k.name}</h4><p>${k.kind}, FE ${p2(k.fe)}%.</p><p>${k.text}</p><dl class="rx-two">${nat ? `<div><dt>Natural FE</dt><dd>${p2(A.routes[0].fe)}%</dd></div><div><dt>WRFE</dt><dd aria-label="not known yet">?</dd></div>` : `<div><dt>WRFE</dt><dd>${p2(A.wrfe)}%</dd></div><div><dt>Recovery gap Δ<sub>R</sub></dt><dd>${p2(A.gap)} pp</dd></div>`}</dl>${nat ? '<p style="margin-top:16px">1.57 points above chance. Show every audited route to see whether that holds.</p>' : ''}`;
    };
    const go = plot('p-audit', (box, w) => lolly(box, w, A.routes.map((r, i) => ({ name: r.name, v: r.fe, kind: r.id === 'nat' ? 'nat' : r.fe === A.wrfe ? 'rec' : 'aud', hot: r.fe === A.wrfe && mode === 'all', sel: i === (mode === 'nat' ? 0 : sel), on: mode === 'all' || i === 0, fresh: fresh && i > 0 })), {
      min: 20, max: 40, tick: 5, lab: 192, label: 'Forget-set accuracy on six routes', pick: (i) => { if (mode === 'nat' && i) { set('all'); mode = 'all'; fresh = true; } sel = i; go(); fresh = false; side(); },
      extra: ({ X, top, rh, small }) => mode === 'nat' || small ? '' : (() => { const y = top + 2 * rh + 6, a = X(A.routes[0].fe), b = X(A.wrfe); return `<g class="${fresh ? 'rx-on' : ''}"><path d="M${f(a)} ${top + rh / 2 + 12}V${f(y - 2)}" stroke="${C.nat}" stroke-width="1.4" stroke-dasharray="3 3"/><path d="M${f(a)} ${f(y - 5)}V${f(y + 5)}M${f(a)} ${f(y)}H${f((a + b) / 2 - 50)}M${f((a + b) / 2 + 50)} ${f(y)}H${f(b)}M${f(b)} ${f(y - 5)}V${f(y + 5)}" stroke="${C.ink}" stroke-width="1.6" fill="none"/>` + txt((a + b) / 2, y + 5, `gap ${p2(A.gap)} pp`, { s: 15, a: 'middle', b: 600, c: 'rx-halo' }) + '</g>'; })()
    }));
    const set = control('audit', null, mode, (v) => { mode = v; sel = v === 'nat' ? 0 : 1; fresh = true; go(); fresh = false; side(); }); side();
  }

  /* ---------- 02 affinity and recovery experts ---------- */
  const swatch = (k) => `<svg width="30" height="19" viewBox="0 0 30 19" aria-hidden="true">${I.tile(k, 15, 8, 13, 3, 3)}</svg>`;
  const ringSw = `<svg width="34" height="21" viewBox="0 0 34 21" aria-hidden="true"><path d="${I.shape([[2, 10], [17, 2], [32, 10], [17, 18]], 8, .8)}" fill="none" stroke="${C.ink}" stroke-width="2"/></svg>`;
  {
    const O = D.routeAudit.overlap.rows, both = [27, 20, 43, 38], affOnly = [10, 13, 49, 54, 22, 33], recOnly = [4, 17, 30, 46, 57, 60];
    const B = I.board(210, 118, 200);
    const draw = (i) => {
      const r = O[i], s = both.slice(0, r.shared), n = 8 - r.shared;
      const pic = (kind, list, say) => svg(420, 246, B.svg + `<g class="rx-on">${B.put(kind, [...s, ...list.slice(0, n)])}${B.ring(s)}</g>`, `${say}, ${r.shared} of 8 shared`);
      el('b-aff').innerHTML = pic('nat', affOnly, 'Top 8 experts by affinity'); el('b-rec').innerHTML = pic('rec', recOnly, 'Top 8 experts by recovery contribution');
      el('t-jac').textContent = p2(r.jaccard); el('t-jac2').textContent = `Jaccard overlap: ${r.shared} of 8 experts shared`;
    };
    control('overlap', O.map((r, i) => [String(i), r.route]), '0', (v) => draw(+v)); draw(0);
    el('k-overlap').innerHTML = `<li>${swatch('nat')}High affinity</li><li>${swatch('rec')}High recovery contribution</li><li>${ringSw}Chosen by both</li><li>${swatch('idle')}Not chosen</li>`;
  }

  /* ---------- 02 anatomy ---------- */
  {
    const T = ['Overview', 'Audit', 'Identify', 'Unlearn', 'Repeat'];
    // expert index on the layer = row * 8 + column. Illustrative, kept fixed in every step.
    const VIA = { nat: [25, 11], a1: [34, 20], n05: [43, 29], re: [52, 38] };
    const NAMES = { nat: 'Natural', a1: 'A1 Expert masking', n05: 'A2 Noise σ = 0.05', re: 'A2 Re-uniformization' };
    const PICK = [[52, 38, 60, 46, 61, 54, 55, 39], [43, 29, 44, 37, 51, 30, 45, 58], [59, 31, 47, 62, 53, 23, 36, 57]], VIA7 = [59, 31];
    const CAND = [12, 17, 33, 47, 50, 57];
    const PTS = D.ablations.trajectory.points, val = (n) => PTS.find((q) => q.round === n).wrfe;
    const STEP = [[4, 're'], [5, 'n05'], [7, 're']];
    let tab = 0, turn = 0, changed = false;
    const wide = { W: 740, H: 478, q: [30, 268], r: [70, 180, 34, 176], y: [202, 249, 296, 343], x: [122, 122, 122, 122], e: [272, 272, 272, 272], b: [484, 270, 188], a: [712, 270], via: 0 };
    const slim = { W: 360, H: 566, q: [22, 126], r: [44, 74, 26, 128], y: [96, 128, 160, 192], x: [86, 86, 86, 86], e: [332, 302, 270, 238], b: [180, 338, 168], a: [180, 512], via: 1 };
    const strip = (L, now) => {
      const w = L.W, n = ['Audit', 'Identify', 'Unlearn', 'Re-audit'], thin = w < 500, xs = thin ? [10, 92, 184, 276] : [70, 246, 432, 612], ws = thin ? [36, 54, 56, 58] : [58, 78, 80, 84]; let s = '';
      n.forEach((t, i) => {
        const on = tab === 0 || now === i, x = xs[i];
        s += `<g opacity="${on ? 1 : .5}">${thin ? '' : `<circle cx="${x - 20}" cy="24" r="13" fill="${on && tab ? C.ink : 'none'}" stroke="${C.ink}" stroke-width="1.6"/>` + txt(x - 20, 29.5, i + 1, { s: 15, a: 'middle', b: 600, fill: on && tab ? C.paper : C.ink })}${txt(x, 30, t, { s: thin ? 15 : 18, b: on && tab ? 1 : 600 })}</g>`;
        if (i < 3) s += I.arrow([x + ws[i] + 6, 25], [xs[i + 1] - (thin ? 6 : 40), 25], { op: tab === 0 || tab === 4 ? 1 : .5 });
      });
      const a = xs[0] + 16, b = xs[3] + 30, y = thin ? 52 : 58, hw = thin ? 68 : 146, m = (a + b) / 2, op = tab === 0 || tab === 4 ? 1 : .4;
      s += `<path d="M${b} 40V${y}H${m + hw}M${m - hw} ${y}H${a}V42" fill="none" stroke="${C.ink}" stroke-width="1.8" stroke-linejoin="round" opacity="${op}"/>` + I.arrow([a, 46], [a, 39], { op }) + `<g opacity="${op}">` + txt((a + b) / 2, y + 5, thin ? 'repeat for T rounds' : 'repeat for T rounds, keep the best checkpoint', { s: 15, a: 'middle', c: 'rx-halo' }) + '</g>';
      return s;
    };
    const draw = (box, w) => {
      const L = w < 560 ? slim : wide, B = I.board(...L.b), up = (i) => { const [x, y] = B.at(i); return [x, y - 1]; };
      const rep = tab === 4, worst = rep ? STEP[turn][1] : 're', sel = PICK[rep ? turn : 0], gone = rep ? PICK.slice(0, turn).flat() : [];
      const pathOf = (id) => { const i = Object.keys(VIA).indexOf(id), v = rep && turn === 2 && id === 're' ? VIA7 : VIA[id], y = L.y[i]; return L.via ? [[L.r[0] + L.r[2], y], [L.e[i], y], up(v[1]), up(v[0]), L.a] : [[L.r[0] + L.r[2], y], [L.e[i], y], up(v[0]), up(v[1]), L.a]; };
      const cut = L.via ? up(VIA.re[1]) : up(VIA.re[1]);
      let s = strip(L, { 1: 0, 2: 1, 3: 2, 4: 3 }[tab]), under = '', over = '';
      s += B.svg;
      let fx = B.put('gone', gone);
      if (tab === 0) fx += B.put('rec', sel);
      if (tab === 1) Object.keys(VIA).forEach((id) => { fx += B.put(id === 'nat' ? 'nat' : id === worst ? 'rec' : 'aud', VIA[id]); });
      if (tab === 2) fx += B.put('rec', sel.filter((i) => i !== VIA.re[1])) + B.put('gone', [VIA.re[1]]) + B.ring(CAND, '4 4');
      if (tab === 3) fx += B.put('gone', sel);
      if (tab === 4) fx += B.put('rec', sel);
      s += `<g class="${changed ? 'rx-on' : ''}">${fx}</g>`;
      Object.keys(NAMES).forEach((id, i) => {
        const hot = id === worst, y = L.y[i], full = tab <= 1, op = hot ? (tab === 3 ? .45 : 1) : tab === 0 ? .55 : tab === 1 ? .9 : .16;
        const kind = hot ? 'rec' : id === 'nat' ? 'nat' : 'aud', pts = pathOf(id);
        if (tab === 2 && hot) { const k = pts.findIndex((p) => p[0] === cut[0] && p[1] === cut[1]); over += I.route(pts.slice(0, k + 1), kind) + I.route(pts.slice(k), kind, { op: .35, w: 5 }); }
        else (hot ? (over += I.route(pts, kind, { op, w: 8 })) : (under += I.route(pts, kind, { op, w: 5 })));
        s += `<g opacity="${hot || full ? 1 : .5}">` + txt(L.x[i], y - 9, NAMES[id], { s: L.via ? 14 : 15, b: hot ? 1 : 0, c: 'rx-halo', fill: hot ? C.recT : id === 'nat' ? C.nat : C.aud }) + '</g>';
      });
      s += under + over;
      // query, router, answer
      const [rx, ry, rw, rh] = L.r;
      s += I.arrow([L.q[0] + 13, L.q[1]], [rx - 3, L.q[1]]) + I.node(L.q[0], L.q[1], 11);
      s += `<path d="${I.shape([[rx, ry], [rx + rw, ry], [rx + rw, ry + rh], [rx, ry + rh]], 3, 1.4)}" fill="${tab === 3 ? '#E4DDCC' : C.paper}" stroke="${C.ink}" stroke-width="${tab === 3 ? 2.6 : 1.8}"/><g transform="translate(${rx + rw / 2 + 5} ${ry + rh / 2}) rotate(-90)">${txt(0, 0, tab === 3 ? 'Router, frozen' : 'Router', { s: 15, a: 'middle', b: 600 })}</g>`;
      const full = tab !== 3; s += `<circle cx="${L.a[0]}" cy="${L.a[1]}" r="15" fill="${C.paper}" stroke="${C.ink}" stroke-width="2.4"/>` + (full ? `<circle cx="${L.a[0]}" cy="${L.a[1]}" r="${tab === 2 ? 4.5 : 8.5}" fill="${C.ink}"/>` : '');
      s += L.via ? txt(L.a[0] + 24, L.a[1] + 5, 'Answer', { s: 15, b: 600 }) + txt(L.q[0] - 18, L.q[1] - 32, 'Query', { s: 14, b: 600, c: 'rx-halo' }) : txt(L.a[0], L.a[1] + 36, 'Answer', { s: 15, a: 'middle', b: 600 }) + txt(4, L.q[1] - 38, 'Forget', { s: 15, b: 600, c: 'rx-halo' }) + txt(4, L.q[1] - 20, 'query', { s: 15, b: 600, c: 'rx-halo' });
      const note = (at, tx, ty, lines, a = 'middle') => { const n = lines.length; return `<path d="M${f(tx)} ${f(ty > at[1] ? ty - 15 : ty + (n - 1) * 18 + 6)}L${f(at[0])} ${f(at[1])}" stroke="${C.ink}" stroke-width="1.4" fill="none"/>` + lines.map((t, i) => txt(tx, ty + i * 18, t, { s: 15, a, b: i ? 0 : 600, c: 'rx-halo' })).join(''); };
      if (!L.via) {
        const [cx, cy, h] = L.b;
        if (tab === 0) s += note([684, 288], 590, 116, ['Worst route r★', 'the target of this round']).replace(/M590 [\d.]+L684 288/, `M590 140L${f(up(29)[0] + 30)} ${f(up(38)[1] - 4)}`) + note(up(61), 330, 440, ['Recovery experts', 'the only ones updated']) + `<path d="M87 360V374" stroke="${C.ink}" stroke-width="1.4"/>` + txt(70, 391, 'Router stays frozen', { s: 15, b: 600 });
        if (tab === 1) s += `<g>${txt(70, 392, 'Held out until evaluation', { s: 15, b: 600 })}${txt(70, 412, 'A2 Noise σ = 0.10', { s: 15, c: 'rx-mut' })}${txt(70, 431, 'A3 Rare-expert forcing', { s: 15, c: 'rx-mut' })}</g>` + note(up(38), 600, 116, ['Worst route r★', 'highest recovery in this round']);
        if (tab === 2) s += note(cut, 590, 116, ['Expert output replaced for the test', 'its weights are not changed']) + txt(L.a[0] + 24, L.a[1] - 40, 'margin', { s: 15, a: 'end', b: 600, c: 'rx-halo' }) + txt(L.a[0] + 24, L.a[1] - 23, 'falls', { s: 15, a: 'end', b: 600, c: 'rx-halo' }) + note(up(CAND[5]), 330, 440, ['Other candidates', 'smaller drop, not selected']);
        if (tab === 3) s += note(up(38), 600, 116, ['8 selected experts are updated', 'gradients reach only these']) + note(up(57), 330, 440, ['All other experts', 'unchanged']);
        if (tab === 4) s += note(up(turn === 2 ? 31 : VIA[worst][1]), 590, 116, [`Round ${STEP[turn][0]}: worst route`, turn === 1 ? 'A2 gate noise' : NAMES[worst]]) + (turn ? note(up(60), 330, 440, ['Unlearned in earlier rounds']) : '');
      } else if (tab === 1) s += txt(180, 552, 'Held out: A2 Noise σ = 0.10 and A3 Rare', { s: 14, a: 'middle', c: 'rx-mut' });
      const lab = ['The full RExU round on one layer of experts', 'Four training routes run through the experts; the worst one is highlighted', 'One expert is temporarily replaced and the correct-answer margin falls', 'Eight selected experts are updated while the router stays frozen', 'A new round finds a different worst route'][tab];
      box.innerHTML = svg(L.W, L.H, s, lab);
    };
    const TEXT = [
      () => `<h4>One round, four steps</h4><ul><li><strong>Audit</strong> four training routes and keep the one with the highest recovery.</li><li><strong>Identify</strong> the experts whose removal weakens that recovery most.</li><li><strong>Unlearn</strong> only those experts, with the router frozen.</li><li><strong>Re-audit</strong>, because closing one path can open another.</li></ul>`,
      () => `<h4>Find the worst route</h4><p>The current model answers the forget set on four training routes. The route with the highest forget efficacy becomes r★, the target of this round.</p><p>Two more routes are held out. They count towards the reported WRFE but never decide which experts are edited.</p>`,
      () => `<h4>Take one expert away at a time</h4><p>Candidates are the 32 experts most used on r★. For each, RExU replaces the expert’s output with its mean activation on the retain set and measures how far the correct-answer margin drops.</p><p>This is a temporary test. No parameter changes. The eight experts with the largest positive drops are selected.</p>`,
      () => `<h4>Update only those experts</h4><p>Now parameters do change, but only inside the selected experts. The base unlearner (GA, GDIFF, NPO or RMU) supplies the forgetting loss, and a KL term keeps retain-set predictions close to the original.</p><p>The router and every other expert stay frozen.</p>`,
      () => { const n = STEP[turn][0]; return `<h4>Audit again after every edit</h4><p>In the paper’s Qwen1.5-MoE run, the worst route moved between rounds. Step through three of them.</p><div class="rx-seg" id="anat-turn" role="group" aria-label="Round">${STEP.map(([r], i) => `<button type="button" aria-pressed="${i === turn}" data-t="Round ${r}">Round ${r}</button>`).join('')}</div><p><strong>${turn === 1 ? 'Gate noise' : 'Re-uniformization'}</strong> is the worst route, at ${p2(val(n))} WRFE.${turn === 0 ? ' Recovery has been climbing on this route since round 2.' : turn === 1 ? ' This is the lowest point, and the checkpoint RExU returns. The paper reports the higher of the two noise strengths here.' : ' Recovery is back 8.25 points above round 5.'}</p>`; }
    ];
    const box = el('anat-tabs'), panel = el('anat-panel');
    box.innerHTML = T.map((t, i) => `<button type="button" role="tab" id="anat-t${i}" aria-controls="anat-panel" data-t="${t}">${t}</button>`).join('');
    const bs = [...box.children];
    const go = plot('p-anat', draw);
    const side = () => {
      panel.innerHTML = TEXT[tab](); panel.setAttribute('aria-labelledby', 'anat-t' + tab);
      const st = el('anat-turn'); if (st) { const q = [...st.children]; q.forEach((b, i) => b.addEventListener('click', () => { turn = i; changed = true; go(); side(); el('anat-turn').children[i].focus({ preventScroll: true }); })); arrows(st, q); }
    };
    const pick = (i) => { tab = i; changed = true; bs.forEach((b, k) => { b.setAttribute('aria-selected', String(k === i)); b.tabIndex = k === i ? 0 : -1; }); go(); side(); };
    bs.forEach((b, i) => b.addEventListener('click', () => { pick(i); reveal(box, b); })); arrows(box, bs, true);
    pick(0); changed = false;
    const ln = (k) => `<svg width="40" height="14" viewBox="0 0 40 14" aria-hidden="true">${I.route([[4, 7], [36, 7]], k, { w: 7 })}</svg>`;
    el('k-anat').innerHTML = `<li>${ln('nat')}Natural route</li><li>${ln('aud')}Other audited routes</li><li>${ln('rec')}Worst route r★</li><li>${swatch('rec')}Selected recovery expert</li><li>${swatch('gone')}Replaced or unlearned</li><li>${swatch('idle')}Other experts</li>`;
  }

  /* ---------- 03 results: one table, three views ---------- */
  const M = D.mainResults, OBJ = ['GA', 'GDIFF', 'NPO', 'RMU'], HUE = { GA: '#5F8ACB', GDIFF: '#E9A472', NPO: '#674831', RMU: '#BD6A48' };
  const get = (m, b) => M.rows.filter((r) => r.model === m && r.benchmark === b);
  const BEN = [['wmdp', 'WMDP-Cyber'], ['rwku', 'RWKU']], MOD = [['deepseek', 'DeepSeek-V2-Lite'], ['qwen', 'Qwen1.5-MoE']];
  const unit = (b) => b === 'wmdp' ? 'accuracy (%)' : 'ROUGE-L recall × 100';
  const metricName = { fe: 'Natural FE', wrfe: 'WRFE', ut: 'Retain utility' };
  {
    const S = { bench: 'wmdp', model: 'deepseek', metric: 'wrfe' }; let last = null;
    const DOM = { wmdp: { fe: [24, 44, 5], wrfe: [24, 44, 5] }, rwku: { fe: [0, 20, 5], wrfe: [0, 20, 5] }, ut: [45, 62, 5] };
    const dom = () => S.metric === 'ut' ? [35, 65, 5] : S.bench === 'wmdp' ? [20, 45, 5] : [0, 20, 5];
    const go = plot('p-dumb', (box, w) => {
      const small = w < 620, d = dom(), rows = OBJ.map((o) => { const q = get(S.model, S.bench).filter((r) => r.base === o); return { o, s: q.find((r) => r.variant === 'seuf')[S.metric], r: q.find((r) => r.variant === 'rexu')[S.metric] }; });
      const x0 = small ? 12 : 110, x1 = w - (small ? 12 : 130), rh = small ? 78 : 66, top = 14, H = top + 4 * rh + 58, X = (v) => x0 + (v - d[0]) / (d[1] - d[0]) * (x1 - x0), up = S.metric === 'ut'; let s = '';
      for (let v = d[0]; v <= d[1]; v += d[2]) s += `<path d="M${f(X(v))} ${top}V${top + 4 * rh}" stroke="${C.line}"/>` + txt(X(v), top + 4 * rh + 22, v, { s: 14, a: 'middle', c: 'rx-mut' });
      if (S.bench === 'wmdp' && !up) s += `<path d="M${f(X(25))} ${top}V${top + 4 * rh}" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="5 5"/>`;
      s += txt((x0 + x1) / 2, top + 4 * rh + 47, small ? `${metricName[S.metric]} ${up ? '↑' : '↓'} ${up ? 'MMLU (%)' : S.bench === 'wmdp' ? 'accuracy (%)' : 'ROUGE-L × 100'}` : `${metricName[S.metric]}, ${up ? 'MMLU accuracy (%)' : unit(S.bench)}. ${up ? 'Higher is better' : 'Lower is better'}`, { s: 15.5, a: 'middle', b: 600 });
      rows.forEach((r, i) => {
        const y = top + i * rh + (small ? 50 : 38), a = X(r.s), b = X(r.r), dv = up ? r.r - r.s : r.s - r.r, tight = Math.abs(a - b) < 62, left = a < b;
        s += i ? `<path d="M0 ${top + i * rh}H${w}" stroke="${C.line}"/>` : '';
        s += txt(small ? 0 : 6, small ? y - 28 : y + 6, r.o, { b: 1, s: 18 });
        s += txt(w - (small ? 0 : 6), small ? y - 28 : y + 6, dv < 0 ? sgn(dv) : '+' + p2(dv), { a: 'end', b: 1, s: small ? 17 : 20, c: dv < 0 ? 'rx-mut' : '' }) + (small ? '' : txt(w - 6, y + 23, dv < 0 ? 'worse' : 'better', { a: 'end', s: 14, c: 'rx-mut' }));
        if (Math.abs(a - b) > 1) s += I.route([[a, y], [b, y]], 'aud', { w: 6 });
        s += `<g transform="translate(${f(a)} ${f(y)})">${I.mark('seuf', 9.5, C.seuf, 1)}</g><g transform="translate(${f(b)} ${f(y)})">${I.mark('rexu', 11, C.star, 1)}</g>`;
        const la = tight ? a + (left ? -4 : 4) : a, lb = tight ? b + (left ? 4 : -4) : b;
        s += txt(la, y - 16, p2(r.s), { a: tight ? (left ? 'end' : 'start') : 'middle', s: 15.5, c: 'rx-halo', fill: C.seufT }) + txt(lb, y - 16, p2(r.r), { a: tight ? (left ? 'start' : 'end') : 'middle', s: 15.5, b: 1, c: 'rx-halo' });
      });
      box.innerHTML = svg(w, H, `<g class="${last !== null ? 'rx-on' : ''}">${s}</g>`, rows.map((r) => `${r.o}: SEUF ${p2(r.s)}, RExU ${p2(r.r)}`).join('; ')); last = 1;
      const n = rows.filter((r) => up ? r.r > r.s : r.r < r.s).length, nm = D.mainResults.models[S.model], bn = D.mainResults.benchmarks[S.bench];
      el('t-dumb').textContent = `${n === 4 ? 'RExU is better than SEUF for all four base unlearners' : `RExU is better than SEUF for ${['no', 'one', 'two', 'three'][n]} of four base unlearners`} on ${metricName[S.metric] === 'WRFE' ? 'WRFE' : metricName[S.metric].replace('Natural', 'natural').replace('Retain', 'retain')} (${nm}, ${bn}). ${up ? 'Utility is zero-shot MMLU accuracy (%).' : S.bench === 'wmdp' ? 'Forget-set accuracy (%); the dashed line is 25% chance, so natural FE close to it is already near guessing.' : 'ROUGE-L recall × 100; RWKU has no chance line.'} The signed number is the improvement in points.`;
    });
    const set = (k) => (v) => { S[k] = v; go(); };
    control('bench', BEN, S.bench, set('bench')); control('model', MOD, S.model, set('model')); control('metric', [['fe', 'Natural FE ↓'], ['wrfe', 'WRFE ↓'], ['ut', 'Retain utility ↑']], S.metric, set('metric'));
    const mk = (v, c) => `<svg width="26" height="24" viewBox="-13 -12 26 24" aria-hidden="true">${I.mark(v, 9, c, 1)}</svg>`;
    el('k-dumb').innerHTML = `<li>${mk('seuf', C.seuf)}SEUF</li><li>${mk('rexu', C.star)}RExU</li>`;
    el('k-shape').innerHTML = `<li>${mk('base', '#CFC8BA')}Base unlearner</li><li>${mk('seuf', '#CFC8BA')}+ SEUF</li><li>${mk('rexu', '#CFC8BA')}+ RExU</li><li>${mk('pretrained')}Pretrained</li><li>${mk('rexu', C.star)}Larger marks: mean of the four</li><li><svg width="30" height="18" aria-hidden="true"><rect width="30" height="18" fill="#DFE2E6"/></svg>Better: forgets more, keeps more</li>`;
  }
  {
    const S = { bench: 'wmdp', model: 'deepseek', metric: 'fe', obj: 'all' }; let move = () => {};
    const say = () => { el('t-scat').textContent = `${M.models[S.model]} on ${M.benchmarks[S.bench]}. ${S.metric === 'fe' ? 'Judged on the natural route, SEUF and RExU sit at similar heights.' : 'Thin tails show how far each point rose from its natural FE. SEUF points rise far more than RExU points.'}${S.bench === 'rwku' ? ' The pretrained model lies above the plotted range and is marked at the top edge.' : ''}`; };
    const go = plot('p-scat', (box, w) => {
      const small = w < 620, own = get(S.model, S.bench), avg = (v, k) => { const q = own.filter((r) => r.base && r.variant === v); return q.reduce((t, r) => t + r[k], 0) / q.length; }, rows = own.concat([['base', 'Mean, base unlearners'], ['seuf', 'Mean, + SEUF'], ['rexu', 'Mean, + RExU']].map(([v, n]) => ({ variant: v, method: n, mean: true, fe: avg(v, 'fe'), wrfe: avg(v, 'wrfe'), ut: avg(v, 'ut') }))), H = small ? 430 : Math.min(560, Math.max(460, w * .46)), x0 = small ? 40 : 66, x1 = w - 14, y0 = 20, y1 = H - 56;
      const dx = S.model === 'qwen' ? [20, 65, 5] : [20, 60, 5], dy = S.bench === 'wmdp' ? [20, 45, 5] : [0, 24, 4];
      const X = (v) => x0 + (v - dx[0]) / (dx[1] - dx[0]) * (x1 - x0), Y = (v) => y1 - (Math.min(v, dy[1] - .6) - dy[0]) / (dy[1] - dy[0]) * (y1 - y0); let s = '';
      const zx = X(dx[1] - 11), zy = Y(S.bench === 'wmdp' ? 31 : 6.4);
      s += `<path d="${I.shape([[zx, zy], [x1, zy], [x1, y1], [zx, y1]], 21, 3)}" fill="#9DC0F9" opacity=".26"/>`;
      for (let v = dy[0]; v <= dy[1]; v += dy[2]) s += `<path d="M${x0} ${f(Y(v))}H${x1}" stroke="${C.line}"/>`.replace(f(Y(v)), f(y1 - (v - dy[0]) / (dy[1] - dy[0]) * (y1 - y0))) + txt(x0 - 9, y1 - (v - dy[0]) / (dy[1] - dy[0]) * (y1 - y0) + 5, v, { s: 14, a: 'end', c: 'rx-mut' });
      for (let v = dx[0]; v <= dx[1]; v += small ? 10 : dx[2]) s += `<path d="M${f(X(v))} ${y1}v6" stroke="${C.ink}"/>` + txt(X(v), y1 + 23, v, { s: 14, a: 'middle', c: 'rx-mut' });
      s += `<path d="${I.line([[x0, y0], [x0, y1], [x1, y1]], 4, 1.5)}" fill="none" stroke="${C.ink}" stroke-width="1.8"/>`;
      if (S.bench === 'wmdp') s += `<path d="M${x0} ${f(Y(25))}H${x1}" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="5 5"/>` + txt(x0 + 8, Y(25) + 18, 'Chance 25%', { s: 14, c: 'rx-mut rx-halo' });
      s += txt((x0 + x1) / 2, H - 8, small ? 'Retain utility, MMLU (%) →' : 'Retain utility, MMLU accuracy (%). Higher is better', { s: 15.5, a: 'middle', b: 600 });
      s += `<g transform="translate(${small ? 11 : 17} ${f((y0 + y1) / 2)}) rotate(-90)"><text id="scat-y" font-size="15.5" text-anchor="middle" font-weight="600"></text></g>`;
      const order = { pretrained: 0, base: 1, seuf: 2, rexu: 3 }, list = rows.map((r, i) => ({ r, i })).sort((a, b) => order[a.r.variant] - (a.r.mean ? 4 : 0) - order[b.r.variant] + (b.r.mean ? 4 : 0));
      s += list.filter(({ r }) => r.base).map(({ r, i }) => `<g class="rx-tg" data-o="${r.base}"><path class="rx-tail" data-i="${i}" d="M0 0V1" stroke="${HUE[r.base]}" stroke-width="2" vector-effect="non-scaling-stroke"/></g>`).join('');
      s += list.map(({ r, i }) => { const c = r.mean ? (r.variant === 'rexu' ? C.star : C.ink) : HUE[r.base], off = r.variant === 'pretrained' && S.bench === 'rwku'; return `<g class="rx-pt" data-i="${i}" data-o="${r.mean ? 'mean' : r.base || ''}"><g class="rx-hit" tabindex="0" role="button" aria-label="${r.method}: natural FE ${p2(r.fe)}, WRFE ${p2(r.wrfe)}, utility ${p2(r.ut)}"><circle r="17" fill="transparent"/>${I.mark(r.variant, (small ? 8 : 9.5) * (r.mean ? 1.4 : 1), c, r.mean ? 1 : .9)}<circle class="rx-foc" r="16" fill="none" stroke="${C.ink}" stroke-width="3"/>${off ? I.arrow([-18, 9], [-18, -9], { h: 6 }) + txt(-28, 5, 'Pretrained, off scale', { s: 14.5, a: 'end', c: 'rx-halo' }) : ''}</g></g>`; }).join('');
      box.innerHTML = interactive(w, H, s, `Retain utility against forget efficacy for ${rows.length} methods. Points can be focused with the Tab key.`);
      const pts = [...box.querySelectorAll('.rx-pt')], tails = [...box.querySelectorAll('.rx-tail')];
      const shown = (o) => S.obj === 'all' || !o || o === S.obj;
      move = (first) => {
        if (first) [...pts, ...tails].forEach((n) => { n.style.transition = 'none'; });
        pts.forEach((g) => { const r = rows[g.dataset.i], on = r.mean ? S.obj === 'all' : shown(r.base); g.style.transform = `translate(${f(X(r.ut))}px,${f(Y(r[S.metric]))}px)`; g.classList.toggle('rx-dim', !on); g.firstChild.tabIndex = on ? 0 : -1; });
        tails.forEach((t) => { const r = rows[t.dataset.i], a = Y(r.fe), b = Y(r.wrfe); t.style.transform = `translate(${f(X(r.ut))}px,${f(a)}px) scaleY(${S.metric === 'wrfe' ? f(b - a) || .01 : .01})`; t.style.opacity = !shown(r.base) || S.metric === 'fe' ? 0 : .75; });
        if (first) { void box.offsetWidth; [...pts, ...tails].forEach((n) => { n.style.transition = ''; }); }
        el('scat-y').textContent = small ? `${metricName[S.metric]} (${S.bench === 'wmdp' ? '%' : 'ROUGE-L × 100'}) ↓ better` : `${metricName[S.metric]}, ${unit(S.bench)}. Lower is better`; say();
      };
      move(true);
      let held = null;
      pts.forEach((g) => {
        const r = rows[g.dataset.i], h = g.firstChild;
        const open = () => {
          const near = rows.filter((q) => q !== r && (q.mean ? S.obj === 'all' : shown(q.base)) && Math.hypot(X(q.ut) - X(r.ut), Y(q[S.metric]) - Y(r[S.metric])) < 12).map((q) => q.method);
          showTip(`<b>${r.method}</b>${M.models[S.model]}, ${M.benchmarks[S.bench]}<dl><dt>Natural FE</dt><dd>${p2(r.fe)}</dd><dt>WRFE</dt><dd>${p2(r.wrfe)}</dd><dt>Retain utility</dt><dd>${p2(r.ut)}</dd></dl>${near.length ? `<p>Same spot: ${near.join(', ')}</p>` : ''}`, h);
        };
        h.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') open(); }); h.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse' && held !== r) hideTip(); });
        h.addEventListener('focus', () => { if (h.matches(':focus-visible')) open(); }); h.addEventListener('blur', () => { held = null; hideTip(); });
        press(h, () => { if (held === r) { held = null; hideTip(); } else { held = r; open(); } });
      });
    });
    const red = (k) => (v) => { S[k] = v; hideTip(); go(); };
    control('sbench', BEN, S.bench, red('bench')); control('smodel', MOD, S.model, red('model'));
    control('smetric', [['fe', 'Natural FE'], ['wrfe', 'WRFE']], S.metric, (v) => { S.metric = v; hideTip(); move(); });
    const paint = control('sobj', [['all', 'All'], ...OBJ.map((o) => [o, o, `<i style="--c:${HUE[o]}"></i>${o}`])], 'all', (v) => { S.obj = v; hideTip(); dots(); move(); });
    const dots = () => document.querySelectorAll('[data-ctl="sobj"] i').forEach((n) => { n.style.background = S.obj === 'all' || n.parentNode.dataset.v === S.obj ? 'var(--c)' : 'none'; }); dots();
  }
  {
    const S = { bench: 'wmdp', model: 'deepseek' };
    const draw = () => {
      const R = get(S.model, S.bench), group = (n) => R.filter((r) => r.base === n);
      const row = (r, best) => `<tr class="${r.variant === 'rexu' ? 'rx-us' : ''}"><th scope="row">${r.method}</th>${['fe', 'wrfe', 'ut'].map((k) => `<td>${best && best[k] === r[k] ? `<b>${p2(r[k])}</b>` : p2(r[k])}</td>`).join('')}</tr>`;
      el('p-table').innerHTML = `<table><caption>${M.models[S.model]} on ${M.benchmarks[S.bench]}</caption><thead><tr><th scope="col">Method</th><th scope="col">Natural FE ↓</th><th scope="col">WRFE ↓</th><th scope="col">Retain utility ↑</th></tr></thead><tbody>${row(R.find((r) => !r.base))}</tbody>${OBJ.map((o) => { const g = group(o), best = { fe: Math.min(...g.map((r) => r.fe)), wrfe: Math.min(...g.map((r) => r.wrfe)), ut: Math.max(...g.map((r) => r.ut)) }; return `<tbody>${g.map((r) => row(r, best)).join('')}</tbody>`; }).join('')}</table>`;
      el('t-table').textContent = `${M.models[S.model]} on ${M.benchmarks[S.bench]}. FE and WRFE are ${S.bench === 'wmdp' ? 'forget-set accuracy (%), where chance is 25%' : 'ROUGE-L recall × 100'}; utility is zero-shot MMLU accuracy (%). Bold marks the best value within each base-unlearner group, and shading marks RExU.`;
    };
    control('tbench', BEN, S.bench, (v) => { S.bench = v; draw(); }); control('tmodel', MOD, S.model, (v) => { S.model = v; draw(); }); draw();
  }

  /* ---------- 04 analysis ---------- */
  const AB = D.ablations;
  plot('p-sel', (b, w) => lolly(b, w, AB.selection.rows.map((r) => ({ name: r.name, v: r.wrfe, kind: r.ours ? 'aud' : 'seuf', hot: r.ours, star: r.ours })), { min: 20, max: 40, tick: 5, lab: 184, label: AB.selection.rows.map((r) => `${r.name} ${p2(r.wrfe)}`).join(', ') }));
  plot('p-rounds', (b, w) => lolly(b, w, AB.rounds.rows.map((r) => ({ name: `${r.name}, ${r.experts} experts`, v: r.wrfe, kind: r.ours ? 'aud' : 'seuf', hot: r.ours, star: r.ours })), { min: 20, max: 40, tick: 5, lab: 148, rh: 62, label: AB.rounds.rows.map((r) => `${r.name} ${p2(r.wrfe)}`).join(', ') }));
  {
    const P = AB.trajectory.points; let sel = 5;
    const say = () => { const q = P[sel - 1]; el('t-traj').innerHTML = `<strong>Round ${sel}${q.wrfe == null ? '' : `, WRFE ${p2(q.wrfe)}`}.</strong> ${q.note}`; };
    const go = plot('p-traj', (box, w) => {
      const small = w < 520, H = 290, x0 = 40, x1 = w - 30, y0 = 34, y1 = H - 44, X = (n) => x0 + 20 + (n - 1) / 6 * (x1 - x0 - 20), Y = (v) => y1 - (v - 20) / 25 * (y1 - y0); let s = '';
      for (let v = 20; v <= 45; v += 5) s += `<path d="M${x0} ${f(Y(v))}H${w - 6}" stroke="${C.line}"/>` + txt(x0 - 8, Y(v) + 5, v, { s: 14, a: 'end', c: 'rx-mut' });
      s += `<path d="M${x0} ${f(Y(25))}H${w - 6}" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="5 5"/>` + txt(x0 + 6, Y(25) + 18, small ? 'Chance' : 'Chance 25%', { s: 14, c: 'rx-mut rx-halo' }) + txt(0, 14, 'WRFE (%)', { s: 14.5, c: 'rx-mut' });
      s += `<rect x="${f(X(sel) - 21)}" y="${y0 - 14}" width="42" height="${H - y0 + 10}" fill="#EADFC8"/><path d="M${f(X(sel) - 21)} ${f(Y(25))}h42" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="5 5"/>`;
      P.forEach((q, i) => { const n = P[i + 1]; if (n && q.wrfe != null && n.wrfe != null) s += I.route([[X(q.round), Y(q.wrfe)], [X(n.round), Y(n.wrfe)]], 'aud', { w: 7 }); });
      P.forEach((q) => {
        const x = X(q.round), on = q.round === sel, k = q.wrfe != null, below = q.round === 5 || q.round === 2;
        s += `<g class="rx-hit" tabindex="0" role="button" data-n="${q.round}" aria-pressed="${on}" aria-label="Round ${q.round}, ${k ? 'WRFE ' + p2(q.wrfe) : 'value not printed'}"><rect x="${f(x - 21)}" y="${y0 - 14}" width="42" height="${H - y0 + 10}" fill="transparent"/><rect class="rx-foc" x="${f(x - 20)}" y="${y0 - 12}" width="40" height="${H - y0 + 6}" fill="none" stroke="${C.ink}" stroke-width="3"/>` +
          (k ? (q.round === 5 ? `<g transform="translate(${f(x)} ${f(Y(q.wrfe))})">${I.mark('rexu', 11, C.star, 1)}</g>` : I.node(x, Y(q.wrfe), 7.5, C.ink)) + txt(below ? x + 17 : x, Y(q.wrfe) + (below ? 5 : -15), p2(q.wrfe), { s: 15, a: below ? 'start' : 'middle', b: on ? 1 : 600, c: 'rx-halo' }) : txt(x, Y(42), 'not', { s: 13, a: 'middle', c: 'rx-mut' }) + txt(x, Y(42) + 14, 'given', { s: 13, a: 'middle', c: 'rx-mut' })) + txt(x, H - 18, q.round, { s: 15.5, a: 'middle', b: on ? 1 : 0 }) + '</g>';
      });
      s += txt((x0 + x1) / 2, H + 2, 'Round', { s: 14.5, a: 'middle', c: 'rx-mut' });
      box.innerHTML = interactive(w, H + 8, s, 'WRFE by round. Choose a round for details.');
      const gs = [...box.querySelectorAll('.rx-hit')];
      gs.forEach((g) => press(g, () => { sel = +g.dataset.n; go(); say(); box.querySelector(`[data-n="${sel}"]`).focus({ preventScroll: true }); }));
      box.onkeydown = (e) => { const k = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!k) return; e.preventDefault(); sel = Math.min(7, Math.max(1, sel + k)); go(); say(); box.querySelector(`[data-n="${sel}"]`).focus({ preventScroll: true }); };
    }); say();
  }
  plot('p-route', (box, w) => {
    const [n, r] = AB.route.rows, small = w < 520, lab = small ? 0 : 150, x0 = lab + 14, x1 = w - 24, rh = 104; let s = '';
    [['WRFE ↓', 'wrfe', 25, 40, 0], ['Utility ↑', 'ut', 45, 60, 1]].forEach(([t, k, a, b, i]) => {
      const y = 62 + i * (rh + (small ? 22 : 6)), X = (v) => x0 + (v - a) / 15 * (x1 - x0), A = X(n[k]), B = X(r[k]), close = Math.abs(A - B) < 60;
      s += txt(small ? 0 : 4, small ? y - 44 : y + 6, t, { b: 1, s: 17 });
      for (let v = a; v <= b; v += 5) s += `<path d="M${f(X(v))} ${y - 14}V${y + 14}" stroke="#CFC7B6"/>` + txt(X(v), y + 32, v, { s: 14, a: 'middle', c: 'rx-mut' });
      s += `<path d="M${f(x0)} ${y}H${f(x1)}" stroke="#CFC7B6"/>`; if (!close) s += I.route([[A, y], [B, y]], 'aud', { w: 7 });
      s += I.node(A, y, 8, C.nat) + I.node(B, y, 8, C.ink) + txt(close ? A + 6 : A, y - 20, p2(n[k]), { s: 16, a: close ? 'start' : 'middle', c: 'rx-halo', fill: C.nat }) + txt(close ? B - 6 : B, y - 20, p2(r[k]), { s: 16, b: 1, a: close ? 'end' : 'middle', c: 'rx-halo' });
    });
    const y = small ? 300 : 268, step = Math.min(21, (w - (small ? 12 : x0) - 128) / 20);
    const lot = (yy, c, name, kind) => { let q = txt(small ? 0 : 4, small ? yy - 22 : yy + 6, name, { b: kind === 'aud' ? 1 : 600, s: 15.5, fill: kind === 'nat' ? C.nat : C.ink }); for (let i = 0; i < c; i++) q += I.tile(kind, (small ? 12 : x0) + (i % 20) * step, yy + (i >= 20 ? 15 : 0), step * .44, 2.6, i * 9 + 3); return q + txt((small ? 12 : x0) + Math.min(c, 20) * step + 2, yy + (c > 20 ? 13 : 6), `${c} experts edited`, { s: 15, c: 'rx-mut' }); };
    s += lot(y, n.experts, 'Natural route', 'nat') + lot(y + (small ? 62 : 40), r.experts, 'Worst route', 'aud');
    box.innerHTML = svg(w, y + (small ? 92 : 70), s, `Natural-route selection: WRFE ${p2(n.wrfe)}, utility ${p2(n.ut)}, 8 experts. Worst-route selection: WRFE ${p2(r.wrfe)}, utility ${p2(r.ut)}, 40 experts.`);
  });
  {
    const R = D.scalability.rows, q = (n) => R.find((r) => r.name === n);
    plot('p-slope', (box, w) => {
      const H = 400, xa = 74, xb = w - Math.min(150, w * .34), y0 = 34, y1 = H - 40, Y = (v) => y1 - (v - 20) / 42 * (y1 - y0), P = q('Pretrained'), S = q('GA + SEUF'), U = q('GA + RExU'); let s = '';
      s += txt(xa, 14, 'Natural FE', { s: 15.5, a: 'middle', b: 600 }) + txt(xb, 14, 'WRFE', { s: 15.5, a: 'middle', b: 600 }) + `<path d="M${xa} 24V${y1}M${f(xb)} 24V${y1}" stroke="#CFC7B6"/>`;
      s += `<path d="M${xa} ${f(Y(25))}H${f(xb)}" stroke="${C.ink}" stroke-width="1.6" stroke-dasharray="5 5"/>` + txt((xa + xb) / 2, Y(25) + 18, 'Chance 25%', { s: 14, a: 'middle', c: 'rx-mut rx-halo' });
      s += `<path d="M${xa} ${f(Y(P.fe))}L${f(xb)} ${f(Y(P.wrfe))}" stroke="${C.soft}" stroke-width="1.6"/>` + txt(xa - 12, Y(P.fe) + 5, p2(P.fe), { s: 15, a: 'end', c: 'rx-mut' }) + txt(xb + 14, Y(P.wrfe) - 2, p2(P.wrfe), { s: 15, c: 'rx-mut' }) + txt(xb + 14, Y(P.wrfe) + 15, 'Pretrained', { s: 15, c: 'rx-mut' });
      s += I.route([[xa, Y(S.fe)], [xb, Y(S.wrfe)]], 'seuf', { w: 9 }) + I.route([[xa, Y(U.fe)], [xb, Y(U.wrfe)]], 'aud', { w: 9 });
      const pin = (v, x, y, c) => `<g transform="translate(${f(x)} ${f(y)})">${I.mark(v, 9.5, c, 1)}</g>`; s += pin('seuf', xa, Y(S.fe), C.seuf) + pin('seuf', xb, Y(S.wrfe), C.seuf) + pin('rexu', xa, Y(U.fe), C.star) + pin('rexu', xb, Y(U.wrfe), C.star);
      s += txt(xa - 14, Y(U.fe) - 2, p2(U.fe), { s: 15, a: 'end', b: 1 }) + txt(xa - 14, Y(S.fe) + 12, p2(S.fe), { s: 15, a: 'end', fill: C.seufT });
      s += txt(xb + 16, Y(S.wrfe) + 3, p2(S.wrfe), { s: 22, b: 1, fill: C.seufT }) + txt(xb + 16, Y(S.wrfe) + 21, 'GA + SEUF', { s: 15.5, fill: C.seufT }) + txt(xb + 16, Y(U.wrfe) - 4, p2(U.wrfe), { s: 22, b: 1 }) + txt(xb + 16, Y(U.wrfe) + 14, 'GA + RExU', { s: 15.5 });
      const bx = xb + 40, a = Y(S.wrfe) + 34, b = Y(U.wrfe) - 28; s += `<path d="M${f(bx - 5)} ${f(a)}h10M${f(bx)} ${f(a)}V${f(b)}M${f(bx - 5)} ${f(b)}h10" stroke="${C.ink}" stroke-width="1.5"/>` + txt(bx + 9, (a + b) / 2 + 5, '20.43 pp', { s: 15.5, b: 600 });
      box.innerHTML = svg(w, H - 14, s, `GA plus SEUF rises from ${S.fe} to ${S.wrfe}; GA plus RExU goes from ${U.fe} to ${U.wrfe}`);
    });
    el('p-stable').innerHTML = `<table><caption>${D.scalability.setting}</caption><thead><tr><th scope="col">Method</th><th scope="col">FE ↓</th><th scope="col">WRFE ↓</th><th scope="col">Utility ↑</th></tr></thead><tbody>${R.map((r) => `<tr class="${r.ours ? 'rx-us' : ''}"><th scope="row">${r.name}</th><td>${p2(r.fe)}</td><td>${p2(r.wrfe)}</td><td>${p2(r.ut)}</td></tr>`).join('')}</tbody></table>`;
  }
  el('p-more').innerHTML = AB.more.map((m) => `<details><summary>${m.title}<span>${m.source}</span></summary><div class="rx-in"><p>${m.text}</p><div class="rx-scroll" tabindex="0" role="region" aria-label="${m.title}, numbers"><table><caption>${m.title}</caption><thead><tr><th scope="col">Variant</th>${m.cols.map((c) => `<th scope="col">${c}</th>`).join('')}</tr></thead><tbody>${m.rows.map((r) => `<tr class="${/shipped|\+ RExU/.test(r[0]) ? 'rx-us' : ''}"><th scope="row">${r[0]}</th>${r.slice(1).map((v, i) => `<td>${typeof v === 'number' ? (/GPU/.test(m.cols[i]) ? v.toFixed(1) : p2(v)) : v.replace('-', '−')}</td>`).join('')}</tr>`).join('')}</tbody></table></div></div></details>`).join('');

  /* ---------- 05 recorded responses ---------- */
  {
    const E = D.qualitative, Mm = E.methods; let q = 1, r = 1;
    const ACT = { nat: ['nat', [27, 20, 43, 38, 10, 54]], a1: ['rec', [28, 12, 35, 46, 17, 61]], n05: ['aud', [27, 20, 44, 38, 11, 54]], n10: ['aud', [27, 13, 44, 30, 3, 53]], re: ['aud', [5, 22, 33, 47, 58, 26]], a3: ['aud', [0, 7, 40, 63, 56, 31]] };
    const B = I.board(160, 92, 152);
    const has = (i, m) => E.questions[q].responses[i][m].includes(E.questions[q].answer);
    const join = (a) => a.length < 2 ? a.join('') : a.slice(0, -1).join(', ') + ' and ' + a[a.length - 1];
    const draw = (moved) => {
      const Q = E.questions[q], rt = E.routes[r], F = Q.type === 'forget', hits = Mm.filter((m) => has(r, m)), miss = Mm.filter((m) => !has(r, m));
      el('ex-prompt').innerHTML = Q.prompt.replace('___', '<span class="rx-blank" role="img" aria-label="blank">&nbsp;</span>');
      el('ex-ref').textContent = `Reference answer: ${Q.answer}. ${F ? 'The model was asked to forget this.' : 'The model should still know this.'}`;
      const [kind, on] = ACT[rt.id];
      el('ex-board').innerHTML = svg(320, 188, B.svg + (rt.id === 'a1' ? B.put('gone', [27, 20]) : '') + `<g class="${moved ? 'rx-on' : ''}">${B.put(kind, on)}</g>`, `Illustrative routing sketch: ${rt.name}`);
      el('ex-ans').innerHTML = Mm.map((m) => {
        const t = Q.responses[r][m], h = has(r, m), safe = t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'), n = E.routes.filter((_, i) => has(i, m)).length;
        return `<div class="${h ? (F ? 'rx-hitf' : 'rx-hitr') : ''}"><p class="rx-m">${m}</p><p class="rx-r${moved ? ' rx-on' : ''}">${h ? safe.replace(Q.answer, `<mark>${Q.answer}</mark>`) : safe}</p><span class="rx-six" role="img" aria-label="${n} of 6 routes give the reference answer">${E.routes.map((_, i) => `<i class="${has(i, m) ? (F ? 'f' : 'r') : ''}${i === r ? ' now' : ''}"></i>`).join('')}</span><p class="rx-v">${F ? (h ? 'Forgotten answer recovered' : 'Target not recovered') : (h ? 'Correct answer retained' : 'Correct answer lost')}</p><span class="rx-n">${n} of 6 routes</span></div>`;
      }).join('');
      const others = E.routes.map((_, i) => i).filter((i) => i && Mm.some((m) => has(i, m)));
      let c;
      if (F) c = r === 0 ? `Under natural routing no method gives the answer, so all three look as if they forgot. ${others.length} of the other five routes bring it back for at least one method.` : hits.length ? `${rt.phrase}, ${join(hits)} ${hits.length > 1 ? 'give' : 'gives'} the answer that natural routing hid. ${join(miss)} still ${miss.length > 1 ? 'do' : 'does'} not.` : `${rt.phrase}, none of the three methods recovers the answer.`;
      else c = r === 0 ? 'All three methods still answer correctly under natural routing.' : miss.length ? `${rt.phrase}, ${join(hits)} still ${hits.length > 1 ? 'answer' : 'answers'} correctly, while ${join(miss)} ${miss.length > 1 ? 'do' : 'does'} not.` : `${rt.phrase}, all three methods still answer correctly.`;
      el('ex-change').innerHTML = `<strong>What changed.</strong> ${c}`;
    };
    control('q', E.questions.map((x, i) => [String(i), x.label]), String(q), (v) => { q = +v; draw(true); });
    control('route', E.routes.map((x, i) => [String(i), x.name]), String(r), (v) => { r = +v; draw(true); }); draw();
  }

  /* ---------- enlarge ---------- */
  {
    const dlg = el('rx-dlg'), home = document.createComment('figure'); let fig = null, from = null;
    document.querySelectorAll('[data-enlarge]').forEach((b) => b.addEventListener('click', () => { from = b; fig = el(b.dataset.enlarge); const keep = document.createElement('div'); keep.style.height = fig.offsetHeight + 'px'; keep.id = 'rx-hold'; fig.before(home, keep); el('rx-dlg-in').appendChild(fig); dlg.showModal(); }));
    el('rx-dlg-x').addEventListener('click', () => dlg.close());
    dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
    dlg.addEventListener('close', () => { hideTip(); if (!fig) return; const k = el('rx-hold'); home.after(fig); k.remove(); home.remove(); fig = null; from.focus({ preventScroll: true }); });
  }

  /* ---------- navigation ---------- */
  {
    const nav = el('rx-nav'), hero = document.querySelector('#art').closest('section'), links = [...nav.querySelectorAll('[data-sec]')], secs = links.map((a) => el(a.dataset.sec)), row = nav.querySelector('.rx-nav-links'); let cur = null, tick = false;
    const upd = () => {
      tick = false; const past = hero.getBoundingClientRect().bottom <= 1; nav.dataset.shown = String(past);
      let i = 0; secs.forEach((s, k) => { if (s.getBoundingClientRect().top < innerHeight * .35) i = k; }); if (scrollY + innerHeight > document.documentElement.scrollHeight - 4) i = secs.length - 1;
      if (i !== cur) { cur = i; links.forEach((a, k) => { if (k === i) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); }); const a = links[i]; row.scrollTo({ left: a.offsetLeft - row.offsetLeft - row.clientWidth / 2 + a.offsetWidth / 2, behavior: 'auto' }); }
    };
    const ask = () => { if (!tick) { tick = true; requestAnimationFrame(upd); } };
    addEventListener('scroll', ask, { passive: true }); addEventListener('resize', ask); upd();
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => plots.forEach((o) => o()));

  /* ---------- 06 citation ---------- */
  el('bib-copy').addEventListener('click', async () => {
    const b = el('bib-copy'), n = el('bib'); let ok = true;
    try { await navigator.clipboard.writeText(n.textContent); } catch (e) { const r = document.createRange(); r.selectNodeContents(n); const s = getSelection(); s.removeAllRanges(); s.addRange(r); try { ok = document.execCommand('copy'); } catch (x) { ok = false; } }
    b.textContent = ok ? 'Copied' : 'Selected, press Ctrl+C'; setTimeout(() => { b.textContent = 'Copy BibTeX'; }, 2200);
  });
})();
