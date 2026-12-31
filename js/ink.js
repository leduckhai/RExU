/* Drawing helpers that carry the Hero's look into SVG: watercolour expert blocks,
   ink outlines with a slight wobble, and route strokes with a dark core. */
window.REXU_INK = (() => {
  'use strict';
  const C = { ink: '#1B2333', paper: '#F7F1E1', nat: '#875627', rec: '#B98A35', recT: '#80591A', aud: '#44484E', mut: '#8C857A', line: '#DDD8CD', soft: '#54514D', seuf: '#BD6A48', seufT: '#97452B', star: 'url(#rx-g-star)' };
  const TOP = { idle: ['#9DC0F9', '#BDBDF3', '#E1B9D9', '#FBBFA6'], nat: ['#875627', '#9E6D3B', '#B68C61', '#D0B08A'], rec: ['#C2994E', '#CDA763', '#DBBB7F', '#ECD6A8'], aud: ['#3D4146', '#595D62', '#7B7F83', '#A7A9A9'] };
  const SIDE = { idle: ['#C3C6D6', '#E6DEDC'], nat: ['#70411A', '#8C5B2B'], rec: ['#A87E36', '#C2994E'], aud: ['#2C3035', '#474B51'] };
  const WASH = { seuf: '#E3BFAC', nat: '#C19E75', rec: '#E0C38C', aud: '#A6A8A8', mut: '#DAD0BC' };
  const rnd = (n) => { const v = Math.sin(n * 91.73 + 17.31) * 43758.5453; return v - Math.floor(v); };
  const f = (n) => Math.round(n * 100) / 100;
  // an ink edge: straight, with a small bow so it reads as drawn
  const edge = (a, b, s, amp) => { const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, k = (rnd(s) - .5) * 2 * amp; return `Q${f((a[0] + b[0]) / 2 - (b[1] - a[1]) / l * k)} ${f((a[1] + b[1]) / 2 + (b[0] - a[0]) / l * k)} ${f(b[0])} ${f(b[1])}`; };
  const shape = (p, s, amp = .8) => { const q = p.map((v, i) => [v[0] + (rnd(s + i * 3) - .5) * amp, v[1] + (rnd(s + i * 3 + 1) - .5) * amp]); return `M${f(q[0][0])} ${f(q[0][1])}` + q.map((v, i) => edge(v, q[(i + 1) % q.length], s + i * 7 + 2, amp)).join('') + 'Z'; };
  const line = (p, s, amp = 1) => `M${f(p[0][0])} ${f(p[0][1])}` + p.slice(1).map((v, i) => edge(p[i], v, s + i * 5, amp)).join('');

  const defs = () => {
    if (document.getElementById('rx-defs')) return;
    const d = document.createElement('div');
    d.innerHTML = `<svg id="rx-defs" width="0" height="0" aria-hidden="true" style="position:absolute"><defs>${Object.entries(TOP).map(([k, c]) => `<linearGradient id="rx-g-${k}">${c.map((v, i) => `<stop offset="${i / 3}" stop-color="${v}"/>`).join('')}</linearGradient>`).join('')}<linearGradient id="rx-g-star"><stop offset="0" stop-color="#9DC0F9"/><stop offset=".5" stop-color="#BDBDF3"/><stop offset="1" stop-color="#E1B9D9"/></linearGradient><filter id="rx-wob" x="-6%" y="-6%" width="112%" height="116%"><feTurbulence type="fractalNoise" baseFrequency=".045" numOctaves="2" seed="4" result="n"/><feDisplacementMap in="SourceGraphic" in2="n" scale="3.4" xChannelSelector="R" yChannelSelector="G"/></filter><filter id="rx-shade" x="-20%" y="-20%" width="140%" height="150%"><feTurbulence type="fractalNoise" baseFrequency=".05" numOctaves="3" seed="9" result="n"/><feDisplacementMap in="SourceGraphic" in2="n" scale="16"/><feGaussianBlur stdDeviation=".7"/></filter></defs></svg>`;
    document.body.appendChild(d.firstChild);
  };

  // one expert block. hw is half its width; the top is a 2:1 diamond
  const tile = (kind, x, y, hw, tall, s) => {
    const hh = hw / 2, L = [x - hw, y], T = [x, y - hh], R = [x + hw, y], B = [x, y + hh], dn = (p) => [p[0], p[1] + tall];
    if (kind === 'gone') return `<path d="${shape([L, T, R, B], s, .5)}" fill="#EDE8DB" stroke="${C.ink}" stroke-width="1" stroke-dasharray="1.6 2.6" stroke-linecap="round"/>`;
    const on = kind !== 'idle', w = on ? 1.15 : .8, o = on ? 1 : .82;
    return `<g stroke="${C.ink}" stroke-width="${w}" stroke-linejoin="round" stroke-opacity="${o}"><path d="${shape([L, B, dn(B), dn(L)], s + 11, .5)}" fill="${SIDE[kind][0]}"/><path d="${shape([B, R, dn(R), dn(B)], s + 23, .5)}" fill="${SIDE[kind][1]}"/><path d="${shape([L, T, R, B], s, .7)}" fill="url(#rx-g-${kind})"/></g>`;
  };

  // a layer of 64 experts on its slab, centred at (cx, cy)
  const board = (cx, cy, half) => {
    const CW = half * .955 / 8, CH = CW / 2, hw = CW * .85, tall = Math.max(2.5, half / 42);
    const at = (i) => [cx + (i % 8 - (i >> 3)) * CW, cy + (i % 8 + (i >> 3) - 7) * CH];
    const hh = half / 2, th = half / 16, y = cy + 3, L = [cx - half, y], T = [cx, y - hh], R = [cx + half, y], B = [cx, y + hh], dn = (p) => [p[0], p[1] + th];
    let s = `<path d="${shape([[L[0] + 14, y + th], [cx, B[1] + 2], [R[0] - 14, y + th], [cx + half * .1, B[1] + th * 2.4], [cx - half * .06, B[1] + th * 2.6]], 5, 6)}" fill="#BFB8AC" opacity=".5" filter="url(#rx-shade)"/>`;
    s += `<g filter="url(#rx-wob)"><g stroke="${C.ink}" stroke-width="1.5" stroke-linejoin="round"><path d="${shape([L, B, dn(B), dn(L)], 71, 1)}" fill="#DDD8CD"/><path d="${shape([B, R, dn(R), dn(B)], 83, 1)}" fill="#CFC8BA"/><path d="${shape([L, T, R, B], 97, 1.4)}" fill="#EFE9DA"/><path d="${line([[L[0] - 6, y + 3], [cx, B[1] + 1.6], [R[0] + 6, y - 3]], 31, 3)}" fill="none" stroke-width="1" stroke-linecap="round"/><path d="${line([[L[0] - 3, y + 2], [cx, T[1] - 2], [R[0] + 3, y + 1]], 47, 3)}" fill="none" stroke-width=".9" stroke-linecap="round"/></g>`;
    for (let i = 0; i < 64; i++) { const [x, z] = at(i); s += tile('idle', x, z, hw, tall, i * 13 + 200); }
    s += '</g>';
    const wob = (t) => t && `<g filter="url(#rx-wob)">${t}</g>`;
    const put = (kind, list) => wob([...list].sort((a, b) => (a % 8 + (a >> 3)) - (b % 8 + (b >> 3))).map((i) => { const [x, z] = at(i); return tile(kind, x, z, hw, tall, i * 13 + 200); }).join(''));
    const ring = (list, dash) => wob(list.map((i) => { const [x, z] = at(i); return `<path d="${shape([[x - hw * 1.24, z], [x, z - hw * .62], [x + hw * 1.24, z], [x, z + hw * .62 + tall * .6]], i * 5 + 40, .8)}" fill="none" stroke="${C.ink}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`; }).join(''));
    return { svg: s, at, put, ring, hw, tall };
  };

  // a route: wide wash, ink core
  const route = (p, kind, o = {}) => {
    const w = o.w || 8, d = `M${p.map((v) => f(v[0]) + ' ' + f(v[1])).join('L')}`;
    return `<g fill="none" stroke-linejoin="round" stroke-linecap="round" opacity="${o.op == null ? 1 : o.op}"><path d="${d}" stroke="${C.paper}" stroke-width="${w + 3}" opacity=".7"/><path d="${d}" stroke="${WASH[kind]}" stroke-width="${w}"/><path d="${d}" stroke="${C[kind]}" stroke-width="${w * .56}"/><path d="${d}" stroke="${C.ink}" stroke-width="${Math.max(1, w * .2)}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}/></g>`;
  };
  const arrow = (a, b, o = {}) => {
    const t = Math.atan2(b[1] - a[1], b[0] - a[0]), h = o.h || 9, q = (d) => `${f(b[0] - Math.cos(t + d) * h)} ${f(b[1] - Math.sin(t + d) * h)}`;
    return `<path d="M${f(a[0])} ${f(a[1])}L${f(b[0])} ${f(b[1])}M${q(.48)}L${f(b[0])} ${f(b[1])}L${q(-.48)}" fill="none" stroke="${o.c || C.ink}" stroke-width="${o.w || 1.8}" stroke-linecap="round" stroke-linejoin="round" opacity="${o.op || 1}"/>`;
  };
  // the travelling point of the Hero, used as the end of every measured stroke
  const node = (x, y, r = 7, c = C.ink) => `<circle cx="${f(x)}" cy="${f(y)}" r="${r}" fill="${C.paper}" stroke="${c}" stroke-width="1.6"/><circle cx="${f(x)}" cy="${f(y)}" r="${r * .6}" fill="${c}"/>`;
  const star = (r) => { let d = ''; for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * .46 : r; d += (i ? 'L' : 'M') + f(Math.cos(a) * q) + ' ' + f(Math.sin(a) * q); } return d + 'Z'; };
  const mark = (variant, r, c, fill = .85) => ({
    base: `<circle r="${r * .82}" fill="${c}" fill-opacity="${fill}" stroke="${C.ink}" stroke-width="1.1"/>`,
    seuf: `<path d="${shape([[-r * .78, -r * .78], [r * .78, -r * .78], [r * .78, r * .78], [-r * .78, r * .78]], 9, .5)}" fill="${c}" fill-opacity="${fill}" stroke="${C.ink}" stroke-width="1.1"/>`,
    rexu: `<path d="${star(r * 1.3)}" fill="${c}" fill-opacity="${fill}" stroke="${C.ink}" stroke-width="1.1" stroke-linejoin="round"/>`,
    pretrained: `<path d="M${-r * .8} ${-r * .8}L${r * .8} ${r * .8}M${r * .8} ${-r * .8}L${-r * .8} ${r * .8}" stroke="${C.ink}" stroke-width="2.6" stroke-linecap="round"/>`
  })[variant];
  return { C, WASH, defs, tile, board, route, arrow, node, mark, shape, line, f, rnd };
})();
