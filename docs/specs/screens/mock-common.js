// Shared drawing helpers and sample data for the two UI mockups (static, no server).
// Colors follow docs/specs/visual-language.md.

const COLOR = {
  input: '#2563eb', inputBg: '#dbeafe', pos: '#16a34a', neg: '#dc2626', bias: '#6b7280',
  act: ['#d97706', '#7c3aed', '#0d9488'], actBg: ['#fef3c7', '#ede9fe', '#ccfbf1'],
};
const INPUTS = [['🍞', 'głód'], ['💤', 'zmęczenie'], ['😨', 'strach'], ['⛈️', 'burza']];
const ACTIONS = [['🌾', 'PRACUJ'], ['🏠', 'ODPOCZYWAJ'], ['🥣', 'JEDZ']];

const BARTEK = {
  name: 'Bartek',
  inputs: [0.6, 0.2, 0.0, 1.0],
  w: [[0.1, -0.3, -0.2, -0.8], [-0.1, 0.5, 0.3, 0.2], [0.9, 0.0, -0.1, 0.0]],
  b: [0.4, 0.0, -0.2],
  wAfter: [[-0.03, -0.34, -0.2, -1.02], [-0.04, 0.52, 0.3, 0.31], [0.97, 0.02, -0.1, 0.12]],
  bAfter: [0.18, 0.11, -0.08],
  scores: [-0.4, 0.24, 0.34],
  probs: [0.20, 0.38, 0.42],
  probsAfter: [0.10, 0.42, 0.48],
  action: 0,
  reward: -0.28,
};

// name, action, satisfaction 0..1, female
const VILLAGERS = [
  ['Ania', 2, 0.92, true], ['Bartek', 0, 0.55, false], ['Celina', 1, 0.88, true], ['Darek', 1, 0.81, false],
  ['Ewa', 0, 0.86, true], ['Franek', 1, 0.79, false], ['Gosia', 2, 0.9, true], ['Henryk', 1, 0.84, false],
  ['Iza', 1, 0.87, true], ['Janek', 0, 0.83, false], ['Kasia', 1, 0.91, true], ['Leon', 2, 0.89, false],
];

const CHRONICLE = [
  { t: 'dzień 12, 14:00', icon: '⚡', change: [0, 3], text: '<b>Bartek</b> pracował w burzy i trafił go piorun. Kara <span class="neg">−0.28</span> → waga ⛈️→🌾 <span class="neg">−0.80 → −1.02</span>. Szansa na pracę w burzy: <b>20% → 10%</b>.' },
  { t: 'dzień 12, 12:00', icon: '⛈️', change: null, text: 'Nadciąga burza. Potrwa 4 h.' },
  { t: 'dzień 12, 09:00', icon: '🥣', change: [2, 0], text: '<b>Gosia</b> zjadła, głód spadł. Nagroda <span class="pos">+0.16</span> → waga 🍞→🥣 <span class="pos">0.71 → 0.77</span>. Szansa na jedzenie: <b>38% → 41%</b>.' },
  { t: 'dzień 11, 22:00', icon: '🏠', change: [1, 1], text: '<b>Darek</b> odpoczywał, zmęczenie spadło. Nagroda <span class="pos">+0.15</span> → waga 💤→🏠 <span class="pos">0.44 → 0.50</span>.' },
];

const fmt = (x) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(2);
const pct = (p) => Math.round(p * 100) + '%';
const edgeColor = (w) => (Math.abs(w) < 1e-9 ? '#9ca3af' : w > 0 ? COLOR.pos : COLOR.neg);
const edgeWidth = (w) => 1 + 4.5 * Math.min(1.2, Math.abs(w));

// The brain: inputs on the left, actions on the right, edges coloured by sign, width by size.
function brainSVG(o) {
  const W = o.width || 420, H = o.height || 270, compact = !!o.compact;
  const x0 = compact ? 12 : 128, x1 = compact ? W - 12 : W - 150;
  const iy = (i) => (compact ? 8 : 26) + i * ((H - (compact ? 16 : 52)) / 3);
  const ay = (a) => (compact ? 14 : 48) + a * ((H - (compact ? 28 : 96)) / 2);
  const rI = compact ? 4 : 19, rA = compact ? 5 : 22;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="mózg">`;
  if (o.ghost) {
    o.ghost.forEach((row, a) => row.forEach((w, i) => {
      s += `<line x1="${x0}" y1="${iy(i)}" x2="${x1}" y2="${ay(a)}" stroke="${edgeColor(w)}" stroke-width="${edgeWidth(w)}" opacity=".18"/>`;
    }));
  }
  o.w.forEach((row, a) => row.forEach((w, i) => {
    const hot = o.highlight && o.highlight[0] === a && o.highlight[1] === i;
    const dash = Math.abs(w) < 1e-9 ? 'stroke-dasharray="4 4"' : '';
    const dim = o.focus !== undefined && o.focus !== a ? 'opacity=".15"' : '';
    s += `<line x1="${x0}" y1="${iy(i)}" x2="${x1}" y2="${ay(a)}" stroke="${edgeColor(w)}" stroke-width="${edgeWidth(w) * (hot ? 1.6 : 1)}" ${dash} ${dim} class="${hot ? 'pulse' : ''}"/>`;
    if (o.products && !compact && (o.focus === undefined || o.focus === a)) {
      const mx = x0 + (x1 - x0) * 0.42, my = iy(i) + (ay(a) - iy(i)) * 0.42 - 5;
      const p = o.inputs[i] * w;
      s += `<text x="${mx}" y="${my}" font-size="12" text-anchor="middle" fill="${edgeColor(p)}" paint-order="stroke" stroke="#fff" stroke-width="4">${o.inputs[i].toFixed(1)}×${fmt(w)} = ${fmt(p)}</text>`;
    }
  }));
  INPUTS.forEach(([icon, label], i) => {
    const v = o.inputs ? o.inputs[i] : 0.5;
    s += `<circle cx="${x0}" cy="${iy(i)}" r="${rI}" fill="${COLOR.input}" fill-opacity="${0.12 + 0.75 * v}" stroke="${COLOR.input}" stroke-width="${compact ? 1 : 2.5}"/>`;
    if (!compact) {
      s += `<text x="${x0}" y="${iy(i) + 5}" text-anchor="middle" font-size="13" fill="${v > 0.55 ? '#fff' : '#111827'}" font-weight="600">${v.toFixed(1)}</text>`;
      s += `<text x="${x0 - 28}" y="${iy(i) + 5}" text-anchor="end" font-size="13" fill="#1e3a8a">${icon} ${label}</text>`;
    }
  });
  ACTIONS.forEach(([icon, label], a) => {
    const p = o.probs ? o.probs[a] : 0.33;
    const chosen = o.chosen === a;
    s += `<circle cx="${x1}" cy="${ay(a)}" r="${rA}" fill="${COLOR.act[a]}" fill-opacity="${0.15 + 0.85 * p}" stroke="${COLOR.act[a]}" stroke-width="${chosen ? 5 : compact ? 1.5 : 3}"/>`;
    if (!compact) {
      s += `<text x="${x1}" y="${ay(a) + 5}" text-anchor="middle" font-size="15">${icon}</text>`;
      s += `<text x="${x1 + 32}" y="${ay(a) - 6}" font-size="13" font-weight="700" fill="${COLOR.act[a]}">${label}</text>`;
      s += `<rect x="${x1 + 32}" y="${ay(a) + 2}" width="${100 * p}" height="12" rx="3" fill="${COLOR.act[a]}"/>`;
      s += `<text x="${x1 + 38 + 100 * p}" y="${ay(a) + 13}" font-size="12" font-weight="700" fill="#111827">${pct(p)}</text>`;
      if (o.b) s += `<text x="${x1 + 32}" y="${ay(a) + 30}" font-size="11" fill="${COLOR.bias}">bias ${fmt(o.b[a])}</text>`;
    }
  });
  return s + '</svg>';
}

// Horizontal probability bars, optionally "before" ghosts.
function barsHTML(probs, before) {
  return ACTIONS.map(([icon, label], a) => `
    <div class="bar-row"><span class="bar-label" style="color:${COLOR.act[a]}">${icon} ${label}</span>
      <span class="bar-track">${before ? `<span class="bar ghost" style="width:${before[a] * 100}%;background:${COLOR.act[a]}"></span>` : ''}
      <span class="bar" style="width:${probs[a] * 100}%;background:${COLOR.act[a]}"></span></span>
      <span class="bar-num">${before ? pct(before[a]) + ' → ' : ''}<b>${pct(probs[a])}</b></span></div>`).join('');
}

// Waterfall: how one action's score is built from products and bias.
function waterfallSVG(inputs, w, b, a, width) {
  const W = width || 360, H = 190, zero = W * 0.55, k = W * 0.32;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
  s += `<line x1="${zero}" y1="6" x2="${zero}" y2="${H - 22}" stroke="#9ca3af"/>`;
  let acc = 0, y = 8;
  const rows = inputs.map((x, i) => [INPUTS[i][0] + ' ' + INPUTS[i][1], x * w[a][i], COLOR.input]).concat([['bias', b[a], COLOR.bias]]);
  rows.forEach(([label, v]) => {
    const from = zero + acc * k, to = zero + (acc + v) * k;
    s += `<rect x="${Math.min(from, to)}" y="${y}" width="${Math.max(2, Math.abs(to - from))}" height="18" rx="2" fill="${v === 0 ? '#9ca3af' : v > 0 ? COLOR.pos : COLOR.neg}"/>`;
    s += `<text x="6" y="${y + 13}" font-size="12" fill="#374151">${label}</text><text x="${W - 4}" y="${y + 13}" font-size="12" text-anchor="end" fill="${edgeColor(v)}">${fmt(v)}</text>`;
    acc += v; y += 26;
  });
  s += `<rect x="${Math.min(zero, zero + acc * k)}" y="${y + 2}" width="${Math.abs(acc * k)}" height="22" rx="3" fill="${COLOR.act[a]}"/>`;
  s += `<text x="6" y="${y + 18}" font-size="13" font-weight="700">= wynik ${ACTIONS[a][1]}</text><text x="${W - 4}" y="${y + 18}" font-size="13" font-weight="700" text-anchor="end">${fmt(acc)}</text>`;
  return s + '</svg>';
}

// The village: field, house, granary; villagers placed by action, coloured by satisfaction.
function villageSVG(o) {
  const W = o.width || 760, H = o.height || 440;
  const places = [[W * 0.22, H * 0.42], [W * 0.78, H * 0.36], [W * 0.5, H * 0.8]];
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="osada">`;
  s += `<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${o.storm ? '#64748b' : '#bae6fd'}"/><stop offset="1" stop-color="${o.storm ? '#94a3b8' : '#e0f2fe'}"/></linearGradient></defs>`;
  s += `<rect width="${W}" height="${H}" fill="url(#sky)"/><rect y="${H * 0.18}" width="${W}" height="${H * 0.82}" fill="${o.storm ? '#4d7c0f' : '#86efac'}"/>`;
  // field
  s += `<rect x="${W * 0.06}" y="${H * 0.24}" width="${W * 0.32}" height="${H * 0.36}" rx="10" fill="#fde68a" stroke="#d97706" stroke-width="2"/>`;
  for (let r = 0; r < 6; r++) s += `<line x1="${W * 0.08}" y1="${H * 0.28 + r * H * 0.055}" x2="${W * 0.36}" y2="${H * 0.28 + r * H * 0.055}" stroke="#d97706" stroke-width="2" stroke-dasharray="3 7" opacity=".6"/>`;
  s += `<text x="${W * 0.22}" y="${H * 0.22}" text-anchor="middle" font-size="14" font-weight="700" fill="#78350f">🌾 pole</text>`;
  // house
  s += `<polygon points="${W * 0.66},${H * 0.3} ${W * 0.78},${H * 0.18} ${W * 0.9},${H * 0.3}" fill="#7c3aed" opacity=".85"/><rect x="${W * 0.67}" y="${H * 0.3}" width="${W * 0.22}" height="${H * 0.2}" fill="#ede9fe" stroke="#7c3aed" stroke-width="2"/>`;
  s += `<text x="${W * 0.78}" y="${H * 0.15}" text-anchor="middle" font-size="14" font-weight="700" fill="#4c1d95">🏠 dom</text>`;
  // granary
  const fill = o.granary === undefined ? 0.64 : o.granary / 100;
  s += `<rect x="${W * 0.43}" y="${H * 0.62}" width="${W * 0.14}" height="${H * 0.26}" rx="8" fill="#ccfbf1" stroke="#0d9488" stroke-width="2"/>`;
  s += `<rect x="${W * 0.43 + 4}" y="${H * 0.62 + 4 + (H * 0.26 - 8) * (1 - fill)}" width="${W * 0.14 - 8}" height="${(H * 0.26 - 8) * fill}" rx="5" fill="#fbbf24" opacity=".8"/>`;
  s += `<text x="${W * 0.5}" y="${H * 0.97}" text-anchor="middle" font-size="13" font-weight="700" fill="#134e4a">🥣 spichlerz ${Math.round(fill * 100)}/100</text>`;
  if (o.storm) {
    for (let r = 0; r < 40; r++) { const x = (r * 97) % W, y = (r * 53) % (H * 0.9); s += `<line x1="${x}" y1="${y}" x2="${x - 6}" y2="${y + 16}" stroke="#e2e8f0" stroke-width="1.5" opacity=".7"/>`; }
    s += `<polygon class="bolt" points="${W * 0.2},0 ${W * 0.15},${H * 0.2} ${W * 0.19},${H * 0.2} ${W * 0.14},${H * 0.38} ${W * 0.24},${H * 0.15} ${W * 0.2},${H * 0.15} ${W * 0.25},0" fill="#facc15" stroke="#ca8a04"/>`;
  }
  // villagers
  const count = [0, 0, 0];
  VILLAGERS.forEach(([name, a, sat], idx) => {
    const n = count[a]++;
    const [px, py] = places[a];
    const x = px + ((n % 3) - 1) * 46, y = py + Math.floor(n / 3) * 44 - 10;
    const face = sat > 0.8 ? '🙂' : sat > 0.6 ? '😐' : '😣';
    const sel = o.selected === name;
    const col = sat > 0.8 ? '#16a34a' : sat > 0.6 ? '#ca8a04' : '#dc2626';
    s += `<g class="villager${sel ? ' selected' : ''}" style="animation-delay:${(idx % 5) * 0.3}s">`;
    if (sel) s += `<circle cx="${x}" cy="${y}" r="22" fill="none" stroke="#111827" stroke-width="2.5" stroke-dasharray="4 3"/>`;
    s += `<circle cx="${x}" cy="${y}" r="16" fill="#fff" stroke="${col}" stroke-width="4"/><text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17">${face}</text>`;
    s += `<text x="${x}" y="${y + 31}" text-anchor="middle" font-size="11" font-weight="${sel ? 700 : 500}" fill="#111827" paint-order="stroke" stroke="#fff" stroke-width="3">${name}${name === 'Bartek' ? ' ⚡' : ''}</text></g>`;
  });
  return s + '</svg>';
}

// Learning curve: mean chance to work in a storm, falling over the days.
function curveSVG(o) {
  const W = o.width || 420, H = o.height || 170, days = 40;
  const pts = [];
  for (let d = 0; d <= days; d += 0.5) pts.push([d, 0.35 - 0.23 * (1 - Math.exp(-d / 18)) + 0.02 * Math.sin(d * 1.7) + 0.012 * Math.sin(d * 4.1)]);
  const X = (d) => 40 + (d / days) * (W - 84), Y = (p) => H - 24 - (p / 0.4) * (H - 40);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%">`;
  [0, 0.1, 0.2, 0.3, 0.4].forEach((p) => { s += `<line x1="40" x2="${W - 16}" y1="${Y(p)}" y2="${Y(p)}" stroke="#e5e7eb"/><text x="34" y="${Y(p) + 4}" font-size="11" text-anchor="end" fill="#6b7280">${p * 100}%</text>`; });
  [3, 8, 13, 19, 24, 31, 36].forEach((d) => { s += `<text x="${X(d)}" y="${16}" font-size="12" text-anchor="middle">⛈️</text><line x1="${X(d)}" x2="${X(d)}" y1="22" y2="${H - 24}" stroke="#cbd5e1" stroke-dasharray="2 3"/>`; });
  s += `<polyline fill="none" stroke="${COLOR.act[0]}" stroke-width="3" points="${pts.map(([d, p]) => X(d) + ',' + Y(p)).join(' ')}"/>`;
  s += `<circle cx="${X(days)}" cy="${Y(pts[pts.length - 1][1])}" r="5" fill="${COLOR.act[0]}"/>`;
  [0, 10, 20, 30, 40].forEach((d) => { s += `<text x="${X(d)}" y="${H - 6}" font-size="11" text-anchor="middle" fill="#6b7280">dzień ${d}</text>`; });
  return s + '</svg>';
}

// The decision film: six steps from inputs to new weights.
const FILM = [
  { title: '1. Co czuje', text: 'Bartek: głód 0.6, zmęczenie 0.2, strach 0, a na polu burza (1). To 4 wejścia.', o: { inputs: BARTEK.inputs, w: BARTEK.w.map((r) => r.map(() => 0)), probs: [0, 0, 0] } },
  { title: '2. Wejście × waga', text: 'Każde wejście płynie po krawędzi i mnoży się przez wagę. Burza × (−0.8) = −0.8 mocno odpycha od pracy.', o: { inputs: BARTEK.inputs, w: BARTEK.w, products: true, focus: 0, probs: [0, 0, 0] } },
  { title: '3. Suma + bias', text: 'Neuron PRACUJ dodaje iloczyny i bias: −0.4. ODPOCZYWAJ: 0.24, JEDZ: 0.34.', o: { inputs: BARTEK.inputs, w: BARTEK.w, b: BARTEK.b, probs: [0, 0, 0] }, waterfall: 0 },
  { title: '4. Softmax', text: 'Wyniki zamieniają się w szanse: praca 20%, odpoczynek 38%, jedzenie 42%.', o: { inputs: BARTEK.inputs, w: BARTEK.w, probs: BARTEK.probs } },
  { title: '5. Kostka 🎲', text: 'Los wybrał PRACUJ, choć miało tylko 20%. Tak działa eksploracja.', o: { inputs: BARTEK.inputs, w: BARTEK.w, probs: BARTEK.probs, chosen: 0 } },
  { title: '6. ⚡ Kara i nauka', text: 'Piorun: zadowolenie −0.28. Waga ⛈️→🌾 spada −0.80 → −1.02, a pozostałe akcje rosną. Szansa na pracę w burzy: 20% → 10%.', o: { inputs: BARTEK.inputs, w: BARTEK.wAfter, ghost: BARTEK.w, probs: BARTEK.probsAfter, chosen: 0, highlight: [0, 3] }, before: BARTEK.probs },
];

const MOCK_CSS = `
  :root { --bg:#f8fafc; --panel:#fff; --ink:#111827; --muted:#6b7280; --line:#e5e7eb; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 "Segoe UI", system-ui, sans-serif; }
  .pos { color:${COLOR.pos}; font-weight:600 } .neg { color:${COLOR.neg}; font-weight:600 }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px; }
  .panel h3 { margin:0 0 8px; font-size:14px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }
  .bar-row { display:grid; grid-template-columns:130px 1fr 86px; align-items:center; gap:8px; margin:6px 0; }
  .bar-label { font-weight:700; font-size:13px } .bar-num { font-size:13px; text-align:right }
  .bar-track { position:relative; height:16px; background:#f1f5f9; border-radius:4px; overflow:hidden }
  .bar { position:absolute; left:0; top:0; bottom:0; border-radius:4px } .bar.ghost { opacity:.25 }
  .term { border-bottom:2px dotted #94a3b8; cursor:help }
  .pulse { animation:pulse 1.2s ease-in-out infinite } @keyframes pulse { 50% { opacity:.35 } }
  .villager { animation:bob 2.4s ease-in-out infinite } @keyframes bob { 50% { transform:translateY(-3px) } }
  .bolt { animation:flash 2.6s steps(1) infinite } @keyframes flash { 0%,8% { opacity:1 } 9%,100% { opacity:0 } }
  button { font:inherit; border:1px solid var(--line); background:#fff; border-radius:8px; padding:6px 12px; cursor:pointer }
  button.primary { background:#111827; color:#fff; border-color:#111827 }
  .tabs { display:flex; gap:6px } .tabs button.on { background:#111827; color:#fff }
  .tip { position:relative } .tip:hover::after { content:attr(data-tip); position:absolute; left:0; top:120%; width:240px; background:#111827; color:#fff; padding:8px 10px; border-radius:8px; font-size:12px; z-index:5; font-weight:400 }
  input[type=range] { width:100% }
`;

function mountTabs(root) {
  const buttons = root.querySelectorAll('[data-tab]');
  buttons.forEach((b) => b.addEventListener('click', () => {
    buttons.forEach((x) => x.classList.toggle('on', x === b));
    root.querySelectorAll('[data-view]').forEach((v) => { v.hidden = v.dataset.view !== b.dataset.tab; });
  }));
}
