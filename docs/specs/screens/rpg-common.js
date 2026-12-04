// Shared pixel-RPG drawing helpers and sample data for the UI mockups (static, no server).
// Colors are the dark-theme values of docs/specs/visual-language.md.

const COLOR = {
  input: '#60a5fa', pos: '#4ade80', neg: '#f87171', zero: '#64748b', bias: '#9ca3af',
  act: ['#fbbf24', '#a78bfa', '#2dd4bf'],
  stat: { sat: '#4ade80', glod: '#f59e0b', zmeczenie: '#a78bfa', strach: '#60a5fa' },
};
const INPUTS = [['🍞', 'głód'], ['💤', 'zmęczenie'], ['😨', 'strach'], ['⛈️', 'burza']];
const ACTIONS = [['🌾', 'PRACUJ'], ['🏠', 'ODPOCZYWAJ'], ['🥣', 'JEDZ']];

const BARTEK = {
  name: 'Bartek', lessons: 287,
  state: { sat: 0.55, glod: 0.6, zmeczenie: 0.2, strach: 0.56 },
  inputs: [0.6, 0.2, 0.0, 1.0],
  w: [[0.1, -0.3, -0.2, -0.8], [-0.1, 0.5, 0.3, 0.2], [0.9, 0.0, -0.1, 0.0]],
  b: [0.4, 0.0, -0.2],
  wAfter: [[-0.03, -0.34, -0.2, -1.02], [-0.04, 0.52, 0.3, 0.31], [0.97, 0.02, -0.1, 0.12]],
  bAfter: [0.18, 0.11, -0.08],
  probs: [0.20, 0.38, 0.42],
  probsAfter: [0.10, 0.42, 0.48],
};

// name, action, satisfaction, hair, tile x, tile y (24 x 14 map)
const VILLAGERS = [
  ['Bartek', 0, 0.55, '#3b2412', 5, 6], ['Ewa', 0, 0.86, '#d6a243', 3, 5], ['Janek', 0, 0.83, '#1f1f1f', 7, 4],
  ['Celina', 1, 0.88, '#8b2c1c', 14.2, 6], ['Darek', 1, 0.81, '#3b2412', 15.6, 6], ['Franek', 1, 0.79, '#d6a243', 17, 6],
  ['Henryk', 1, 0.84, '#9ca3af', 18.4, 6], ['Iza', 1, 0.87, '#1f1f1f', 14.9, 6.9], ['Kasia', 1, 0.91, '#8b2c1c', 16.3, 6.9],
  ['Ania', 2, 0.92, '#d6a243', 10, 8.2], ['Gosia', 2, 0.9, '#3b2412', 13.4, 8.4], ['Leon', 2, 0.89, '#1f1f1f', 11.6, 7.6],
];

const LOG = [
  ['D12 14:00', '⚡', 'neg', '<b>Bartek</b> pracuje w burzy → piorun. <span class="neg">kara −0.28</span> · ⛈️→🌾 <span class="neg">−0.80→−1.02</span> · szansa 🌾 <b>20%→10%</b>', [0, 3]],
  ['D12 12:00', '⛈️', '', 'Nadciąga burza (4 h).', null],
  ['D12 09:00', '🥣', 'pos', '<b>Gosia</b> je, głód spada. <span class="pos">nagroda +0.16</span> · 🍞→🥣 <span class="pos">0.71→0.77</span> · szansa 🥣 <b>38%→41%</b>', [2, 0]],
  ['D11 22:00', '🏠', 'pos', '<b>Darek</b> odpoczywa, zmęczenie spada. <span class="pos">nagroda +0.15</span> · 💤→🏠 <span class="pos">0.44→0.50</span>', [1, 1]],
  ['D11 19:00', '☀️', '', 'Burza minęła.', null],
];

const CODEX = [
  ['Neuron', true, 1], ['Waga', true, 1], ['Bias', true, 1], ['Softmax', true, 2], ['Eksploracja', true, 2],
  ['Nagroda', true, 3], ['Learning rate', true, 3], ['Przypisanie zasługi', true, 3], ['Pamięć ludka', true, 0],
  ['Warstwa ukryta', false, 'etap 2'], ['Backpropagation', false, 'etap 2'], ['Kontekst', false, 'etap 2b'], ['Neuroewolucja', false, 'etap 5'],
];

const FILM = [
  ['1', 'Wejścia', 'Głód 0.6, zmęczenie 0.2, strach 0, burza 1.'],
  ['2', 'Wejście × waga', 'Burza × (−0.8) = −0.8: mocno odpycha od pracy.'],
  ['3', 'Suma + bias', 'PRACUJ −0.40 · ODPOCZYWAJ 0.24 · JEDZ 0.34.'],
  ['4', 'Softmax', 'Szanse: 20% · 38% · 42%.'],
  ['5', 'Rzut kością', 'Wypadło PRACUJ (tylko 20%): eksploracja.'],
  ['6', 'Kara → nauka', 'Piorun, kara −0.28. ⛈️→🌾 −0.80 → −1.02. Szansa 20% → 10%.'],
];

const fmt = (x) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(2);
const pct = (p) => Math.round(p * 100) + '%';
const wColor = (w) => (Math.abs(w) < 1e-9 ? COLOR.zero : w > 0 ? COLOR.pos : COLOR.neg);
const wWidth = (w) => 1 + 4 * Math.min(1.2, Math.abs(w));

// --- pixel map ---------------------------------------------------------------------------------

const T = 16; // tile size in map units
function px(x, y, w, h, c) { return `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`; }
function noise(i, j) { return ((i * 73856093) ^ (j * 19349663)) & 7; }

function grassTile(i, j) {
  let s = px(i * T, j * T, T, T, (i + j) % 2 ? '#3d7a35' : '#417f38');
  const n = noise(i, j);
  s += px(i * T + 2 + n, j * T + 3, 2, 2, '#56a046') + px(i * T + 10 - n, j * T + 11, 2, 2, '#2f6329');
  return s;
}
function fieldTile(i, j) {
  let s = px(i * T, j * T, T, T, '#c99a2e');
  for (let k = 0; k < 4; k++) s += px(i * T + 1 + k * 4, j * T + 2 + (k % 2) * 2, 2, 10, '#e0b545') + px(i * T + 1 + k * 4, j * T + 12, 2, 2, '#8a6a1c');
  return s;
}
function pathTile(i, j) { return px(i * T, j * T, T, T, '#9a7b4f') + px(i * T + 4 + noise(i, j), j * T + 6, 2, 2, '#7d6240'); }
function tree(i, j) {
  const x = i * T, y = j * T;
  return px(x + 6, y + 10, 4, 6, '#5b3a1e') + px(x + 2, y + 2, 12, 9, '#1f5a2a') + px(x + 4, y, 8, 3, '#27703a') + px(x + 4, y + 3, 3, 3, '#3c8f4f');
}
function house(i, j) {
  const x = i * T, y = j * T, W = 5 * T;
  let s = '';
  for (let r = 0; r < 4; r++) s += px(x - 4 + r * 4, y + r * 6, W + 8 - r * 8, 6, r % 2 ? '#9b2f25' : '#b23a2e');
  s += px(x, y + 24, W, 30, '#8b5a2b') + px(x, y + 24, W, 2, '#6b4320');
  for (let k = 0; k < 5; k++) s += px(x + k * 16, y + 26, 1, 28, '#6b4320');
  s += px(x + 34, y + 36, 12, 18, '#3d2412') + px(x + 8, y + 32, 12, 10, '#fde68a') + px(x + 60, y + 32, 12, 10, '#fde68a');
  s += px(x + 13, y + 32, 2, 10, '#6b4320') + px(x + 65, y + 32, 2, 10, '#6b4320');
  return s;
}
function granary(i, j, fill) {
  const x = i * T, y = j * T, W = 4 * T;
  let s = px(x - 4, y, W + 8, 11, '#5b3415') + px(x, y + 11, W, 34, '#7c4a1e');
  for (let k = 0; k < 8; k++) s += px(x + k * 8, y + 11, 1, 34, '#5b3415');
  s += px(x + 4, y + 14, W - 8, 5, '#111') + px(x + 4, y + 14, (W - 8) * fill, 5, '#fbbf24');
  s += px(x + 22, y + 26, 20, 19, '#3d2412');
  return s + `<text class="map-tag" x="${x + W / 2}" y="${y + 8}">SPICHLERZ</text>`;
}
// 8 x 10 sprite: H hair, S skin, E eye, T tunic, L legs, B boots
const SPRITE = ['..HHHH..', '.HHHHHH.', '.HSSSSH.', '.SESSES.', '..SSSS..', '.TTTTTT.', 'STTTTTTS', '.TTTTTT.', '.LL..LL.', '.BB..BB.'];
function sprite(x, y, hair, tunic, scale) {
  const k = scale || 2, map = { H: hair, S: '#f2c39b', E: '#1f1f1f', T: tunic, L: '#3f3f46', B: '#1c1917' };
  let s = '';
  SPRITE.forEach((row, r) => [...row].forEach((ch, c) => { if (map[ch]) s += px(x + c * k, y + r * k, k, k, map[ch]); }));
  return s;
}

function mapSVG(o) {
  const cols = 24, rows = 14, W = cols * T, H = rows * T;
  let s = `<svg class="pixel-map" viewBox="0 0 ${W} ${H}" width="100%" shape-rendering="crispEdges" role="img" aria-label="mapa osady">`;
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const field = i >= 2 && i <= 8 && j >= 3 && j <= 8;
    const path = (j === 9 && i >= 8 && i <= 15) || (i === 15 && j >= 6 && j <= 9);
    s += field ? fieldTile(i, j) : path ? pathTile(i, j) : grassTile(i, j);
  }
  [[0, 0], [1, 2], [0, 6], [1, 11], [0, 13], [22, 0], [23, 3], [22, 9], [23, 12], [20, 13], [9, 0], [12, 1]].forEach(([i, j]) => { s += tree(i, j); });
  s += house(14, 2) + granary(10, 10, o.granary === undefined ? 0.64 : o.granary);
  s += `<text class="map-tag" x="${5.5 * T}" y="${2.6 * T}">POLE</text><text class="map-tag" x="${16.5 * T}" y="${1.6 * T}">DOM</text>`;
  if (o.storm) {
    s += `<rect width="${W}" height="${H}" fill="#0b1220" opacity=".42"/>`;
    for (let r = 0; r < 70; r++) { const x = (r * 61) % W, y = (r * 37) % H; s += px(x, y, 1, 5, '#cbd5e1'); }
    s += `<g class="bolt">${px(5.6 * T, 0, 3, 20, '#fde047')}${px(5.6 * T - 4, 20, 7, 3, '#fde047')}${px(5.6 * T - 4, 23, 3, 22, '#fde047')}${px(5.6 * T - 8, 45, 7, 3, '#fde047')}${px(5.6 * T - 8, 48, 3, 30, '#fde047')}</g>`;
  }
  VILLAGERS.forEach(([name, a, sat, hair, tx, ty], idx) => {
    const x = Math.round(tx * T), y = Math.round(ty * T), sel = o.selected === name;
    s += `<g class="unit" style="animation-delay:${(idx % 4) * 0.25}s">`;
    s += px(x - 1, y - 7, 18, 4, '#0b0b0b') + px(x, y - 6, 16 * sat, 2, sat > 0.8 ? COLOR.pos : sat > 0.6 ? '#facc15' : COLOR.neg);
    s += sprite(x, y, hair, COLOR.act[a]) + '</g>';
    if (sel) {
      s += `<g class="cursor">${px(x + 5, y - 17, 6, 2, '#fff')}${px(x + 6, y - 15, 4, 2, '#fff')}${px(x + 7, y - 13, 2, 2, '#fff')}</g>`;
      s += `<rect x="${x - 10}" y="${y + 21}" width="36" height="9" fill="#0b0b0b" stroke="#fbbf24" stroke-width="1"/><text class="map-name" x="${x + 8}" y="${y + 28}">${name}</text>`;
    }
  });
  return s + '</svg>';
}

// --- brain -------------------------------------------------------------------------------------

function brainSVG(o) {
  const W = o.width || 420, H = o.height || 250, mini = !!o.mini;
  const x0 = mini ? 10 : 118, x1 = mini ? W - 10 : W - 132;
  const iy = (i) => (mini ? 7 : 24) + i * ((H - (mini ? 14 : 48)) / 3);
  const ay = (a) => (mini ? 12 : 44) + a * ((H - (mini ? 24 : 88)) / 2);
  let s = `<svg class="brain" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="mózg">`;
  if (o.ghost) o.ghost.forEach((row, a) => row.forEach((w, i) => { s += `<line x1="${x0}" y1="${iy(i)}" x2="${x1}" y2="${ay(a)}" stroke="${wColor(w)}" stroke-width="${wWidth(w)}" opacity=".18"/>`; }));
  o.w.forEach((row, a) => row.forEach((w, i) => {
    const hot = o.highlight && o.highlight[0] === a && o.highlight[1] === i;
    const dim = o.focus !== undefined && o.focus !== a ? ' opacity=".15"' : '';
    const dash = Math.abs(w) < 1e-9 ? ' stroke-dasharray="3 3"' : '';
    s += `<line x1="${x0}" y1="${iy(i)}" x2="${x1}" y2="${ay(a)}" stroke="${wColor(w)}" stroke-width="${wWidth(w) * (hot ? 1.7 : 1)}"${dash}${dim} class="${hot ? 'pulse' : ''}"/>`;
    if (o.products && !mini && (o.focus === undefined || o.focus === a)) {
      const p = o.inputs[i] * w, mx = x0 + (x1 - x0) * 0.42, my = iy(i) + (ay(a) - iy(i)) * 0.42 - 4;
      s += `<text class="bn-prod" x="${mx}" y="${my}" fill="${wColor(p)}">${o.inputs[i].toFixed(1)}×${fmt(w)}=${fmt(p)}</text>`;
    }
  }));
  INPUTS.forEach(([icon, label], i) => {
    const v = o.inputs ? o.inputs[i] : 0.5;
    s += `<rect x="${x0 - (mini ? 3 : 16)}" y="${iy(i) - (mini ? 3 : 14)}" width="${mini ? 6 : 32}" height="${mini ? 6 : 28}" fill="${COLOR.input}" fill-opacity="${0.12 + 0.7 * v}" stroke="${COLOR.input}" stroke-width="${mini ? 1 : 2}"/>`;
    if (!mini) s += `<text class="bn-val" x="${x0}" y="${iy(i) + 5}">${v.toFixed(1)}</text><text class="bn-in" x="${x0 - 24}" y="${iy(i) + 5}">${icon} ${label}</text>`;
  });
  ACTIONS.forEach(([icon, label], a) => {
    const p = o.probs ? o.probs[a] : 0.33, chosen = o.chosen === a;
    s += `<rect x="${x1 - (mini ? 4 : 17)}" y="${ay(a) - (mini ? 4 : 17)}" width="${mini ? 8 : 34}" height="${mini ? 8 : 34}" fill="${COLOR.act[a]}" fill-opacity="${0.15 + 0.8 * p}" stroke="${chosen ? '#fff' : COLOR.act[a]}" stroke-width="${chosen ? 3 : mini ? 1 : 2}"/>`;
    if (!mini) {
      s += `<text class="bn-icon" x="${x1}" y="${ay(a) + 6}">${icon}</text>`;
      s += `<text class="bn-act" x="${x1 + 24}" y="${ay(a) - 5}" fill="${COLOR.act[a]}">${label}</text>`;
      s += `<rect x="${x1 + 24}" y="${ay(a) + 1}" width="${70 * p}" height="9" fill="${COLOR.act[a]}"/><text class="bn-pct" x="${x1 + 28 + 70 * p}" y="${ay(a) + 10}">${pct(p)}</text>`;
      if (o.b) s += `<text class="bn-bias" x="${x1 + 24}" y="${ay(a) + 24}">bias ${fmt(o.b[a])}</text>`;
    }
  });
  return s + '</svg>';
}

// --- small widgets -----------------------------------------------------------------------------

function statBar(icon, label, v, color) {
  return `<div class="stat"><span>${icon} ${label}</span><span class="stat-track"><span style="width:${v * 100}%;background:${color}"></span></span><b>${v.toFixed(2)}</b></div>`;
}
function probBars(probs, before) {
  return ACTIONS.map(([icon, label], a) => `<div class="pbar"><span style="color:${COLOR.act[a]}">${icon} ${label}</span><span class="stat-track">${before ? `<span class="ghost" style="width:${before[a] * 100}%;background:${COLOR.act[a]}"></span>` : ''}<span style="width:${probs[a] * 100}%;background:${COLOR.act[a]}"></span></span><b>${before ? pct(before[a]) + '→' : ''}${pct(probs[a])}</b></div>`).join('');
}
function waterfallSVG(a, width) {
  const W = width || 340, H = 170, zero = W * 0.58, k = W * 0.3, x = BARTEK.inputs, w = BARTEK.w, b = BARTEK.b;
  let s = `<svg class="wf" viewBox="0 0 ${W} ${H}" width="100%" shape-rendering="crispEdges"><line x1="${zero}" y1="4" x2="${zero}" y2="${H - 4}" stroke="#475569"/>`;
  let acc = 0, y = 6;
  x.map((v, i) => [INPUTS[i][0] + ' ' + INPUTS[i][1], v * w[a][i]]).concat([['bias', b[a]]]).forEach(([label, v]) => {
    const f = zero + acc * k, t = zero + (acc + v) * k;
    s += `<rect x="${Math.min(f, t)}" y="${y}" width="${Math.max(2, Math.abs(t - f))}" height="16" fill="${wColor(v)}"/><text class="wf-l" x="4" y="${y + 12}">${label}</text><text class="wf-v" x="${W - 4}" y="${y + 12}" fill="${wColor(v)}">${fmt(v)}</text>`;
    acc += v; y += 24;
  });
  s += `<rect x="${Math.min(zero, zero + acc * k)}" y="${y + 2}" width="${Math.abs(acc * k)}" height="18" fill="${COLOR.act[a]}"/><text class="wf-l" x="4" y="${y + 16}"><tspan font-weight="700">= ${ACTIONS[a][1]}</tspan></text><text class="wf-v" x="${W - 4}" y="${y + 16}" font-weight="700">${fmt(acc)}</text>`;
  return s + '</svg>';
}
function curveSVG(width, height) {
  const W = width || 360, H = height || 140, days = 40, X = (d) => 34 + (d / days) * (W - 70), Y = (p) => H - 20 - (p / 0.4) * (H - 34);
  let s = `<svg class="curve" viewBox="0 0 ${W} ${H}" width="100%">`;
  [0, 0.2, 0.4].forEach((p) => { s += `<line x1="34" x2="${W - 30}" y1="${Y(p)}" y2="${Y(p)}" stroke="#334155"/><text class="ax" x="28" y="${Y(p) + 4}" text-anchor="end">${p * 100}%</text>`; });
  [3, 8, 13, 19, 24, 31, 36].forEach((d) => { s += `<line x1="${X(d)}" x2="${X(d)}" y1="12" y2="${H - 20}" stroke="#475569" stroke-dasharray="2 3"/><text x="${X(d)}" y="11" font-size="9" text-anchor="middle">⛈️</text>`; });
  const pts = []; for (let d = 0; d <= days; d += 0.5) pts.push(X(d) + ',' + Y(0.35 - 0.23 * (1 - Math.exp(-d / 18)) + 0.02 * Math.sin(d * 1.7)));
  s += `<polyline fill="none" stroke="${COLOR.act[0]}" stroke-width="2.5" points="${pts.join(' ')}"/>`;
  [0, 20, 40].forEach((d) => { s += `<text class="ax" x="${X(d)}" y="${H - 6}" text-anchor="middle">D${d}</text>`; });
  return s + '</svg>';
}
function logHTML(limit) {
  return LOG.slice(0, limit || LOG.length).map(([t, icon, kind, text, change]) =>
    `<li class="${kind}"><span class="t">${t}</span><span class="i">${icon}</span><span class="x">${text}</span><span class="m">${change ? brainSVG({ mini: true, w: BARTEK.w, inputs: [0.5, 0.5, 0.5, 1], highlight: change, width: 58, height: 34 }) : ''}</span></li>`).join('');
}
function codexHTML() {
  return CODEX.map(([n, open, where]) => `<li class="${open ? '' : 'locked'}${n === 'Waga' ? ' on' : ''}">${open ? '📖' : '🔒'} ${n}${open ? '' : `<small>${where}</small>`}</li>`).join('');
}
function portraitSVG() {
  return `<svg viewBox="0 0 16 20" width="64" height="80" shape-rendering="crispEdges">${sprite(0, 0, '#3b2412', COLOR.act[0], 2)}</svg>`;
}
function tabs(root) {
  const btns = root.querySelectorAll('[data-tab]');
  btns.forEach((b) => b.addEventListener('click', () => {
    btns.forEach((x) => x.classList.toggle('on', x.dataset.tab === b.dataset.tab));
    root.querySelectorAll('[data-view]').forEach((v) => { v.hidden = v.dataset.view !== b.dataset.tab; });
  }));
}

// Shared look of SVG text, used by both mockups.
const RPG_SVG_CSS = `
  .pixel-map { image-rendering: pixelated; display:block }
  .map-tag { font: 700 7px monospace; fill:#fff; text-anchor:middle; paint-order:stroke; stroke:#000; stroke-width:2px; letter-spacing:1px }
  .map-name { font: 700 6px monospace; fill:#fbbf24; text-anchor:middle }
  .unit { animation: step 1s steps(2) infinite } @keyframes step { 50% { transform: translateY(-1px) } }
  .cursor { animation: bob .6s steps(2) infinite } @keyframes bob { 50% { transform: translateY(2px) } }
  .bolt { animation: flash 2.4s steps(1) infinite } @keyframes flash { 0%,6% { opacity:1 } 7%,100% { opacity:0 } }
  .pulse { animation: pulse 1s steps(2) infinite } @keyframes pulse { 50% { opacity:.3 } }
  .brain text { font-family: ui-monospace, Consolas, monospace }
  .bn-val { font-size:12px; font-weight:700; fill:#fff; text-anchor:middle }
  .bn-in { font-size:12px; fill:#93c5fd; text-anchor:end }
  .bn-icon { font-size:15px; text-anchor:middle }
  .bn-act { font-size:11px; font-weight:700; letter-spacing:.5px }
  .bn-pct { font-size:11px; font-weight:700; fill:#e5e7eb }
  .bn-bias { font-size:10px; fill:#9ca3af }
  .bn-prod { font-size:11px; text-anchor:middle; paint-order:stroke; stroke:#0b0f17; stroke-width:4px; font-weight:700 }
  .wf-l, .wf-v, .ax { font: 11px ui-monospace, Consolas, monospace; fill:#cbd5e1 } .wf-v { text-anchor:end }
`;
