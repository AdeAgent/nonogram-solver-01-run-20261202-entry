import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ZLAM = new Float64Array(128);
let nodes = 0, bpRuns = 0;
const NODE_CAP = 5000, BP_ITERS = 20, PLAN_LEN = 128;

function parse(t) {
  const L = t.split('\n'), p = L[0].trim().split(/\s+/);
  const W = +p[0], H = +p[1];
  const clue = s => { s = (s ?? '').trim(); return !s || s === '0' ? [] : s.split(/\s+/).map(Number); };
  const rows = [], cols = [];
  for (let r = 0; r < H; r++) rows.push(clue(L[1 + r]));
  for (let c = 0; c < W; c++) cols.push(clue(L[1 + H + c]));
  return { W, H, rows, cols };
}
function la(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  if (a - b > 30) return a;
  if (b - a > 30) return b;
  return (a > b ? a : b) + Math.log1p(Math.exp(-Math.abs(a - b)));
}
// One exact DP for both jobs: forward/backward log-partitions with
// per-cell log-odds weights lam (all zero = uniform). forced: 1 filled,
// 2 empty, 0 unknown; marg: raw log-odds per cell (known cells +-40).
// Null when the line has no placement at all.
let sF = new Float64Array(0), sB = new Float64Array(0);
function lineDP(cell, clues, n, lam) {
  const k = clues.length, st = k + 1, need = (n + 1) * st;
  if (sF.length < need) { sF = new Float64Array(need * 2); sB = new Float64Array(need * 2); }
  const F = sF, B = sB, NEG = -Infinity;
  const canF = new Uint8Array(n), canE = new Uint8Array(n);
  for (let i = 0; i < n; i++) { canF[i] = cell[i] !== 2 ? 1 : 0; canE[i] = cell[i] !== 1 ? 1 : 0; }
  const fP = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) fP[i + 1] = fP[i] + (canF[i] ? 0 : 1);
  const fillable = (s, e) => fP[e] - fP[s] === 0;
  const lw = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) lw[i + 1] = lw[i] + lam[i];
  F.fill(NEG, 0, need); B.fill(NEG, 0, need);
  F[0] = 0;
  const pre = (s, j) => s === 0 ? (j === 0 ? 0 : NEG) : canE[s - 1] ? F[(s - 1) * st + j] : NEG;
  for (let i = 1; i <= n; i++) for (let j = 0; j <= k; j++) {
    let v = canE[i - 1] ? F[(i - 1) * st + j] : NEG;
    if (j > 0) { const c = clues[j - 1]; if (i >= c && fillable(i - c, i)) v = la(v, pre(i - c, j - 1) + lw[i] - lw[i - c]); }
    F[i * st + j] = v;
  }
  B[n * st + k] = 0;
  const suf = (e, j) => e === n ? (j === k ? 0 : NEG) : canE[e] ? B[(e + 1) * st + j] : NEG;
  for (let i = n - 1; i >= 0; i--) for (let j = k; j >= 0; j--) {
    let v = canE[i] ? B[(i + 1) * st + j] : NEG;
    if (j < k) { const c = clues[j]; if (i + c <= n && fillable(i, i + c)) v = la(v, lw[i + c] - lw[i] + suf(i + c, j + 1)); }
    B[i * st + j] = v;
  }
  if (F[n * st + k] === NEG) return null;
  const forced = new Int8Array(n), marg = new Float64Array(n);
  for (let p = 0; p < n; p++) {
    if (cell[p] === 1) { forced[p] = 1; marg[p] = 40; continue; }
    if (cell[p] === 2) { forced[p] = 2; marg[p] = -40; continue; }
    let pe = NEG;
    for (let j = 0; j <= k; j++) pe = la(pe, F[p * st + j] + B[(p + 1) * st + j]);
    let pf = NEG;
    for (let j = 0; j < k; j++) {
      const c = clues[j], s0 = Math.max(0, p - c + 1), s1 = Math.min(p, n - c);
      for (let s = s0; s <= s1; s++) if (fillable(s, s + c)) pf = la(pf, pre(s, j) + lw[s + c] - lw[s] + suf(s + c, j + 1));
    }
    if (pe === NEG && pf === NEG) return null;
    forced[p] = pe === NEG ? 1 : pf === NEG ? 2 : 0;
    let b = pf - pe;
    marg[p] = b > 40 ? 40 : b < -40 ? -40 : b;
  }
  return { forced, marg };
}
// Exact propagation to a fixpoint; only lines touching a changed cell
// are solved again. seedRow/seedCol name the one cell changed since the
// parent grid's fixpoint (full solve when absent). False on contradiction.
function propagate(g, P, sr, sc) {
  const { W, H, rows, cols } = P, line = new Int8Array(Math.max(W, H));
  const rd = new Uint8Array(H), cd = new Uint8Array(W);
  if (sr === undefined || sr < 0) { rd.fill(1); cd.fill(1); } else { rd[sr] = 1; cd[sc] = 1; }
  let prog = true, guard = 0;
  while (prog && guard++ < 10000) {
    prog = false;
    for (let r = 0; r < H; r++) {
      if (!rd[r]) continue;
      rd[r] = 0;
      for (let c = 0; c < W; c++) line[c] = g[r * W + c];
      const res = lineDP(line, rows[r], W, ZLAM);
      if (!res) return false;
      for (let c = 0; c < W; c++) if (res.forced[c] && g[r * W + c] === 0) { g[r * W + c] = res.forced[c]; cd[c] = 1; prog = true; }
    }
    for (let c = 0; c < W; c++) {
      if (!cd[c]) continue;
      cd[c] = 0;
      for (let r = 0; r < H; r++) line[r] = g[r * W + c];
      const res = lineDP(line, cols[c], H, ZLAM);
      if (!res) return false;
      for (let r = 0; r < H; r++) if (res.forced[r] && g[r * W + c] === 0) { g[r * W + c] = res.forced[r]; rd[r] = 1; prog = true; }
    }
  }
  return true;
}
function solved(g) { for (let i = 0; i < g.length; i++) if (!g[i]) return false; return true; }
// Loopy belief propagation between row and column line factors, damped,
// stopping early once messages settle. Returns total belief per cell.
function bp(g, P, mR, mC, iters) {
  const { W, H, rows, cols } = P, lam = new Float64Array(Math.max(W, H)), cell = new Int8Array(Math.max(W, H));
  for (let t = 0; t < iters; t++) {
    let md = 0;
    for (let r = 0; r < H; r++) {
      let unk = false;
      for (let c = 0; c < W; c++) { lam[c] = mC[r * W + c]; cell[c] = g[r * W + c]; if (!cell[c]) unk = true; }
      if (!unk) continue;
      const m = lineDP(cell, rows[r], W, lam).marg;
      for (let c = 0; c < W; c++) {
        let nv = m[c] - mC[r * W + c];
        nv = nv > 30 ? 30 : nv < -30 ? -30 : nv;
        const o = mR[r * W + c];
        mR[r * W + c] = 0.5 * o + 0.5 * nv;
        md = Math.max(md, Math.abs(mR[r * W + c] - o));
      }
    }
    for (let c = 0; c < W; c++) {
      let unk = false;
      for (let r = 0; r < H; r++) { lam[r] = mR[r * W + c]; cell[r] = g[r * W + c]; if (!cell[r]) unk = true; }
      if (!unk) continue;
      const m = lineDP(cell, cols[c], H, lam).marg;
      for (let r = 0; r < H; r++) {
        let nv = m[r] - mR[r * W + c];
        nv = nv > 30 ? 30 : nv < -30 ? -30 : nv;
        const o = mC[r * W + c];
        mC[r * W + c] = 0.5 * o + 0.5 * nv;
        md = Math.max(md, Math.abs(mC[r * W + c] - o));
      }
    }
    if (md < 0.05) break;
  }
  const bel = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) { const b = mR[i] + mC[i]; bel[i] = b > 40 ? 40 : b < -40 ? -40 : b; }
  return bel;
}
function pickCell(g, P) {
  const { W, H } = P, ru = new Int32Array(H), cu = new Int32Array(W);
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (!g[r * W + c]) { ru[r]++; cu[c]++; }
  let best = -1, bs = 1e9;
  for (let r = 0; r < H; r++) for (let c = 0; c < W; c++) if (!g[r * W + c] && ru[r] + cu[c] < bs) { bs = ru[r] + cu[c]; best = r * W + c; }
  return best;
}
// Search: exact propagation, then branch on BP beliefs. One BP run
// yields a plan of the 128 most biased unknown cells, consumed one per
// recursion level. Budgets count nodes and BP rounds, never wall time,
// so two runs agree byte for byte.
function dfs(g, P, mR, mC, plan, sr, sc) {
  if (!propagate(g, P, sr, sc)) return null;
  if (solved(g)) return g;
  if (++nodes > NODE_CAP) return null;
  while (plan.length && g[plan[0].idx] !== 0) plan = plan.slice(1);
  if (!plan.length) {
    bpRuns++;
    const bel = bp(g, P, mR, mC, BP_ITERS), cand = [];
    for (let i = 0; i < g.length; i++) if (!g[i] && Math.abs(bel[i]) >= 1) cand.push(i);
    cand.sort((a, b) => Math.abs(bel[b]) - Math.abs(bel[a]) || a - b);
    plan = cand.slice(0, PLAN_LEN).map(i => ({ idx: i, val: bel[i] >= 0 ? 1 : 2 }));
    if (!plan.length) plan = [{ idx: pickCell(g, P), val: 1 }];
  }
  const s = plan[0], rest = plan.slice(1);
  for (const v of [s.val, 3 - s.val]) {
    const g2 = Int8Array.from(g);
    g2[s.idx] = v;
    const r = dfs(g2, P, Float64Array.from(mR), Float64Array.from(mC), rest, Math.floor(s.idx / P.W), s.idx % P.W);
    if (r) return r;
  }
  return null;
}
for (const id of readdirSync(IN).sort()) {
  const P = parse(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  nodes = 0; bpRuns = 0;
  const g = new Int8Array(P.W * P.H);
  let sol = dfs(g, P, new Float64Array(P.W * P.H), new Float64Array(P.W * P.H), []);
  if (!sol) sol = g;
  const lines = [];
  for (let r = 0; r < P.H; r++) { let s = ''; for (let c = 0; c < P.W; c++) s += sol[r * P.W + c] === 1 ? '#' : '.'; lines.push(s); }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
