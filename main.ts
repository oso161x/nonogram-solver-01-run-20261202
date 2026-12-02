// OSO-161 nonogram solver — belief propagation + exact line solving + DFS.
// Original code. Node 22 stdlib only.
//
// Method:
//  1. Loopy belief propagation over the row/column clue factors (weighted
//     line DP, forward-backward) gives a per-cell belief. BP alone is close
//     but not exact on these random puzzles, so it is only a guide.
//  2. Exact line solving (prefix/suffix DP over placements, verified against
//     brute force) propagates forced cells to a fixed point.
//  3. Depth-first search branches on the most-certain unknown cell (by BP
//     belief), believed value first, with exact propagation at each node.
//  4. Every instance is answered in the stated format: a solved grid when
//     found, else the BP threshold grid (a complete grid, valid format).
// Deterministic: fixed BP iterations, work-counted node budget, no clock
// reads, no randomness — two runs on the same input write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const UNKNOWN = -1, EMPTY = 0, FILLED = 1;
const INF = 1e9;
// Belief propagation settings (fixed).
const BP_ITERS = 40;
const BP_DAMP = 0.3;
// Deterministic work budget per puzzle (DFS branch expansions).
const NODE_BUDGET_PER_PUZZLE = 1000;

let nodesUsed = 0;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---- belief propagation ----
// Per-cell posterior marginals of one line given per-cell priors q (P(cell=1)).
// Block products come from a prefix product of q (O(1) instead of an O(b)
// loop), and the DP tables live in reused scratch buffers. The summation
// order is unchanged, so beliefs match the original to float rounding.
function lineMarginals(clue, q) {
  const n = q.length, k = clue.length, W = k + 1;
  bpPrefQ[0] = 1;
  for (let i = 0; i < n; i++) bpPrefQ[i + 1] = bpPrefQ[i] * q[i];
  const fwd = bpFwd, bwd = bpBwd;
  fwd[0] = 1;
  for (let j = 1; j <= k; j++) fwd[j] = 0;
  for (let i = 1; i <= n; i++) {
    fwd[i * W] = fwd[(i - 1) * W] * (1 - q[i - 1]);
    for (let j = 1; j <= k; j++) {
      let v = fwd[(i - 1) * W + j] * (1 - q[i - 1]);
      const b = clue[j - 1];
      if (i >= b) {
        const bw = bpPrefQ[i] / bpPrefQ[i - b];
        let prev;
        if (i - b === 0) prev = j - 1 === 0 ? 1 : 0;
        else prev = fwd[(i - b - 1) * W + j - 1] * (1 - q[i - b - 1]);
        v += bw * prev;
      }
      fwd[i * W + j] = v;
    }
  }
  bwd[n * W] = 1;
  for (let j = 1; j <= k; j++) bwd[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    bwd[i * W] = bwd[(i + 1) * W] * (1 - q[i]);
    for (let j = 1; j <= k; j++) {
      let v = bwd[(i + 1) * W + j] * (1 - q[i]);
      const b = clue[k - j];
      if (i + b <= n) {
        const bw = bpPrefQ[i + b] / bpPrefQ[i];
        let next;
        if (i + b === n) next = j - 1 === 0 ? 1 : 0;
        else next = bwd[(i + b + 1) * W + j - 1] * (1 - q[i + b]);
        v += bw * next;
      }
      bwd[i * W + j] = v;
    }
  }
  const total = fwd[n * W + k];
  const marg = bpMarg;
  if (total <= 0) { for (let c = 0; c < n; c++) marg[c] = 0.5; return marg; }
  for (let c = 0; c < n; c++) {
    let p0 = 0;
    for (let j = 0; j <= k; j++) p0 += fwd[c * W + j] * bwd[(c + 1) * W + k - j];
    let p1 = 0;
    for (let t = 0; t < k; t++) {
      const b = clue[t];
      for (let s = c - b + 1; s <= c; s++) {
        if (s < 0 || s + b > n) continue;
        const e = s + b;
        let before;
        if (s === 0) before = t === 0 ? 1 : 0;
        else before = fwd[(s - 1) * W + t] * (1 - q[s - 1]);
        if (before === 0) continue;
        let after;
        if (e === n) after = t === k - 1 ? 1 : 0;
        else after = bwd[(e + 1) * W + k - t - 1] * (1 - q[e]);
        if (after === 0) continue;
        const bw = bpPrefQ[e] / bpPrefQ[s];
        p1 += before * bw * after;
      }
    }
    const P0 = (p0 * (1 - q[c])) / total;
    const P1 = p1 / total;
    marg[c] = P1 / (P0 + P1);
  }
  return marg;
}

function runBP(p) {
  const { width: W, height: H, rows, cols } = p;
  let rowMsg = new Float64Array(W * H).fill(0.5);
  let colMsg = new Float64Array(W * H).fill(0.5);
  const qRow = new Float64Array(Math.max(W, H));
  const qCol = new Float64Array(Math.max(W, H));
  for (let it = 0; it < BP_ITERS; it++) {
    const newRow = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) qRow[x] = Math.min(0.999, Math.max(0.001, colMsg[y * W + x]));
      const m = lineMarginals(rows[y], qRow.subarray(0, W));
      for (let x = 0; x < W; x++) newRow[y * W + x] = m[x];
    }
    const newCol = new Float64Array(W * H);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) qCol[y] = Math.min(0.999, Math.max(0.001, rowMsg[y * W + x]));
      const m = lineMarginals(cols[x], qCol.subarray(0, H));
      for (let y = 0; y < H; y++) newCol[y * W + x] = m[y];
    }
    for (let i = 0; i < W * H; i++) {
      rowMsg[i] = BP_DAMP * rowMsg[i] + (1 - BP_DAMP) * newRow[i];
      colMsg[i] = BP_DAMP * colMsg[i] + (1 - BP_DAMP) * newCol[i];
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const a = Math.min(0.999, Math.max(0.001, rowMsg[i]));
    const b = Math.min(0.999, Math.max(0.001, colMsg[i]));
    belief[i] = (a * b) / (a * b + (1 - a) * (1 - b));
  }
  return belief;
}

// ---- exact line solving (scratch buffers, no per-call allocation) ----
// NOTE: only the booleans matter here. analyzeLine's return is used only as
// "any placement exists" (propagate checks !tot), and only canFill/canEmpty
// are read by propagate — the placement counts were dead weight, so the DP
// is boolean-only now. Block-fit checks are O(1) via a prefix sum of EMPTY
// cells, and canFill is accumulated with a difference array over block
// placements instead of a per-cell O(k*b) scan.
const MAXN = 70, MAXK = 36, SW = MAXK + 1;
const pref = new Uint8Array((MAXN + 1) * SW);
const suff = new Uint8Array((MAXN + 1) * SW);
const canFill = new Uint8Array(MAXN);
const canEmpty = new Uint8Array(MAXN);
const emptyPref = new Int32Array(MAXN + 1);
const diffFill = new Int32Array(MAXN + 1);
const bpFwd = new Float64Array((MAXN + 1) * SW);
const bpBwd = new Float64Array((MAXN + 1) * SW);
const bpMarg = new Float64Array(MAXN);
const bpPrefQ = new Float64Array(MAXN + 1);

// Full line analysis into scratch arrays. Returns 1 if any placement
// exists, 0 on contradiction.
function analyzeLine(clue, cells) {
  const n = cells.length, k = clue.length;
  const W = k + 1;
  emptyPref[0] = 0;
  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
  const fits = (s, e) => emptyPref[e] - emptyPref[s] === 0;
  pref[0] = 1;
  for (let j = 1; j <= k; j++) pref[j] = 0;
  for (let i = 1; i <= n; i++) {
    const ce = cells[i - 1] !== FILLED ? 1 : 0;
    pref[i * W] = (pref[(i - 1) * W] && ce) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (ce) ok = pref[(i - 1) * W + j];
      const b = clue[j - 1];
      if (i >= b && fits(i - b, i)) {
        if (i - b === 0) { if (j - 1 === 0) ok = 1; }
        else if (cells[i - b - 1] !== FILLED && pref[(i - b - 1) * W + j - 1]) ok = 1;
      }
      pref[i * W + j] = ok;
    }
  }
  suff[n * W] = 1;
  for (let j = 1; j <= k; j++) suff[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const ce = cells[i] !== FILLED ? 1 : 0;
    suff[i * W] = (suff[(i + 1) * W] && ce) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let ok = 0;
      if (ce) ok = suff[(i + 1) * W + j];
      const b = clue[k - j];
      if (i + b <= n && fits(i, i + b)) {
        if (i + b === n) { if (j - 1 === 0) ok = 1; }
        else if (cells[i + b] !== FILLED && suff[(i + b + 1) * W + j - 1]) ok = 1;
      }
      suff[i * W + j] = ok;
    }
  }
  if (!pref[n * W + k]) return 0;
  for (let c = 0; c < n; c++) canFill[c] = 0, canEmpty[c] = 0;
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) { canFill[c] = 1; continue; }
    if (cells[c] === EMPTY) { canEmpty[c] = 1; continue; }
    for (let j = 0; j <= k; j++) {
      if (pref[c * W + j] && suff[(c + 1) * W + k - j]) { canEmpty[c] = 1; break; }
    }
  }
  for (let c = 0; c <= n; c++) diffFill[c] = 0;
  for (let t = 0; t < k; t++) {
    const b = clue[t];
    for (let s = 0; s + b <= n; s++) {
      if (!fits(s, s + b)) continue;
      const e = s + b;
      let cb;
      if (s === 0) cb = t === 0 ? 1 : 0;
      else cb = (cells[s - 1] !== FILLED && pref[(s - 1) * W + t]) ? 1 : 0;
      if (!cb) continue;
      let ca;
      if (e === n) ca = t === k - 1 ? 1 : 0;
      else ca = (cells[e] !== FILLED && suff[(e + 1) * W + k - t - 1]) ? 1 : 0;
      if (!ca) continue;
      diffFill[s]++; diffFill[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diffFill[c];
    if (run > 0) canFill[c] = 1;
  }
  for (let c = 0; c < n; c++) {
    if (cells[c] === FILLED) canFill[c] = 1;
    else if (cells[c] === EMPTY) canFill[c] = 0;
  }
  return 1;
}

// Propagate a grid to a fixed point. Returns 1 solved, 0 stuck, -1 contradiction.
// propagate() runs once per DFS node, so its work buffers are module scratch
// (reset at each call; propagate is never re-entrant — dfs calls it, returns,
// then recurses).
const propRowBuf = new Int8Array(MAXN);
const propColBuf = new Int8Array(MAXN);
const propRowDirty = new Uint8Array(MAXN);
const propColDirty = new Uint8Array(MAXN);
const propStack = new Int32Array(2 * MAXN);
function propagate(g, W, H, rowClues, colClues, dirtyRows, dirtyCols) {
  const rowBuf = propRowBuf, colBuf = propColBuf;
  const rowDirty = propRowDirty, colDirty = propColDirty;
  let sp = 0;
  for (let y = 0; y < H; y++) rowDirty[y] = 0;
  for (let x = 0; x < W; x++) colDirty[x] = 0;
  for (let y = 0; y < H; y++) if (!dirtyRows || dirtyRows[y]) { rowDirty[y] = 1; propStack[sp++] = y; }
  for (let x = 0; x < W; x++) if (!dirtyCols || dirtyCols[x]) { colDirty[x] = 1; propStack[sp++] = H + x; }
  let unknown = 0;
  for (let i = 0; i < W * H; i++) if (g[i] === UNKNOWN) unknown++;
  while (sp > 0) {
    const id = propStack[--sp];
    if (id < H) {
      const y = id;
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = g[y * W + x];
      const tot = analyzeLine(rowClues[y], rowBuf.subarray(0, W));
      if (!tot) return -1;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] !== UNKNOWN) continue;
        if (canFill[x] && !canEmpty[x]) {
          g[y * W + x] = FILLED; unknown--;
          if (!colDirty[x]) { colDirty[x] = 1; propStack[sp++] = H + x; }
        } else if (!canFill[x] && canEmpty[x]) {
          g[y * W + x] = EMPTY; unknown--;
          if (!colDirty[x]) { colDirty[x] = 1; propStack[sp++] = H + x; }
        }
      }
    } else {
      const x = id - H;
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = g[y * W + x];
      const tot = analyzeLine(colClues[x], colBuf.subarray(0, H));
      if (!tot) return -1;
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] !== UNKNOWN) continue;
        if (canFill[y] && !canEmpty[y]) {
          g[y * W + x] = FILLED; unknown--;
          if (!rowDirty[y]) { rowDirty[y] = 1; propStack[sp++] = y; }
        } else if (!canFill[y] && canEmpty[y]) {
          g[y * W + x] = EMPTY; unknown--;
          if (!rowDirty[y]) { rowDirty[y] = 1; propStack[sp++] = y; }
        }
      }
    }
  }
  return unknown === 0 ? 1 : 0;
}

// Branch: most-certain unknown cell by BP belief; believed value first.
function pickBranch(g, W, H, belief) {
  let best = -1, bestCert = -1;
  for (let i = 0; i < W * H; i++) {
    if (g[i] !== UNKNOWN) continue;
    const cert = Math.abs(belief[i] - 0.5);
    if (cert > bestCert) { bestCert = cert; best = i; }
  }
  if (best < 0) return null;
  return { idx: best, first: belief[best] > 0.5 ? FILLED : EMPTY };
}

function dfs(g, W, H, rowClues, colClues, belief, budget, dr, dc) {
  const st = propagate(g, W, H, rowClues, colClues, dr, dc);
  if (st === -1) return null;
  if (st === 1) return g;
  if (nodesUsed >= budget) return null;
  nodesUsed++;
  const br = pickBranch(g, W, H, belief);
  if (!br) return null;
  const y = Math.floor(br.idx / W), x = br.idx % W;
  for (const v of [br.first, 1 - br.first]) {
    const g2 = g.slice();
    g2[br.idx] = v;
    const dr2 = new Uint8Array(H); dr2[y] = 1;
    const dc2 = new Uint8Array(W); dc2[x] = 1;
    const r = dfs(g2, W, H, rowClues, colClues, belief, budget, dr2, dc2);
    if (r) return r;
    if (nodesUsed >= budget) return null;
  }
  return null;
}

for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { width: W, height: H } = p;
  const belief = runBP(p);
  // Fallback answer: the BP threshold grid (complete, valid format).
  const fallback = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) fallback[i] = belief[i] > 0.5 ? FILLED : EMPTY;
  const startNodes = nodesUsed;
  const g0 = new Int8Array(W * H).fill(UNKNOWN);
  const solved = dfs(g0, W, H, p.rows, p.cols, belief, startNodes + NODE_BUDGET_PER_PUZZLE);
  const g = solved ?? fallback;
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += g[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
