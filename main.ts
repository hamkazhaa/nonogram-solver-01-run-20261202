// Line-MRV nonogram solver: exact line DP to a fixpoint, then branch on the
// line (row/column) with the fewest consistent placements, ordering each
// placement by its agreement-vote; deterministic seeded restarts on budget
// exhaustion. Work budget is counted in search nodes, never in wall time.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// --- seeded PRNG (mulberry32) from a 32-bit FNV-1a hash of the clue text ---
function hash32(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// --- line DP: pref/suff tables; returns forced cells or null on contradiction ---
// cells: Int8Array view (-1 unknown, 0 empty, 1 filled), clue: number[]
const _pref = new Uint8Array(72 * 40), _suff = new Uint8Array(72 * 40);
let lfCalls = 0;
function lineForce(cells, clue) {
  lfCalls++;
  const n = cells.length, k = clue.length;
  const W = k + 1;
  const pref = _pref, suff = _suff;
  pref[0] = 1;
  for (let j = 1; j <= k; j++) pref[j] = 0;
  for (let i = 1; i <= n; i++) pref[i * W] = (cells[i - 1] !== 1 && pref[(i - 1) * W]) ? 1 : 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= k; j++) {
    let v = 0;
    if (cells[i - 1] !== 1 && pref[(i - 1) * W + j]) v = 1;
    else {
      const L = clue[j - 1];
      if (i >= L) {
        let ok = 1;
        for (let t = i - L; t < i; t++) if (cells[t] === 0) { ok = 0; break; }
        if (ok) {
          if (i - L === 0) { if (j === 1) v = 1; }
          else if (cells[i - L - 1] !== 1 && pref[(i - L - 1) * W + j - 1]) v = 1;
        }
      }
    }
    pref[i * W + j] = v;
  }
  if (!pref[n * W + k]) return null;
  suff[n * W + k] = 1;
  for (let j = 0; j < k; j++) suff[n * W + j] = 0;
  for (let i = n - 1; i >= 0; i--) suff[i * W + k] = (cells[i] !== 1 && suff[(i + 1) * W + k]) ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) for (let j = k - 1; j >= 0; j--) {
    let v = 0;
    if (cells[i] !== 1 && suff[(i + 1) * W + j]) v = 1;
    else {
      const L = clue[j];
      if (i + L <= n) {
        let ok = 1;
        for (let t = i; t < i + L; t++) if (cells[t] === 0) { ok = 0; break; }
        if (ok) {
          if (i + L === n) { if (j === k - 1) v = 1; }
          else if (cells[i + L] !== 1 && suff[(i + L + 1) * W + j + 1]) v = 1;
        }
      }
    }
    suff[i * W + j] = v;
  }
  // valid[j][s]: block j placed at start s is consistent with pref/suff + cells
  const canFill = new Uint8Array(n);
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let s = 0; s + L <= n; s++) {
      let ok = 1;
      for (let t = s; t < s + L; t++) if (cells[t] === 0) { ok = 0; break; }
      if (!ok) continue;
      const pre = s === 0 ? j === 0 : (cells[s - 1] !== 1 && pref[(s - 1) * W + j]);
      const suf = s + L === n ? j === k - 1 : (cells[s + L] !== 1 && suff[(s + L + 1) * W + j + 1]);
      if (pre && suf) for (let t = s; t < s + L; t++) canFill[t] = 1;
    }
  }
  const out = new Int8Array(n).fill(-1);
  for (let x = 0; x < n; x++) {
    let canE = 0;
    if (cells[x] !== 1) for (let j = 0; j <= k; j++) if (pref[x * W + j] && suff[(x + 1) * W + j]) { canE = 1; break; }
    const canF = canFill[x];
    if (!canF && !canE) return null;
    if (canF && !canE) out[x] = 1;
    else if (canE && !canF) out[x] = 0;
  }
  return out;
}

// --- placement counting (capped) for MRV line choice ---
const _cdp = new Float64Array(72 * 40);
function countPlacements(cells, clue, cap) {
  const n = cells.length, k = clue.length, W = k + 1;
  const dp = _cdp;
  dp[0] = 1;
  for (let j = 1; j <= k; j++) dp[j] = 0;
  for (let i = 1; i <= n; i++) dp[i * W] = cells[i - 1] !== 1 ? dp[(i - 1) * W] : 0;
  for (let i = 1; i <= n; i++) for (let j = 1; j <= k; j++) {
    let v = cells[i - 1] !== 1 ? dp[(i - 1) * W + j] : 0;
    const L = clue[j - 1];
    if (i >= L) {
      let ok = 1;
      for (let t = i - L; t < i; t++) if (cells[t] === 0) { ok = 0; break; }
      if (ok) {
        if (i - L === 0) { if (j === 1) v += 1; }
        else if (cells[i - L - 1] !== 1) v += dp[(i - L - 1) * W + j - 1];
      }
    }
    dp[i * W + j] = v > cap ? cap + 1 : v;
  }
  return dp[n * W + k];
}

// --- enumerate all placements of a line (assumes count is small) ---
function enumPlacements(cells, clue, out, cap) {
  const n = cells.length, k = clue.length;
  const mask = new Int8Array(n);
  const rec = (bi, start) => {
    if (out.length >= cap) return;
    if (bi === k) {
      for (let t = start; t < n; t++) if (cells[t] === 1) return;
      out.push(mask.slice());
      return;
    }
    const L = clue[bi];
    for (let s = start; s + L <= n; s++) {
      let ok = 1;
      for (let t = start; t < s; t++) if (cells[t] === 1) { ok = 0; break; }
      if (!ok) break;
      for (let t = s; t < s + L; t++) if (cells[t] === 0) { ok = 0; break; }
      if (!ok) continue;
      if (bi < k - 1) {
        if (s + L >= n || cells[s + L] === 1) continue;
        for (let t = s; t < s + L; t++) mask[t] = 1;
        rec(bi + 1, s + L + 1);
        for (let t = s; t < s + L; t++) mask[t] = 0;
      } else {
        let ok2 = 1;
        for (let t = s + L; t < n; t++) if (cells[t] === 1) { ok2 = 0; break; }
        if (!ok2) continue;
        for (let t = s; t < s + L; t++) mask[t] = 1;
        out.push(mask.slice());
        for (let t = s; t < s + L; t++) mask[t] = 0;
        if (out.length >= cap) return;
      }
    }
  };
  rec(0, 0);
  return out;
}


// --- weighted line marginals: P(cell filled | line clue, cell weights) ---
// forward H/F and backward K/B tables over placements, weights in (0,1).
const _P = new Float64Array(72), _H = new Float64Array(72 * 40), _F = new Float64Array(72 * 40), _K = new Float64Array(72 * 40), _B = new Float64Array(72 * 40);
function lineMarginals(cells, clue, w) {
  const n = cells.length, k = clue.length, W = k + 1;
  const P = _P, H = _H, F = _F, K = _K, B = _B;
  P[0] = 1;
  for (let i = 0; i < n; i++) P[i + 1] = P[i] * w[i];
  const prod = (a, b) => P[b] / P[a];
  for (let j = 1; j <= k; j++) { H[j] = 0; F[j] = 0; }
  H[0] = 1; F[0] = 1;
  for (let i = 1; i <= n; i++) for (let j = 0; j <= k; j++) {
    H[i * W + j] = F[(i - 1) * W + j] * (1 - w[i - 1]);
    let v = H[i * W + j];
    if (j > 0) {
      const L = clue[j - 1];
      if (i >= L) v += H[(i - L) * W + j - 1] * prod(i - L, i);
    }
    F[i * W + j] = v;
  }
  for (let j = 0; j < k; j++) { K[n * W + j] = 0; B[n * W + j] = 0; }
  K[n * W + k] = 1; B[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) for (let j = k; j >= 0; j--) {
    K[i * W + j] = B[(i + 1) * W + j] * (1 - w[i]);
    let v = K[i * W + j];
    if (j < k) {
      const L = clue[j];
      if (i + L <= n) v += K[(i + L) * W + j + 1] * prod(i, i + L);
    }
    B[i * W + j] = v;
  }
  const Z = F[n * W + k];
  const out = new Float64Array(n);
  out.Z = Z;
  if (!(Z > 0)) return out;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    for (let st = 0; st + L <= n; st++) {
      const m = H[st * W + j] * prod(st, st + L) * K[(st + L) * W + j + 1] / Z;
      for (let t = st; t < st + L; t++) out[t] += m;
    }
  }
  return out;
}

// --- solver for one puzzle ---
// proper loopy BP on the row/column factor graph. rowMsg/colMsg hold the
// factor->cell messages; cell->factor messages are the other factor's
// message (prior 1/2). The factor->cell message removes the cell's own
// incoming message from the line marginal (cavity correction).
let bpCalls = 0;
function bpBeliefs(g, w, h, rows, cols) {
  bpCalls++;
  const N = w * h;
  const rowMsg = new Float64Array(N).fill(0.5);
  const colMsg = new Float64Array(N).fill(0.5);
  const bel = new Float64Array(N);
  const wts = new Float64Array(Math.max(w, h));
  const dum = new Int8Array(Math.max(w, h));
  const clamp = (v) => Math.min(0.999999, Math.max(0.000001, v));
  for (let i = 0; i < N; i++) {
    if (g[i] === 1) { rowMsg[i] = 0.999999; colMsg[i] = 0.999999; }
    else if (g[i] === 0) { rowMsg[i] = 0.000001; colMsg[i] = 0.000001; }
  }
  for (let it = 0; it < 7; it++) {
    let maxCh = 0;
    // rows: weights = cell->row messages (= colMsg); new row->cell messages
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) wts[x] = g[y * w + x] >= 0 ? (g[y * w + x] ? 0.999999 : 0.000001) : clamp(colMsg[y * w + x]);
      const m = lineMarginals(dum.subarray(0, w), rows[y], wts.subarray(0, w));
      const Z = m.Z;
      for (let x = 0; x < w; x++) {
        const i = y * w + x;
        if (g[i] >= 0) continue;
        const wt = wts[x];
        const A = m[x] * Z, C = Z - A;
        const Ap = A * (0.5 / wt), Cp = C * (0.5 / (1 - wt));
        const nm = Ap + Cp > 0 ? Ap / (Ap + Cp) : 0.5;
        const nv = 0.5 * rowMsg[i] + 0.5 * clamp(nm);
        if (Math.abs(nv - rowMsg[i]) > maxCh) maxCh = Math.abs(nv - rowMsg[i]);
        rowMsg[i] = nv;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) wts[y] = g[y * w + x] >= 0 ? (g[y * w + x] ? 0.999999 : 0.000001) : clamp(rowMsg[y * w + x]);
      const m = lineMarginals(dum.subarray(0, h), cols[x], wts.subarray(0, h));
      const Z = m.Z;
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        if (g[i] >= 0) continue;
        const wt = wts[y];
        const A = m[y] * Z, C = Z - A;
        const Ap = A * (0.5 / wt), Cp = C * (0.5 / (1 - wt));
        const nm = Ap + Cp > 0 ? Ap / (Ap + Cp) : 0.5;
        const nv = 0.5 * colMsg[i] + 0.5 * clamp(nm);
        if (Math.abs(nv - colMsg[i]) > maxCh) maxCh = Math.abs(nv - colMsg[i]);
        colMsg[i] = nv;
      }
    }
    if (maxCh < 0.002) break;
  }
  for (let i = 0; i < N; i++) {
    if (g[i] >= 0) { bel[i] = g[i]; continue; }
    const r = clamp(rowMsg[i]), c = clamp(colMsg[i]);
    const o = (r / (1 - r)) * (c / (1 - c));
    bel[i] = o / (1 + o);
  }
  return bel;
}

let lastPuzzleWork = 0;
function solvePuzzle(w, h, rows, cols, seedText, workCap) {
  const N = w * h;
  const grid = new Int8Array(N).fill(-1);
  const seed = hash32(seedText);
  bpCalls = 0; lfCalls = 0;
  const work = () => cumNodes + 17 * bpCalls + ((lfCalls / 128) | 0);
  const shares = [0.5, 0.25, 0.15, 0.1];
  const cells = w * h;
  // node budget scales with puzzle area; restarts multiply the attempt budget
  let attemptCap = workCap; // set per attempt below
  const maxAttempts = 4;
  let best = null, bestKnown = -1;

  const lineCells = (g, isRow, idx, buf) => {
    if (isRow) { for (let x = 0; x < w; x++) buf[x] = g[idx * w + x]; }
    else { for (let y = 0; y < h; y++) buf[y] = g[y * w + idx]; }
    return buf;
  };
  const writeLine = (g, isRow, idx, vals) => {
    let changed = 0;
    if (isRow) for (let x = 0; x < w; x++) { if (vals[x] >= 0 && g[idx * w + x] === -1) { g[idx * w + x] = vals[x]; changed = 1; } }
    else for (let y = 0; y < h; y++) { if (vals[y] >= 0 && g[y * w + idx] === -1) { g[y * w + idx] = vals[y]; changed = 1; } }
    return changed;
  };

  // propagate to fixpoint; seeds = lines to (re)check (null = all lines)
  function propagate(g, seedR, seedC) {
    const rq = seedR ? seedR.slice() : Array.from({length: h}, (_, i) => i);
    const cq = seedC ? seedC.slice() : Array.from({length: w}, (_, i) => i);
    const inR = new Uint8Array(h), inC = new Uint8Array(w);
    for (const y of rq) inR[y] = 1;
    for (const x of cq) inC[x] = 1;
    const buf = new Int8Array(Math.max(w, h));
    let known = 0;
    for (let i = 0; i < N; i++) if (g[i] >= 0) known++;
    while (rq.length || cq.length) {
      while (rq.length) {
        const y = rq.pop(); inR[y] = 0;
        const sub = buf.subarray(0, w);
        lineCells(g, true, y, sub);
        const f = lineForce(sub, rows[y]);
        if (!f) return -1;
        for (let x = 0; x < w; x++) if (f[x] >= 0 && g[y * w + x] === -1) {
          g[y * w + x] = f[x]; known++;
          if (!inC[x]) { cq.push(x); inC[x] = 1; }
        }
      }
      while (cq.length) {
        const x = cq.pop(); inC[x] = 0;
        const sub = buf.subarray(0, h);
        lineCells(g, false, x, sub);
        const f = lineForce(sub, cols[x]);
        if (!f) return -1;
        for (let y = 0; y < h; y++) if (f[y] >= 0 && g[y * w + x] === -1) {
          g[y * w + x] = f[y]; known++;
          if (!inR[y]) { rq.push(y); inR[y] = 1; }
        }
      }
    }
    return known === N ? 1 : 0;
  }

  // cell probing: for each unknown cell (capped), propagate both values;
  // a side that contradicts forces the other value; cells forced in both
  // sides are forced unconditionally. Repeats until no progress.
  function probeRound(g) {
    for (let iter = 0; iter < 5; iter++) {
      const cells = [];
      for (let i = 0; i < N && cells.length < 150; i++) if (g[i] === -1) cells.push(i);
      if (!cells.length) return 1;
      let forced = 0;
      for (const ci of cells) {
        if (g[ci] !== -1) continue;
        const cy = Math.floor(ci / w), cx = ci % w;
        const c0 = g.slice(); c0[ci] = 0;
        const s0 = propagate(c0, [cy], [cx]);
        const c1 = g.slice(); c1[ci] = 1;
        const s1 = propagate(c1, [cy], [cx]);
        if (s0 === -1 && s1 === -1) return -1;
        if (s0 === -1) { g[ci] = 1; forced++; continue; }
        if (s1 === -1) { g[ci] = 0; forced++; continue; }
        for (let i = 0; i < N; i++) {
          if (g[i] === -1 && c0[i] >= 0 && c0[i] === c1[i]) { g[i] = c0[i]; forced++; }
        }
        if (work() > attemptCap) return 0;
      }
      const st = propagate(g, null, null);
      if (st === 1) return 1;
      if (st === -1) return -1;
      if (!forced) return 0;
    }
    return 0;
  }

  // BP decimation with a backtracking trail: fix batches of the most
  // confident cells; on contradiction undo the last batch and retry it
  // with one cell flipped (up to 3 flips), then backtrack further.
  // The confidence threshold drops (0.49 -> 0.42 -> 0.35) when no cell
  // qualifies, with smaller batches at lower confidence.
  function decimate(g0, batchSize) {
    const cur = g0.slice();
    const trail = [];
    let thresh = 0.49;
    let seedR = null, seedC = null;
    for (let round = 0; round < 400; round++) {
      if (work() > attemptCap) return [0, cur];
      const st = propagate(cur, seedR, seedC);
      if (st === 1) return [1, cur];
      if (st === -1) {
        let recovered = false;
        while (trail.length) {
          const fr = trail[trail.length - 1];
          if (fr.flip < 2 && fr.flip + 1 < fr.batch.length) {
            fr.flip++;
            cur.set(fr.save);
            const bR = [], bC = [];
            for (let q = 0; q < fr.batch.length; q++) {
              const cell = fr.batch[q];
              cur[cell.i] = fr.flip === q ? 1 - cell.v : cell.v;
              const cy = Math.floor(cell.i / w), cx = cell.i % w;
              if (!bR.includes(cy)) bR.push(cy);
              if (!bC.includes(cx)) bC.push(cx);
            }
            seedR = bR; seedC = bC;
            recovered = true;
            break;
          }
          trail.pop();
          cur.set(fr.save);
        }
        if (!recovered) return [-1, cur];
        seedR = null; seedC = null;
        // re-propagate from scratch after the undo (seeds reset above)
        continue;
      }
      const bel = bpBeliefs(cur, w, h, rows, cols);
      const conf = [];
      for (let i = 0; i < N; i++) if (cur[i] === -1) {
        const c = Math.abs(bel[i] - 0.5);
        if (c >= thresh) conf.push({ i, c, v: bel[i] > 0.5 ? 1 : 0 });
      }
      if (!conf.length) {
        if (thresh > 0.36) { thresh -= 0.07; continue; }
        return [0, cur];
      }
      conf.sort((a, b) => b.c - a.c);
      const bs = thresh >= 0.49 ? batchSize : thresh >= 0.42 ? Math.min(8, batchSize) : Math.min(4, batchSize);
      const batch = conf.slice(0, bs);
      trail.push({ save: cur.slice(), batch, flip: -1 });
      const bR = [], bC = [];
      for (const q of batch) {
        cur[q.i] = q.v;
        const cy = Math.floor(q.i / w), cx = q.i % w;
        if (!bR.includes(cy)) bR.push(cy);
        if (!bC.includes(cx)) bC.push(cx);
      }
      seedR = bR; seedC = bC;
    }
    return [0, cur];
  }

  let nodes = 0;
  let cumNodes = 0;
  let softLimit = Infinity;
  function dfs(g, attempt, seedR, seedC, depth) {
    if (nodes > softLimit) return null;
    if (work() > attemptCap) return null;
    nodes++; cumNodes++;
    const st = propagate(g, seedR, seedC);
    if (st === -1) return null;
    if (st === 1) return g;
    let known = 0;
    for (let i = 0; i < N; i++) if (g[i] >= 0) known++;
    if (known > bestKnown) { bestKnown = known; best = g.slice(); }
    if (depth === 0) {
      const bs = [16, 8, 32, 4][attempt] || 0;
      if (bs) {
        const [dst, dg] = decimate(g, bs);
        if (dst === 1) return dg;
        if (dst === 0) {
          softLimit = nodes + 5000;
          const r = dfs(dg, attempt, [], [], depth + 1);
          softLimit = Infinity;
          if (r) return r;
          if (work() > attemptCap) return null;
        }
        // decimation failed or its subtree failed: branch on original grid
      }
    }
    if (depth <= 2) {
      const pr = probeRound(g);
      if (pr === -1) return null;
      if (pr === 1) return g;
    }
    // MRV line: among lines with fewest unknown cells, the one with the
    // fewest consistent placements (counted exactly, capped at 20000)
    const buf = new Int8Array(Math.max(w, h));
    const cand = [];
    for (let y = 0; y < h; y++) {
      let u = 0;
      for (let x = 0; x < w; x++) if (g[y * w + x] === -1) u++;
      if (u) cand.push({ u, isRow: true, idx: y });
    }
    for (let x = 0; x < w; x++) {
      let u = 0;
      for (let y = 0; y < h; y++) if (g[y * w + x] === -1) u++;
      if (u) cand.push({ u, isRow: false, idx: x });
    }
    cand.sort((a, b) => a.u - b.u);
    let bi = -1, bIsRow = true, bCnt = 20001;
    for (const c of cand.slice(0, 10)) {
      const n = c.isRow ? w : h;
      lineCells(g, c.isRow, c.idx, buf.subarray(0, n));
      const cnt = countPlacements(buf.subarray(0, n), c.isRow ? rows[c.idx] : cols[c.idx], 20000);
      if (cnt > 1 && cnt < bCnt) { bCnt = cnt; bi = c.idx; bIsRow = c.isRow; if (cnt === 2) break; }
    }
    if ((bi === -1 || N - known > 250) && work() <= attemptCap - 50) {
      const bel = bpBeliefs(g, w, h, rows, cols);
      const conf = [];
      for (let i = 0; i < N; i++) if (g[i] === -1) {
        const c = Math.abs(bel[i] - 0.5);
        if (c >= 0.35) conf.push({ i, c, v: bel[i] > 0.5 ? 1 : 0 });
      }
      if (conf.length) {
        conf.sort((a, b) => b.c - a.c);
        const batch = conf.slice(0, 8);
        for (const flip of [null, 0, 1]) {
          if (flip !== null && flip >= batch.length) continue;
          const n0 = nodes, sl0 = softLimit;
          softLimit = nodes + 1500;
          const child = g.slice();
          const bRows = [], bCols = [];
          for (let q = 0; q < batch.length; q++) {
            child[batch[q].i] = flip === q ? 1 - batch[q].v : batch[q].v;
            const cy = Math.floor(batch[q].i / w), cx = batch[q].i % w;
            if (!bRows.includes(cy)) bRows.push(cy);
            if (!bCols.includes(cx)) bCols.push(cx);
          }
          const r = dfs(child, attempt, bRows, bCols, depth + 1);
          softLimit = sl0;
          if (r) return r;
          if (work() > attemptCap) return null;
          if (nodes - n0 > 1500) break;
        }
        // fall through to MRV branching on the original grid
      }
    }
    if (bi === -1) {
      // no line branchable (all counts huge): branch on one unknown cell
      let ci = -1;
      for (let i = 0; i < N; i++) if (g[i] === -1) { ci = i; break; }
      if (ci < 0) return null;
      const cy = Math.floor(ci / w), cx = ci % w;
      for (const v of [1, 0]) {
        const child = g.slice();
        child[ci] = v;
        const r = dfs(child, attempt, [cy], [cx], depth + 1);
        if (r) return r;
        if (work() > attemptCap) return null;
      }
      return null;
    }
    const n = bIsRow ? w : h;
    const clue = bIsRow ? rows[bi] : cols[bi];
    lineCells(g, bIsRow, bi, buf.subarray(0, n));
    const allCols = Array.from({length: w}, (_, i) => i);
    const allRows = Array.from({length: h}, (_, i) => i);
    // cell fallback when the best line still has too many placements
    if (bCnt > 5000) {
      let cx = -1, cy = -1;
      if (bIsRow) { cy = bi; for (let x = 0; x < w; x++) if (g[bi * w + x] === -1) { cx = x; break; } }
      else { cx = bi; for (let y = 0; y < h; y++) if (g[y * w + bi] === -1) { cy = y; break; } }
      for (const v of [1, 0]) {
        const child = g.slice();
        child[cy * w + cx] = v;
        const r = dfs(child, attempt, [cy], [cx], depth + 1);
        if (r) return r;
        if (work() > attemptCap) return null;
      }
      return null;
    }
    const pls = enumPlacements(buf.subarray(0, n), clue, [], 5000);
    if (!pls.length) return null;
    // agreement-vote ordering (seeded tie-break, per puzzle + attempt)
    const vote = new Float64Array(n);
    for (const p of pls) for (let i = 0; i < n; i++) vote[i] += p[i];
    for (let i = 0; i < n; i++) vote[i] /= pls.length;
    const rnd = rng((seed ^ Math.imul(attempt + 1, 2654435761)) >>> 0);
    const scored = pls.map((p) => {
      let s = 0;
      for (let i = 0; i < n; i++) s += p[i] ? vote[i] : 1 - vote[i];
      return { p, s: s + rnd() * 0.002 };
    });
    scored.sort((a, b) => b.s - a.s);
    if (bCnt <= 64) {
      // placement probing: propagate every placement, keep survivors,
      // force cells all survivors agree on, then branch on survivors
      const surv = [];
      for (const { p } of scored) {
        if (work() > attemptCap) return null;
        const child = g.slice();
        writeLine(child, bIsRow, bi, p);
        const st2 = propagate(child, bIsRow ? [] : allRows, bIsRow ? allCols : []);
        if (st2 === 1) return child;
        if (st2 !== -1) surv.push(child);
      }
      if (!surv.length) return null;
      if (surv.length === 1) return dfs(surv[0], attempt, [], [], depth + 1);
      let forced = 0;
      for (let i = 0; i < N; i++) {
        if (g[i] !== -1) continue;
        const v = surv[0][i];
        if (v < 0) continue;
        let all = 1;
        for (let q = 1; q < surv.length; q++) if (surv[q][i] !== v) { all = 0; break; }
        if (all) { g[i] = v; forced++; }
      }
      if (forced) return dfs(g, attempt, null, null, depth + 1);
      for (const child of surv) {
        const r = dfs(child, attempt, [], [], depth + 1);
        if (r) return r;
        if (work() > attemptCap) return null;
      }
      return null;
    }
    for (const { p } of scored) {
      const child = g.slice();
      writeLine(child, bIsRow, bi, p);
      const r = dfs(child, attempt, bIsRow ? [] : allRows, bIsRow ? allCols : [], depth + 1);
      if (r) return r;
      if (work() > attemptCap) return null;
    }
    return null;
  }

  const cumShares = [1, 1.08, 1.16, 1.24];
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    nodes = 0;
    attemptCap = Math.max(300, Math.floor(workCap * cumShares[attempt]));
    const r = dfs(grid.slice(), attempt, null, null, 0);
    console.error('  attempt', attempt, 'nodes', nodes, 'bpCalls', bpCalls, 'work', work(), 'solved', !!r);
    if (r) { lastPuzzleWork = work(); return r; }
  }
  const out = best ? best.slice() : grid.slice();
  for (let i = 0; i < N; i++) if (out[i] < 0) out[i] = 0;
  lastPuzzleWork = work();
  return out;
}

function checkSolved(w, h, rows, cols, g) {
  const runs = (line) => {
    const r = [];
    let c = 0;
    for (const v of line) { if (v === 1) c++; else if (c) { r.push(c); c = 0; } }
    if (c) r.push(c);
    return r;
  };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < h; y++) if (!eq(runs(g.subarray(y * w, (y + 1) * w)), rows[y])) return false;
  for (let x = 0; x < w; x++) {
    const col = new Int8Array(h);
    for (let y = 0; y < h; y++) col[y] = g[y * w + x];
    if (!eq(runs(col), cols[x])) return false;
  }
  return true;
}

let totalWork = 0;
const TOTAL_WORK = 30000;
const ids = readdirSync(IN).sort();
// puzzle areas first, so the work budget is shared by size
const areas = {};
let cellsLeft = 0;
for (const id of ids) {
  const l0 = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').split('\n')[0].split(' ').map(Number);
  areas[id] = l0[0] * l0[1]; cellsLeft += areas[id];
}
for (let ii = 0; ii < ids.length; ii++) {
  const id = ids[ii];
  const txt = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8').trim().split('\n');
  const [w, h] = txt[0].split(' ').map(Number);
  const clue = (s) => s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number);
  const rows = txt.slice(1, 1 + h).map(clue);
  const cols = txt.slice(1 + h, 1 + h + w).map(clue);
  const workCap = Math.max(400, Math.floor((TOTAL_WORK - totalWork) * areas[id] / cellsLeft));
  cellsLeft -= areas[id];
  const g = solvePuzzle(w, h, rows, cols, txt.join('\n'), workCap);
  totalWork += lastPuzzleWork;
  console.error(id, w + 'x' + h, 'solved=' + checkSolved(w, h, rows, cols, g));
  const lines = [];
  for (let y = 0; y < h; y++) {
    let s = '';
    for (let x = 0; x < w; x++) s += g[y * w + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
