// Nonogram solver entry for make.fun bounty "Build the best nonogram solver,
// 2 December 2026" (nonogram-solver-01-run-20261202).
//
// Method (own implementation):
//   1. Exact line solving (forward/backward placement DP) to a fixed point.
//   2. Loopy belief propagation over the grid (weighted line DP) to estimate
//      per-cell marginals; branch on the most confident cell, trying its
//      likelier value first, with depth-first search.
//   3. Beliefs are recomputed every `bpEvery` depths (decimation chain):
//      branching on the top confident cells of one belief pass fills a region
//      before the beliefs are refreshed, which keeps the search on track.
//   4. Every budget is a deterministic count of line-solve calls (work), never
//      the wall clock, so two executions write byte-identical outputs.
//   5. If a puzzle is not solved inside its work budget, a best-effort grid
//      (line-solved cells plus belief-guided fill) is written, so every
//      instance is always answered in the stated format.
//
// Runs as: node /bot/main.ts  (Node 22, type stripping, erasable syntax only)
// Reads /input/<id>/puzzle.txt (or MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt (or MAKEFUN_OUTPUT_DIR).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- puzzle parsing ----------
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const parts = lines[0].split(/\s+/).map(Number);
  const W = parts[0];
  const H = parts[1];
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < H; y++) {
    const nums = lines[1 + y].split(/\s+/).map(Number);
    rows.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  for (let x = 0; x < W; x++) {
    const nums = lines[1 + H + x].split(/\s+/).map(Number);
    cols.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  return { width: W, height: H, rows, cols };
}

// ---------- exact line solver ----------
interface LineCtx {
  work: number;
  budget: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  lineOut: Int8Array;
  rowCells: Int8Array;
  colCells: Int8Array;
}

function makeCtx(puzzle: Puzzle, budget: number): LineCtx {
  const W = puzzle.width;
  const H = puzzle.height;
  let maxK = 0;
  for (const c of puzzle.rows) if (c.length > maxK) maxK = c.length;
  for (const c of puzzle.cols) if (c.length > maxK) maxK = c.length;
  const maxL = Math.max(W, H);
  return {
    work: 0,
    budget,
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    lineOut: new Int8Array(maxL),
    rowCells: new Int8Array(W),
    colCells: new Int8Array(H),
  };
}

// Solve one line exactly. Writes forced values into `out` (UNKNOWN unless
// forced). Returns 'ok' or 'contradiction'.
function solveLine(
  clue: number[],
  cells: Int8Array,
  out: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
): string {
  const L = cells.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  out.fill(UNKNOWN);
  if (k === 0) {
    for (let c = 0; c < L; c++) {
      if (cells[c] === FILLED) return 'contradiction';
      out[c] = EMPTY;
    }
    return 'ok';
  }
  // fwd[j][i]: first j blocks fit within cells [0, i).
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = cells[i - 1] !== FILLED && fwd[i - 1] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = cells[i - 1] !== FILLED && fwd[base + i - 1] ? 1 : 0;
      const s = i - len;
      if (s >= 0) {
        let ok = 1;
        for (let c = s; c < i; c++) if (cells[c] === EMPTY) { ok = 0; break; }
        if (ok) {
          if (j === 1) {
            if (s === 0) v = 1;
            else if (cells[s - 1] !== FILLED && fwd[s - 1]) v = 1;
          } else if (s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1]) {
            v = 1;
          }
        }
      }
      fwd[base + i] = v;
    }
  }
  if (!fwd[k * W1 + L]) return 'contradiction';
  // bwd[j][i]: blocks j..k-1 fit within cells [i, L).
  // bwd[k][i] = no FILLED cells in [i, L) (zero blocks left, suffix must be empty).
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = cells[i] !== FILLED && bwd[k * W2 + i + 1] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = cells[i] !== FILLED && bwd[base + i + 1] ? 1 : 0;
      const e = i + len;
      if (e <= L) {
        let ok = 1;
        for (let c = i; c < e; c++) if (cells[c] === EMPTY) { ok = 0; break; }
        if (ok) {
          if (j === k - 1) {
            if (e === L) v = 1;
            else if (cells[e] !== FILLED && bwd[next + e + 1]) v = 1;
          } else if (e < L && cells[e] !== FILLED && bwd[next + e + 1]) {
            v = 1;
          }
        }
      }
      bwd[base + i] = v;
    }
  }
  const canEmpty = new Uint8Array(L);
  const canFill = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (cells[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canEmpty[c] = 1; break; }
      }
    }
    if (cells[c] !== EMPTY) {
      for (let j = 1; j <= k; j++) {
        const len = clue[j - 1];
        const sMin = Math.max(0, c - len + 1);
        const sMax = Math.min(c, L - len);
        for (let s = sMin; s <= sMax; s++) {
          const e = s + len;
          let ok = 1;
          for (let t = s; t < e; t++) if (cells[t] === EMPTY) { ok = 0; break; }
          if (!ok) continue;
          if (s > 0 && cells[s - 1] === FILLED) continue;
          if (e < L && cells[e] === FILLED) continue;
          const before = s === 0 ? (j - 1 === 0 ? 1 : 0) : fwd[(j - 1) * W1 + s - 1];
          if (!before) continue;
          const after = e === L ? (k - j === 0 ? 1 : 0) : bwd[j * W2 + e + 1];
          if (!after) continue;
          canFill[c] = 1;
          break;
        }
        if (canFill[c]) break;
      }
    }
  }
  for (let c = 0; c < L; c++) {
    if (!canEmpty[c] && !canFill[c]) return 'contradiction';
    if (canFill[c] && !canEmpty[c]) out[c] = FILLED;
    else if (canEmpty[c] && !canFill[c]) out[c] = EMPTY;
  }
  return 'ok';
}

// Fixed-point line solving. Mutates grid. Returns 'solved' | 'stuck' |
// 'contradiction'. ctx.work counts solveLine calls (deterministic budget).
function lineSolve(puzzle: Puzzle, grid: Int8Array, ctx: LineCtx): string {
  const W = puzzle.width;
  const H = puzzle.height;
  const rows = puzzle.rows;
  const cols = puzzle.cols;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  for (;;) {
    let changed = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) ctx.rowCells[x] = grid[y * W + x];
      ctx.work++;
      const r = solveLine(rows[y], ctx.rowCells, ctx.lineOut, ctx.fwd, ctx.bwd);
      if (r === 'contradiction') return 'contradiction';
      for (let x = 0; x < W; x++) {
        const v = ctx.lineOut[x];
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = v;
          colDirty[x] = 1;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) ctx.colCells[y] = grid[y * W + x];
      ctx.work++;
      const r = solveLine(cols[x], ctx.colCells, ctx.lineOut, ctx.fwd, ctx.bwd);
      if (r === 'contradiction') return 'contradiction';
      for (let y = 0; y < H; y++) {
        const v = ctx.lineOut[y];
        if (v !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = v;
          rowDirty[y] = 1;
          changed = true;
        }
      }
    }
    if (!changed) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const W = puzzle.width;
  const H = puzzle.height;
  const check = (clue: number[], cells: number[]): boolean => {
    const runs: number[] = [];
    let n = 0;
    for (const c of cells) {
      if (c === FILLED) n++;
      else if (n > 0) { runs.push(n); n = 0; }
    }
    if (n > 0) runs.push(n);
    if (runs.length !== clue.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clue[i]) return false;
    return true;
  };
  for (let y = 0; y < H; y++) {
    const cells: number[] = [];
    for (let x = 0; x < W; x++) cells.push(grid[y * W + x]);
    if (!check(puzzle.rows[y], cells)) return false;
  }
  for (let x = 0; x < W; x++) {
    const cells: number[] = [];
    for (let y = 0; y < H; y++) cells.push(grid[y * W + x]);
    if (!check(puzzle.cols[x], cells)) return false;
  }
  return true;
}

// ---------- belief propagation (weighted line DP) ----------
interface BeliefWs {
  lf: Float64Array;
  le: Float64Array;
  prefF: Float64Array;
  prefE: Float64Array;
  fwd: Float64Array;
  bwd: Float64Array;
  out: Float64Array;
}

function makeBeliefWs(maxL: number, maxK: number): BeliefWs {
  return {
    lf: new Float64Array(maxL),
    le: new Float64Array(maxL),
    prefF: new Float64Array(maxL + 1),
    prefE: new Float64Array(maxL + 1),
    fwd: new Float64Array((maxK + 1) * (maxL + 1)),
    bwd: new Float64Array((maxK + 1) * (maxL + 2)),
    out: new Float64Array(maxL),
  };
}

// P(cell filled) for one line given per-cell log-odds w. Zero-allocation,
// prefix products. Writes into ws.out and returns it.
function lineBeliefs(clue: number[], w: Float64Array, ws: BeliefWs): Float64Array {
  const L = w.length;
  const k = clue.length;
  const lf = ws.lf;
  const le = ws.le;
  const prefF = ws.prefF;
  const prefE = ws.prefE;
  const fwd = ws.fwd;
  const bwd = ws.bwd;
  const out = ws.out;
  const W1 = L + 1;
  const W2 = L + 2;
  for (let c = 0; c < L; c++) {
    const s = 1 / (1 + Math.exp(-w[c]));
    lf[c] = s;
    le[c] = 1 - s;
  }
  prefF[0] = 1;
  prefE[0] = 1;
  for (let i = 0; i < L; i++) {
    prefF[i + 1] = prefF[i] * lf[i];
    prefE[i + 1] = prefE[i] * le[i];
  }
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1] * le[i - 1];
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = fwd[base + i - 1] * le[i - 1];
      const s = i - len;
      if (s >= 0) {
        const blkF = prefF[s] > 0 ? prefF[i] / prefF[s] : 0;
        if (blkF > 0) {
          if (j === 1) v += fwd[s] * blkF;
          else if (s >= 1) v += fwd[prev + s - 1] * le[s - 1] * blkF;
        }
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  out.fill(0.5);
  if (!(total > 0) || !Number.isFinite(total)) return out;
  // bwd[k][i] = prod_{t=i}^{L-1} le[t] (direct suffix product: the
  // prefE[L]/prefE[i] ratio is wrong when prefE[L] is exactly 0 because of a
  // known-filled cell before i while the suffix itself is possible).
  let suf = 1;
  for (let i = L; i >= 0; i--) {
    bwd[k * W2 + i] = suf;
    if (i > 0) suf *= le[i - 1];
  }
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = bwd[base + i + 1] * le[i];
      const e = i + len;
      if (e <= L) {
        const blkF = prefF[i] > 0 ? prefF[e] / prefF[i] : 0;
        if (blkF > 0) {
          if (j === k - 1) v += blkF * bwd[k * W2 + e];
          else if (e < L) v += blkF * le[e] * bwd[next + e + 1];
        }
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    let pEmpty = 0;
    for (let j = 0; j <= k; j++) pEmpty += fwd[j * W1 + c] * le[c] * bwd[j * W2 + c + 1];
    pEmpty /= total;
    out[c] = Math.min(0.999999, Math.max(0.000001, 1 - pEmpty));
  }
  return out;
}

const CLAMP = 25;
function clampLO(x: number): number {
  return x > CLAMP ? CLAMP : x < -CLAMP ? -CLAMP : x;
}
function logit(p: number): number {
  return Math.log(p / (1 - p));
}
function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

// ---------- BP-guided DFS ----------
const BP_ITERS = 12;
const BP_EVERY = 5;

interface SolverState {
  puzzle: Puzzle;
  ctx: LineCtx;
  wsRow: BeliefWs;
  wsCol: BeliefWs;
  wRow: Float64Array;
  wCol: Float64Array;
  prior: number;
  bpCalls: number;
  aborted: boolean;
}

function runBP(st: SolverState, grid: Int8Array): Float64Array {
  const puzzle = st.puzzle;
  const W = puzzle.width;
  const H = puzzle.height;
  const rows = puzzle.rows;
  const cols = puzzle.cols;
  const prior = st.prior;
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  for (let it = 0; it < BP_ITERS; it++) {
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        if (grid[c] === UNKNOWN) unk++;
        st.wRow[x] = grid[c] === FILLED ? 40 : grid[c] === EMPTY ? -40 : clampLO(prior + colMsg[c]);
      }
      if (unk === 0) continue; // fully-known line: beliefs are determined, messages stay 0
      const bel = lineBeliefs(rows[y], st.wRow, st.wsRow);
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        if (grid[c] !== UNKNOWN) {
          rowMsg[c] = 0;
          continue;
        }
        const incoming = clampLO(prior + colMsg[c]);
        rowMsg[c] = 0.5 * rowMsg[c] + 0.5 * clampLO(logit(bel[x]) - incoming);
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        if (grid[c] === UNKNOWN) unk++;
        st.wCol[y] = grid[c] === FILLED ? 40 : grid[c] === EMPTY ? -40 : clampLO(prior + rowMsg[c]);
      }
      if (unk === 0) continue;
      const bel = lineBeliefs(cols[x], st.wCol, st.wsCol);
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        if (grid[c] !== UNKNOWN) {
          colMsg[c] = 0;
          continue;
        }
        const incoming = clampLO(prior + rowMsg[c]);
        colMsg[c] = 0.5 * colMsg[c] + 0.5 * clampLO(logit(bel[y]) - incoming);
      }
    }
  }
  const probs = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    probs[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : sigmoid(clampLO(prior + rowMsg[i] + colMsg[i]));
  }
  st.bpCalls++;
  return probs;
}

function dfs(st: SolverState, grid: Int8Array, depth: number, probs: Float64Array | null): Int8Array | null {
  if (st.aborted) return null;
  const puzzle = st.puzzle;
  const ctx = st.ctx;
  const r = lineSolve(puzzle, grid, ctx);
  if (ctx.work > ctx.budget) {
    st.aborted = true;
    return null;
  }
  if (r === 'contradiction') return null;
  if (r === 'solved') return grid;
  if (!probs || depth % BP_EVERY === 0) probs = runBP(st, grid);
  let best = -1;
  let bestConf = -1;
  let bestP = 0.5;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const p = probs[i];
    const conf = Math.abs(p - 0.5);
    if (conf > bestConf) {
      bestConf = conf;
      best = i;
      bestP = p;
    }
  }
  if (best < 0) return null;
  const order = bestP >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    g[best] = v;
    const sol = dfs(st, g, depth + 1, probs);
    if (sol) return sol;
    if (st.aborted) return null;
  }
  return null;
}

// Work budget by puzzle size (deterministic; no clock). Small and medium
// puzzles solve far inside these caps; the cap only bounds the worst case so
// the whole 10-puzzle run stays inside the 60 s wall.
function workBudget(puzzle: Puzzle): number {
  const m = Math.max(puzzle.width, puzzle.height);
  if (m <= 25) return 20000;
  if (m <= 30) return 30000;
  if (m <= 50) return 100000;
  // 60-70 puzzles need ~500k work to finish a search on the practice set,
  // far beyond a safe share of the 60 s wall, so only a short bounded
  // attempt is made here; an unsolved one is answered best-effort.
  return 12000;
}

function solvePuzzle(puzzle: Puzzle): { grid: Int8Array; work: number } {
  const W = puzzle.width;
  const H = puzzle.height;
  const budget = workBudget(puzzle);
  const ctx = makeCtx(puzzle, budget);
  let totalFilled = 0;
  for (const c of puzzle.rows) for (const n of c) totalFilled += n;
  const p0 = Math.min(0.9, Math.max(0.1, totalFilled / (W * H)));
  let maxK = 0;
  for (const c of puzzle.rows) if (c.length > maxK) maxK = c.length;
  for (const c of puzzle.cols) if (c.length > maxK) maxK = c.length;
  const st: SolverState = {
    puzzle,
    ctx,
    wsRow: makeBeliefWs(W, maxK),
    wsCol: makeBeliefWs(H, maxK),
    wRow: new Float64Array(W),
    wCol: new Float64Array(H),
    prior: logit(p0),
    bpCalls: 0,
    aborted: false,
  };
  const grid = new Int8Array(W * H);
  const sol = dfs(st, grid, 0, null);
  if (sol) return { grid: sol, work: ctx.work };
  // Best effort: line-solve what is forced, then fill the rest by belief.
  const g2 = new Int8Array(W * H);
  const ctx2 = makeCtx(puzzle, 100000);
  lineSolve(puzzle, g2, ctx2);
  const probs = runBP(st, g2);
  for (let i = 0; i < g2.length; i++) {
    if (g2[i] === UNKNOWN) g2[i] = probs[i] >= 0.5 ? FILLED : EMPTY;
  }
  return { grid: g2, work: ctx.work + ctx2.work };
}

function gridToText(puzzle: Puzzle, grid: Int8Array): string {
  const W = puzzle.width;
  const H = puzzle.height;
  let s = '';
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    s += '\n';
  }
  return s;
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
let globalWork = 0;
const GLOBAL_WORK_CAP = 200000;
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  let grid: Int8Array;
  if (globalWork >= GLOBAL_WORK_CAP) {
    // Safety net: no more search budget left in this run; answer with the
    // line-solved grid (best effort) so the instance is still answered.
    const ctx = makeCtx(puzzle, 100000);
    grid = new Int8Array(puzzle.width * puzzle.height);
    lineSolve(puzzle, grid, ctx);
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    globalWork += ctx.work;
  } else {
    const res = solvePuzzle(puzzle);
    grid = res.grid;
    globalWork += res.work;
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridToText(puzzle, grid));
}
