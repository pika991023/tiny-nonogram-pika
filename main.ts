// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Reads /input/<id>/puzzle.txt (first line "<width> <height>", then one line
// of block lengths per row, top to bottom, then one per column, left to right;
// an empty clue is "0") and writes /output/<id>/solution.txt (one line per
// row, '#' filled, '.' empty).
//
// Method: exact line solving (forward/backward DP over block placements)
// propagated to a fixed point, then probing (try each unknown cell both ways;
// a value that contradicts is ruled out), run at every node of a
// deterministic depth-first search branching on the first unknown cell of
// the most constrained line. Per-node probing is what keeps the tree tiny:
// the kit's own reference search needs only ~76k line solves on the hardest
// practice puzzle this way, versus tens of millions without it.
// No randomness, no clock reads: all budgets are counted in line solves, so
// two runs write byte-identical outputs. Node 22 strips the types natively
// (erasable syntax only); no imports beyond node builtins.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget for the whole set, counted in line solves. Calibrated on the
// practice set (see STATUS.md); the grader gives one 60 s wall for 10
// puzzles on 1 CPU, and this budget keeps a local run well inside it.
const TOTAL_WORK = 500000;
// Per-puzzle fair share: limit = work + floor((TOTAL_WORK - work) / remaining).
// i001..i006 need ~93k work total (~3.2s); i007..i010 cannot be solved by this
// search (propagation settles ~2% of cells, probing ~5 cells/node, no line has
// <=32 placements), so they burn their share and give up: ~102k work each
// (~5s each at ~20k work/s). Total ~500k work / ~24s, well inside 60s.
// (TOTAL_WORK must stay >= ~415k so i005's fair-share cap of ~90k covers its
// 75,907-work solve.)

interface Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
}

interface Ctx {
  work: number;
  limit: number;
}

function readPuzzle(text: string): Puzzle {
  const lines = text
    .split('\n')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  return {
    W,
    H,
    rows: lines.slice(1, 1 + H).map(clue),
    cols: lines.slice(1 + H, 1 + H + W).map(clue),
  };
}

/**
 * One puzzle's solver. Scratch arrays are allocated once per puzzle and
 * reused by every line solve, so the hot path allocates nothing.
 */
class Solver {
  puz: Puzzle;
  ctx: Ctx;
  maxL: number;
  maxK: number;
  preE: Int32Array;
  preF: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canE: Uint8Array;
  cover: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(puz: Puzzle, ctx: Ctx) {
    this.puz = puz;
    this.ctx = ctx;
    this.maxL = Math.max(puz.W, puz.H);
    let maxK = 0;
    for (const c of puz.rows) maxK = Math.max(maxK, c.length);
    for (const c of puz.cols) maxK = Math.max(maxK, c.length);
    this.maxK = maxK;
    this.preE = new Int32Array(this.maxL + 1);
    this.preF = new Int32Array(this.maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (this.maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (this.maxL + 2));
    this.canE = new Uint8Array(this.maxL);
    this.cover = new Int32Array(this.maxL + 1);
    this.rowBuf = new Int8Array(this.maxL);
    this.rowOut = new Int8Array(this.maxL);
    this.colBuf = new Int8Array(this.maxL);
    this.colOut = new Int8Array(this.maxL);
  }

  /**
   * One line solved exactly: every cell every placement of `clue` consistent
   * with `line` agrees on is written to `out` (UNKNOWN where placements
   * disagree). Answers false when no placement fits the line.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const { preE, preF, fwd, bwd, canE, cover } = this;
    // The DP tables are reused scratch: clear them first. Their boundary
    // cells (fwd[j][0] for j >= 1, bwd[j][L] for j < k) are never written by
    // the recurrences below, so stale values from a previous line would
    // silently over-approximate feasibility and cripple propagation.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
    const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
    // fwd[j][i]: the first j blocks fit in [0, i).
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit in [i, L).
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // canE[c]: some placement leaves cell c empty.
    for (let c = 0; c < L; c++) {
      canE[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canE[c] = 1;
          break;
        }
      }
    }
    // cover: cells some placement fills, as a difference array.
    for (let c = 0; c <= L; c++) cover[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noE(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        cover[s]++;
        cover[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += cover[c];
      const f = run > 0;
      const e = canE[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Line solving to a fixed point on `grid` (changed in place). */
  propagate(
    grid: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): 'solved' | 'stuck' | 'contradiction' | 'over' {
    const { W, H, rows, cols } = this.puz;
    const { ctx, rowBuf, rowOut, colBuf, colOut } = this;
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          rowBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++ctx.work > ctx.limit) return 'over';
        if (!this.solveLine(rowBuf.subarray(0, W), rows[y], rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x];
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          colBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++ctx.work > ctx.limit) return 'over';
        if (!this.solveLine(colBuf.subarray(0, H), cols[x], colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y];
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

  propagateAll(grid: Int8Array): 'solved' | 'stuck' | 'contradiction' | 'over' {
    const rowDirty = new Uint8Array(this.puz.H).fill(1);
    const colDirty = new Uint8Array(this.puz.W).fill(1);
    return this.propagate(grid, rowDirty, colDirty);
  }

  /** Line solving with one cell set, on a copy. */
  trial(grid: Int8Array, cell: number, value: number): { status: string; grid: Int8Array } {
    const g = grid.slice();
    g[cell] = value;
    const rowDirty = new Uint8Array(this.puz.H);
    const colDirty = new Uint8Array(this.puz.W);
    rowDirty[(cell / this.puz.W) | 0] = 1;
    colDirty[cell % this.puz.W] = 1;
    return { status: this.propagate(g, rowDirty, colDirty), grid: g };
  }

  /**
   * Probing: every unknown cell tried filled and empty; a value that
   * contradicts is ruled out, cells both trials agree on are set. Passes
   * repeat while anything moves. This is the strongest pruner here: the
   * search below runs it at every node, which keeps the tree tiny.
   */
  probe(grid: Int8Array): 'solved' | 'stuck' | 'contradiction' | 'over' {
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.ctx.work > this.ctx.limit) return 'over';
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'over' || b.status === 'over') return 'over';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
          continue;
        }
        if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
          continue;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const st = this.propagateAll(grid);
          if (st !== 'stuck') return st;
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  /** The unknown cell to branch on: the first unknown of the line with the fewest unknowns. */
  branchCell(grid: Int8Array): number {
    const { W, H } = this.puz;
    let best = -1;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Number of placements of `clue` consistent with `line`, capped at `cap`
   * (returns `cap` once the true count reaches it). DP over blocks: ways[j][i]
   * counts the first j blocks placed in [0, i). Capping preserves the
   * "at least cap" verdict because every step only adds.
   */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const preF = new Int32Array(L + 1);
    const preE = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
    const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
    const W = L + 1;
    const ways = new Int32Array((k + 1) * W);
    for (let i = 0; i <= L; i++) ways[i] = noF(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? ways[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          const add = j === 1 ? ways[s] : s >= 1 && line[s - 1] !== FILLED ? ways[prev + s - 1] : 0;
          v += add;
        }
        ways[base + i] = v > cap ? cap : v;
      }
    }
    return ways[k * W + L];
  }

  /**
   * All placements of `clue` consistent with `line`, up to `cap` of them,
   * each a full line of FILLED/EMPTY, enumerated leftmost-first.
   */
  enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const preF = new Int32Array(L + 1);
    const preE = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
    const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
    const out: Int8Array[] = [];
    const cur = new Int8Array(L);
    const rec = (j: number, pos: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        if (noF(pos, L)) {
          for (let c = pos; c < L; c++) cur[c] = EMPTY;
          out.push(cur.slice());
        }
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        if (!noF(pos, s)) break;
        if (!noE(s, s + len)) continue;
        for (let c = pos; c < s; c++) cur[c] = EMPTY;
        for (let c = s; c < s + len; c++) cur[c] = FILLED;
        if (s + len === L) {
          rec(j + 1, L);
        } else if (line[s + len] !== FILLED) {
          cur[s + len] = EMPTY;
          rec(j + 1, s + len + 1);
        }
        if (out.length >= cap) return;
      }
    };
    rec(0, 0);
    return out;
  }

  /**
   * The most constrained line (fewest placements, 2..32): its placements.
   * Returns null when no line qualifies, so the caller falls back to
   * branching on a single cell.
   */
  bestLineBranch(grid: Int8Array): { isRow: boolean; index: number; placements: Int8Array[] } | null {
    const CAP = 32;
    const { W, H, rows, cols } = this.puz;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = -1;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        this.rowBuf[x] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      const c = this.countPlacements(this.rowBuf.subarray(0, W), rows[y], CAP + 1);
      if (c >= 2 && c < bestCount) {
        bestCount = c;
        bestIsRow = true;
        bestIndex = y;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        this.colBuf[y] = grid[y * W + x];
        if (grid[y * W + x] === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      const c = this.countPlacements(this.colBuf.subarray(0, H), cols[x], CAP + 1);
      if (c >= 2 && c < bestCount) {
        bestCount = c;
        bestIsRow = false;
        bestIndex = x;
      }
    }
    if (bestIndex < 0 || bestCount > CAP) return null;
    let line: Int8Array;
    let clue: number[];
    if (bestIsRow) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[bestIndex * W + x];
      line = this.rowBuf.subarray(0, W);
      clue = rows[bestIndex];
    } else {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + bestIndex];
      line = this.colBuf.subarray(0, H);
      clue = cols[bestIndex];
    }
    const placements = this.enumPlacements(line, clue, CAP);
    // Count and enumeration must agree; if they ever do not, fall back to
    // cell branching rather than risk skipping a solution.
    if (placements.length !== bestCount) return null;
    return { isRow: bestIsRow, index: bestIndex, placements };
  }

  /** Depth-first search with propagation and probing at every node. */
  dfs(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): boolean {
    let st = this.propagate(grid, rowDirty, colDirty);
    if (st === 'solved') return true;
    if (st !== 'stuck') return false;
    st = this.probe(grid);
    if (st === 'solved') return true;
    if (st !== 'stuck') return false;
    // Branch on a whole line when one has few placements: one placement
    // settles many cells at once and prunes far harder than one cell.
    const lb = this.bestLineBranch(grid);
    if (lb) {
      for (const p of lb.placements) {
        const g = grid.slice();
        const rd = new Uint8Array(this.puz.H);
        const cd = new Uint8Array(this.puz.W);
        if (lb.isRow) {
          for (let x = 0; x < this.puz.W; x++) g[lb.index * this.puz.W + x] = p[x];
          rd[lb.index] = 1;
          cd.fill(1);
        } else {
          for (let y = 0; y < this.puz.H; y++) g[y * this.puz.W + lb.index] = p[y];
          cd[lb.index] = 1;
          rd.fill(1);
        }
        if (this.dfs(g, rd, cd)) {
          grid.set(g);
          return true;
        }
        if (this.ctx.work > this.ctx.limit) return false;
      }
      return false;
    }
    const cell = this.branchCell(grid);
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const rd = new Uint8Array(this.puz.H);
      const cd = new Uint8Array(this.puz.W);
      rd[(cell / this.puz.W) | 0] = 1;
      cd[cell % this.puz.W] = 1;
      if (this.dfs(g, rd, cd)) {
        grid.set(g);
        return true;
      }
      if (this.ctx.work > this.ctx.limit) return false;
    }
    return false;
  }
}

/** Solve one puzzle; returns the grid and whether it was solved. */
function solvePuzzle(puz: Puzzle, ctx: Ctx): { grid: Int8Array; solved: boolean } {
  const s = new Solver(puz, ctx);
  const grid = new Int8Array(puz.W * puz.H);
  const rowDirty = new Uint8Array(puz.H).fill(1);
  const colDirty = new Uint8Array(puz.W).fill(1);
  // dfs propagates and probes at every node, the root included.
  if (s.dfs(grid, rowDirty, colDirty)) return { grid, solved: true };
  return { grid, solved: false };
}

function gridText(puz: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < puz.H; y++) {
    let s = '';
    for (let x = 0; x < puz.W; x++) s += grid[y * puz.W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ctx: Ctx = { work: 0, limit: TOTAL_WORK };
const ids = readdirSync(I).sort();
for (let i = 0; i < ids.length; i++) {
  const id = ids[i];
  const puz = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  // Fair share of the remaining budget for this puzzle; unused work flows on.
  ctx.limit = ctx.work + Math.floor((TOTAL_WORK - ctx.work) / (ids.length - i));
  const before = ctx.work;
  const { grid, solved } = solvePuzzle(puz, ctx);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
  console.error(`${id}: ${puz.W}x${puz.H} ${solved ? 'solved' : 'unsolved'} work=${ctx.work - before} total=${ctx.work}`);
}
console.error(`total work=${ctx.work}`);
