// Nonogram solver — written from scratch for the make.fun
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Method: exact line solving (forward/backward dynamic programming over
// block placements), propagation to a fixed point with a dirty-line queue,
// single-cell probing, then depth-first search that branches on the
// placements of the most constrained line. Fully deterministic: all work
// is budgeted by node/trial counts, never by the wall clock; no randomness,
// no Date, no environment reads.
//
// Reads /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), one run for all 10
// instances. Every instance always gets a valid-format grid, even when
// unsolved (unknown cells written as '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counts of work, never clock): keep a whole 10-puzzle run
// far inside the 60 s wall even on a slow sandbox.
const PROBE_TRIAL_BUDGET = 8000; // trial propagations per puzzle (root probing)
const NODE_PROBE_BUDGET = 5000; // trial propagations per puzzle (node probing)
const DFS_NODE_BUDGET_SMALL = 50000; // search nodes, small puzzles (<=1000 cells)
const DFS_NODE_BUDGET_BIG = 1500; // search nodes, larger puzzles (finisher only)
const DFS_GUIDE_COST_MAX = 15; // larger puzzles: run DFS only if SA got this close
const PLACEMENT_CAP = 64; // a branch line may have at most this many placements
const SA_FLIPS_PER_CELL = 300; // SA flips per puzzle cell, capped below
const SA_FLIP_CAP = 200000; // max SA flips per puzzle
const SA_ROUND_FLIPS = 120000; // flips per SA round (temperature schedule)

// mulberry32 seeded PRNG: deterministic, no clock, no Math.random.
function makeRng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// Exact line solver over reusable scratch buffers. `line` holds the
// current cells (UNKNOWN/FILLED/EMPTY), `clue` the block lengths. Writes
// deductions into `out` (0 = no deduction, else FILLED/EMPTY) and returns
// the number of deductions, or -1 on contradiction.
class LineSolver {
  constructor(maxL, maxK) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.prefE = new Int32Array(maxL + 1);
    this.prefF = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.cnt = new Uint32Array((maxK + 1) * (maxL + 1));
    this.errDp = new Int32Array((maxK + 1) * (maxL + 1));
  }

  // Minimum flips to make `line` (0 empty / 1 filled, length L) match
  // `clue`. 0 exactly when the line already satisfies its clue. Used
  // as the simulated-annealing cost: sum of line errors over rows and
  // columns. Pure DP over block placements; reuses prefE/prefF scratch.
  lineError(line, L, clue) {
    const k = clue.length;
    const W = L + 1;
    const INF = 1e9;
    const { prefE, errDp } = this;
    for (let i = 0; i < L; i++) prefE[i + 1] = prefE[i] + line[i];
    prefE[0] = 0;
    for (let i = 0; i <= L; i++) errDp[i] = prefE[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      errDp[base] = INF;
      for (let i = 1; i <= L; i++) {
        let best = errDp[base + i - 1] + line[i - 1];
        const s = i - len;
        if (s >= 0) {
          const fillCost = len - (prefE[i] - prefE[s]);
          let c = INF;
          if (j === 1) c = prefE[s] + fillCost;
          else if (s >= 1) c = errDp[prev + s - 1] + line[s - 1] + fillCost;
          if (c < best) best = c;
        }
        errDp[base + i] = best;
      }
    }
    return errDp[k * W + L];
  }

  // fwd[j][i]: blocks 0..j-1 fit inside [0, i).
  // bwd[j][i]: blocks j..k-1 fit inside [i, L).
  solve(line, L, clue, out) {
    const k = clue.length;
    const { fwd, bwd, prefE, prefF, canEmpty, fillMark } = this;
    const W = L + 1;
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
    const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = line[i - 1] !== FILLED && fwd[base + i - 1] === 1;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return -1;
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    for (let i = 0; i < L; i++) {
      canEmpty[i] = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + i] === 1 && bwd[j * W + i + 1] === 1) {
          canEmpty[i] = 1;
          break;
        }
      }
    }
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let n = 0;
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += fillMark[i];
      const canFill = run > 0;
      const ce = canEmpty[i] === 1;
      const v = line[i];
      if (v === UNKNOWN) {
        if (canFill && !ce) {
          out[i] = FILLED;
          n++;
        } else if (ce && !canFill) {
          out[i] = EMPTY;
          n++;
        } else if (!canFill && !ce) {
          return -1;
        } else {
          out[i] = 0;
        }
      } else if (v === FILLED) {
        if (!canFill) return -1;
        out[i] = 0;
      } else {
        if (!ce) return -1;
        out[i] = 0;
      }
    }
    return n;
  }

  // Number of placements of `clue` consistent with `line`, capped at cap+1.
  countPlacements(line, L, clue, cap) {
    const k = clue.length;
    const { cnt, prefE, prefF } = this;
    const W = L + 1;
    for (let i = 0; i < L; i++) {
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
    const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
    const limit = cap + 1;
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let total = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          let add = 0;
          if (j === 1) add = noFilled(0, s) ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED) add = cnt[prev + s - 1];
          total += add;
        }
        cnt[base + i] = total > limit ? limit : total;
      }
    }
    return cnt[k * W + L];
  }

  // Enumerate every placement (list of block start positions) of `clue`
  // consistent with `line`. Call only when countPlacements returned a
  // small number. Deterministic order. Rebuilds the count table for this
  // line first, since the shared scratch may hold another line's table.
  enumeratePlacements(line, L, clue) {
    const k = clue.length;
    this.countPlacements(line, L, clue, 1 << 30);
    const { cnt, prefE, prefF } = this;
    const W = L + 1;
    const noEmpty = (a, b) => prefE[b] - prefE[a] === 0;
    const noFilled = (a, b) => prefF[b] - prefF[a] === 0;
    const out = [];
    const acc = new Int32Array(k);
    const rec = (j, i) => {
      if (j === 0) {
        if (noFilled(0, i)) out.push(Array.from(acc));
        return;
      }
      if (i <= 0) return;
      // Cell i-1 empty: block j-1 ends before i.
      if (line[i - 1] !== FILLED && cnt[j * W + i - 1] > 0) rec(j, i - 1);
      // Block j-1 ends exactly at i.
      const len = clue[j - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        let ok = false;
        if (j === 1) ok = noFilled(0, s);
        else if (s >= 1 && line[s - 1] !== FILLED) ok = cnt[(j - 1) * W + s - 1] > 0;
        if (ok) {
          acc[j - 1] = s;
          rec(j - 1, s - 1 >= 0 ? s - 1 : 0);
          // Note: rec's i for j-1 blocks is s-1 (separator cell), or 0.
        }
      }
    };
    rec(k, L);
    return out;
  }
}

class Puzzle {
  constructor(p, ordinal) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.grid = new Int8Array(this.W * this.H);
    // Deterministic seed from the puzzle's place in the run and size.
    this.seed =
      (0x13579bdf ^ Math.imul(ordinal + 1, 0x9e3779b9) ^ Math.imul(this.W, 1000003) ^ Math.imul(this.H, 9176)) >>> 0;
    this.guide = null; // best SA grid (0/1), or null before SA runs
    this.guideCost = Infinity;
    this.nodeBudget = DFS_NODE_BUDGET_SMALL;
    // Root probing learns almost nothing on large puzzles and each
    // trial costs a clone + propagation, so cap it there.
    this.probeBudget = this.W * this.H <= 1000 ? PROBE_TRIAL_BUDGET : 500;
    const maxL = Math.max(this.W, this.H);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(maxL, maxK);
    this.rowBuf = new Int8Array(maxL);
    this.colBuf = new Int8Array(maxL);
    this.outBuf = new Int8Array(maxL);
    this.dirtyR = new Uint8Array(this.H);
    this.dirtyC = new Uint8Array(this.W);
    this.inQueue = new Uint8Array(this.H + this.W);
    // Plain array queue: total pushes during one propagation can exceed
    // H+W (every deduction re-queues a perpendicular line), so a fixed
    // typed array would silently drop entries.
    this.queue = [];
    this.probeTrials = 0;
    this.nodeProbeTrials = 0;
    this.nodes = 0;
  }

  clone() {
    const q = Object.create(Puzzle.prototype);
    q.W = this.W;
    q.H = this.H;
    q.rows = this.rows;
    q.cols = this.cols;
    q.grid = this.grid.slice();
    q.seed = this.seed;
    q.guide = this.guide;
    q.guideCost = this.guideCost;
    q.nodeBudget = this.nodeBudget;
    q.probeBudget = this.probeBudget;
    q.ls = this.ls;
    q.rowBuf = new Int8Array(this.rowBuf.length);
    q.colBuf = new Int8Array(this.colBuf.length);
    q.outBuf = new Int8Array(this.outBuf.length);
    q.dirtyR = new Uint8Array(this.H);
    q.dirtyC = new Uint8Array(this.W);
    q.inQueue = new Uint8Array(this.H + this.W);
    q.queue = [];
    q.probeTrials = this.probeTrials;
    q.nodeProbeTrials = this.nodeProbeTrials;
    q.nodes = this.nodes;
    return q;
  }

  pushLine(idx) {
    if (this.inQueue[idx]) return;
    this.inQueue[idx] = 1;
    this.queue.push(idx);
  }

  markAllDirty() {
    this.qhead = 0;
    this.queue.length = 0;
    this.inQueue.fill(0);
    for (let y = 0; y < this.H; y++) this.pushLine(y);
    for (let x = 0; x < this.W; x++) this.pushLine(this.H + x);
  }

  // Propagate line solving to a fixed point. Returns false on contradiction.
  propagate() {
    this.markAllDirty();
    return this.drainQueue();
  }

  drainQueue() {
    const { W, H, grid, ls } = this;
    while (this.qhead < this.queue.length) {
      const idx = this.queue[this.qhead++];
      this.inQueue[idx] = 0;
      if (idx < H) {
        const y = idx;
        const base = y * W;
        this.rowBuf.set(grid.subarray(base, base + W));
        const n = ls.solve(this.rowBuf, W, this.rows[y], this.outBuf);
        if (n < 0) return false;
        for (let x = 0; x < W; x++) {
          const d = this.outBuf[x];
          if (d !== 0 && grid[base + x] === UNKNOWN) {
            grid[base + x] = d;
            if (!this.dirtyC[x]) {
              this.dirtyC[x] = 1;
              this.pushLine(H + x);
            }
          }
        }
      } else {
        const x = idx - H;
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
        const n = ls.solve(this.colBuf, H, this.cols[x], this.outBuf);
        if (n < 0) return false;
        for (let y = 0; y < H; y++) {
          const d = this.outBuf[y];
          if (d !== 0 && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = d;
            if (!this.dirtyR[y]) {
              this.dirtyR[y] = 1;
              this.pushLine(y);
            }
          }
        }
      }
      // Clear the dirty marks of the line just processed so a later
      // change can re-queue it; perpendicular marks are set above.
      if (idx < H) this.dirtyR[idx] = 0;
      else this.dirtyC[idx - H] = 0;
    }
    return true;
  }

  solved() {
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) return false;
    return true;
  }

  // Try setting cell idx to val, propagate in a copy. Returns the child
  // puzzle on success, null on contradiction.
  trial(idx, val) {
    const child = this.clone();
    child.grid[idx] = val;
    child.probeTrials = this.probeTrials;
    // Seed the queue with just the two lines through the cell.
    child.qhead = 0;
    child.queue.length = 0;
    child.inQueue.fill(0);
    child.dirtyR.fill(0);
    child.dirtyC.fill(0);
    const y = Math.floor(idx / this.W);
    const x = idx % this.W;
    child.pushLine(y);
    child.pushLine(this.H + x);
    if (!child.drainQueue()) return null;
    return child;
  }

  // Single-cell probing: a value that contradicts is ruled out.
  // Returns 'solved', 'contradiction', or 'stuck'. Cells are tried in
  // order of how constrained their lines are (fewest placements first),
  // so the trial budget is spent where it can learn the most.
  probe() {
    const n = this.W * this.H;
    for (let pass = 0; pass < 8; pass++) {
      const rowC = new Int32Array(this.H);
      const colC = new Int32Array(this.W);
      for (let y = 0; y < this.H; y++) {
        this.rowBuf.set(this.grid.subarray(y * this.W, (y + 1) * this.W));
        rowC[y] = this.ls.countPlacements(this.rowBuf, this.W, this.rows[y], 1 << 20);
      }
      for (let x = 0; x < this.W; x++) {
        for (let y = 0; y < this.H; y++) this.colBuf[y] = this.grid[y * this.W + x];
        colC[x] = this.ls.countPlacements(this.colBuf, this.H, this.cols[x], 1 << 20);
      }
      const order = [];
      for (let idx = 0; idx < n; idx++) if (this.grid[idx] === UNKNOWN) order.push(idx);
      const W = this.W;
      order.sort((a, b) => {
        const sa = rowC[(a / W) | 0] + colC[a % W];
        const sb = rowC[(b / W) | 0] + colC[b % W];
        return sa - sb || a - b;
      });
      let changed = false;
      for (const idx of order) {
        if (this.grid[idx] !== UNKNOWN) continue;
        if (this.probeTrials >= this.probeBudget) return 'stuck';
        const learned = this.probeCell(idx, 'root');
        if (learned === 'solved') return 'solved';
        if (learned === 'contradiction') return 'contradiction';
        if (learned === 'changed') changed = true;
      }
      if (!changed) break;
    }
    return 'stuck';
  }

  // Probe one cell: try both values; a contradicting value proves the
  // other. Returns 'solved' / 'contradiction' / 'changed' / 'stuck'.
  // `which` selects the trial budget ('root' or 'node').
  probeCell(idx, which) {
    let learned = 0;
    // Try the SA guide's value first when one exists.
    const guideVal = this.guide ? this.guide[idx] : 1;
    const order = guideVal === 1 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const val of order) {
      if (which === 'root') {
        if (this.probeTrials >= this.probeBudget) return 'stuck';
        this.probeTrials++;
      } else {
        if (this.nodeProbeTrials >= NODE_PROBE_BUDGET) return 'stuck';
        this.nodeProbeTrials++;
      }
      const child = this.trial(idx, val);
      if (child === null) {
        learned = val === FILLED ? EMPTY : FILLED;
        break;
      }
      if (child.solved()) {
        this.grid.set(child.grid);
        return 'solved';
      }
    }
    if (learned !== 0) {
      this.grid[idx] = learned;
      const y = Math.floor(idx / this.W);
      const x = idx % this.W;
      this.qhead = 0;
      this.queue.length = 0;
      this.inQueue.fill(0);
      this.dirtyR.fill(0);
      this.dirtyC.fill(0);
      this.pushLine(y);
      this.pushLine(this.H + x);
      if (!this.drainQueue()) return 'contradiction';
      return 'changed';
    }
    return 'stuck';
  }

  // Probe the unknown cells of one line (used inside search nodes).
  // Returns 'solved' / 'contradiction' / 'changed' / 'stuck'.
  probeLine(idx, isRow, maxTrials) {
    let used = 0;
    let changed = false;
    const cells = [];
    if (isRow) {
      const base = idx * this.W;
      for (let x = 0; x < this.W; x++) if (this.grid[base + x] === UNKNOWN) cells.push(base + x);
    } else {
      for (let y = 0; y < this.H; y++) if (this.grid[y * this.W + idx] === UNKNOWN) cells.push(y * this.W + idx);
    }
    for (const cell of cells) {
      if (this.grid[cell] !== UNKNOWN) continue;
      if (used >= maxTrials) break;
      const before = this.nodeProbeTrials;
      const r = this.probeCell(cell, 'node');
      used += this.nodeProbeTrials - before;
      if (r === 'solved') return 'solved';
      if (r === 'contradiction') return 'contradiction';
      if (r === 'changed') changed = true;
    }
    return changed ? 'changed' : 'stuck';
  }

  // Depth-first search branching on the placements of the most
  // constrained line. Call only when the grid is already propagated to
  // a fixed point; child nodes drain only from the lines a placement
  // touches, which keeps the invariant. Returns true when solved
  // (grid updated in place).
  dfs() {
    if (this.solved()) return true;
    if (this.nodes >= this.nodeBudget) return false;
    this.nodes++;
    // Pick the line with the fewest placements (>1), rows and
    // columns together. 2 is the smallest possible count above 1.
    // Counts are capped high here so the minimum is meaningful even
    // when every line has more than PLACEMENT_CAP placements.
    let bestIdx = -1;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestLen = 0;
    for (let y = 0; y < this.H && bestCount > 2; y++) {
      const base = y * this.W;
      this.rowBuf.set(this.grid.subarray(base, base + this.W));
      let unknowns = 0;
      for (let x = 0; x < this.W; x++) if (this.rowBuf[x] === UNKNOWN) unknowns++;
      if (unknowns === 0) continue;
      const c = this.ls.countPlacements(this.rowBuf, this.W, this.rows[y], 1 << 20);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestIdx = y;
        bestIsRow = true;
        bestLen = this.W;
      }
    }
    for (let x = 0; x < this.W && bestCount > 2; x++) {
      for (let y = 0; y < this.H; y++) this.colBuf[y] = this.grid[y * this.W + x];
      let unknowns = 0;
      for (let y = 0; y < this.H; y++) if (this.colBuf[y] === UNKNOWN) unknowns++;
      if (unknowns === 0) continue;
      const c = this.ls.countPlacements(this.colBuf, this.H, this.cols[x], 1 << 20);
      if (c > 1 && c < bestCount) {
        bestCount = c;
        bestIdx = x;
        bestIsRow = false;
        bestLen = this.H;
      }
    }
    if (bestIdx === -1 || bestCount > PLACEMENT_CAP) {
      // No line with few placements: probe the most constrained line's
      // cells, and if that learns nothing, branch on a single cell.
      if (bestIdx !== -1) {
        const r = this.probeLine(bestIdx, bestIsRow, 200);
        if (r === 'solved') return true;
        if (r === 'contradiction') return false;
        if (r === 'changed') return this.dfs();
      }
      let cell = -1;
      if (bestIdx !== -1) {
        if (bestIsRow) {
          const base = bestIdx * this.W;
          for (let x = 0; x < this.W; x++) {
            if (this.grid[base + x] === UNKNOWN) {
              cell = base + x;
              break;
            }
          }
        } else {
          for (let y = 0; y < this.H; y++) {
            if (this.grid[y * this.W + bestIdx] === UNKNOWN) {
              cell = y * this.W + bestIdx;
              break;
            }
          }
        }
      }
      if (cell === -1) {
        for (let i = 0; i < this.grid.length; i++) {
          if (this.grid[i] === UNKNOWN) {
            cell = i;
            break;
          }
        }
      }
      if (cell === -1) return this.solved();
      this.nodes++;
      // Try the SA guide's value for this cell first.
      const guideVal = this.guide ? this.guide[cell] : 1;
      const order = guideVal === 1 ? [FILLED, EMPTY] : [EMPTY, FILLED];
      for (const val of order) {
        const child = this.trial(cell, val);
        if (child === null) continue;
        child.nodes = this.nodes;
        if (child.dfs()) {
          this.grid.set(child.grid);
          this.nodes = child.nodes;
          return true;
        }
        this.nodes = Math.max(this.nodes, child.nodes);
        if (this.nodes >= this.nodeBudget) return false;
      }
      return false;
    }
    // Enumerate the chosen line's placements.
    let lineBuf;
    if (bestIsRow) {
      const base = bestIdx * this.W;
      this.rowBuf.set(this.grid.subarray(base, base + this.W));
      lineBuf = this.rowBuf;
    } else {
      for (let y = 0; y < this.H; y++) this.colBuf[y] = this.grid[y * this.W + bestIdx];
      lineBuf = this.colBuf;
    }
    const clue = bestIsRow ? this.rows[bestIdx] : this.cols[bestIdx];
    const placements = this.ls.enumeratePlacements(lineBuf, bestLen, clue);
    if (this.guide) {
      // Try placements agreeing most with the SA guide first.
      const scored = placements.map((starts, i) => {
        let agree = 0;
        const mark = new Uint8Array(bestLen);
        for (let j = 0; j < starts.length; j++) {
          for (let t = 0; t < clue[j]; t++) mark[starts[j] + t] = 1;
        }
        for (let c = 0; c < bestLen; c++) {
          const gv = bestIsRow
            ? this.guide[bestIdx * this.W + c]
            : this.guide[c * this.W + bestIdx];
          if (mark[c] === gv) agree++;
        }
        return { starts, agree, i };
      });
      scored.sort((a, b) => b.agree - a.agree || a.i - b.i);
      placements.length = 0;
      for (const s of scored) placements.push(s.starts);
    }
    for (const starts of placements) {
      const child = this.clone();
      child.nodes = this.nodes;
      // Apply the placement: blocks filled, everything else empty.
      // The placement writes the whole line directly, so seed the
      // queue with every perpendicular line (each one changed).
      child.qhead = 0;
      child.queue.length = 0;
      child.inQueue.fill(0);
      child.dirtyR.fill(0);
      child.dirtyC.fill(0);
      if (bestIsRow) {
        const base = bestIdx * this.W;
        for (let x = 0; x < this.W; x++) child.grid[base + x] = EMPTY;
        for (let j = 0; j < starts.length; j++) {
          for (let t = 0; t < clue[j]; t++) child.grid[base + starts[j] + t] = FILLED;
        }
        for (let x = 0; x < this.W; x++) child.pushLine(this.H + x);
      } else {
        for (let y = 0; y < this.H; y++) child.grid[y * this.W + bestIdx] = EMPTY;
        for (let j = 0; j < starts.length; j++) {
          for (let t = 0; t < clue[j]; t++) child.grid[(starts[j] + t) * this.W + bestIdx] = FILLED;
        }
        for (let y = 0; y < this.H; y++) child.pushLine(y);
      }
      if (child.drainQueue() && child.dfs()) {
        this.grid.set(child.grid);
        this.nodes = child.nodes;
        return true;
      }
      this.nodes = Math.max(this.nodes, child.nodes);
      if (this.nodes >= this.nodeBudget) return false;
    }
    return false;
  }

  solve() {
    if (!this.propagate()) return false;
    if (this.solved()) return true;
    const r = this.probe();
    if (r === 'solved') return true;
    if (r === 'contradiction') return false;
    if (this.solved()) return true;
    // Simulated annealing: may solve outright, and always leaves a
    // guide grid that orders the exact search below.
    if (this.saSolve()) return true;
    if (this.solved()) return true;
    // Depth-first search is the finisher: small puzzles get a large
    // budget (it solves them), larger ones only a small one, and only
    // when SA got close -- otherwise it thrashes and blows the wall.
    this.nodeBudget = this.W * this.H <= 1000 ? DFS_NODE_BUDGET_SMALL : DFS_NODE_BUDGET_BIG;
    if (this.W * this.H > 1000 && this.guideCost > DFS_GUIDE_COST_MAX) return false;
    return this.dfs();
  }

  // Deterministic simulated annealing over single-cell flips, cost =
  // sum of min-flips line errors. Cells already fixed by exact solving
  // are frozen. Returns true when a valid grid is found (adopted into
  // this.grid); otherwise keeps the best grid as the search guide.
  saSolve() {
    const { W, H, ls } = this;
    const n = W * H;
    const rand = makeRng(this.seed);
    const sa = new Uint8Array(n);
    const frozen = new Uint8Array(n);
    for (let i = 0; i < n; i++) frozen[i] = this.grid[i] === UNKNOWN ? 0 : 1;
    const rowErr = new Int32Array(H);
    const colErr = new Int32Array(W);
    const rowError = (y) => {
      this.rowBuf.set(sa.subarray(y * W, (y + 1) * W));
      return ls.lineError(this.rowBuf, W, this.rows[y]);
    };
    const colError = (x) => {
      for (let y = 0; y < H; y++) this.colBuf[y] = sa[y * W + x];
      return ls.lineError(this.colBuf, H, this.cols[x]);
    };
    // SA only ever solves small puzzles (medium/large ones plateau
    // far from 0 even with millions of flips), so give large puzzles
    // just a lottery ticket and keep the wall safe.
    const totalFlips =
      n <= 1000 ? Math.min(SA_FLIP_CAP, n * SA_FLIPS_PER_CELL) : 60000;
    const rounds = Math.max(1, Math.ceil(totalFlips / SA_ROUND_FLIPS));
    const perRound = Math.ceil(totalFlips / rounds);
    const T0 = 1.5;
    const T1 = 0.02;
    const logRatio = Math.log(T1 / T0);
    let bestCost = Infinity;
    let bestGrid = null;
    for (let round = 0; round < rounds; round++) {
      for (let i = 0; i < n; i++) {
        sa[i] = frozen[i] ? (this.grid[i] === FILLED ? 1 : 0) : rand() < 0.5 ? 1 : 0;
      }
      let total = 0;
      for (let y = 0; y < H; y++) {
        rowErr[y] = rowError(y);
        total += rowErr[y];
      }
      for (let x = 0; x < W; x++) {
        colErr[x] = colError(x);
        total += colErr[x];
      }
      for (let f = 0; f < perRound; f++) {
        if (total === 0) {
          for (let i = 0; i < n; i++) this.grid[i] = sa[i] === 1 ? FILLED : EMPTY;
          this.guide = sa.slice();
          this.guideCost = 0;
          return true;
        }
        const T = T0 * Math.exp((logRatio * f) / perRound);
        let idx = -1;
        for (let t = 0; t < 20; t++) {
          const li = (rand() * (H + W)) | 0;
          if (li < H) {
            if (rowErr[li] > 0) {
              const c = li * W + ((rand() * W) | 0);
              if (!frozen[c]) {
                idx = c;
                break;
              }
            }
          } else if (colErr[li - H] > 0) {
            const c = ((rand() * H) | 0) * W + (li - H);
            if (!frozen[c]) {
              idx = c;
              break;
            }
          }
        }
        if (idx < 0) idx = (rand() * n) | 0;
        if (frozen[idx]) continue;
        const y = (idx / W) | 0;
        const x = idx % W;
        sa[idx] ^= 1;
        const nr = rowError(y);
        const nc = colError(x);
        const delta = nr + nc - rowErr[y] - colErr[x];
        if (delta <= 0 || rand() < Math.exp(-delta / T)) {
          rowErr[y] = nr;
          colErr[x] = nc;
          total += delta;
        } else {
          sa[idx] ^= 1;
        }
      }
      if (total < bestCost) {
        bestCost = total;
        bestGrid = sa.slice();
      }
    }
    this.guide = bestGrid;
    this.guideCost = bestCost;
    return false;
  }

  toText() {
    const lines = [];
    for (let y = 0; y < this.H; y++) {
      let s = '';
      for (let x = 0; x < this.W; x++) s += this.grid[y * this.W + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    return lines.join('\n') + '\n';
  }
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
for (let k = 0; k < ids.length; k++) {
  const id = ids[k];
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const puzzle = new Puzzle(p, k);
  puzzle.solve();
  if (process.env.MAKEFUN_DEBUG) {
    console.error(
      id,
      puzzle.solved() ? 'SOLVED' : 'UNSOLVED',
      'probeTrials=' + puzzle.probeTrials,
      'nodes=' + puzzle.nodes +
      ' guideCost=' + puzzle.guideCost +
      ' unknown=' + puzzle.grid.reduce((a, v) => a + (v === 0 ? 1 : 0), 0),
    );
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), puzzle.toText());
}
