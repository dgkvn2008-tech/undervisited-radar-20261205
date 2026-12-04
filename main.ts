// Undervisited Radar: ranks eligible games by fitted breakout probability.
import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

type Game = {
  id: string; visits: number; favorites: number; avg_session_min: number;
  days_since_release: number; daily_visits: number[];
};

const median = (a: number[]) => {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
const slope = (a: number[]) => {
  // least-squares slope of log(1+x) per day
  const n = a.length;
  if (n < 2) return 0;
  const y = a.map((v) => Math.log1p(v)), xm = (n - 1) / 2, ym = mean(y);
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (i - xm) * (y[i] - ym); den += (i - xm) ** 2; }
  return num / den;
};

// Platform drift per week: median log growth of established games.
export function drift(games: Game[]): number {
  const r: number[] = [];
  for (const g of games) {
    if (g.visits < 25000 || g.days_since_release <= 30) continue;
    const d = g.daily_visits, h = d.length >> 1;
    const a = mean(d.slice(0, h)), b = mean(d.slice(d.length - h));
    if (a > 0 && b > 0) r.push(Math.log(b / a) * (7 / h));
  }
  return r.length ? median(r) : 0;
}

// Days since release inside the window; drop pre-release zeros.
function live(g: Game): number[] {
  const d = g.daily_visits;
  const start = Math.max(0, d.length - g.days_since_release);
  return d.slice(start);
}

// Cut series at first one-day spike (> SPIKE x median of the 3 days before).
const SPIKE = 2.5;
export function cut(s: number[]): number[] {
  for (let i = 3; i < s.length; i++) {
    const m = median(s.slice(i - 3, i));
    if (m >= 5 && s[i] > SPIKE * m) return s.slice(0, i);
  }
  return s;
}

export function features(g: Game, dr: number): number[] {
  const full = live(g), s = cut(full);
  const need = Math.max(1, (100000 - g.visits) / 30);
  const level = mean(s.slice(-3));
  const last = full[full.length - 1], prev = full.length > 1 ? full[full.length - 2] : last;
  const med = median(full);
  // Slopes over fewer than 5 days are noise; new launches get 0 and the flag.
  const s7 = s.length >= 5 ? slope(s.slice(-7)) : 0, sa = s.length >= 5 ? slope(s) : 0;
  // Projected 30-day visits if the whole-history growth rate holds (capped).
  const gr = Math.max(-0.1, Math.min(0.12, sa));
  let proj = 0;
  for (let t = 1; t <= 30; t++) proj += level * Math.exp(gr * (t + 1));
  return [
    Math.log((level + 1) / need),
    s7,
    sa,
    Math.log((proj + 1) / (need * 30)),
    Math.log((Math.max(...full) + 1) / (med + 1)),
    Math.log((last + 1) / (prev + 1)),
    Math.log((g.favorites + 1) / (g.visits + 1)),
    Math.log(g.avg_session_min + 0.5),
    full.length <= 3 ? 1 : 0,
    dr,
    s.length < full.length ? 1 : 0,
  ];
}

// Fitted by tools/train.ts on the 12 practice snapshots (standardised inputs).
const W = {
  mu: [-3.4614, 0.0015, 0.0007, -3.4064, 0.6673, 0.0283, -3.0913, 2.5105, 0.0955, -0.0006, 0.1088],
  sd: [1.4938, 0.068, 0.063, 1.8448, 0.8018, 0.4881, 0.5831, 0.5864, 0.2939, 0.1311, 0.3114],
  w: [0.3986, 0.2595, 0.3247, 0.4427, -0.0478, 0.0338, 0.2484, 0.1974, 0.141, 0.3177, 0.0342],
  b: -4.3987,
};

export function prob(x: number[], m = W): number {
  let z = m.b;
  for (let i = 0; i < x.length; i++) z += m.w[i] * (x[i] - m.mu[i]) / m.sd[i];
  return 1 / (1 + Math.exp(-z));
}

// NDCG-style score from the rules.
export function score(picks: boolean[], nBreak: number): number {
  const n = Math.max(picks.length, Math.min(nBreak, 10));
  if (n === 0) return 1;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) den += 1 / Math.log2(i + 2);
  picks.forEach((hit, i) => { if (hit) num += 1 / Math.log2(i + 2); });
  return num / den;
}

function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ps: every eligible game's probability, sorted descending.
// Choose list length 1..10 maximising expected test points by Monte Carlo,
// conditioned on at least one breakout.
export function chooseK(ps: number[], sims = 4000): number {
  const r = rng(12345), pts = new Array(11).fill(0);
  for (let t = 0; t < sims; t++) {
    const hit = ps.map((p) => r() < p);
    const nb = hit.filter(Boolean).length;
    for (let k = 0; k <= 10; k++) {
      if (nb === 0) continue; // drift gate already ruled out an empty week
      const sc = score(hit.slice(0, k), nb);
      pts[k] += 2 * ((sc >= 0.2 ? 1 : 0) + (sc >= 0.4 ? 1 : 0) + (sc >= 0.6 ? 1 : 0));
    }
  }
  let best = 1;
  for (let k = 2; k <= 10; k++) if (pts[k] > pts[best] + 1e-9) best = k;
  return best;
}

export const DRIFT_EMPTY = -0.11, DRIFT_VIRAL = 0.1;
const QUIET_NORMAL = -0.01;
const N_QUIET = 3, N_NORMAL = 6; // mid-range breakout counts of quiet and normal weeks

export function rank(snap: { games: Game[] }, m = W): string[] {
  const dr = drift(snap.games);
  const elig = snap.games.filter((g) => g.visits < 25000);
  const sc = elig.map((g) => ({ id: g.id, p: prob(features(g, dr), m) }))
    .sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  // Platform-level gates; the example has no established games (drift 0).
  if (dr < DRIFT_EMPTY) return [];
  if (dr > DRIFT_VIRAL) return sc.slice(0, 10).map((x) => x.id);
  // Shift logits so expected breakouts match the week kind the drift suggests.
  const target = Math.min(dr < QUIET_NORMAL ? N_QUIET : N_NORMAL, sc.length);
  const lg = sc.map((x) => Math.log(x.p / (1 - x.p)));
  const sum = (c: number) => lg.reduce((s, l) => s + 1 / (1 + Math.exp(-l - c)), 0);
  let lo = -20, hi = 20;
  for (let i = 0; i < 60; i++) { const c = (lo + hi) / 2; if (sum(c) < target) lo = c; else hi = c; }
  const all = lg.map((l) => 1 / (1 + Math.exp(-l - lo)));
  return sc.slice(0, chooseK(all)).map((x) => x.id);
}

if (process.argv[1]?.endsWith("main.ts")) {
  const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  mkdirSync(outDir, { recursive: true });
  for (const f of readdirSync(inDir)) {
    if (!f.endsWith(".in")) continue;
    let ranked: string[] = [];
    try { ranked = rank(JSON.parse(readFileSync(join(inDir, f), "utf8"))); } catch {}
    writeFileSync(join(outDir, f.slice(0, -3) + ".out"), JSON.stringify({ ranked }) + "\n");
  }
}
