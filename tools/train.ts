// Fit logistic weights on the kit's practice snapshots; prints LOSO CV and weights.
// Usage: node tools/train.ts <kit>/examples/reference
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { drift, features, rank, score } from "../main.ts";

const dir = process.argv[2];
const L2 = Number(process.env.L2 ?? 0.03);
const snaps = Array.from({ length: 12 }, (_, i) => `p${String(i + 1).padStart(2, "0")}`).map((id) => {
  const snap = JSON.parse(readFileSync(join(dir, id + ".in"), "utf8"));
  const ref = JSON.parse(readFileSync(join(dir, id + ".out"), "utf8"));
  const dr = drift(snap.games);
  const T = new Set<string>(ref.breakouts);
  const rows = snap.games.filter((g: any) => g.visits < 25000)
    .map((g: any) => ({ x: features(g, dr), y: T.has(g.id) ? 1 : 0 }));
  return { id, snap, T, dr, rows };
});

function fit(rows: { x: number[]; y: number }[]) {
  const d = rows[0].x.length;
  const mu = Array.from({ length: d }, (_, j) => rows.reduce((s, r) => s + r.x[j], 0) / rows.length);
  const sd = mu.map((m, j) => Math.sqrt(rows.reduce((s, r) => s + (r.x[j] - m) ** 2, 0) / rows.length) || 1);
  const X = rows.map((r) => r.x.map((v, j) => (v - mu[j]) / sd[j]));
  const w = new Array(d).fill(0); let b = 0;
  // Newton-free: plain full-batch gradient descent, enough for ~3k rows x 10 dims.
  for (let it = 0; it < 3000; it++) {
    const gw = new Array(d).fill(0); let gb = 0;
    X.forEach((x, i) => {
      let z = b; for (let j = 0; j < d; j++) z += w[j] * x[j];
      const e = 1 / (1 + Math.exp(-z)) - rows[i].y;
      for (let j = 0; j < d; j++) gw[j] += e * x[j];
      gb += e;
    });
    for (let j = 0; j < d; j++) w[j] -= 0.5 * (gw[j] / X.length + L2 * w[j]);
    b -= 0.5 * gb / X.length;
  }
  return { mu, sd, w, b };
}

const evalSnap = (s: (typeof snaps)[0], m: any) => {
  const r = rank(s.snap, m);
  return score(r.map((id) => s.T.has(id)), s.T.size);
};

let pass = 0, pts = 0;
for (const s of snaps) {
  const m = fit(snaps.filter((o) => o !== s).flatMap((o) => o.rows));
  const sc = evalSnap(s, m), r = rank(s.snap, m);
  if (sc >= 0.4) pass++;
  pts += s.T.size ? 2 * [0.2, 0.4, 0.6].filter((b) => sc >= b).length : sc === 1 ? 5 : 0;
  console.error(`${s.id} drift=${s.dr.toFixed(3)} nb=${s.T.size} k=${r.length} score=${sc.toFixed(3)}`);
}
const m = fit(snaps.flatMap((o) => o.rows));
console.error(`LOSO pass@0.4 ${pass}/12, bar-points ${pts}/${9 * 6 + 3 * 5}; in-sample ${snaps.filter((s) => evalSnap(s, m) >= 0.4).length}/12`);
const r4 = (a: number[]) => a.map((v) => +v.toFixed(4));
console.log(JSON.stringify({ mu: r4(m.mu), sd: r4(m.sd), w: r4(m.w), b: +m.b.toFixed(4) }));
