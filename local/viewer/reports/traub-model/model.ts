/** 電位で動く 8 個のゲート。AHP ゲート q は Ca 濃度で動くので含めない。 */
export type Gate = 'm' | 'h' | 'n' | 'a' | 'b' | 's' | 'r' | 'c';
export type Point = { x: number; y: number };
/** 開く速さ α と閉じる速さ β（1/ms）。 */
export type Rates = { alpha: number; beta: number };
/** 図の一本の線。ラベルはゲートの名前。 */
export type Trace = { label: string; points: Point[] };

export const GATES: Gate[] = ['m', 'h', 'n', 'a', 'b', 's', 'r', 'c'];
/** 相対電位 u = V + 60（「電位の目盛り」）。 */
export const REST = -60;

/** L(z) = z/(e^z − 1)、L(0) = 1（「Na と K のレート」）。0 の近くは展開 1 − z/2 を返す。 */
export function lFunction(z: number): number {
  if (Math.abs(z) < 1e-9) return 1 - z / 2;
  return z / (Math.exp(z) - 1);
}

/** Na の m,h と K の n,a,b のレート（原著表1,2）。 */
export function fastRates(gate: Gate, u: number): Rates {
  if (gate === 'm') return { alpha: 1.28 * lFunction((13.1 - u) / 4), beta: 1.4 * lFunction((u - 40.1) / 5) };
  if (gate === 'h') return { alpha: 0.128 * Math.exp((17 - u) / 18), beta: 4 / (1 + Math.exp((40 - u) / 5)) };
  if (gate === 'n') return { alpha: 0.08 * lFunction((35.1 - u) / 5), beta: 0.25 * Math.exp((20 - u) / 40) };
  if (gate === 'a') return { alpha: 0.2 * lFunction((13.1 - u) / 10), beta: 0.175 * lFunction((u - 40.1) / 10) };
  return { alpha: 0.0016 * Math.exp((-13 - u) / 18), beta: 0.05 / (1 + Math.exp((10.1 - u) / 5)) };
}

/** Ca チャネルの s,r と Ca 依存 K の c のレート（原著表1,2）。r と c は枝で式が変わる。 */
export function calciumRates(gate: Gate, u: number): Rates {
  if (gate === 's') return { alpha: 1.6 / (1 + Math.exp(-0.072 * (u - 65))), beta: 0.1 * lFunction((u - 51.1) / 5) };
  if (gate === 'r') {
    if (u <= 0) return { alpha: 0.005, beta: 0 };
    const alphaR = 0.005 * Math.exp(-u / 20);
    return { alpha: alphaR, beta: 0.005 - alphaR };
  }
  const sum = 2 * Math.exp(-(u - 6.5) / 27);
  if (u > 50) return { alpha: sum, beta: 0 };
  const alphaC = Math.exp((u - 10) / 11 - (u - 6.5) / 27) / 18.975;
  return { alpha: alphaC, beta: sum - alphaC };
}

/** 絶対電位 V（mV）でのレート。表は u で書かれているので、ここで u = V + 60 に直す。 */
export function rates(gate: Gate, v: number): Rates {
  const u = v - REST;
  if (gate === 's' || gate === 'r' || gate === 'c') return calciumRates(gate, u);
  return fastRates(gate, u);
}

/** 行き先 x∞ = α/(α+β)（「ゲートの式」）。 */
export function steady(gate: Gate, v: number): number {
  const r = rates(gate, v);
  return r.alpha / (r.alpha + r.beta);
}

/** 時定数 τ = 1/(α+β)（ms、「ゲートの式」）。 */
export function timeConstant(gate: Gate, v: number): number {
  const r = rates(gate, v);
  return 1 / (r.alpha + r.beta);
}

// ---- 時定数の比較 ----
export const V_DOMAIN: [number, number] = [-80, 40];

/** V_DOMAIN を 0.5 mV 刻みで、x∞ か τ を描く点列（「時定数の比較」の図）。 */
export function gateCurve(gate: Gate, kind: 'steady' | 'tau'): Point[] {
  const points: Point[] = [];
  for (let v = V_DOMAIN[0]; v <= V_DOMAIN[1]; v += 0.5) {
    points.push({ x: v, y: kind === 'steady' ? steady(gate, v) : timeConstant(gate, v) });
  }
  return points;
}

/** 選んだゲートを、表と同じ m,h,n,a,b,s,r,c の順に並べる。 */
export function orderGates(shownGates: Gate[]): Gate[] {
  const ordered: Gate[] = [];
  for (const gate of GATES) if (shownGates.includes(gate)) ordered.push(gate);
  return ordered;
}

/** 並べたゲートごとの x∞ と τ の線（「時定数の比較」の図）。 */
export function gateTraces(orderedGates: Gate[]): { steady: Trace[]; tau: Trace[] } {
  const steadyTraces: Trace[] = [];
  const tauTraces: Trace[] = [];
  for (const gate of orderedGates) {
    steadyTraces.push({ label: gate, points: gateCurve(gate, 'steady') });
    tauTraces.push({ label: gate, points: gateCurve(gate, 'tau') });
  }
  return { steady: steadyTraces, tau: tauTraces };
}

// ---- 区画ごとの密度（原著表3、CA3、mS/cm²）----
/** 行は g_Na, g_Ca, g_DR, g_A, g_AHP, g_C の順、列は区画 1〜19（1〜8 基底側、9 細胞体、10〜19 尖端側）。 */
export const DENSITY = [
  [0, 0, 0, 0, 0, 20, 0, 15, 30, 15, 0, 20, 0, 0, 0, 0, 0, 0, 0],
  [0, 5, 5, 12, 12, 12, 5, 8, 4, 8, 5, 17, 17, 17, 10, 10, 5, 5, 0],
  [0, 0, 0, 0, 0, 20, 0, 5, 15, 5, 0, 20, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0],
  [0, 5, 5, 10, 10, 10, 5, 20, 10, 20, 5, 15, 15, 15, 15, 15, 5, 5, 0],
];
